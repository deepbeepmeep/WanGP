# Grog3D pipeline: unposed views -> VGGT-Omega points and cameras -> sparse structure, geometry and texture flows grounded in the
# points -> repaired, optionally textured scene mesh. Inference port of facebookresearch/grog3d (grog3d/inference/{pipeline,texture,
# postprocess,run}.py, grog3d/models/encoders.py).
# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the FAIR Noncommercial Research License (LICENSE in this folder).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# WanGP changes: the flows, decoders, DINOv3 encoder, mesh extraction, remeshing and texture baking of WanGP's TRELLIS.2 port; the
# point encoder run once per flow stage; the texture stage voxelizes the repaired mesh with WanGP's flexible dual grid (upstream: its
# own grid-crossing kernel); the mesh repair keeps the inner shell of the narrow band (a room's visible side) without projecting it
# back; one cube over the whole scene (upstream's tiled --chunks mode is not ported).
import hashlib
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from mmgp import offload, runtime
from PIL import Image
from tqdm import tqdm

from models.recon3d.dinov2 import QKV_SPLIT_MAP
from models.trellis2 import sampler
from models.trellis2.dinov3 import IMAGE_MEAN, IMAGE_STD, DINOv3ViT
from models.trellis2.dit import fused_split_map
from models.trellis2.export import bake_textures, export_glb
from models.trellis2.fdg_mesh import compact, decode_fdg, fill_holes, flexible_dual_grid_to_mesh, remove_duplicate_faces, remove_small_components
from models.trellis2.remesh import remesh_narrow_band
from models.trellis2.sparse import SparseTensor
from models.trellis2.trellis2_main import (CONFIG_PATH as TRELLIS2_CONFIG, IMAGE_ENCODER_FILE, SHAPE_DECODER_FILE, SHAPE_ENCODER_FILE, SS_DECODER_FILE,
                                           TEXTURE_DECODER_FILE, _keep_checkpoint_dtypes, _load_module)
from models.trellis2.vae import SparseStructureDecoder, SparseUnetDecoder
from shared.utils import files_locator as fl
from shared.utils.phase_progress import PhaseProgress, check_abort, generation_progress, set_phase_status, text_encoding_progress
from shared.utils.text_encoder_cache import TextEncoderCache
from shared.utils.video_decode import decode_video_frame_indices_ffmpeg, probe_video_stream_metadata
from . import points as P
from .flow import GrogFlowDiT
from .settings import BAKE_FACES, DEFAULTS, MAX_VIEWS, OUTDOOR_FILTERS, VGGT_FILE
from .vggt_omega import VGGTOmega

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "configs", "grog3d.json")
PATCH = 16
PREVIEW_SIZE = 512
REPAIR_FACES = 1000000  # the repaired mesh a texture is sampled on (upstream POSTPROCESS_FACES)
UNWRAP_REGION_FACES = 40000
CACHE_MB = 256  # the DINOv3 tokens of MAX_VIEWS views at both sizes (FP32 on the CPU, views up to 2:1)
OPENCV_TO_GLTF = (1.0, -1.0, -1.0)  # a 180 degree turn about X: +Y up, the first camera looking down -Z


def _fit(image, width, height):
    """image centre-cropped to the reference aspect ratio and resized to the reference size."""
    if image.size == (width, height):
        return image
    scale = max(width / image.width, height / image.height)
    size = (max(width, round(image.width * scale)), max(height, round(image.height * scale)))
    image = image.resize(size, Image.Resampling.LANCZOS)
    left, top = (size[0] - width) // 2, (size[1] - height) // 2
    return image.crop((left, top, left + width, top + height))


def _opencv_to_gltf(vertices):
    return vertices * vertices.new_tensor(OPENCV_TO_GLTF)


class model_factory:
    def __init__(self, model_filename, model_type, base_model_type, save_quantized=False):
        self.device = torch.device("cuda")
        with open(CONFIG_PATH, encoding="utf-8") as reader:
            self.config = json.load(reader)
        with open(TRELLIS2_CONFIG, encoding="utf-8") as reader:
            trellis = json.load(reader)
        self.trellis = trellis
        dit, point = self.config["dit"], self.config["point"]
        with init_empty_weights():
            container = nn.ModuleDict({name: GrogFlowDiT(**stage, point_args=point, camera_channels=self.config["camera_channels"], **dit)
                                       for name, stage in self.config["stages"].items()})
        # BF16 checkpoint (INT8 linears compute in BF16); the fused q/k/v and k/v projections of the blocks are split at load
        offload.load_model_data(container, model_filename[0], writable_tensors=False, default_dtype=None, fp32_dtype=torch.bfloat16,
                                fused_split_map=fused_split_map(dit["model_channels"]))
        container.eval().requires_grad_(False)
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(container, model_type, model_filename[0], torch.bfloat16, None)
        self.flows = {name: _keep_checkpoint_dtypes(flow) for name, flow in container.items()}
        self.transformer = self.flows["ss_flow"]
        with init_empty_weights(include_buffers=True):
            vggt = VGGTOmega()
        offload.load_model_data(vggt, fl.locate_file(VGGT_FILE), writable_tensors=False, default_dtype=None, fused_split_map=QKV_SPLIT_MAP)
        self.vggt = _keep_checkpoint_dtypes(vggt)
        with init_empty_weights():
            image_encoder = DINOv3ViT(**trellis["image_encoder"])
            ss_decoder, shape_decoder = SparseStructureDecoder(**trellis["ss_decoder"]), SparseUnetDecoder(**trellis["shape_decoder"])
            from models.supratex.encoder import SparseUnetEncoder
            shape_encoder, texture_decoder = SparseUnetEncoder(**trellis["shape_encoder"]), SparseUnetDecoder(**trellis["texture_decoder"])
        ss_decoder.lock_checkpoint_fp32_modules()
        self.ss_decoder = _load_module(ss_decoder, fl.locate_file(SS_DECODER_FILE))
        self.shape_decoder = _load_module(shape_decoder, fl.locate_file(SHAPE_DECODER_FILE))
        self.shape_encoder = _load_module(shape_encoder, fl.locate_file(SHAPE_ENCODER_FILE))
        self.texture_decoder = _load_module(texture_decoder, fl.locate_file(TEXTURE_DECODER_FILE))
        self.image_encoder = _load_module(image_encoder, fl.locate_file(IMAGE_ENCODER_FILE))
        self.cache = TextEncoderCache(CACHE_MB)
        self._interrupt = False

    def pipe(self):
        return {"transformer": self.flows["ss_flow"], "transformer2": self.flows["geo_flow"], "transformer3": self.flows["tex_flow"], "vggt": self.vggt,
                "image_encoder": self.image_encoder, "ss_decoder": self.ss_decoder, "shape_decoder": self.shape_decoder, "shape_encoder": self.shape_encoder,
                "texture_decoder": self.texture_decoder}

    # ---- views and scene ----
    def _views(self, photos, video, max_frames):
        """The photos then evenly spaced video frames (the last frame of a video is skipped: recordings often end on an incomplete one), at
        most MAX_VIEWS, every view centre-cropped and resized to the first one. Returns (PIL images, source names)."""
        views = [(photo.convert("RGB"), f"photo {index + 1}") for index, photo in enumerate(photos[:MAX_VIEWS])]
        if video is not None and len(views) < MAX_VIEWS:
            set_phase_status("Reading Video Frames")
            metadata = probe_video_stream_metadata(video)
            if metadata is None or not metadata["frame_count"]:
                raise ValueError("Could not read the frames of the reference video.")
            usable = max(1, int(metadata["frame_count"]) - 1)
            count = min(int(max_frames), MAX_VIEWS - len(views), usable)
            for index in sorted(set(np.linspace(0, usable - 1, count).round().astype(int).tolist())):
                views.append((Image.fromarray(decode_video_frame_indices_ffmpeg(video, [index], bridge="numpy")[0]).convert("RGB"), f"frame {index}"))
                check_abort()
        if not views:
            raise ValueError("Grog3D needs photos or a reference video.")
        width, height = views[0][0].size
        return [_fit(image, width, height) for image, _ in views], [source for _, source in views]

    def _dino(self, images, size):
        """DINOv3 tokens (views, 5 + patches, 1024) FP32 of the views resized (LANCZOS) to size (width, height), cached on the CPU by
        content and size."""
        digests = [hashlib.sha1(image.tobytes() + repr(image.size).encode()).hexdigest() for image in images]
        mean = torch.tensor(IMAGE_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGE_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

        def encode(batch):  # one pass over the layers, each view apart: its tokens do not depend on the views encoded with it
            pixels = [(torch.from_numpy(np.asarray(images[index].resize(size, Image.LANCZOS), dtype=np.float32) / 255).permute(2, 0, 1)[None].to(self.device)
                       - mean) / std for index in batch]
            runtime.ensure_loaded(self.image_encoder)
            with text_encoding_progress(self.image_encoder.layer, title="Encoding Views", prompt_count=len(batch), calls=len(batch)):
                return [features[0] for features in self.image_encoder.forward_each(pixels)]

        features = self.cache.encode(encode, list(range(len(images))), device=self.device, parallel=True, cache_keys=[(digest, size) for digest in digests])
        return torch.stack(features).float()

    def _scene(self, images, scene_type, gravity, textured):
        """VGGT-Omega geometry, the optional outdoor filters and gravity frame, the points (scene frame, float64), their confidence and
        colours, the scene cube and the views' DINOv3 tokens (and the square ones the texture flow was trained with)."""
        width, height = images[0].size
        vggt_width = max(PATCH, round(self.config["image_height"] * width / height / PATCH) * PATCH)
        set_phase_status("Preparing Views")
        pixels = torch.cat([F.interpolate(torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).permute(2, 0, 1)[None], size=(self.config["image_height"], vggt_width),
                                          mode="bilinear", antialias=True, align_corners=False) for image in images]).to(self.device)
        with PhaseProgress(self.vggt.aggregator.layer_count, "Estimating Depth and Cameras", "layers") as progress:
            output = self.vggt(pixels, progress=progress.advance)
        geometry = P.Geometry(output["depth"], output["confidence"], output["extrinsics"], output["intrinsics"], output["camera_tokens"])
        del output
        filters = OUTDOOR_FILTERS if scene_type == "outdoor" else {}
        geometry, dropped = P.filter_points(geometry, filters.get("cull_radius"), filters.get("drop_floaters"))
        if dropped:
            tqdm.write(f"[Grog3D] point filters dropped {dropped}")
        frame = None
        if gravity:
            set_phase_status("Levelling the Scene")
            frame = P.estimate_gravity_frame(geometry)
        view_points, confidence = P.observations(geometry, frame=frame)
        cube, _ = P.fit_cube(view_points)
        scene = {"geometry": geometry, "frame": frame, "points": view_points.reshape(-1, 3), "confidence": confidence.reshape(-1),
                 "rgb": pixels.permute(0, 2, 3, 1).reshape(-1, 3), "cube": cube, "size": (vggt_width, self.config["image_height"])}
        scene["cond"] = self._dino(images, (vggt_width, self.config["image_height"]))
        if textured:
            scene["square_cond"] = self._dino(images, (self.config["image_height"], self.config["image_height"]))
        return scene

    def _pack(self, scene, cube, resolution, generator):
        return P.pack(scene["points"], scene["confidence"], scene["rgb"], cube, resolution, generator)

    # ---- sampling ----
    def _denoise(self, flow, noise, context, coords, params, steps, title, callback, residual, guidance=None, concat=None, dense=False):
        """Euler sampling of one flow over the tokens of one sample (dense structure grid or sparse voxels)."""
        guidance = params["guidance_strength"] if guidance is None else guidance
        phases = flow.phases(coords).to(self.device)
        channels = noise.shape[1]

        def model(x, t, contexts):
            tokens = x.view(1, channels, -1).transpose(1, 2).contiguous() if dense else x[None]
            if concat is not None:
                tokens = torch.cat([tokens, concat[None]], dim=-1)
            outputs = flow(tokens, t, contexts, phases, residual=residual)
            return [out.transpose(1, 2).reshape(noise.shape) if dense else out[0] for out in outputs]

        bar = tqdm(total=steps, desc=title)

        def on_step(step):
            bar.update(1)
            if callback is not None:
                callback(step, None, False, override_num_inference_steps=steps, progress_title=title)
            check_abort()

        if callback is not None:
            callback(-1, None, True, override_num_inference_steps=steps, progress_title=title)
        try:
            return sampler.sample(model, noise, context, torch.zeros_like(context), steps, params["rescale_t"], guidance, params["guidance_rescale"],
                                  params["guidance_interval"], self.config["sigma_min"], sampler.dense_std if dense else sampler.sparse_std, on_step)
        finally:
            bar.close()

    def _normalization(self, name):
        stats = self.trellis[name]
        return (torch.tensor(stats["mean"], dtype=torch.float32, device=self.device)[None],
                torch.tensor(stats["std"], dtype=torch.float32, device=self.device)[None])

    def _decode(self, decoder, x, title, subdivisions=None):
        with PhaseProgress(decoder.block_count(False), title, "blocks") as progress:
            return decoder([x], subdivisions, False, progress=progress.advance)

    def _geometry(self, scene, seed, steps, guidance, callback):
        """Sparse structure then geometry flows over the scene cube: the raw mesh (vertices in its [-0.5, 0.5]^3 frame, faces)."""
        generator = torch.Generator(device="cpu").manual_seed(seed)  # upstream draws both noises from the seeded CPU stream
        point_generator = torch.Generator(device=self.device).manual_seed(seed)
        samplers = self.config["samplers"]
        flow = self.flows["ss_flow"]
        set_phase_status("Encoding Points")
        context = flow.view_context(scene["cond"], scene["geometry"].camera_tokens)
        residual = flow.point_residual(*self._pack(scene, scene["cube"], flow.resolution, point_generator))
        grid = flow.resolution
        noise = torch.randn(1, flow.in_channels, grid, grid, grid, generator=generator, device="cpu").to(self.device)
        axis = torch.arange(grid, device="cpu")
        coords = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
        latent = self._denoise(flow, noise, context, coords, samplers["structure"], steps, "Denoising Structure", callback, residual, guidance, dense=True)
        del context, residual
        set_phase_status("Decoding Structure")
        occupied = F.max_pool3d((self.ss_decoder(latent) > 0).float(), 2, 2, 0) > 0.5
        coords = torch.argwhere(occupied[0, 0]).int()
        del latent, occupied
        if not len(coords):
            raise ValueError("Grog3D found no surface in this scene.")
        flow = self.flows["geo_flow"]
        set_phase_status("Encoding Points")
        context = flow.view_context(scene["cond"], scene["geometry"].camera_tokens)
        residual = flow.point_residual(*self._pack(scene, scene["cube"], flow.resolution, point_generator), coords)
        noise = torch.randn(coords.shape[0], flow.in_channels, generator=generator, device="cpu").to(self.device)
        slat = self._denoise(flow, noise, context, coords, samplers["geometry"], steps, "Denoising Geometry", callback, residual, guidance)
        del context, residual, noise
        mean, std = self._normalization("shape_normalization")
        fields, _ = self._decode(self.shape_decoder, SparseTensor(slat * std + mean, coords), "Decoding Geometry")
        del slat
        set_phase_status("Extracting Surface")
        resolution = self.config["geometry_resolution"]
        mesh = list(flexible_dual_grid_to_mesh(fields, *decode_fdg(fields.feats, self.trellis["shape_decoder"]["voxel_margin"]), resolution))
        del fields
        tqdm.write(f"[Grog3D] {len(coords)} geometry tokens, {len(mesh[1])} raw faces, scene cube {scene['cube'].lo.tolist()} side {float(scene['cube'].side):.4f}")
        return mesh

    def _repair(self, mesh, max_faces):
        """Upstream's repair of the raw surface: small then large holes filled, a narrow-band remesh that keeps both shells (rooms are
        seen from inside), decimation and cleanup. Returns (vertices, faces) on the CPU in the cube frame."""
        from shared.mesh3d import Mesh
        from shared.mesh3d.cleanup import decimate

        set_phase_status("Repairing Mesh")
        vertices, faces = compact(*mesh)
        mesh.clear()
        for perimeter in self.config["hole_perimeters"]:
            vertices, faces = fill_holes(vertices, faces, perimeter)
        vertices, faces = remesh_narrow_band([vertices, faces], self.config["geometry_resolution"], self.config["remesh_band"], keep_inner=True)
        check_abort()
        vertices, faces = vertices.cpu(), faces.cpu()
        if faces.shape[0] > max_faces:
            set_phase_status("Simplifying Mesh")
            simplified = decimate(Mesh(vertices, faces), max_faces, parts=2, welded=True)
            vertices, faces = simplified.vertices, simplified.faces
        vertices, faces = remove_small_components(vertices, remove_duplicate_faces(faces), self.config["min_component_area"])
        return fill_holes(vertices, faces, self.config["hole_perimeters"][0])

    def _texture(self, scene, vertices, faces, seed, steps, texture_size, callback):
        """PBR texture of the repaired mesh (scene frame): the mesh in its own cube (its bound padded 2 % per side) is encoded as a shape
        latent, the texture flow samples the material latent conditioned on the square views and the points in that cube, and the
        decoded material voxels are baked into a UV atlas of the mesh reduced to BAKE_FACES. Returns a textured shared.mesh3d Mesh."""
        from models.supratex import dual_grid, encoder
        from shared.mesh3d import BackgroundUnwrap, Mesh
        from shared.mesh3d.cleanup import decimate

        resolution = self.config["texture_resolution"]
        lo, hi = vertices.amin(0), vertices.amax(0)
        side = float((hi - lo).max()) * (1.0 + 2.0 * self.config["texture_pad"])
        centre = (lo + hi) / 2
        cube = P.Cube(lo=(centre - side / 2).to(self.device, torch.float64), side=torch.tensor(side, dtype=torch.float64, device=self.device))
        baked = decimate(Mesh(vertices.float(), faces), BAKE_FACES, parts=2, welded=True) if faces.shape[0] > BAKE_FACES else Mesh(vertices.float(), faces)
        unwrap = BackgroundUnwrap(baked, max_faces=UNWRAP_REGION_FACES)  # xatlas in a child process, overlapped with the GPU stages
        try:
            def to_cube(points):
                return ((points.to(self.device, torch.float64) - cube.lo) / cube.side - 0.5).float()

            set_phase_status("Encoding Shape")
            voxels, offsets, intersected = dual_grid.mesh_to_flexible_dual_grid((to_cube(vertices) + 0.5) * resolution, faces.to(self.device), resolution)
            check_abort()
            shape, levels = self.shape_encoder([encoder.shape_input(voxels, offsets, intersected)])
            del voxels, offsets, intersected
            flow = self.flows["tex_flow"]
            mean, std = self._normalization("shape_normalization")
            concat = (shape.feats - mean) / std
            set_phase_status("Encoding Points")
            context = flow.view_context(scene["square_cond"], scene["geometry"].camera_tokens)
            residual = flow.point_residual(*self._pack(scene, cube, flow.resolution, torch.Generator(device=self.device).manual_seed(seed)), shape.coords)
            generator = torch.Generator(device=self.device).manual_seed(seed)  # upstream's texture noise stream
            noise = torch.randn(len(shape), flow.in_channels - concat.shape[1], generator=generator, device=self.device)
            latents = self._denoise(flow, noise, context, shape.coords, self.config["samplers"]["texture"], steps, "Denoising Texture", callback, residual, concat=concat)
            del concat, noise, context, residual
            mean, std = self._normalization("texture_normalization")
            subdivisions = encoder.decoder_subdivisions(levels, shape.coords)  # the decoder rebuilds exactly the encoded voxels
            material, _ = self._decode(self.texture_decoder, SparseTensor(latents * std + mean, shape.coords), "Decoding Texture", subdivisions)
            material.feats.mul_(0.5).add_(0.5)
            del latents, shape, levels, subdivisions
            set_phase_status("Unwrapping UVs")
            unwrapped = unwrap.result(check_abort=check_abort, progress=True)
        finally:
            unwrap.close()
        cube_mesh = Mesh(to_cube(unwrapped.vertices), unwrapped.faces.to(self.device), uvs=unwrapped.uvs.to(self.device))
        _, faces, uvs, base_color, metallic_roughness = bake_textures(cube_mesh, material, material.feats, resolution, texture_size, 0.0)
        del material, cube_mesh
        return Mesh(unwrapped.vertices.float().cpu(), faces.cpu(), uvs=uvs.cpu(), base_color=base_color[..., :3].contiguous(), metallic_roughness=metallic_roughness)

    def _cameras(self, scene, sources):
        """Every view's camera in the mesh's glTF frame (camera looking down -Z), for the viewer's walk mode."""
        geometry = scene["geometry"]
        extrinsics = geometry.extrinsics.double()
        world_to_camera = torch.eye(4, dtype=torch.float64, device=extrinsics.device).repeat(len(extrinsics), 1, 1)
        world_to_camera[:, :3] = extrinsics
        to_reference = world_to_camera[0] @ torch.linalg.inv(world_to_camera)  # camera -> reference camera frame (the mesh frame)
        flip = torch.diag(torch.tensor((*OPENCV_TO_GLTF, 1.0), dtype=torch.float64, device=extrinsics.device))
        camera_to_world = (flip @ to_reference @ flip).cpu()
        width, height = scene["size"]
        intrinsics = geometry.intrinsics.cpu()
        return [{"view": index, "source": source, "width": width, "height": height, "camera_to_world": camera_to_world[index].tolist(),
                 "intrinsics": intrinsics[index].tolist(), "fov_x_degrees": math.degrees(2 * math.atan(width / (2 * float(intrinsics[index, 0, 0])))),
                 "fov_y_degrees": math.degrees(2 * math.atan(height / (2 * float(intrinsics[index, 1, 1]))))} for index, source in enumerate(sources)]

    def _preview(self, mesh, scene):
        """Thumbnail seen from the first view (square, covering its whole field of view)."""
        from shared.mesh3d.render import perspective, render

        geometry = scene["geometry"]
        width, height = scene["size"]
        intrinsics = geometry.intrinsics[0]
        fov = 2 * math.degrees(math.atan(max(width / (2 * float(intrinsics[0, 0])), height / (2 * float(intrinsics[1, 1])))))
        near = 0.01 * float(torch.nanmedian(geometry.depth[0]))
        device = self.device
        projection = perspective(fov, 1.0, near, 1e4 * near, device=device)
        view = torch.eye(4, dtype=torch.float32, device=device)
        textures = {name: None if value is None else value.to(device) for name, value in (("uvs", mesh.uvs), ("base_color", mesh.base_color),
                                                                                          ("metallic_roughness", mesh.metallic_roughness))}
        shown = type(mesh)(mesh.vertices.to(device), mesh.faces.to(device), **textures)
        image = render(shown, (view[None], projection[None]), PREVIEW_SIZE, "shaded", supersample=2)[0]
        return image.permute(2, 0, 1).mul(2).sub(1).cpu()

    @generation_progress
    @torch.inference_mode()
    def generate(self, seed, sampling_steps, guide_scale, model_mode, custom_settings, original_input_ref_images=None, video_guide=None, callback=None,
                 set_progress_status=None, **kwargs):
        """original_input_ref_images: the photos (PIL), the first one the reference view; video_guide: the Reference Video file or None."""
        from shared.mesh3d import Mesh

        settings = DEFAULTS | custom_settings
        textured = model_mode == "textured"
        images, sources = self._views(original_input_ref_images or [], video_guide, settings["max_frames"])
        tqdm.write(f"[Grog3D] {len(images)} views ({', '.join(sources)})")
        scene = self._scene(images, settings["scene"], int(settings["gravity"]), textured)
        del images
        mesh = self._geometry(scene, int(seed), int(sampling_steps), float(guide_scale), callback)
        vertices, faces = self._repair(mesh, REPAIR_FACES if textured else int(settings["max_faces"]))
        cube = scene["cube"]
        vertices = (vertices.double() + 0.5) * float(cube.side) + cube.lo.double().cpu()  # the scene frame
        if textured:
            result = self._texture(scene, vertices, faces, int(seed), int(sampling_steps), int(settings["texture_size"]), callback)
            vertices, faces = result.vertices.double(), result.faces
        if scene["frame"] is not None:
            vertices = vertices @ scene["frame"].double().cpu()  # back to the first view's frame
        vertices = _opencv_to_gltf(vertices.float())
        mesh = Mesh(vertices, faces.long(), uvs=result.uvs, base_color=result.base_color, metallic_roughness=result.metallic_roughness) if textured \
            else Mesh(vertices, faces.long())
        set_phase_status("Exporting Mesh")
        cameras = self._cameras(scene, sources)
        preview = self._preview(mesh, scene)
        glb = export_glb(mesh)
        tqdm.write(f"[Grog3D] {len(faces)} faces{' (textured)' if textured else ''}")
        return {"x": preview[:, None], "meshes": [glb], "side_files": {"_cameras.json": json.dumps(cameras, indent=1).encode("utf-8")}}
