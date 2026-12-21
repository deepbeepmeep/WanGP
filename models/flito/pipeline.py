# Inference port of apple-aiml-research/ml-flito (Copyright (C) 2026 Apple Inc. All Rights Reserved. See LICENSE).
# Modifications Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""FLiTo generation, native PBR decoding and mesh-conditioned material transfer."""
import hashlib
import json
import os

import cv2
import numpy as np
import torch
from accelerate import init_empty_weights
from mmgp import offload
from tqdm import tqdm

from models.trellis2 import trellis2_main as trellis
from models.trellis2.export import bake_textures, export_glb, finish_surface, remesh_surface, render_preview, to_gltf_mesh
from models.trellis2.fdg_mesh import decode_fdg, flexible_dual_grid_to_mesh
from models.trellis2.sparse import SparseTensor
from models.trellis2.vae import SparseStructureDecoder, SparseUnetDecoder
from shared.mesh3d import BackgroundUnwrap, Mesh, load_mesh
from shared.mesh3d.cleanup import decimate, merge_vertices
from shared.mesh3d.render import splat_preview
from shared.mesh3d.splats import splats_to_ply
from shared.utils import files_locator as fl
from shared.utils.phase_progress import PhaseProgress, check_abort, generation_progress, set_phase_status, text_encoding_progress
from shared.utils.text_encoder_cache import TextEncoderCache
from .decoder import PointDecoder, VoxelDecoder
from .flito_handler import OUTPUTS
from .transformer import Dino, Generator, split_map

RESOLUTION = 1024


def load(module, filename, splits=None, compute_dtype=None):
    offload.load_model_data(module, filename, default_dtype=None, fp32_dtype=compute_dtype, writable_tensors=False, fused_split_map=splits)
    return trellis._keep_checkpoint_dtypes(module)


class Pipeline:
    def __init__(self, filename, model_type, base_type, definition, save_quantized):
        self.device = torch.device("cuda")
        self._interrupt = False
        self.cache = TextEncoderCache()
        self.texture_only = base_type == "flito_texture"
        self.output = definition["flito_output"]
        self.steps = definition["flito_steps"]
        self.splats = self.output == "splats"
        self.mean_flow = base_type != "flito_fm"
        with open(trellis.CONFIG_PATH, encoding="utf-8") as f:
            config = json.load(f)
        with init_empty_weights(include_buffers=True):
            generator = Generator(self.mean_flow)
            dino = Dino()
            head = PointDecoder(self.splats)
            voxel = VoxelDecoder()
            ss = SparseStructureDecoder(**config["ss_decoder"])
            if not self.splats:
                shape = SparseUnetDecoder(**config["shape_decoder"])
            if self.output == "pbr":
                texture = SparseUnetDecoder(**config["texture_decoder"])
        self.transformer = load(generator, filename, generator.split_linear_modules_map, torch.bfloat16)
        dino_file = fl.locate_file(os.path.join("flito", definition["flito_dino"]))
        self.image_encoder = load(dino, dino_file, compute_dtype=torch.bfloat16)
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(generator, model_type, filename, torch.bfloat16, None)
        lito, _ = OUTPUTS[self.output]
        self.head = load(head, fl.locate_file(os.path.join("flito", lito[1])), split_map(512))
        self.voxel = load(voxel, fl.locate_file(os.path.join("flito", lito[0])), split_map(1024))
        ss.lock_checkpoint_fp32_modules()
        self.ss_decoder = load(ss, fl.locate_file(trellis.SS_DECODER_FILE))
        if not self.splats:
            self.shape_decoder = load(shape, fl.locate_file(trellis.SHAPE_DECODER_FILE))
        if self.output == "pbr":
            self.texture_decoder = load(texture, fl.locate_file(trellis.TEXTURE_DECODER_FILE))

    def pipe(self):
        return {key: value for key, value in vars(self).items() if isinstance(value, torch.nn.Module)}

    def _encode(self, image):
        from preprocessing.rembg.assets import OBJECT_MODEL, selected_model
        key = hashlib.sha256(image.tobytes() + repr((image.mode, image.size, selected_model(OBJECT_MODEL))).encode()).digest()

        def encode(_):
            rgba = prepare_image(image).to(self.device)
            with text_encoding_progress(self.image_encoder.layer, title="Encoding Image", next_status="Preparing Shape Tokens"):
                features = self.image_encoder(rgba[:, :3])
            check_abort()
            return [(features, rgba)]

        return self.cache.encode(encode, ["image"], cache_keys=[key], device=self.device)[0]

    def _sample(self, encoded, seed, steps, guidance, callback):
        generator = torch.Generator(device=self.device).manual_seed(seed)
        x = torch.randn((1, 8192, 32), generator=generator, device=self.device, dtype=torch.float32)
        ts = torch.linspace(0 if self.mean_flow else 1e-4, 1, steps + 1, device=self.device, dtype=torch.float32)
        title = "Denoising Shape Tokens"
        if callback is not None:
            callback(-1, None, True, override_num_inference_steps=steps, progress_title=title)
        for i in tqdm(range(steps), desc=title):
            start, end = ts[i], ts[i + 1]
            velocity = self.transformer(x, start, end, *encoded, guidance)
            check_abort()
            if self.steps == 25:  # LiTo FM teacher uses Heun, including the final interval
                predicted = x + (end - start) * velocity
                velocity = (velocity + self.transformer(predicted, end, end, *encoded, guidance)) * 0.5
            x = x + (end - start) * velocity
            if callback is not None:
                callback(i, None, False, override_num_inference_steps=steps, progress_title=title)
            check_abort()
        return x.mul_(1.6464).add_(0.0661)

    def _cells(self, tokens):
        with PhaseProgress(4, "Predicting Occupancy", "blocks") as progress:
            latent = self.voxel(tokens, progress.advance)
        set_phase_status("Decoding Occupancy")
        coords = torch.nonzero(self.ss_decoder(latent)[0, 0].permute(2, 1, 0) >= 0).int()
        if not len(coords):
            raise ValueError("FLiTo found no occupied cells. Try a centered, unobstructed object image.")
        return coords

    def _head(self, tokens, coords, material):
        with PhaseProgress(6, "Decoding Gaussians" if self.splats else "Predicting Surface Features", "blocks") as progress:
            return self.head(tokens, coords, progress.advance, material)

    @staticmethod
    def _decode(decoder, features, coords, title, subdivisions=None):
        with PhaseProgress(decoder.block_count(), title, "blocks") as progress:
            return decoder([SparseTensor(features, coords)], subdivisions, progress=progress.advance)

    def _bake(self, surface, coords, material, subdivisions, size, offset, target=None):
        voxels, _ = self._decode(self.texture_decoder, material, coords, "Decoding Material", subdivisions)
        voxels.feats.mul_(0.5).add_(0.5)
        options = {}
        if target is not None:
            from .transfer import Projection
            set_phase_status("Aligning Material to Mesh")
            options["sample"] = Projection(target, voxels.coords, RESOLUTION)
            set_phase_status("Unwrapping UVs")
            surface = surface.result(check_abort=check_abort, progress=True)
        vertices, faces, uvs, base, mr = bake_textures(surface, voxels, voxels.feats, RESOLUTION, size, offset, **options)
        return vertices, faces, uvs, base[..., :3].contiguous(), mr

    def _mesh(self, tokens, max_faces, size):
        coords = self._cells(tokens)
        shape, material = self._head(tokens, coords, bool(size))
        fields, flags = self._decode(self.shape_decoder, shape, coords, "Decoding Shape")
        set_phase_status("Extracting Surface")
        raw = list(flexible_dual_grid_to_mesh(fields, *decode_fdg(fields.feats, self.shape_decoder.voxel_margin), RESOLUTION))
        del fields
        if not raw[1].numel():
            raise ValueError("FLiTo could not extract a surface. Try another seed or object image.")
        vertices, faces, offset = remesh_surface(raw, RESOLUTION)
        set_phase_status("Simplifying Mesh")
        surface = finish_surface(vertices.cpu(), faces.cpu(), max_faces, size)
        del vertices, faces
        check_abort()
        if not size:
            return to_gltf_mesh(surface.vertices, surface.faces)
        return to_gltf_mesh(*self._bake(surface, coords, material, flags, size, offset))

    def _transfer(self, mesh, tokens, size, max_faces):
        """The native head is trained on its own geometry. Only project its materials onto the target."""
        set_phase_status("Preparing Mesh")
        mesh = merge_vertices(Mesh(mesh.vertices.float().cpu(), mesh.faces.cpu()))
        if max_faces and len(mesh.faces) > max_faces:
            mesh = decimate(mesh, max_faces)
        if not len(mesh.faces):
            raise ValueError("FLiTo Texture needs a non-empty triangle mesh.")
        unwrap = BackgroundUnwrap(mesh, resolution=size, max_faces=trellis.UNWRAP_REGION_FACES)
        try:
            coords = self._cells(tokens)
            shape, material = self._head(tokens, coords, True)
            fields, flags = self._decode(self.shape_decoder, shape, coords, "Decoding Shape")
            del fields
            vertices, faces, uvs, base, mr = self._bake(unwrap, coords, material, flags, size, 0.0, target=mesh)
        finally:
            unwrap.close()
        return Mesh(vertices.cpu(), faces.cpu(), uvs=uvs.cpu(), base_color=base, metallic_roughness=mr)

    @generation_progress
    @torch.inference_mode()
    def texture_mesh(self, mesh, image, seed, max_faces, texture_size, callback=None, set_progress_status=None, object_camera=None):
        tokens = self._sample(self._encode(image), seed, 1, 1.0, callback)
        return self._transfer(mesh, tokens, texture_size, max_faces)

    @generation_progress
    @torch.inference_mode()
    def generate(self, seed, sampling_steps, guide_scale, batch_size, original_input_ref_images, custom_settings, model_mode=None,
                 input_custom=None, callback=None, set_progress_status=None, **kwargs):
        encoded = self._encode(original_input_ref_images[0])
        if self.texture_only:
            set_phase_status("Loading Mesh")
            source = load_mesh(input_custom)
        steps, guidance = (sampling_steps, guide_scale) if self.steps == 25 else (self.steps, 1.0)
        previews, files = [], []
        for i in range(batch_size):
            tokens = self._sample(encoded, seed + i, steps, guidance, callback)
            if self.splats:
                splats = self._head(tokens, self._cells(tokens), False)
                set_phase_status("Rendering Preview")
                previews.append(splat_preview(splats, 512).cpu())
                set_phase_status("Exporting Splats")
                files.append(splats_to_ply(**splats))
                del splats
            else:
                size = int(custom_settings.get("texture_size", 2048))
                if self.texture_only:
                    mesh = self._transfer(source, tokens, size, int(custom_settings.get("max_faces", 0)))
                else:
                    mesh = self._mesh(tokens, int(custom_settings.get("max_faces", 100000)), size if model_mode == "pbr" else 0)
                set_phase_status("Exporting Mesh")
                files.append(export_glb(mesh))
                previews.append(render_preview(mesh))
                del mesh
            check_abort()
        return {"x": torch.stack(previews, dim=1), "splats" if self.splats else "meshes": files}


def prepare_image(image):
    """Apple demo defaults: keep the optical axis, 80% fill, resize premultiplied RGBA over black."""
    if image.mode != "RGBA" or image.getextrema()[3][0] == 255:
        image = trellis._rembg(image.convert("RGB"))
    ys, xs = np.nonzero(np.asarray(image.getchannel("A")) > 204)
    if not len(xs):
        raise ValueError("FLiTo needs a visible object. Check the image or its alpha mask.")
    cx, cy = image.width / 2, image.height / 2
    size = max(1, int(max(cx - xs.min(), xs.max() - cx, cy - ys.min(), ys.max() - cy) * 2 / 0.8))
    left, top = int(cx - size / 2), int(cy - size / 2)
    pixels = np.asarray(image.crop((left, top, left + size, top + size)), dtype=np.float32) / 255
    pixels[..., :3] *= pixels[..., 3:]
    pixels = cv2.resize(pixels, (518, 518), interpolation=cv2.INTER_AREA)
    pixels[..., :3] = (pixels[..., :3] - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    return torch.from_numpy(pixels).permute(2, 0, 1)[None]
