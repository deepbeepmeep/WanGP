# ActionMeshV2 for WanGP: a video, and optionally the mesh of its subject, to an animated mesh. Port of facebook/ActionMeshV2
# (actionmeshv2/pipeline.py and representations/mesh/representation.py).
# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the FAIR Noncommercial Research License (LICENSE in this folder).
# The mesh is reduced to 128 nodes on its surface and an identity free of its pose; a flow model generates the poses of the nodes from the
# video, 16 frames at a time; the mesh then follows them through a skin of 1,024 joints. Without a mesh, TripoSG makes it from the first frame.
# Modified by DeepBeepMeep for WanGP: model loading through MMGP, the WanGP generation contract (GLB bytes and previews), the first
# frame's mesh made by WanGP's own TripoSG model type, the video features cached on the CPU, the guidance branches run block by block when
# that saves weight transfers, WanGP's 3D Refiners and Texturers run on the mesh before its animation, the shared mesh toolkit for mesh
# files, cleanup and previews.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import functools
import hashlib
import json
import os

import torch
from accelerate import init_empty_weights
from mmgp import offload, runtime
from tqdm import tqdm

from models.hunyuan3d.dinov2 import Dinov2Model
from postprocessing.spatial_upsamplers import method_parameters
from shared.attention import attention_shared_state
from shared.mesh3d import load_mesh, mesh_to_glb, skinned_mesh_to_glb
from shared.mesh3d.cleanup import decimate, merge_vertices, remove_floaters
from shared.mesh3d.render import preview
from shared.utils import files_locator as fl, offload_registry
from shared.utils.default_device import keep_default_device
from shared.utils.mesh_postprocessing import process_mesh
from shared.utils.phase_progress import PhaseProgress, check_abort, generation_progress, set_phase_status
from shared.utils.text_encoder_cache import TextEncoderCache
from .decoupler import Decoupler, rigid_copies
from .encoder import SurfaceEncoder, query_points
from .nodes import pack_nodes, sample_window, select_nodes, smooth_positions, unpack_nodes, windows
from .settings import DEFAULT_CUSTOM_SETTINGS, WINDOW
from .skinning import WELD_TOLERANCE, Reference
from .transformer import MotionDiffusionModel
from .video import read_frames, subject_pictures

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "configs", "actionmesh_v2.json")
DECOUPLER_FILE = "actionmesh_v2/actionmesh_v2_mesh_decoupler_bf16.safetensors"
SURFACE_ENCODER_FILE = "triposg/triposg_vae_encoder_fp16.safetensors"
IMAGE_ENCODER_FILE = "hunyuan3d/dinov2_large_fp16.safetensors"
SHAPE_MODEL, SHAPE_NAME = "triposg", "ActionMesh V2 Mesh Generator"  # the model type that makes the mesh of the first frame
PREVIEW_SIZE = 512


def _load(module, filename):
    """A 16-bit checkpoint in its own dtypes, which MMGP keeps (INT8 linears compute in BF16)."""
    offload.load_model_data(module, filename, writable_tensors=False, default_dtype=None, fp32_dtype=torch.bfloat16)
    module._convertWeightsFloatTo = None
    return module.eval().requires_grad_(False)


@functools.cache
def _shape_runtime():
    """TripoSG beside the main model: one for all instances of this model, released with the other extensions."""
    from postprocessing.mesh3d_models import ModelRuntime

    return ModelRuntime(SHAPE_NAME, SHAPE_MODEL)


class model_factory:
    def __init__(self, model_filename, model_type, base_model_type, save_quantized=False):
        self.device = torch.device("cuda")
        self._interrupt = False
        with open(CONFIG_PATH, encoding="utf-8") as reader:
            self.config = json.load(reader)
        with init_empty_weights():
            transformer, decoupler = MotionDiffusionModel(**self.config["transformer"]), Decoupler(**self.config["decoupler"])
            surface_encoder, image_encoder = SurfaceEncoder(**self.config["surface_encoder"]), Dinov2Model(**self.config["image_encoder"])
        self.transformer = _load(transformer, model_filename[0])
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(self.transformer, model_type, model_filename[0], torch.bfloat16, None)
        self.dtype = self.transformer.norm_out.weight.dtype
        self.decoupler = _load(decoupler, fl.locate_file(DECOUPLER_FILE))
        self.surface_encoder = _load(surface_encoder, fl.locate_file(SURFACE_ENCODER_FILE))
        self.image_encoder = _load(image_encoder, fl.locate_file(IMAGE_ENCODER_FILE))
        self.cache = TextEncoderCache()
        self._prepared = (None, None, None)  # (digest of the source frames, crop_subject's pictures and cutout): background removal of the last video

    def pipe(self):
        return {"transformer": self.transformer, "decoupler": self.decoupler, "surface_encoder": self.surface_encoder, "image_encoder": self.image_encoder}

    # ---------------------------------------------------------------- video

    def _subject(self, video, max_frames, step):
        """Square pictures of the video's subject on white, the first one's cutout, the digest that names them, and their frame rate."""
        from preprocessing.rembg.assets import OBJECT_MODEL, selected_model

        set_phase_status("Reading Video")
        frames, fps = read_frames(video, max_frames, step)
        digest = hashlib.sha1(repr((frames[0].shape, selected_model(OBJECT_MODEL))).encode())
        for frame in frames:
            digest.update(frame)
        digest = digest.hexdigest()
        if self._prepared[0] != digest:
            self._prepared = (digest, *subject_pictures(frames))
        return *self._prepared[1:], digest, fps

    def _video_features(self, pictures, digest):
        """DINOv2-L last hidden states (frames, 257, 1024) of the pictures (BitImageProcessor: shortest edge 256 bicubic, center crop 224)."""
        from transformers import BitImageProcessor

        def encode(_):
            processor, size, features = BitImageProcessor(**self.config["image_processor"]), self.config["video_batch"], []
            with PhaseProgress(len(pictures), "Encoding Video", "frames") as progress:
                for start in range(0, len(pictures), size):
                    pixels = processor(images=pictures[start:start + size], return_tensors="pt").pixel_values
                    features.append(self.image_encoder(pixels.to(self.device, torch.float16)).to(self.dtype))
                    progress.advance(len(pixels))
            return [torch.cat(features)]

        return self.cache.encode(encode, ["video"], device=self.device, cache_keys=[("actionmesh_v2_dinov2", digest)])[0]

    # ---------------------------------------------------------------- mesh

    def _shape_model(self):
        """TripoSG, downloaded and loaded the first time a video comes without its mesh, outside inference mode: MMGP updates its weights later."""
        with keep_default_device(), torch.inference_mode(False), torch.no_grad():
            return _shape_runtime().model()

    def _first_frame_mesh(self, picture, seed, max_faces, offloadobj, callback):
        """The Mesh of the subject in the first frame: TripoSG's, reduced and without its small floating parts."""
        settings = self.config["generated_mesh"]
        offloadobj.unload_all()
        try:
            with attention_shared_state():
                mesh = self._shape_model().object_mesh(picture, seed, settings["steps"], settings["guidance_scale"], settings["resolution"], callback)
        finally:
            offload_registry.unload_vram([SHAPE_NAME])
        set_phase_status("Reducing Mesh")
        mesh = remove_floaters(decimate(merge_vertices(mesh), max_faces))
        check_abort()
        return mesh.to("cpu")

    def _finish_mesh(self, mesh, cutout, processors, seed, max_faces, offloadobj, callback):
        """The mesh refined then textured by the chosen processors (model_upsampling), which read the subject's cutout in the first frame. A refiner
        left to its own face count, up to millions, makes max_faces faces: the mesh is animated."""
        def progress(phase, current=None, total=None, unit=None):
            if callback is None or total is None:
                set_phase_status(phase)
            else:
                callback(current - 1, None, False, override_num_inference_steps=total, progress_title=phase, progress_unit=unit)

        refiner, refiner_values = processors["spatial"], dict(processors["spatial_parameters"])
        for limit in (one["name"] for one in (method_parameters(refiner) if refiner else ()) if one.get("setting") == "max_faces"):
            refiner_values[limit] = refiner_values.get(limit) or max_faces
        with keep_default_device(), torch.inference_mode(False), torch.no_grad():
            mesh = process_mesh(mesh, refiner, processors["temporal"], spatial_values=refiner_values, temporal_values=processors["temporal_parameters"],
                                reference_image=cutout, seed=seed, progress_callback=progress, main_offloadobj=offloadobj)
        check_abort()
        return mesh.to("cpu")

    def _factorize(self, reference, seed):
        """The nodes of the reference mesh, indices (K,) and positions (K, 3) of their vertices, and its pose-free identity (1, tokens, 64)."""
        config = self.config
        set_phase_status("Encoding Mesh")
        points = torch.from_numpy(reference.vertices).float().to(self.device)
        nodes = select_nodes(points, config["num_nodes"], config["max_node_candidates"], seed)
        surfaces, positions, rotations = rigid_copies(reference.sample_surface(config["surface_points"], seed).to(self.device), points[nodes], config["rigid_copies"], seed)
        latents = self.surface_encoder(surfaces, query_points(surfaces[0], config["identity_tokens"], seed))
        identity = self.decoupler(latents, pack_nodes(positions, rotations[:, None].expand(-1, len(nodes), -1, -1)))
        check_abort()
        return nodes, points[nodes], identity

    # ---------------------------------------------------------------- motion

    def _denoise(self, features, identity, nodes_ref, seed, steps, guidance_scale, joint_pass, title, callback):
        """Positions (frames, K, 3) and rotations (frames, K, 3, 3) of the nodes in every frame of the video, frame 0 being nodes_ref: windows of
        WINDOW frames, each starting on the last frame of the one before."""
        model, scale, count = self.transformer, self.config["position_scale"], len(nodes_ref)
        packed_ref = pack_nodes(nodes_ref / scale, torch.eye(3, device=self.device).expand(count, 3, 3))
        nodes = torch.zeros((len(features), count, 9), device=self.device)
        nodes[0], done = packed_ref, 1
        spans = windows(len(features), WINDOW)
        total = steps * len(spans)
        together = guidance_scale != 1 and joint_pass and runtime.joint_pass_useful(model, WINDOW * (count + 1), model.width)
        if callback is not None:
            callback(-1, None, True, override_num_inference_steps=total, progress_title=title)
        with tqdm(total=total, desc=title) as bar:
            for window, (start, stop) in enumerate(spans):
                video = features[start:stop]

                def velocity(x, flow_step):
                    branches = [[video]] if guidance_scale == 1 else [[video, None]] if together else [[video], [None]]
                    predictions = [prediction for videos in branches for prediction in model(x, packed_ref, flow_step, identity, videos)]
                    return predictions[0] if guidance_scale == 1 else predictions[1] + guidance_scale * (predictions[0] - predictions[1])

                def on_step(i):
                    bar.update()
                    if callback is not None:
                        callback(window * steps + i, None, False, override_num_inference_steps=total, progress_title=title)
                    check_abort()

                noise = torch.randn((WINDOW, count, 9), generator=torch.Generator(device="cpu").manual_seed(seed + window), device="cpu").to(self.device)
                given = done - start
                sample = sample_window(velocity, noise, nodes[start:stop], given, steps, self.config["flow_shift"], on_step)
                nodes[done:stop] = pack_nodes(*unpack_nodes(sample[given:]))
                done = stop
        positions, rotations = unpack_nodes(nodes)
        return positions * scale, rotations

    # ---------------------------------------------------------------- generation

    @generation_progress
    @torch.inference_mode()
    def generate(self, seed, sampling_steps, guide_scale, batch_size, custom_settings, video_guide, offloadobj, input_custom=None, joint_pass=False,
                 callback=None, set_progress_status=None, model_upsampling=None, **kwargs):
        settings = DEFAULT_CUSTOM_SETTINGS | custom_settings
        max_faces = int(settings["max_faces"])
        given = reference = None
        if input_custom:
            set_phase_status("Loading Mesh")
            given = load_mesh(input_custom, device="cpu")
            if model_upsampling is None:
                reference = Reference(given)
        else:
            self._shape_model()  # its download, if any, comes before the work on the video
        pictures, cutout, digest, fps = self._subject(video_guide, int(settings["max_frames"]), int(settings["frame_step"]))
        features = self._video_features(pictures, digest)
        previews, meshes, side_files = [], [], {}
        for sample_no in range(batch_size):
            sample_seed, suffix = seed + sample_no, f" {sample_no + 1}/{batch_size}" if batch_size > 1 else ""
            if given is None or reference is None:  # a given mesh serves all samples
                mesh = self._first_frame_mesh(pictures[0], sample_seed, max_faces, offloadobj, callback) if given is None else given
                if model_upsampling is not None:
                    mesh = self._finish_mesh(mesh, cutout, model_upsampling, sample_seed, max_faces, offloadobj, callback)
                reference = Reference(mesh, weld_tolerance=0 if given is None else WELD_TOLERANCE)
                side_files[f"_mesh_{sample_no + 1}.glb" if batch_size > 1 and given is None else "_mesh.glb"] = mesh_to_glb(reference.mesh)
            nodes, nodes_ref, identity = self._factorize(reference, sample_seed)
            positions, rotations = self._denoise(features, identity, nodes_ref, sample_seed, sampling_steps, float(guide_scale), joint_pass, "Denoising Motion" + suffix, callback)
            del identity
            set_phase_status("Rigging Mesh")
            skin = reference.skinning(nodes, smooth_positions(positions, float(settings["smoothing"])), rotations)
            check_abort()
            set_phase_status("Exporting Animated Mesh")
            meshes.append(skinned_mesh_to_glb(reference.mesh, skin.joints, skin.weights, skin.rest, skin.positions, skin.rotations, fps))
            middle = skin.deform(reference.mesh.vertices, len(features) // 2)
            previews.append(preview(reference.mesh.replace(vertices=middle, normals=None).to(self.device), PREVIEW_SIZE).cpu())
            del skin, positions, rotations
            check_abort()
        return {"x": torch.stack(previews, dim=1), "meshes": meshes, "side_files": side_files}
