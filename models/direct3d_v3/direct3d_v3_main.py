# Direct3D-V3 mesh refinement for WanGP, inference port of DreamTechAI/Direct3D-V3 (direct3d/pipeline.py and
# direct3d/schedulers/x0_prediction_sampler.py: MIT License, Copyright (c) 2026 Direct3D-V3 contributors; see LICENSE in this folder).
# A coarse mesh and a picture of the same object in, a detailed geometry-only mesh out: a cascade of up to three stages (512, 1024 and
# 1536 SDF grids), each denoising the raw SDF of the 8^3 patches the current mesh touches (x0 prediction, fresh noise at each step,
# guidance against an all-zero condition inside t in (0.1, 0.9)) and extracting the next mesh by sparse marching cubes.
# Modified by DeepBeepMeep for WanGP: model loading through MMGP, the WanGP generation contract (GLB bytes and previews), explicit
# devices, the image features cached on the CPU, the guidance branch skipped at the steps whose guidance scale is 1 (upstream computes
# it and adds it back), the guidance branches run block by block when that saves weight transfers, the output kept in the input mesh's
# frame (upstream leaves it in the normalized cube) and the shared mesh toolkit for decimation, previews and GLB export.
# Modifications Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import hashlib
import json
import os

import torch
from accelerate import init_empty_weights
from mmgp import offload, runtime
from tqdm import tqdm

from shared.mesh3d import Mesh, load_mesh, mesh_to_glb
from shared.mesh3d.cleanup import decimate
from shared.mesh3d.mesh import vertex_normals
from shared.mesh3d.render import preview
from shared.utils import files_locator as fl
from shared.utils.phase_progress import check_abort, generation_progress, set_phase_status, text_encoding_progress
from shared.utils.text_encoder_cache import TextEncoderCache
from .dit import Cascade
from .encoder import DINOv3Features, encoder_pixels, prepare_image
from .mesh import mesh_patches, sparse_marching_cubes

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "configs", "direct3d_v3.json")
ENCODER_FILE = "dinov3_vith16plus/dinov3_vith16plus_lvd1689m_bf16.safetensors"
LEVELS = (512, 1024, 1536)
DEFAULT_SETTINGS = {"level": 1024, "max_faces": 0, "max_tokens": 180000}
DEFAULT_FACES = 4_000_000  # upstream's simplification target
PREVIEW_SIZE = 512


def _keep_dtypes(module):
    """MMGP keeps the checkpoint dtypes (no conversion to the shared default dtype)."""
    module._convertWeightsFloatTo = None
    return module.eval().requires_grad_(False)


def _image_digest(image):
    digest = hashlib.sha1(image.tobytes())
    digest.update(repr((image.mode, image.size)).encode())
    return digest.hexdigest()


def _has_alpha_cutout(image):
    """Whether the image carries its own cutout (transparent pixels)."""
    return (image.mode in ("RGBA", "LA") or image.mode == "P" and "transparency" in image.info) and image.convert("RGBA").getextrema()[3][0] < 255


class model_factory:
    def __init__(self, model_filename, model_type, base_model_type, save_quantized=False):
        self.device = torch.device("cuda")
        with open(CONFIG_PATH, encoding="utf-8") as reader:
            self.config = {int(key): value for key, value in json.load(reader).items()}
        with init_empty_weights():
            cascade = Cascade({level: self.config[level]["denoiser"] for level in LEVELS})
        # BF16 checkpoint (INT8 linears compute in BF16): MMGP would otherwise cast the FP32 inputs of the INT8 kernels
        offload.load_model_data(cascade, model_filename[0], writable_tensors=False, default_dtype=None, fp32_dtype=torch.bfloat16)
        cascade.eval().requires_grad_(False)
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(cascade, model_type, model_filename[0], torch.bfloat16, None)
        self.stages = {level: _keep_dtypes(getattr(cascade, f"stage{level}")) for level in LEVELS}
        for stage in self.stages.values():
            stage.dtype = stage.blocks[0].mlp.fc1.bias.dtype  # biases stay in the compute dtype (also in INT8 checkpoints)
        with init_empty_weights():
            encoder = DINOv3Features()
        offload.load_model_data(encoder, fl.locate_file(ENCODER_FILE), writable_tensors=False, default_dtype=None)
        self.image_encoder = _keep_dtypes(encoder)
        self.cache = TextEncoderCache()
        self._prepared = (None, None)  # (source image digest, background-removed image)

    def pipe(self):
        return {"transformer": self.stages[512], "transformer2": self.stages[1024], "transformer3": self.stages[1536], "image_encoder": self.image_encoder}

    # ---------------------------------------------------------------- conditioning

    def _object_image(self, image):
        """The object's RGBA cutout: an image with transparency keeps its own, others go through rembg BiRefNet General (upstream: BiRefNet)."""
        from preprocessing.rembg.assets import OBJECT_MODEL, selected_model
        digest = (_image_digest(image), selected_model(OBJECT_MODEL))
        if self._prepared[0] != digest:
            source = image
            if not _has_alpha_cutout(image):
                set_phase_status("Removing Background")
                from preprocessing.rembg.native import remove
                from shared.utils.utils import new_rembg_session
                source = remove(image.convert("RGB"), session=new_rembg_session(OBJECT_MODEL))
            self._prepared = (digest, source.convert("RGBA"))
            check_abort()
        return self._prepared[1]

    def _conditions(self, image, levels):
        """{level: (1, 5 + patches, 5120) DINOv3 features of the prepared image at the stage's image size}, cached on the CPU; the missing
        sizes are encoded together, in one pass over the encoder's layers."""
        digest = _image_digest(image)
        sizes = [self.config[level]["image_size"] for level in levels]

        def encode(prompts):
            pixels = prepare_image(image)
            layers = list(self.image_encoder.layer)
            with text_encoding_progress(layers, next_status="Refining Geometry", title="Encoding Image", calls=len(prompts)):
                return self.image_encoder([encoder_pixels(pixels, int(size), self.device) for size in prompts])

        features = self.cache.encode(encode, [str(size) for size in sizes], device=self.device, parallel=True,
                                     cache_keys=[("direct3d_v3_dinov3", digest, size) for size in sizes])
        return dict(zip(levels, features))

    # ---------------------------------------------------------------- refinement

    def _sample(self, stage, plan, condition, steps, guidance, sampling, generator, joint_pass, title, callback):
        """Upstream sample_x0 of one stage: (patches, voxels) predicted clean SDF of the plan's patches."""
        device = self.device
        low, high = sampling["cfg_interval"]
        clamp_min, clamp_max = sampling["clamp_range"]
        latents = torch.randn((plan.tokens, stage.patch_size ** 3 * stage.in_channels), dtype=torch.float32, device=device, generator=generator)
        timesteps = torch.linspace(0.0, 1.0, steps + 1, device=device)
        times = timesteps.cpu()
        guided = [guidance > 1 and bool((times[i] < high) & ((low == 0) | (times[i] > low))) for i in range(steps)]
        scale = torch.tensor(guidance, dtype=torch.float32, device=device)
        context = condition.to(stage.dtype)
        if callback is not None:
            callback(-1, None, True, override_num_inference_steps=steps, progress_title=title)
        for i in tqdm(range(steps), desc=title):
            # upstream hands the model time over in the latents' dtype (16-bit after the first step) and the model reads it in FP32
            t = timesteps[i].reshape(1).to(latents.dtype).float()
            if not guided[i]:
                output = stage(latents, t, [context], plan)[0]
            elif joint_pass and runtime.joint_pass_useful(stage, plan.tokens, stage.x_embedder.out_features):
                positive, negative = stage(latents, t, [context, None], plan)
                output = negative + scale * (positive - negative)
            else:
                positive = stage(latents, t, [context], plan)[0]
                negative = stage(latents, t, [None], plan)[0]
                output = negative + scale * (positive - negative)
            positive = negative = None
            output = output.clamp(clamp_min, clamp_max)
            noise = torch.randn(output.shape, device=device, dtype=output.dtype, generator=generator)
            t_next = timesteps[i + 1]
            latents = output * t_next + (1 - t_next) * noise
            del output, noise
            if callback is not None:
                callback(i, None, False, override_num_inference_steps=steps, progress_title=title)
            check_abort()
        return latents

    def refine(self, mesh, conditions, level, steps, guidance, seed, max_tokens, joint_pass=False, callback=None, prefix=""):
        """The stages up to level on mesh (vertices, faces on the device); returns the refined Mesh in the input mesh's frame."""
        generator = torch.Generator(device=self.device).manual_seed(seed)
        vertices, faces = mesh.vertices.float(), mesh.faces.long()
        del mesh
        frames, passes = [], LEVELS.index(level) + 1
        for k, resolution in enumerate(LEVELS[:passes]):
            stage, config = self.stages[resolution], self.config[resolution]
            set_phase_status("Voxelizing Mesh")
            coords, frame = mesh_patches(vertices, faces, resolution, stage.patch_size, max_tokens)
            frames.append(frame)
            del vertices, faces
            plan = stage.plan(coords)
            sdf = self._sample(stage, plan, conditions[resolution], steps, guidance, config["sampling"], generator, joint_pass,
                               f"{prefix}Refining Geometry {resolution} ({k + 1}/{passes})", callback)
            del plan
            set_phase_status("Extracting Surface")
            vertices, faces = sparse_marching_cubes(sdf.float(), coords, resolution, stage.patch_size, config["mc_threshold"])
            del sdf, coords
            check_abort()
        for frame in reversed(frames):
            vertices = frame.denormalize(vertices)
        return Mesh(vertices, faces)

    # ---------------------------------------------------------------- generation

    def _refined(self, source, conditions, level, max_faces, steps, guidance, seed, max_tokens, joint_pass, callback=None, prefix=""):
        """The refined source mesh, decimated to max_faces (0: upstream's 4M) and with its smooth normals."""
        mesh = self.refine(source, conditions, level, steps, guidance, seed, max_tokens, joint_pass, callback, prefix)
        set_phase_status("Reducing Mesh")
        mesh = decimate(mesh, max_faces or DEFAULT_FACES, aggressiveness=5.0, preserve_border=True, parts=2).to(self.device)
        check_abort()
        return mesh.replace(normals=vertex_normals(mesh.vertices, mesh.faces))

    @generation_progress
    @torch.inference_mode()
    def refine_mesh(self, mesh, image, level=1024, max_faces=0, steps=15, guidance=4.0, seed=0, max_tokens=180000, callback=None, set_progress_status=None):
        """The 3D Refiner entry (post-processing): mesh (shared.mesh3d.Mesh) refined at level from the object image (PIL), in its own frame."""
        level = int(level)
        conditions = self._conditions(self._object_image(image), LEVELS[:LEVELS.index(level) + 1])
        source = Mesh(mesh.vertices.float().to(self.device), mesh.faces.long().to(self.device))
        return self._refined(source, conditions, level, int(max_faces), int(steps), float(guidance), int(seed), int(max_tokens), False, callback)

    @generation_progress
    @torch.inference_mode()
    def generate(self, seed, sampling_steps, guide_scale, batch_size, custom_settings, original_input_ref_images, input_custom, joint_pass=False,
                 callback=None, set_progress_status=None, **kwargs):
        settings = DEFAULT_SETTINGS | custom_settings
        level, max_faces, max_tokens = int(settings["level"]), int(settings["max_faces"]), int(settings["max_tokens"])
        conditions = self._conditions(self._object_image(original_input_ref_images[0]), LEVELS[:LEVELS.index(level) + 1])
        set_phase_status("Loading Mesh")
        source = load_mesh(input_custom, device=self.device)
        source = Mesh(source.vertices.float(), source.faces.long())
        previews, glbs = [], []
        for sample_no in range(batch_size):
            prefix = f"{sample_no + 1}/{batch_size} " if batch_size > 1 else ""
            mesh = self._refined(source, conditions, level, max_faces, sampling_steps, float(guide_scale), seed + sample_no, max_tokens, joint_pass,
                                 callback, prefix)
            set_phase_status("Exporting Mesh")
            previews.append(preview(mesh, PREVIEW_SIZE).cpu())
            glbs.append(mesh_to_glb(mesh.to("cpu")))
            del mesh
            check_abort()
        return {"x": torch.stack(previews, dim=1), "meshes": glbs}
