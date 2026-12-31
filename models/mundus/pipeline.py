# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Mundus Fast reconstruction and offline Dev completion."""
import io
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from mmgp import offload, runtime
from PIL import Image
from tqdm import tqdm

from shared.mesh3d.render import perspective, splat_preview
from shared.mesh3d.splats import splats_to_ply
from shared.utils.phase_progress import PhaseProgress, check_abort, generation_progress, set_phase_status

from . import surface, views
from .fusion import fuse
from .moge3 import MoGe3
from .settings import DEV, DIFIX_VAES, PANORAMA, recovery_moves, validate
from .splats import build_splats


def depth_views(model, image, *, dev=False):
    height, width = image.shape[-2:]
    rig = views.icosphere_rig().to(image.device)
    crop = views.crop_size(width, rig.fov_deg)
    title = "Estimating 360° Geometry"
    with PhaseProgress(len(rig) + 2, title, "views") as progress, tqdm(total=len(rig) + 2, desc=title, unit="view") as bar:
        # The full-width mask decoder peaks above a single depth view. Run it before retaining the depth maps.
        check_abort()
        if dev:
            from .dev.depth.sky.moge import MogeSkyModel
            sky_pass = MogeSkyModel(model).surface_probability
        else:
            sky_pass = lambda chw: model(chw[None], mask_only=True)
        upright = sky_pass(image)
        progress.advance()
        bar.update()
        check_abort()
        rotated = surface.unrotate_map(sky_pass(surface.rotate_panorama(image)))
        progress.advance()
        bar.update()
        weight = surface.nadir_weight(width, height, image.device)
        probability = (1 - weight) * upright + weight * rotated
        sky = surface.filter_components(probability < 0.2, probability)
        del upright, rotated, probability, weight

        estimates = []
        # Bound the grid scratch space and keep only seven RGB crops alive while each group runs.
        for offset in range(0, len(rig), 7):
            check_abort()
            group = slice(offset, offset + 7)
            cameras = views.Rig(rig.extrinsics[group], rig.intrinsics[group], rig.fov_deg)
            images = views.sample_panorama(image, views.erp_pixel_grids(cameras, crop, height, width))
            for index in range(len(cameras)):
                check_abort()
                estimates.append(model(images[index:index + 1]))
                progress.advance()
                bar.update()
            del images
        distance, valid, normal = (torch.stack(items) for items in zip(*estimates))
        del estimates
        normal = torch.einsum("nhwj,nji->nhwi", normal, rig.rotations)
    return views.Views(distance, valid, normal, rig, (height, width)), sky


def geometry(model, panorama, *, dev=False):
    set_phase_status("Preparing Panorama")
    if panorama.width > 4096:
        panorama = panorama.resize((4096, 2048), Image.Resampling.BILINEAR)
    rgb = torch.from_numpy(np.array(panorama.convert("RGB"))).to(runtime.execution_device(model)).float().div_(255.)
    # Fast works on a 2K copy. Dev samples its depth cameras at the working resolution.
    image = rgb.permute(2, 0, 1)
    if not dev and panorama.width > 2048:
        image = F.interpolate(image[None], (1024, 2048), mode="bilinear", antialias=True)[0]
    estimates, sky = depth_views(model, image, dev=dev)
    set_phase_status("Aligning Views")
    estimates = views.align(estimates)
    set_phase_status("Fusing Depth and Normals")
    logs, valid = fuse(estimates, 2048, 1024)
    del estimates
    if sky.shape != valid.shape:
        sky = F.interpolate(sky[None, None].float(), valid.shape, mode="nearest-exact")[0, 0].bool()
    return surface.surface(rgb, logs, valid, sky)


def reconstruct(model, panorama):
    maps = geometry(model, panorama)
    set_phase_status("Building Gaussian Splats")
    return build_splats(maps)


def export(splats, side_files, *, world=None):
    set_phase_status("Rendering Scene Preview")
    device = splats["means"].device
    camera = torch.eye(4, device=device)
    projection = perspective(90., 1., 0.001, 100000., device=device)
    preview = splat_preview(splats, 512, cameras=(camera, projection))
    check_abort()
    set_phase_status("Exporting Gaussian Splats")
    if world is None:
        ply = splats_to_ply(splats["means"], splats["scales"], splats["rotations"], splats["opacities"], splats["sh_dc"])
    else:
        ply = world.export(check_abort)
    check_abort()
    cameras = [{"view": 0, "source": "Panorama", "camera_to_world": camera.tolist(), "fov_x_degrees": 90., "fov_y_degrees": 90.}]
    side_files["_cameras.json"] = json.dumps(cameras).encode()
    return {"x": preview[:, None], "splats": [ply], "side_files": side_files}


class Pipeline:
    def __init__(self, filenames, model_type, architecture, text_encoder_filename, save_quantized):
        self._interrupt = False
        self.architecture = architecture
        self.iris = None
        if architecture != PANORAMA:
            from .iris import Iris
            self.iris = Iris(filenames[0], text_encoder_filename, model_type, save_quantized)
            self.vae = self.iris.vae
        with torch.device("meta"):
            depth = MoGe3().bfloat16()
        filename = filenames[0 if self.iris is None else 1]
        offload.load_model_data(depth, filename, default_dtype=None)
        depth._convertWeightsFloatTo = None
        self.depth = depth.eval().requires_grad_(False)
        if save_quantized and self.iris is None:
            from wgp import save_quantized_model
            save_quantized_model(depth, model_type, filename, torch.bfloat16, None)
        self.transformer = self.model = depth if self.iris is None else self.iris.transformer
        self.fill = None
        if architecture == DEV and len(filenames) > 2:
            from shared.utils import files_locator as fl
            from .fill import Fill
            from .dev.difix import Codec, UNet, load
            self.fill = Fill(filenames[2], filenames[3], model_type, False)
            self.difix = load(UNet, filenames[4])
            self.difix_ref = load(UNet, filenames[5])
            self.difix_vae, self.difix_ref_vae = (
                load(Codec, fl.locate_file(os.path.join("mundus", name))) for name in DIFIX_VAES)
            self.sweep_weights = os.path.getsize(filenames[4]) + sum(p.nbytes for p in self.difix_vae.parameters())

    def pipe(self):
        components = {"transformer": self.transformer}
        if self.iris is not None:
            components.update(depth=self.depth, text_encoder=self.iris.text_encoder, vae=self.iris.vae)
        if self.fill is not None:
            components.update(fill_transformer=self.fill.transformer, fill_text_encoder=self.fill.encoder, fill_vae=self.fill.vae,
                              difix=self.difix, difix_ref=self.difix_ref, difix_vae=self.difix_vae, difix_ref_vae=self.difix_ref_vae)
            # The 768 px sweep alternates encoder, U-Net and decoder 120 times.
            # Give MMGP the actual weight budget plus room for activations and
            # scene geometry, independently of the native panorama resolution.
            if torch.cuda.is_available() and runtime.free_vram() >= self.sweep_weights + (5 << 30):
                return {"pipe": components, "coTenantsMap": {"difix": ["difix_vae"], "difix_vae": ["difix"]}}
        return components

    @generation_progress
    @torch.inference_mode()
    def generate(self, input_prompt, original_input_ref_images, seed, model_mode=None, VAE_tile_size=0, callback=None,
                 set_progress_status=None, custom_settings=None, **kwargs):
        panorama = self.make_panorama(input_prompt, original_input_ref_images, seed, model_mode, VAE_tile_size, callback)
        side_files = {}
        if self.iris is not None:
            buffer = io.BytesIO()
            panorama.save(buffer, format="PNG", compress_level=1)
            side_files["_panorama.png"] = buffer.getvalue()
        scene = self.make_scene(panorama, input_prompt, model_mode, VAE_tile_size, callback, custom_settings)
        return export(scene, side_files)

    @torch.inference_mode(False)
    @torch.no_grad()
    def make_scene(self, panorama, prompt, model_mode, tile, callback, custom_settings=None, *, coverage=None):
        moves = recovery_moves(custom_settings) if self.architecture == DEV else 0
        if not moves:
            return reconstruct(self.depth, panorama)
        from .dev.walk import complete
        from .iris import caption
        room = runtime.free_vram()
        # Native DiFix has full-width residuals and encoder skips. Budget their
        # spatial growth along with room for the scene, using the current MMGP limit.
        native_pixels = min(4096, panorama.width) ** 2 // 2
        if room < max(12 * 2**30, native_pixels * 3072) and panorama.width > 2048:
            panorama = panorama.resize((2048, 1024), Image.Resampling.LANCZOS)
        elif panorama.width > 4096:
            panorama = panorama.resize((4096, 2048), Image.Resampling.LANCZOS)
        tqdm.write(f"Mundus Dev offline completion at {panorama.width} × {panorama.height}")
        maps = geometry(self.depth, panorama, dev=True)
        description = (prompt or "").strip() if model_mode == "panorama" else caption(prompt or "", model_mode != "people")
        return complete(self, maps, description, tile or 0, callback, iterations=moves, resident=room >= 20 * 2**30, coverage=coverage)

    def make_panorama(self, input_prompt, original_input_ref_images, seed, model_mode, VAE_tile_size, callback):
        prompt = input_prompt or ""
        photos = original_input_ref_images or []
        error = validate(self.architecture, prompt, photos, model_mode)
        if error:
            raise ValueError(error)
        if self.iris is None or (self.architecture == DEV and model_mode == "panorama"):
            return photos[0]
        panorama = self.iris.generate(self, prompt, photos, seed, VAE_tile_size or 0, callback, empty_scene=model_mode != "people")
        check_abort()
        return panorama
