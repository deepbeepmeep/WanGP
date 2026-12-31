# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Fit the initial scene and each expanded corpus with WanGP's native rasterizer."""
import torch
from tqdm import tqdm
from mmgp import runtime
from shared.mesh3d.gaussian_training import ColorGrid, SplatFit
from shared.mesh3d.gaussian_views import training_view
from shared.utils.phase_progress import check_abort, PhaseProgress, set_phase_status
from . import constants
from .carve import soft_carve
from .corpus import ITERATION_VIEW_PREFIX
from .losses import surface_loss, view_loss
from .scale import cap_birth_scales
from .splats import create_splats
from .prune import prune_in_front


@torch.inference_mode(False)
@torch.no_grad()
def train_world(corpus, *, base=False, final=False):
    recipe = constants.BASE if base else constants.FINAL if final else constants.ITERATION
    check_abort()
    set_phase_status("Sampling Surface Points")
    splats = _fit(corpus, recipe, base, final)
    splats.zero_grad(set_to_none=True)
    splats.requires_grad_(False)
    if not base:
        check_abort()
        set_phase_status("Removing Unsupported Splats")
        soft_carve(splats, corpus.views)
        check_abort()
        prune_in_front(splats, corpus.views, newest_only=not final)
    return splats


def _view_targets(views, device):
    """Reuse the original byte pixels and FP32 depths only while a fit has room for all views."""
    cache = {}
    if device.type == "cuda":
        room = runtime.free_vram()
        size = sum(v.pixels.nbytes + v.depth.nbytes for v in views)
        # Leave room for splat growth and the largest full-resolution backward pass.
        if size <= min(room // 8, room - (10 << 30)):
            for i, view in enumerate(views):
                check_abort()
                cache[i] = (view.pixels.to(device, non_blocking=True), view.depth.to(device, non_blocking=True))
    return cache


def _fit(corpus, recipe, base, final):
    device = corpus.founder.device
    steps = int(constants.FORNAX_MAX_STEPS * recipe.steps_scaler)
    sample = corpus.training_sample()
    generator = torch.Generator(device=device).manual_seed(constants.FORNAX_SEED)
    splats = create_splats(sample.positions, sample.colors, sample.normals, init_opacity=recipe.init_opacity,
                           flat_ratio=recipe.flat_ratio, generator=generator)
    cap_birth_scales(splats, sample.need, corpus.founder)
    scene_scale = corpus.scene_scale() * 1.1
    grids = ColorGrid(len(corpus.views), device)
    fit = SplatFit(splats, sample.normals, scene_scale, steps, .00016 * scene_scale if base else constants.FORNAX_POSITION_LR,
                   generator, relative=not base)
    order = torch.Generator(device="cpu").manual_seed(constants.FORNAX_SEED)
    poses = torch.linalg.inv(torch.stack([torch.from_numpy(v.c2w) for v in corpus.views]).to(device))
    cameras = torch.stack([torch.from_numpy(v.K) for v in corpus.views]).to(device)
    targets = _view_targets(corpus.views, device)
    permutation = []
    title = "Fitting Initial Scene" if base else "Fitting Final Scene" if final else "Fitting Expanded Scene"
    with PhaseProgress(steps, title, "steps") as progress, torch.enable_grad():
        for step in tqdm(range(steps), desc=title):
            check_abort()
            if not permutation:
                permutation = torch.randperm(len(corpus.views), generator=order, device="cpu").tolist()
            index = permutation.pop()
            view = corpus.views[index]
            rgb, depth = targets[index] if targets else (view.pixels.to(device), view.depth.to(device))
            pixels = rgb.float().div_(255.)[None]
            depth = depth[None]
            unknown = depth <= .0001 if view.name.startswith(ITERATION_VIEW_PREFIX) else None
            out = training_view(splats, poses[index], cameras[index], view.width)
            out = out._replace(colors=grids.correct(out.colors, index))
            loss = view_loss(out, pixels, depth, unknown, recipe.coverage_lambda)
            loss = loss + .01 * splats["scales"].exp().mean() + grids.regularization()
            if recipe.opacity_reg:
                loss = loss + .01 * splats["opacities"].sigmoid().mean()
            if not base and step % constants.FORNAX_SURFACE_EVERY == 0 and len(out.ids):
                flat, drift, orient = surface_loss(splats, out.ids, fit.birth, fit.normals)
                loss = loss + constants.FORNAX_SURFACE_EVERY * (constants.FORNAX_FLAT_LAMBDA * flat
                       + constants.FORNAX_ANCHOR_LAMBDA * drift + constants.FORNAX_ORIENT_LAMBDA * orient)
            loss.backward()
            fit.step(splats, out, step)
            grids.step(step, steps)
            progress.advance()
            del out, loss
    return splats
