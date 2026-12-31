# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Extra training views along the walk, rendered from the splats and refined."""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from tqdm import tqdm
from shared.mesh3d.gaussian_views import FixedGeometry, get_sh_degree
from shared.utils.phase_progress import PhaseProgress, check_abort

from models.mundus.dev.render.batching import run_microbatched
from models.mundus.dev.train.corpus import View, make_view
from models.mundus.dev.train.sweep_path import oriented_poses, spread_headings, walk_grid, walked_path

__all__ = [
    "SWEEP_VIEW_PREFIX",
    "World",
    "focal",
    "opacity_mask",
    "probe_depths",
    "render_view",
    "sweep_poses",
    "sweep_view",
    "sweep_views",
    "view_intrinsics",
    "walked_path",
]

VIEW_RES = 768
FOV_DEG = 90.0
VIEW_COUNT = 120
YAWS = tuple(range(0, 360, 45))
PITCHES = (-20, 0, 25)
PROBE_RES = 128
PROBE_BATCH = 64
PROBE_EMPTY = 1e3
MIN_CLEARANCE = 0.2
MIN_COVER = 0.5
MIN_NEAR = 0.25
MIN_MEDIAN = 0.6
DOWN = (0, -90)
CUBE = ((0, 0), (90, 0), (180, 0), (270, 0), (0, 90), DOWN)
SWEEP_VIEW_PREFIX = "sweep_"


@dataclass(frozen=True, slots=True)
class World:
    """Splats ready to render, without the transparent ones."""

    means: Tensor
    quats: Tensor
    scales: Tensor
    opacities: Tensor
    sh0: Tensor
    sh_degree: int
    fixed: FixedGeometry

    @classmethod
    def of(cls, splats: nn.ParameterDict, min_opacity: float) -> World:
        """Take the splats above an opacity."""
        keep = opacity_mask(splats, min_opacity)
        world = {key: value.detach()[keep].float() for key, value in splats.items()}
        scales = world["scales"].exp()
        return cls(
            world["means"],
            world["quats"],
            scales,
            world["opacities"].sigmoid(),
            world["sh0"],
            get_sh_degree(splats),
            FixedGeometry.prepare(world["quats"], scales),
        )


def opacity_mask(splats: nn.ParameterDict, min_opacity: float) -> Tensor:
    """Return which splats are above an opacity."""
    return splats["opacities"].detach().reshape(-1).sigmoid() >= min_opacity


@torch.no_grad()
def sweep_views(
    world: World,
    views: list[View],
    refine: Callable[[Tensor, int], Tensor],
    camera_height: float,
) -> list[View]:
    """Render views around the walk, close their small holes, refine them and return them as training views."""
    walk, rotation = walked_path(views)
    _, poses = sweep_poses(world, walk, rotation, camera_height)
    if not poses:
        return []

    from models.mundus.dev.generate.ring_fill import OPAQUE_ALPHA, ring_fill

    intrinsics = view_intrinsics(world.means.device)
    sweep: list[View] = []
    title = "Refining Views Along the Camera Path"
    # Keep a single CPU fill in flight during DiFix. The worker only receives
    # host arrays. Rendering, MMGP hooks, seeds and progress stay on this thread.
    def prepare(pool, pose):
        rgb, depth, alpha = render_view(world, pose)
        known = torch.where(alpha >= OPAQUE_ALPHA, depth, torch.zeros_like(depth))
        fill = pool.submit(ring_fill, rgb.cpu().numpy(), alpha.cpu().numpy(), depth.cpu().numpy())
        return rgb, known, fill

    with PhaseProgress(len(poses), title, "views") as progress, ThreadPoolExecutor(max_workers=1) as pool:
        check_abort()
        pending = prepare(pool, poses[0])
        for index, pose in enumerate(tqdm(poses, desc=title, unit="view")):
            check_abort()
            rgb, known, fill = pending
            filled_rgb, filled_depth, filled, safe = fill.result()
            check_abort()
            pending = prepare(pool, poses[index + 1]) if index + 1 < len(poses) else None
            image = torch.from_numpy(filled_rgb).to(world.means.device)
            refined = refine(image.permute(2, 0, 1)[None], index)
            sweep.append(sweep_view(index, pose, intrinsics, refined, rgb, known, filled_depth, filled, safe))
            del image, refined, rgb, known, fill, filled_rgb, filled_depth, filled, safe
            progress.advance()
    return sweep


def sweep_view(
    index: int,
    pose: Tensor,
    intrinsics: Tensor,
    image: Tensor,
    *render: *tuple[Tensor, Tensor, np.ndarray, np.ndarray, np.ndarray],
) -> View:
    """Make a training view of a refined render; pixels nobody has seen keep the render."""
    rgb, known, filled_depth, filled, safe = render
    # Select the colour on the render device before converting and transferring
    # the byte image. Only the small hole mask travels back to the device.
    keep = (known <= 0) & ~torch.from_numpy(filled).to(known.device)
    colors = torch.where(keep[..., None], rgb, image.permute(1, 2, 0))
    pixels = colors.mul(255).round_().byte().cpu().numpy()
    measured = known.cpu().numpy()
    depth = np.where(filled & safe & (filled_depth > 0), filled_depth, measured).astype(np.float32)
    return make_view(f"{SWEEP_VIEW_PREFIX}{index:03d}.png", pose.cpu().numpy(), intrinsics.cpu().numpy(), pixels, depth)


def focal() -> float:
    """Return the focal length of these views, in pixels."""
    return VIEW_RES / (2 * math.tan(math.radians(FOV_DEG) / 2))


def view_intrinsics(device: torch.device) -> Tensor:
    """Return their calibration."""
    half = VIEW_RES / 2
    return torch.tensor([[focal(), 0, half], [0, focal(), half], [0, 0, 1]], device=device, dtype=torch.float32)


def sweep_poses(
    world: World,
    walk: list[np.ndarray],
    rotation: np.ndarray,
    camera_height: float,
) -> tuple[np.ndarray, list[Tensor]]:
    """Choose where the views are taken from: free positions near the walk, looking in different directions."""
    if len(walk) < 2 or not len(world.means):
        return np.empty((0, 3), dtype=np.float32), []
    device = world.means.device
    frame = torch.as_tensor(rotation, dtype=torch.float32, device=device)
    grid = torch.as_tensor(walk_grid(walk, rotation, camera_height), dtype=torch.float32, device=device)
    cube = oriented_poses(grid, frame, CUBE)
    probes = probe_depths(world, cube).view(len(grid), len(CUBE), -1)
    nearest = probes.amin(dim=(1, 2))
    floor = (probes[:, CUBE.index(DOWN)] < PROBE_EMPTY).float().mean(1)
    positions = grid[(nearest.double() >= MIN_CLEARANCE * camera_height) & (floor > MIN_COVER)]
    if not len(positions):
        return positions.cpu().numpy(), []
    del probes
    angles = [(yaw, pitch) for yaw in YAWS for pitch in PITCHES]
    candidates = oriented_poses(positions, frame, angles)
    depth = probe_depths(world, candidates).view(len(candidates), -1)
    accepted = torch.cat([_accepted(chunk, camera_height) for chunk in depth.split(PROBE_BATCH)])
    return positions.cpu().numpy(), spread_headings(candidates[accepted], VIEW_COUNT)


def probe_depths(world: World, c2ws: Tensor) -> Tensor:
    """Render small depth maps to judge positions."""
    from shared.mesh3d.gaussian_views import rasterization

    half = PROBE_RES / 2
    intrinsics = torch.tensor([[half, 0, half], [0, half, half], [0, 0, 1]], device=c2ws.device)
    depths = torch.empty((len(c2ws), PROBE_RES, PROBE_RES), device=c2ws.device)

    def step(start: int, end: int) -> None:
        check_abort()
        batch = c2ws[start:end]
        colors, alphas, _ = rasterization(
            means=world.means,
            fixed=world.fixed,
            quats=world.quats,
            scales=world.scales,
            opacities=world.opacities,
            colors=world.sh0,
            viewmats=torch.linalg.inv(batch),
            Ks=intrinsics[None].expand(len(batch), 3, 3),
            width=PROBE_RES,
            height=PROBE_RES,
            packed=True,
            sh_degree=0,
            render_mode="ED",
        )
        depths[start:end] = torch.where(alphas[..., 0] > 0.5, colors[..., 0], PROBE_EMPTY)

    run_microbatched(len(c2ws), PROBE_BATCH, step)
    return depths


def render_view(world: World, c2w: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Render the colour, depth and opacity of a view."""
    from shared.mesh3d.gaussian_views import rasterization

    colors, alphas, _ = rasterization(
        means=world.means,
        fixed=world.fixed,
        quats=world.quats,
        scales=world.scales,
        opacities=world.opacities,
        colors=world.sh0,
        viewmats=torch.linalg.inv(c2w)[None],
        Ks=view_intrinsics(c2w.device)[None],
        width=VIEW_RES,
        height=VIEW_RES,
        packed=False,
        sh_degree=world.sh_degree,
        render_mode="RGB+ED",
    )
    return colors[0, ..., :3].clamp(0, 1), colors[0, ..., 3], alphas[0, ..., 0]


def _accepted(depth: Tensor, camera_height: float) -> Tensor:
    seen = depth < PROBE_EMPTY
    finite = torch.where(seen, depth, torch.nan)
    near, median = torch.nanquantile(finite, depth.new_tensor([0.1, 0.5]), dim=1)
    return (seen.float().mean(1) > MIN_COVER) & (near >= MIN_NEAR * camera_height) & (median >= MIN_MEDIAN)
