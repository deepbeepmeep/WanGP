# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""How empty the view would be from a new position."""

import torch

from models.mundus.dev.nav import constants
from models.mundus.dev.nav.geom import InvalidNavigationError
from models.mundus.dev.render.cubemap import CubemapRenderer
from models.mundus.dev.render.erp import stitch_cubemap_fields
from models.mundus.dev.render.faces import CUBE_FACES, euler_rotation
from models.mundus.dev.render.frame import WalkDirection


def max_sliding_yaw_deficit(alpha_erp: torch.Tensor) -> float:
    """Return the largest share of transparent pixels in any quarter turn."""
    if alpha_erp.ndim != 2 or alpha_erp.shape[1] % 4:
        raise InvalidNavigationError("alpha ERP must be [H,W] with width divisible by four")
    columns = (1.0 - alpha_erp.clamp(0.0, 1.0)).mean(dim=0)
    width = columns.numel()
    window = width // 4
    circular = torch.cat([columns, columns[: window - 1]])
    prefix = torch.cat([columns.new_zeros(1), circular.cumsum(dim=0)])
    means = (prefix[window : window + width] - prefix[:width]) / window
    return float(means.max())


def pano_yaw_deficit(
    renderer: CubemapRenderer,
    direction: WalkDirection,
    tz: float,
    render_res: int = constants.UNC_RENDER_RES,
    anchor: list[float] | None = None,
) -> float:
    """Measure that share from a position."""
    device = renderer.device
    c2w = renderer._rig(direction, tz, anchor, [euler_rotation(face.pitch, face.yaw) for face in CUBE_FACES])
    intrinsics = renderer._scale_intrinsics(render_res, render_res).to(device)
    intrinsics = intrinsics.unsqueeze(0).expand(len(CUBE_FACES), -1, -1).contiguous()
    count = renderer.splats["means"].shape[0]
    zero_color = torch.zeros((count, 3), device=device)
    with torch.no_grad():
        _, alphas, _ = renderer._rasterize(
            c2w,
            intrinsics,
            render_res,
            render_res,
            override_color=zero_color,
            render_mode="RGB",
        )
        (alpha_erp,), _ = stitch_cubemap_fields(
            (alphas[..., 0][:, None].clamp(0.0, 1.0),),
            ("bilinear",),
            c2w,
            intrinsics,
            render_res,
        )
    return max_sliding_yaw_deficit(alpha_erp[0])


def tz_uncertainty(
    renderer: CubemapRenderer,
    direction: WalkDirection,
    base_tz: float,
    wall_limit: float,
    threshold: float = constants.UNCERTAINTY_DEFICIT_MAX,
    *,
    render_res: int = constants.UNC_RENDER_RES,
    anchor: list[float] | None = None,
) -> float:
    """Return the longest step that keeps it under a limit."""
    lo = constants.STEP_MIN
    if wall_limit <= lo:
        return max(wall_limit, 0.0)

    def deficit(step: float) -> float:
        return pano_yaw_deficit(
            renderer,
            direction,
            base_tz + step,
            render_res,
            anchor=anchor,
        )

    if deficit(lo) > threshold:
        return lo
    under, over = lo, wall_limit
    while True:
        nxt = min(under * constants.UNC_GROW_FACTOR, wall_limit)
        if deficit(nxt) > threshold:
            over = nxt
            break
        under = nxt
        if under >= wall_limit:
            return wall_limit
    for _ in range(constants.UNC_BISECT_ITERS):
        mid = 0.5 * (under + over)
        if deficit(mid) <= threshold:
            under = mid
        else:
            over = mid
    return under
