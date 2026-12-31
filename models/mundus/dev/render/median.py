# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Depth where the front-to-back opacity first crosses one half."""
from shared.mesh3d.gaussian_views import visibility_depths

NEAR, FAR = .01, 1.e10


def median_depths(means, quats, scales, opacities, viewmats, intrinsics, width, height, fixed=None):
    if width != height:
        raise ValueError("Surface visibility requires square cameras.")
    return visibility_depths(means, quats, scales, opacities, viewmats, intrinsics, width, fixed, NEAR, FAR)
