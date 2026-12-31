# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Rendering the scene from a position of the walk."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from models.mundus.dev.render import constants
from models.mundus.dev.render.discs import PLANE_COVERAGE, disc_depth, plane_depth, plane_features
from models.mundus.dev.render.erp import erp_directions
from models.mundus.dev.render.faces import Face, euler_rotation
from models.mundus.dev.render.frame import WalkDirection, WalkFrame, yaw_rotation
from models.mundus.dev.render.median import FAR, NEAR
from models.mundus.dev.render.pinhole import project
from models.mundus.dev.render.types import RenderBundle, RenderedPanorama, SplatIndexError

IDENTITY = WalkFrame()
RasterMeta = dict[str, torch.Tensor | int | bool | None]


class CubemapRenderer:
    """Renders splats to cube faces, or to a panorama blended from many views."""

    def __init__(self, splats: torch.nn.ParameterDict, frame: WalkFrame = IDENTITY) -> None:
        self.splats = splats
        self.frame = frame
        self.base_c2w = torch.eye(4, dtype=torch.float32)

    @property
    def device(self) -> torch.device:
        """The device the splats are on."""
        return self.splats["means"].device

    def render_faces(
        self,
        faces: list[Face],
        walk_direction: WalkDirection,
        tz: float,
        render_res: int,
        *,
        max_batch: int | None = None,
        anchor: Sequence[float] | None = None,
    ) -> dict[str, RenderBundle]:
        """Render cube faces from a position, with their depth."""
        if not faces:
            return {}
        c2w = self._rig(walk_direction, tz, anchor, [euler_rotation(face.pitch, face.yaw, 0.0) for face in faces])
        matrix = self._scale_intrinsics(render_res, render_res).to(self.device)
        intrinsics = matrix.unsqueeze(0).expand(len(faces), -1, -1).contiguous()
        cap = self._safe_face_batch(max_batch, len(faces))
        bundles = [
            bundle
            for start in range(0, len(faces), cap)
            for bundle in self.render_bundles(
                c2w[start : start + cap], intrinsics[start : start + cap], render_res, render_res
            )
        ]
        return {face.name: bundle for face, bundle in zip(faces, bundles, strict=True)}

    @torch.no_grad()
    def render_panorama(
        self,
        walk_direction: WalkDirection,
        tz: float,
        render_res: int,
        height: int,
        anchor: Sequence[float] | None = None,
        max_batch: int | None = None,
    ) -> RenderedPanorama:
        """Render a panorama from a position, blending overlapping views so that no edge shows."""
        rotations = [yaw_rotation(yaw) @ euler_rotation(pitch, 0.0, 0.0) for pitch, yaw in constants.PANORAMA_VIEWS]
        c2w = self._rig(walk_direction, tz, anchor, rotations)
        intrinsics = self._scale_intrinsics(render_res, render_res).to(self.device)
        directions = erp_directions(height, 2 * height, self.device)
        total = torch.zeros((4, height, 2 * height), device=self.device)
        weights = torch.zeros((height, 2 * height), device=self.device)
        cap = self._safe_face_batch(max_batch, len(c2w))
        for start in range(0, len(c2w), cap):
            views = c2w[start : start + cap]
            cameras = intrinsics.expand(len(views), -1, -1).contiguous()
            colours, alphas, _ = self._rasterize(views, cameras, render_res, render_res, render_mode="RGB")
            for view, colour, alpha in zip(views, colours, alphas, strict=True):
                camera = torch.einsum("hwj,jk->hwk", directions, view[:3, :3])
                z = camera[..., 2]
                tangent = torch.maximum(camera[..., 0].abs(), camera[..., 1].abs()) / z.clamp_min(1e-6)
                weight = (1 - tangent).clamp_min(0) ** 2 * (z > 0)
                u, v = project(camera, intrinsics)
                grid = torch.stack(
                    [
                        (u / (render_res - 1) * 2 - 1).clamp(-1, 1),
                        (v / (render_res - 1) * 2 - 1).clamp(-1, 1),
                    ],
                    -1,
                )[None]
                image = torch.cat([colour[..., :3].clamp(0, 1), alpha], -1).permute(2, 0, 1)[None]
                total += F.grid_sample(image, grid, mode="bilinear", align_corners=True)[0] * weight
                weights += weight
            del colours, alphas
        blended = total / weights.clamp_min(1e-6)
        return RenderedPanorama(blended[:3], blended[3])

    @torch.no_grad()
    def render_bundles(
        self,
        c2w: torch.Tensor,
        intrinsics: torch.Tensor,
        width: int,
        height: int,
    ) -> list[RenderBundle]:
        """Render cameras to colour, opacity and three estimates of depth."""
        from shared.mesh3d.gaussian_views import median_depth

        cap = self._safe_face_batch(None, len(c2w))
        if cap < len(c2w):
            return [
                bundle
                for start in range(0, len(c2w), cap)
                for bundle in self.render_bundles(
                    c2w[start : start + cap], intrinsics[start : start + cap], width, height
                )
            ]
        rgbs, alphas, meta = self._rasterize(c2w, intrinsics, width, height)
        medians, ids = median_depth(meta)
        del meta
        expected, alpha = rgbs[..., 3], alphas[..., 0]
        opaque = alpha >= constants.MEDIAN_MIN_ALPHA
        median = torch.where((medians > 0) & opaque, medians, expected)
        disc, hit = disc_depth(self.splats, ids, c2w, intrinsics)
        median = torch.where(hit & opaque, disc, median)
        depth = torch.where(hit & opaque, disc, expected)
        features = plane_features(self.splats, c2w)
        blended, _, _ = self._rasterize(c2w, intrinsics, width, height, override_color=features, render_mode="RGB")
        planes, coverage = plane_depth(blended, intrinsics)
        on_discs = opaque & (coverage >= PLANE_COVERAGE * alpha)
        agree = torch.isfinite(planes) & ((planes - median).abs() <= constants.HYBRID_TOLERANCE * median)
        planes = torch.where(on_discs, torch.where(agree, planes, median), expected)
        rgb_np = rgbs[..., :3].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
        alpha_np = alpha.cpu().numpy().astype(np.float32)
        depth_np = depth.cpu().numpy().astype(np.float32).astype(np.float64)
        median_np = median.cpu().numpy().astype(np.float32).astype(np.float64)
        planes_np = planes.cpu().numpy().astype(np.float32).astype(np.float64)
        c2w_np = c2w.cpu().numpy().astype(np.float64)
        intrinsics_np = intrinsics.cpu().numpy().astype(np.float64)
        return [
            RenderBundle(
                rgb_np[index],
                alpha_np[index],
                depth_np[index],
                c2w_np[index],
                intrinsics_np[index],
                median_np[index],
                planes_np[index],
            )
            for index in range(len(c2w))
        ]

    def _safe_face_batch(self, requested: int | None, count: int) -> int:
        cap = count if requested is None else max(1, int(requested))
        coeffs_per_gaussian = (self.splats["sh0"].shape[1] + self.splats["shN"].shape[1]) * 3
        index_cap = (2**32 - 1) // (len(self.splats["means"]) * coeffs_per_gaussian)
        if index_cap < 1:
            raise SplatIndexError
        return min(count, cap, index_cap)

    def _rig(
        self,
        walk_direction: WalkDirection,
        tz: float,
        anchor: Sequence[float] | None,
        rotations: list[torch.Tensor],
    ) -> torch.Tensor:
        translation = torch.tensor(self.frame.translation(walk_direction, tz), dtype=torch.float32)
        if anchor is not None:
            translation = translation + torch.as_tensor(anchor, dtype=torch.float32)
        walk_yaw = self.frame.rig_rotation(walk_direction)
        c2w_list = []
        for rotation in rotations:
            mat = torch.eye(4)
            mat[:3, :3] = walk_yaw @ rotation
            mat[:3, 3] = translation
            c2w_list.append(self.base_c2w @ mat)
        return torch.stack(c2w_list, dim=0).to(self.device)

    def _rasterize(
        self,
        c2w: torch.Tensor,
        intrinsics: torch.Tensor,
        width: int,
        height: int,
        *,
        override_color: torch.Tensor | None = None,
        render_mode: Literal["RGB", "RGB+ED"] = "RGB+ED",
    ) -> tuple[torch.Tensor, torch.Tensor, RasterMeta]:
        from shared.mesh3d.gaussian_views import rasterization
        from shared.mesh3d.gaussian_views import get_sh_degree

        colors = override_color
        sh_deg = None
        if colors is None:
            colors = torch.cat([self.splats["sh0"], self.splats["shN"]], dim=1)
            sh_deg = get_sh_degree(self.splats)

        return rasterization(
            means=self.splats["means"],
            quats=self.splats["quats"],
            scales=torch.exp(self.splats["scales"]),
            opacities=torch.sigmoid(self.splats["opacities"]),
            colors=colors,
            viewmats=torch.linalg.inv(c2w),
            Ks=intrinsics,
            width=width,
            height=height,
            packed=False,
            near_plane=NEAR,
            far_plane=FAR,
            rasterize_mode="classic",
            sh_degree=sh_deg,
            render_mode=render_mode,
            median=render_mode == "RGB+ED",
        )

    def _scale_intrinsics(self, target_w: int, target_h: int) -> torch.Tensor:
        cx, cy = target_w / 2, target_h / 2
        return torch.tensor([[cx, 0.0, cx], [0.0, cy, cy], [0.0, 0.0, 1.0]], dtype=torch.float32)
