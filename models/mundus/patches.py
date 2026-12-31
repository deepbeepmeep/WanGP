# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Generate a local view of a splat scene and attach new samples in the same world frame."""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from shared.mesh3d import gaussian_fit, gaussians, gaussian_shell
from shared.mesh3d.gaussian_fit import FIELDS
from shared.mesh3d.splats import SH_C0, ply_to_splats, splats_to_ply
from shared.utils.phase_progress import check_abort


def read_scene(path, device):
    scene = ply_to_splats(path, device=device)
    if scene["sh_degree"] != 0:
        raise ValueError("Use a degree-zero Gaussian PLY from Mundus.")
    count = len(scene["means"])
    if not 100 <= count <= 6_000_000 or not all(torch.isfinite(scene[key]).all() for key in FIELDS):
        raise ValueError("Invalid or oversized Mundus scene.")
    return {**{k: scene[k] for k in FIELDS}, "sh_rest": None, "sh_degree": 0}


def serialize(scene):
    return splats_to_ply(*(scene[key] for key in FIELDS))


@dataclass
class Pose:
    position: tuple
    yaw: float
    pitch: float

    @classmethod
    def parse(cls, values, distance, reference=(0., 0., 0.)):
        position = tuple(map(float, values["position"]))
        yaw, pitch = float(values["yaw"]), float(values["pitch"])
        if len(position) != 3 or not all(math.isfinite(x) for x in (*position, yaw, pitch)):
            raise ValueError("Invalid camera")
        if math.dist(position, reference) > distance * 10 or abs(pitch) > 1.56 or abs(yaw) > 1e5:
            raise ValueError("Camera outside the scene")
        return cls(position, yaw, pitch)

    def rotation(self, device):
        # THREE Euler YXZ with no roll. Columns are right, up and back in the gallery's world axes.
        c, s, a, b = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        return torch.tensor([[c, s*b, s*a], [0., a, -b], [-s, c*b, c*a]], device=device, dtype=torch.float32)


@dataclass
class Frame:
    rgb: torch.Tensor
    holes: torch.Tensor
    mask: torch.Tensor
    anchors: torch.Tensor
    center: torch.Tensor
    rotation: torch.Tensor
    surface: torch.Tensor | None = None


def render(scene, pose, size):
    means = scene["means"]
    device = means.device
    center = means.new_tensor(pose.position)
    rotation = pose.rotation(device)
    # Fast adds translucent, elongated samples behind depth edges. They hide gaps from the centre,
    # but must not be used as evidence that the scene was observed from a new position.
    view = gaussians.render(scene, center, rotation, size, min_opacity=.45, max_radius=20)
    visible = view.visible
    if visible.numel() < 256:
        raise ValueError("Too little of the scene is visible. Move back towards known surfaces.")
    check_abort()
    # Sparse depth samples for metric scale recovery. Blended alpha alone never provides a depth.
    x, y, back = ((means[visible] - center) @ rotation).unbind(-1)
    depth = -back
    col = ((1 + x / depth) * (.5 * size)).floor().long()
    row = ((1 - y / depth) * (.5 * size)).floor().long()
    keep = (col >= 0) & (col < size) & (row >= 0) & (row < size) & (scene["opacities"][visible] > .5)
    if scene.get("sky_radius"):
        keep &= depth < scene["sky_radius"] * .5
    anchors = depth.new_full((size * size,), float("inf"))
    anchors.scatter_reduce_(0, row[keep]*size + col[keep], depth[keep], "amin")
    anchors = anchors.view(size, size)
    # A stretched disk can make a wall look opaque from a new viewpoint even when
    # one source texel now covers many pixels. Count independent, front-facing
    # samples instead. Dense new patches then suppress a second fill of that view.
    surface = view.depth
    near = anchors <= surface * 1.25
    density = F.avg_pool2d(near[None].float(), 11, 1, 5, count_include_pad=False)[0]
    coord = (torch.arange(size, device=device, dtype=torch.float32) + .5) * (2 / size) - 1
    v, u = torch.meshgrid(coord, coord, indexing="ij")
    cx, cy, cz = center @ rotation
    radial2 = (cx + u * surface).square() + (cy - v * surface).square() + (cz - surface).square()
    stretched = (density < .18) & (surface.square() < .32 * radial2) & (view.alpha >= .90)
    # A severely foreshortened surface may still be opaque. Reconstruct the
    # whole undersampled area rather than painting separate strips between rows.
    sparse = ((density < .05) & (surface.square() < .30 * radial2)
              | (density < .14) & (surface.square() < .10 * radial2))
    sparse = F.avg_pool2d(sparse[None].float(), 25, 1, 12, count_include_pad=False)[0] > .56
    sparse &= density < .35
    stretched &= (u.abs() < .74) & (v.abs() < .74)
    # Match the Dev walk's half-opacity criterion. Seed only supported gaps,
    # then close small islands. Preserve narrow observed trunks beside a gap.
    missing = view.alpha < .5
    holes = missing & (F.avg_pool2d(missing[None].float(), 5, 1, 2)[0] >= .36)
    core = F.max_pool2d(holes[None].float(), 7, 1, 3)[0]
    holes = (core > 0) & ((view.alpha < .8) | (~near & (density < .09)))
    mask = F.max_pool2d(core[None], 7, 1, 3)[0] > 0
    mask &= ~(near & (density > .35) & (view.alpha > .97))
    stretched = (stretched & ~mask) | (sparse & ~holes & (surface > .02))
    mask |= sparse
    holes |= stretched
    return Frame(view.rgb, holes, mask, anchors, center, rotation, torch.where(stretched, surface, 0.))


def align_depth(depth, anchors, reliable):
    """Robust shift in log depth, with a smooth local correction from overlapping geometry."""
    valid = reliable & anchors.isfinite() & (anchors > 0) & (depth > 0) & depth.isfinite()
    if valid.sum() < 128:
        raise ValueError("Too few depth anchors. Look back towards part of the existing scene.")
    residual = torch.where(valid, anchors.clamp_min(.001).log() - depth.clamp_min(.001).log(), 0.)
    offset = residual[valid].median()
    error = residual - offset
    valid = valid & (error.abs() < .42)
    # Interpolate a coarse grid of local corrections. Unsupported cells keep the global scale.
    grid = torch.stack([error.masked_fill(~valid, 0.), valid.float()])
    sums, counts = F.avg_pool2d(grid, 32, 32).unbind()
    local = (sums / counts.clamp_min(.02)).clamp(-.25, .25)
    correction = F.interpolate(local[None, None], depth.shape, mode="bilinear", align_corners=False)[0, 0]
    return depth * (offset + correction).exp()


def build(frame, filled, model, protected, fit_steps=4, status=None):
    # MoGe-3 returns distance along normalized rays for a square, 90-degree camera.
    size = filled.shape[-1]
    soft = F.avg_pool2d(frame.holes.float()[None], 7, 1, 3)[0]
    if frame.surface is not None:
        # A nearby wall needs finer texture, not an entirely new object. Keep
        # the measured low frequencies and taper the added texture at the seam.
        original, generated = F.avg_pool2d(torch.cat((frame.rgb, filled)), 11, 1, 5, count_include_pad=False).chunk(2)
        # A proposed object can match the wall colour along part of its outline.
        # Check the neighbourhood too so it cannot leave a partial silhouette.
        error = (generated - original).abs().mean(0)
        neighbourhood = F.avg_pool2d(error[None], 41, 1, 20, count_include_pad=False)[0]
        agreement = ((.10 - torch.maximum(error, neighbourhood)) / .08).clamp(0, 1).square()
        texture = (filled - generated).clamp(-.06, .06) * agreement + .18 * (frame.rgb - original)
        detail = (frame.rgb + texture * soft).clamp(0, 1)
        # Taper the transition into the existing texture. Reject large colour
        # shifts on a measured surface, e.g. a new doorway on an existing wall.
        blend = F.avg_pool2d(frame.mask[None].float(), 21, 1, 10, count_include_pad=False)[0]
        detail = torch.lerp(detail, filled, blend * agreement)
        filled = torch.where(frame.surface[None] > 0, detail, filled)
    composed = torch.lerp(frame.rgb, filled, torch.maximum(soft, frame.holes.float())[None])
    distance, valid, _ = model(composed[None])
    check_abort()
    pixels = torch.arange(size, device=distance.device)
    coord = (pixels.float() + .5) * (2 / size) - 1
    v, u = torch.meshgrid(coord, coord, indexing="ij")
    ray_length = torch.sqrt(1 + u.square() + v.square())
    depth = distance / ray_length
    depth = align_depth(depth, frame.anchors, valid & ~frame.mask)
    use = frame.holes & depth.isfinite() & (depth > .02) & (depth < 5000)
    if protected.sky_radius:
        # MoGe-3 extrapolates depths even in regions it marked invalid. Keep
        # broad sky gaps on the distant layer, not at a neighbouring tree's depth.
        sky = ~valid & (F.avg_pool2d(valid[None].float(), 7, 1, 3, count_include_pad=False)[0] < .15)
        depth = torch.where(sky, protected.sky_radius / ray_length, depth)
    if frame.surface is not None:
        # Half-density quincunx on measured surfaces saves page bandwidth.
        use &= (frame.surface == 0) | ((pixels[:, None] + pixels) % 2 == 0)
    z = depth[use]
    rays = torch.stack([u[use], -v[use], -torch.ones_like(z)], -1) @ frame.rotation.T
    if frame.surface is None:
        z, keep = protected.fit(frame.center, rays, z)
        scale = 1.55
    else:
        # New detail sits on the measured surface, just within the origin's
        # depth tolerance. A fit behind that disk would be invisible in Spark.
        measured = frame.surface[use]
        missing = measured == 0
        fitted, accepted = protected.fit(frame.center, rays[missing], z[missing])
        z = measured * .97
        keep = (z > .02) & protected.behind(frame.center + rays * z[:, None], measured=True)
        z[missing], keep[missing] = fitted, accepted
        scale = torch.where(missing[keep], 1.55, 2.1)[:, None]
    points = rays * z[:, None] + frame.center
    points, z = points[keep], z[keep]
    count = len(z)
    # Circular splats about one projected pixel across, with a small overlap at patch seams.
    scales = (z[:, None] * (scale / size)).expand(-1, 3)
    rotations = points.new_zeros((count, 4))
    rotations[:, 0] = 1
    target = torch.zeros_like(depth)
    accepted = use.clone()
    accepted[use] = keep
    if frame.surface is not None:
        # If only strips of the proposed surface survive occlusion testing,
        # don't paint a different material in alternating rows of the original.
        support = F.avg_pool2d(accepted[None].float(), 25, 1, 12, count_include_pad=False)[0]
        edge = ((1 - torch.maximum(u.abs(), v.abs())) * 6).clamp(0, 1)
        weight = torch.where(frame.surface > 0, (support * 3 - .5).clamp(0, 1) * edge, 1.)
        filled = torch.lerp(frame.rgb, filled, weight)
    rgb = filled.permute(1, 2, 0)[accepted]
    layer = {"means": points, "scales": scales, "rotations": rotations, "opacities": z.new_full((count,), .95),
             "sh_dc": (rgb - .5) / SH_C0, "sh_rest": None, "sh_degree": 0}
    target[accepted] = z
    if status:
        status("Refining New Surfaces")
    result, stats = gaussian_fit.refine(layer, frame.center, frame.rotation, filled, target, accepted,
                                        steps=fit_steps, checkpoint=check_abort)
    if frame.surface is not None:
        # Fade detail into its supporting geometry at the camera frustum.
        # Newly revealed background still needs full coverage at the border.
        result["opacities"] *= torch.where(frame.surface > 0, edge.square(), 1.)[accepted]
    # Keep the protected viewing directions clear even after a subpixel position update.
    result["means"] = torch.where(protected.behind(result["means"])[:, None], result["means"], points)
    return result, stats


class OriginDepth:
    """Keep the original centre view clear. Reject invented foreground in front of known surfaces."""
    height = 768

    def __init__(self, scene):
        measured = scene["opacities"] > .5
        self.sky_radius = scene.get("sky_radius")
        if self.sky_radius:
            measured &= scene["means"].norm(dim=1) < self.sky_radius * .95
        positions = scene["means"][measured]
        self.depth = positions.new_full((self.height * self.height * 2,), float("inf"))
        for part in positions.split(262144):
            check_abort()
            index, radial = self.project(part)
            self.depth.scatter_reduce_(0, index, radial, "amin")
        values = self.depth.view(1, self.height, -1)
        self.depth = -F.max_pool2d(-F.pad(values, (1, 1, 0, 0), mode="circular"), 3, 1, (1, 0)).flatten()
        # A grazing disk can cover several angular cells. Its nearest observed
        # edge bounds extra texture. Keep the stricter depth for inferred geometry.
        self.detail_depth = -F.max_pool2d(-F.pad(values, (5, 5, 0, 0), mode="circular"), 11, 1, (5, 0)).flatten()

    def project(self, points):
        return gaussian_shell.project(points, self.height)

    def behind(self, points, measured=False):
        ids, distance = self.project(points)
        existing = (self.detail_depth if measured else self.depth)[ids]
        tolerance = .045 if measured else .01
        return ~existing.isfinite() | (distance >= existing * (1 - tolerance))

    def fit(self, center, rays, depth):
        # A monocular estimate can put a revealed background in front of the occluder.
        # Search along the *new* camera ray to keep its projected pixel fixed. Restrict
        # the correction to nearby depths, otherwise leave the hole for a better view.
        keep = self.behind(center + rays * depth[:, None])
        corrected = depth.clone()
        for factor in (1.025, 1.055, 1.1, 1.16, 1.24, 1.35, 1.5):
            check_abort()
            candidate = depth * factor
            valid = ~keep & self.behind(center + rays * candidate[:, None])
            corrected = torch.where(valid, candidate, corrected)
            keep |= valid
        return corrected, keep
