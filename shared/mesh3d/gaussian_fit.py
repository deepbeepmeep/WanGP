# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)

"""Local visibility-aware refinement. Only a proposed layer ever participates in autograd."""
import torch

from .gaussians import render, backend_for
from .splats import SH_C0

FIELDS = ("means", "scales", "rotations", "opacities", "sh_dc")


def _take(scene, ids):
    return {**{k: scene[k][ids] for k in FIELDS}, "sh_rest": None, "sh_degree": 0}


@torch.no_grad()
def resample(layer, mask, *, min_opacity=.02, split=None):
    """Prune unsupported samples and bisect selected elongated ellipsoids on their principal axis."""
    from .render import _quaternion_matrices
    if layer.get("sh_rest") is not None:
        raise ValueError("Local fitting expects degree-zero splats")
    keep = mask & (layer["opacities"] > min_opacity) & (layer["scales"] > 0).all(1)
    if split is None:
        return _take(layer, keep)
    chosen = (keep & split).nonzero().flatten()
    if not len(chosen):
        return _take(layer, keep)
    result = _take(layer, keep & ~split)
    children = _take(layer, chosen)
    axis = children["scales"].argmax(1)
    rows = torch.arange(len(chosen), device=chosen.device)
    offset = _quaternion_matrices(children["rotations"])[rows, :, axis] * children["scales"][rows, axis, None] * .55
    children["scales"][rows, axis] *= .68
    children["opacities"] = 1 - (1 - children["opacities"]).clamp_min(0).sqrt()
    for k in FIELDS:
        x = children[k]
        result[k] = torch.cat((result[k], x - offset if k == "means" else x, x + offset if k == "means" else x))
    return result


@torch.inference_mode(False)
@torch.enable_grad()
def refine(layer, center, rotation, rgb, depth, mask, *, steps=4, backend=None, checkpoint=None):
    """Fit bounded position, scale, color and opacity updates against the observed RGB-D patch.

    All inputs are borrowed, possibly inference tensors. Compare the candidate with the unmodified
    layer before accepting it. The view and support set are fixed throughout the short solve.
    """
    if not len(layer["means"]) or not steps:
        return layer, {}
    if layer.get("sh_rest") is not None:
        raise ValueError("Local fitting expects degree-zero splats")
    backend = backend or backend_for(center.device)
    original = {**{k: layer[k].detach().clone() for k in FIELDS}, "sh_rest": None, "sh_degree": 0}
    center, rotation, rgb, depth, mask = (x.detach().clone() for x in (center, rotation, rgb, depth, mask))
    mask &= torch.isfinite(depth) & (depth > 0)
    if not mask.any():
        return layer, {}
    size = rgb.shape[-1]
    denom = mask.sum().float()
    target = torch.where(mask, depth, 1.)
    # Normalize position updates to the footprint. A single parameter array also keeps Adam state local.
    delta = original["means"].new_zeros((len(original["means"]), 10), requires_grad=True)
    m, v = torch.zeros_like(delta), torch.zeros_like(delta)
    base_color = original["sh_dc"]
    base_scale = original["scales"]

    def adjusted(delta):
        candidate = dict(original)
        candidate["means"] = original["means"] + delta[:, :3] * base_scale * .35
        candidate["scales"] = base_scale * (.5 * delta[:, 3:6]).exp()
        candidate["sh_dc"] = base_color + delta[:, 6:9] * (.16 / SH_C0)
        candidate["opacities"] = (original["opacities"] + delta[:, 9] * .12).clamp(.05, .99)
        candidate["sh_dc"] = candidate["sh_dc"].clamp(-.5 / SH_C0, .5 / SH_C0)
        return candidate

    for step in range(steps + 1):
        if checkpoint is not None:
            checkpoint()
        image = render(adjusted(delta), center, rotation, size, backend=backend)
        error = (image.rgb - rgb).square().mean(0)
        depth_error = (image.depth / target.clamp_min(.005) - 1.).clamp(-.2, .2).square()
        coverage = (.98 - image.alpha).relu().square()
        loss = ((error + .15 * depth_error + .1 * coverage) * mask).sum() / denom
        loss = loss + .001 * delta.square().mean()
        with torch.no_grad():
            if step == 0:
                best = delta.detach().clone()
                initial = lowest = loss.detach()
            else:
                improved = torch.isfinite(loss) & (loss < lowest)
                best = torch.where(improved, delta, best)
                lowest = torch.where(improved, loss, lowest)
        if step == steps:
            break
        grad, = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            rate = .085 * (1 - .999 ** (step + 1)) ** .5 / (1 - .9 ** (step + 1))
            if backend == "triton":
                from .gaussian_triton import adam_step_
                adam_step_(delta, grad, m, v, denom, rate)
            else:
                grad.mul_(denom)
                m.lerp_(grad, .1)
                v.mul_(.999).addcmul_(grad, grad, value=.001)
                delta.addcdiv_(m, v.sqrt().add_(1e-8), value=-rate).clamp_(-1., 1.)
    with torch.no_grad():
        result = adjusted(best)
        initial, final = torch.stack([initial, lowest]).tolist()
    return result, dict(backend=backend, steps=steps, initial=initial, final=final)
