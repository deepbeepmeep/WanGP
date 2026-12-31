# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Step-specific video projections and temporal priors for Vidu Avatar Mini."""

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from shared.kernels import ops
from shared.utils.pdd import pdd_sampling_plan


@dataclass(frozen=True)
class SceneMotion:
    """Attention gains for recorded portraits with localized motion."""
    edge_share: float
    history_reduction: float
    body_share: float

    def adjust_history(self, table, grid, frames, age, edges):
        # Age in rolling windows. Give a gesture time to develop before
        # reducing the influence of both the opening and subsequent poses.
        if age <= 1.25:
            return
        h, w = grid
        side = w // 4
        if side:
            gain = 1 - self.history_reduction * min(1., 2 * (age - 1.25))
            rows = table[0, :frames * h * w].view(frames, h, w, -1)
            if edges[0]:
                rows[:, :, :side].mul_(gain)
            if edges[1]:
                rows[:, :, -side:].mul_(gain)


@dataclass(frozen=True)
class TemporalJump:
    """Condition the fused early prediction on the last completed low-resolution latent."""
    strength: float
    correction: tuple[float, float, float]
    upper_motion: tuple[float, float] | tuple[float, float, float] | None = None
    scene: SceneMotion | None = None

    @staticmethod
    def _speed(video, frames=3):
        # A previous-frame estimate can hold a moving subject in the opening pose.
        # Separate large local movements from a change affecting the whole shot.
        x = video.view(frames, -1, video.shape[-1]).float()
        return x.diff(dim=0).square().mean((0, 2)).sqrt()

    @staticmethod
    def _contrast(speed):
        typical = speed.median()
        fast = speed.topk(max(1, len(speed) // 10), sorted=False).values.mean()
        return (fast - typical) / (1 + typical)

    @classmethod
    def local_motion(cls, video):
        return cls._contrast(cls._speed(video))

    def opening(self, video, grid, threshold, state=None):
        height, width = grid
        # Both flattened tokens and frame grids have channels last.
        frames = video.numel() // (height * width * video.shape[-1])
        speed = self._speed(video, frames)
        contrast = self._contrast(speed)
        if self.upper_motion is None:
            return contrast.item() > threshold, False
        # A localized blink can be diluted by the average over the fastest
        # tenth of the frame. Use a coarse upper-center portrait region only
        # when motion there is strong compared with the whole shot.
        top, left = height // 4, width // 3
        region = speed.view(grid)[top:max(top + 1, 2 * height // 5), left:width - left]
        floor, share = self.upper_motion[:2]
        peak = region.amax()
        maximum = speed.amax()
        upper = (peak > floor) & (peak >= maximum * share)
        signals = [contrast, upper.float()]
        if self.scene is not None and state is not None and not state.get("live") and width >= 4:
            # A large change near the top outer edges can indicate a raised
            # limb. Reuse the opening map and its single host transfer.
            side = width // 4
            field = speed.view(grid)
            top_half = field[:max(1, height // 2)]
            threshold_edge = maximum * self.scene.edge_share
            signals.extend((region.amax() >= threshold_edge).float()
                           for region in (top_half[:, :side], top_half[:, -side:]))
            signals.append((torch.maximum(field[:, :side].amax(), field[:, -side:].amax()) >= threshold_edge).float())
            bottom = field[3 * height // 4:]
            signals.append((bottom.amax() >= threshold_edge).float())
            signals.append((bottom.median() >= maximum * self.scene.body_share).float())
            signals.append((top_half[:, side:-side].amax() >= threshold_edge).float())
            # With a mostly still backdrop, the prior-free jump can start a
            # new scene in one chunk. Use the same opening motion threshold
            # at half strength for quiet cells. Include the coverage in the
            # existing readback, once per portrait.
            quiet = field < floor * .5
            signals.append(quiet[:max(1, height // 4)].float().mean())
        score, active, *edges = torch.stack(signals).tolist()
        moving = score > threshold
        limit = self.upper_motion[2] if len(self.upper_motion) == 3 else 1.
        upper = bool(active) and score <= limit * threshold
        if edges and (moving or upper):
            left, right, peripheral, lower, body, centered, quiet_share = edges
            state["pdd_edges"] = ()
            if moving and (left or right):
                state["pdd_edges"] = bool(left), bool(right)
            elif lower:
                # Motion near the shoulders as well as the face. Keep the
                # face jump prior-free but condition the outside on continuity.
                weight = video.new_full((height, width), (3 / 64) * self.strength, dtype=torch.float32)
                weight[height // 8:height - height // 4, side:width - side] = 0
                state["pdd_outer_prior"] = weight.view(1, height * width, 1)
            elif body or (moving and peripheral):
                state["pdd_body_motion"] = True
            elif moving and centered:
                # Strong facial activity alone does not justify weakening
                # the stationary setting. Retain the upper projection here.
                moving, upper = False, True
            if quiet_share >= 2 / 3 and (state["pdd_edges"] or upper) and "pdd_outer_prior" not in state:
                # Supply the existing temporal prior only above or beside
                # the face. Keep moving cells, shoulders and clothing free.
                quiet[height // 2:] = False
                quiet[height // 8:, side:width - side] = False
                state["pdd_prior_windows"] = 2 if state["pdd_edges"] else 1
                state["pdd_outer_prior"] = quiet.view(1, height * width, 1).float().mul_((3 / 64) * self.strength)
        return moving, upper

    @staticmethod
    def use_motion_head(state, chunk):
        # Let an explicit change take effect without feeding the old look back.
        # Keep the choice on the stream, even when speakers share the backbone.
        look = None
        if state.get("opening_changed"):
            # The live caption repeats the outfit and setting across changes in
            # speech and direction. A second new look still differs from the opening.
            static = (state.get("caption_text") or "").partition("# Static Description")[2]
            look = static.partition("# Retention Analysis")[0].strip()
        if look != state.get("pdd_look"):
            state["pdd_look"] = look
            state["pdd_transition"] = chunk + 2
        return chunk < state.get("pdd_transition", 0) or (look is None and state.get("pdd_local_motion", False))

    @classmethod
    def load(cls, data):
        strength = data.pop("temporal.strength")
        if strength.dtype != torch.float32 or strength.shape != (1,) or not 0 <= strength.item() <= 1:
            raise ValueError("Invalid temporal PDD strength")
        coef = data.pop("temporal.correction", None)
        if coef is None or coef.dtype != torch.float32 or coef.shape != (3,) or not (coef.abs() <= 0.5).all():
            raise ValueError("Invalid temporal PDD correction")
        upper = data.pop("temporal.upper_motion", None)
        if upper is not None:
            if (upper.dtype != torch.float32 or upper.shape not in ((2,), (3,)) or not (upper > 0).all()
                    or not (upper <= 1).all() or "upper.heads.weight" not in data):
                raise ValueError("Invalid temporal PDD upper motion settings")
            upper = tuple(upper.tolist())
        scene = data.pop("temporal.scene_motion", None)
        if scene is not None:
            if (upper is None or scene.dtype != torch.float32 or scene.shape != (3,)
                    or not (scene > 0).all() or not (scene <= 1).all()):
                raise ValueError("Invalid temporal PDD scene motion settings")
            scene = SceneMotion(*scene.tolist())
        return cls(strength.item(), tuple(coef.tolist()), upper, scene)

    def condition(self, noise, previous):
        weight = (3 / 64) * self.strength
        x = noise.view(-1, *previous.shape)
        return ((1 - weight) * x + weight * previous).view_as(noise)

    def fuse(self, noise, previous, velocity, state):
        # The folded head predicts the combined velocity. Calibrate displacement
        # from the prior separately for each of the three latent frames.
        z, v = (t.view(-1, *previous.shape) for t in (noise, velocity))
        if "pdd_correction" not in state:
            state["pdd_correction"] = v.new_tensor(self.correction).view(3, 1, 1)
        # A camera update can have just two latent frames, or one at the end.
        return (v + state["pdd_correction"][:len(v)] * (v + previous - z)).view_as(noise)


class Residual(nn.Module):
    def __init__(self, down, up):
        super().__init__()
        self.down = nn.Parameter(down, requires_grad=False)
        self.up = nn.Parameter(up, requires_grad=False)

    def forward(self, x, out, scale=1.):
        return out.add_(F.linear(F.linear(x, self.down), self.up).view_as(out), alpha=scale)


class VideoDeltas(nn.Module):
    def mlp(self, mlp, x, scale=1., *, pose=None):
        # Both residuals use the same input. Combine them before the nonlinearity.
        gate_value = mlp.linear_fc1(x)
        if pose is not None:
            pose.linear_fc1(x, gate_value)
        inputs = [self.linear_fc1(x, gate_value, scale)]
        del gate_value
        y = ops.swiglu(inputs)
        out = mlp.linear_fc2(y)
        if pose is not None:
            pose.linear_fc2(y, out)
        return self.linear_fc2(y, out, scale)


def prepare(backbone, tensors):
    """Validate the entire adapter before updating the backbone. The three trained intervals
    are fixed by the released Euler grid. Fold the early heads into one projection once."""
    data = dict(tensors)
    hidden, channels = backbone.hidden, backbone.channels
    passes = 2 if "late.final_delta" in data else 1
    count = 4 - passes

    def take(name, shape):
        t = data.pop(name, None)
        if t is None or t.shape != shape or t.dtype not in (torch.float32, torch.bfloat16) or not torch.isfinite(t).all():
            raise ValueError(f"Invalid Avatar PDD tensor {name}")
        return t

    weights = take("heads.weight", (count, channels, hidden))
    biases = take("heads.bias", (count, channels))
    # Lengths in 64ths of a step for 1 -> .953125 -> .75 -> 0.
    lengths = weights.new_tensor([3, 13, 48], dtype=torch.float32)[:count]
    plan = pdd_sampling_plan(lengths, 0, count)[0]
    head = nn.Linear(hidden, channels, device="meta")
    head.weight = nn.Parameter(torch.einsum("s,soi->oi", plan, weights.float()).bfloat16(), requires_grad=False)
    head.bias = nn.Parameter((plan @ biases.float()).bfloat16(), requires_grad=False)
    blocks = []
    if any(key.endswith((".down", ".up")) for key in data):
        sample = data.get("vidu_blocks.0.self_attention.q_proj.down")
        if sample is None or sample.ndim != 2 or not 1 <= sample.size(0) <= hidden:
            raise ValueError("Invalid Avatar PDD rank")
        rank = sample.size(0)
        for i, block in enumerate(backbone.vidu_blocks):
            delta = VideoDeltas()
            for path in ("self_attention.q_proj", "self_attention.k_proj", "self_attention.v_proj",
                         "self_attention.x_proj", "x_mlp.linear_fc1", "x_mlp.linear_fc2"):
                name = f"vidu_blocks.{i}.{path}"
                target = block.get_submodule(path)
                down = take(name + ".down", (rank, target.in_features))
                up = take(name + ".up", (target.out_features, rank))
                delta.add_module(path.split(".")[1], Residual(down.bfloat16(), up.bfloat16()))
            blocks.append(delta)
    return data, head, blocks, passes
