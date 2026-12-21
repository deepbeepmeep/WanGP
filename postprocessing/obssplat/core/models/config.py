# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""ObsSplat model configuration.

``OBSSPLAT`` is the released model. ``ObsSplatConfig`` keeps the field names of the research code so
that a weights file records its architecture explicitly; values this package does not implement are
refused by ``ObsSplatConfig.check`` instead of being silently ignored.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

# encoder input channels of the exposure conditioning: (exposure fraction e, known flag)
EXPOSURE_COND_CHANNELS = {"none": 0, "global": 2}


@dataclass(frozen=True)
class ObsSplatConfig:
    # flow and encoder
    raft: str = "large"
    raft_iters: int = 12
    raft_scale: int = 1
    encoder: str = "rvrt128_iart"
    feat_ch: int = 64
    # motion
    base: str = "linear"
    num_knots: int = 16
    knots: str = "uniform"  # uniform | learned
    vis_knots: int = 4
    motion_width: int = 64
    motion_depth: int = 4
    refine_iters: int = 0
    consistency_weight: bool = True
    visibility: str = "decoupled"  # decoupled: σ(v)·exp(z)·c; rms: σ(v)
    # splat and fusion
    sources: int = 2  # frames t and t + 1
    payload_ch: int = 16
    context_ch: int = 0
    fusion: str = "set"
    fusion_embed: int = 64
    fusion_coverage: bool = True
    rgb_base: bool = True  # output = RGB base + decoder residual
    # decoder
    decoder_width: int = 192
    decoder_blocks: int = 6
    decoder_attn_blocks: int = 0
    keyframe_projection: bool = False
    projection_delta: float = 1.0 / 255
    backproj_iters: int = 0
    # scale: s > 4 is a learned refinement of the bicubic resize of the ×4 frame
    scale_head: str = "learned"  # learned | bicubic
    hr_feedback: bool = False
    # per-frame exposure fraction e of the frame interval and its known flag, into the encoder's input
    # conv and, for the target's two keyframes, the decoder's FiLM condition
    exposure_cond: str = "global"  # global | none
    degrade_cond: bool = False
    preclean_blocks: int = 0
    preclean_ch: int = 64
    # inference
    render_chunk: int = 8  # output frames rendered together

    def check(self) -> None:
        supported = {
            "raft": ("large",),
            "raft_scale": (1,),
            "encoder": ("rvrt128_iart",),
            "base": ("linear",),
            "knots": ("uniform", "learned"),
            "refine_iters": (0,),
            "visibility": ("decoupled", "rms"),
            "sources": (2,),
            "context_ch": (0,),
            "fusion": ("set",),
            "decoder_attn_blocks": (0,),
            "keyframe_projection": (False,),
            "backproj_iters": (0,),
            "scale_head": ("learned", "bicubic"),
            "hr_feedback": (False,),
            "exposure_cond": tuple(EXPOSURE_COND_CHANNELS),
            "degrade_cond": (False,),
            "preclean_blocks": (0,),
        }
        bad = {k: getattr(self, k) for k, allowed in supported.items() if getattr(self, k) not in allowed}
        if bad:
            raise NotImplementedError(f"model options not supported by this package: {bad}")
        if self.raft_iters < 1 or self.render_chunk < 1:
            raise ValueError(f"raft_iters {self.raft_iters} / render_chunk {self.render_chunk}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> ObsSplatConfig:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown model config fields: {unknown}")
        return cls(**values)


OBSSPLAT = ObsSplatConfig()
