"""Optional Kitchen VAE fusions. The Q/K RMSNorm + RoPE (bit-identical to WanGP's Triton kernel, used when Triton is unavailable) is
more precise than the PyTorch path: both kernel precisions. Fast precision only: group_norm_silu_pad3d (more precise per layer, not
in the encoded latents) and fp16_conv3d (FP16 accumulation)."""
from dataclasses import dataclass

import torch
from shared.kernels import kernel_policy

try:
    from comfy_kitchen import group_norm_silu_pad3d as _group_norm_silu_pad3d
except (ImportError, OSError, RuntimeError):
    _group_norm_silu_pad3d = None
except ValueError as exc:
    if not str(exc).startswith("infer_schema(func):"):
        raise
    _group_norm_silu_pad3d = None

try:
    from comfy_kitchen import rms_rope_split_half_ as _rms_rope
except (ImportError, OSError, RuntimeError):
    _rms_rope = None
except ValueError as exc:
    if not str(exc).startswith("infer_schema(func):"):
        raise
    _rms_rope = None

try:
    from comfy_kitchen import fp16_conv3d as _fp16_conv3d
except (ImportError, OSError, RuntimeError):
    _fp16_conv3d = None
except ValueError as exc:
    if not str(exc).startswith("infer_schema(func):"):
        raise
    _fp16_conv3d = None

_rms_rope_logged = _conv3d_logged = False
# RTX 50 (12.0) and RTX Spark (12.1): Kitchen's sm_120 images run on both (on 12.1 its FP16 conv3d is 10-16x faster than cuDNN's)
KITCHEN_CAPABILITIES = ((12, 0), (12, 1))


@dataclass
class RotaryEmbedding:
    """Keep the per-decode operands visible to MMGP as tensor arguments."""
    pair: tuple
    kitchen_table: torch.Tensor
    kitchen_scale: torch.Tensor

    def __getitem__(self, index):
        return self.pair[index]


def prepare_rotary(cos, sin):
    if (not torch.compiler.is_compiling() and _rms_rope is not None and cos.is_cuda
            and torch.cuda.get_device_capability(cos.device) in KITCHEN_CAPABILITIES
            and torch.is_inference_mode_enabled()):
        c, s = cos[..., :cos.shape[-1] // 2], sin[..., :sin.shape[-1] // 2]
        table = torch.stack((c, -s, s, c), dim=-1).reshape(*c.shape, 2, 2)
        return RotaryEmbedding((cos, sin), table, torch.ones(64, device=cos.device, dtype=torch.float32))
    return cos, sin


def can_fuse_rms_rope(x, rotary):
    return _rms_rope is not None and x.dtype in (torch.bfloat16, torch.float16) and hasattr(rotary, 'kitchen_table')


def rms_rope(q, k, rotary, eps):
    global _rms_rope_logged
    if not _rms_rope_logged:
        print("[H3 VAE] Comfy Kitchen fused Q/K RMSNorm + RoPE is being used.")
        _rms_rope_logged = True
    return _rms_rope(q, k, rotary.kitchen_table, rotary.kitchen_scale,
                     epsilon=eps, rot_dim=rotary[0].shape[-1])


def available(x, norm, pad):
    batch, channels, frames, height, width = x.shape
    left, right, top, bottom, front = pad
    return (kernel_policy.allow_approximate() and _group_norm_silu_pad3d is not None and x.is_cuda
            and torch.cuda.get_device_capability(x.device) in KITCHEN_CAPABILITIES
            and torch.is_inference_mode_enabled()
            and x.dtype in (torch.float16, torch.bfloat16)
            and norm.weight.dtype == x.dtype and norm.bias.dtype == x.dtype
            and channels % 8 == 0 and 256 % (channels // 8) == 0
            and channels % norm.num_groups == 0 and norm.num_groups <= 1024
            and max(left, right) < width and max(top, bottom) < height
            and batch * (frames + front) <= 65535)


def group_norm_silu_pad3d(x, norm, pad):
    return _group_norm_silu_pad3d(x, norm.weight, norm.bias, norm.num_groups, norm.eps, list(pad), True)


def can_conv3d(x, conv):
    return (kernel_policy.allow_approximate() and _fp16_conv3d is not None and x.is_cuda
            and torch.cuda.get_device_capability(x.device) in KITCHEN_CAPABILITIES
            and torch.is_inference_mode_enabled()
            and x.dtype == torch.float16 and conv.weight.dtype == torch.float16
            and conv.bias is not None and conv.bias.dtype == torch.float16 and conv.dilation == (1, 1, 1))


def conv3d(x, conv, residual=None):
    global _conv3d_logged
    if not _conv3d_logged:
        print("[H3 VAE] Comfy Kitchen FP16 conv3d is being used.")
        _conv3d_logged = True
    return _fp16_conv3d(x, conv.weight, conv.bias, residual, list(conv.stride))
