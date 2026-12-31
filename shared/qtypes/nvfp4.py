# Copyright (c) 2025-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import ast
import os
import torch
from torch.utils import _pytree as pytree
from tqdm import tqdm

from optimum.quanto import QModuleMixin
from optimum.quanto.tensor.qtensor import QTensor
from optimum.quanto.tensor.qtype import qtype as _quanto_qtype, qtypes as _quanto_qtypes

try:
    from torch._subclasses.fake_tensor import FakeTensor as _TorchFakeTensor
except Exception:  # pragma: no cover
    _TorchFakeTensor = ()

def _maybe_add_nvfp4_cu13_dll_dir():
    if os.name != "nt":
        return
    try:
        import nvidia.cu13
        dll_dir = os.path.join(nvidia.cu13.__path__[0], "bin", "x86_64")
        if os.path.isdir(dll_dir):
            os.add_dll_directory(dll_dir)
    except Exception:
        pass

try:
    from comfy_kitchen.backends import cuda as _ck_cuda
    _ck_cuda_available = getattr(_ck_cuda, "_EXT_AVAILABLE", False) and torch.version.hip is None  # under ROCm it loads but takes only CUDA tensors
except Exception:
    _ck_cuda = None
    _ck_cuda_available = False
if hasattr(_ck_cuda, "_cublas_workspaces"):  # its cuBLAS workspace (32 MiB), kept for the process otherwise
    from mmgp import cuda_graphs as _cuda_graphs
    _cuda_graphs.on_blas_release(_ck_cuda._cublas_workspaces.clear)

try:  # WGPKernels 1.7+: lightx2v_kernel's NVFP4 operators (the same kernels and bits) behind a C interface, with fused producers of activations
    from wgpkernels import nvfp4 as _wgn
    if not _wgn.available() or torch.version.hip is not None:
        _wgn = None
except ImportError:
    _wgn = None

try:
    from wgpkernels.nvfp4 import two_term as _two_term
except ImportError:
    _two_term = None

try:
    if _wgn is not None:
        _lx_gemm = _wgn  # scaled_nvfp4_quant and cutlass_scaled_nvfp4_mm, the same signatures
    else:
        _maybe_add_nvfp4_cu13_dll_dir()
        from lightx2v_kernel import gemm as _lx_gemm
    _lx_gemm_available = True
except Exception:
    _lx_gemm = None
    _lx_gemm_available = False

# lightx2v_kernel 0.0.3+ (or WGPKernels): a quantizer writing either nibble order (both checkpoint layouts without a swap) and a cuBLASLt GEMM prepared
# once per problem, with FP16 / BF16 output; 0.0.2 installs keep the original operators and paths
_lx_v2 = _wgn is not None or _lx_gemm_available and all(hasattr(torch.ops.lightx2v_kernel, op) for op in ("scaled_nvfp4_quant_v2_sm120", "nvfp4_mm_v2_sm120"))


def _lx_quantize_v2_into(q, x, scales, input_scale, hi_first, inverse_scale, alpha=None, alpha_out=None):
    if _wgn is not None:
        return _wgn.quantize_v2_into(q, x, scales, input_scale, hi_first, inverse_scale, alpha, alpha_out)
    torch.ops.lightx2v_kernel.scaled_nvfp4_quant_v2_sm120(q, x, scales, input_scale, hi_first, inverse_scale)


def _lx_mm_v2(out, q, weight_fp4, q_scale, weight_scale, alpha, bias):
    if _wgn is not None:
        return _wgn.nvfp4_mm(out, q, weight_fp4, q_scale, weight_scale, alpha, bias)
    torch.ops.lightx2v_kernel.nvfp4_mm_v2_sm120(out, q, weight_fp4, q_scale, weight_scale, alpha, bias)
try:  # comfy-kitchen quantizes in either nibble order since 0.2.x: legacy weights then need no swapped copy per call
    import inspect
    _ck_hi_first = _ck_cuda_available and "hi_first" in inspect.signature(_ck_cuda.quantize_nvfp4).parameters
except Exception:
    _ck_hi_first = False

_NVFP4_QTYPE_NAME = "nvfp4"
if _NVFP4_QTYPE_NAME not in _quanto_qtypes:
    _quanto_qtypes[_NVFP4_QTYPE_NAME] = _quanto_qtype(
        _NVFP4_QTYPE_NAME,
        is_floating_point=True,
        bits=4,
        dtype=torch.uint8,
        qmin=-6.0,
        qmax=6.0,
    )
_NVFP4_QTYPE = _quanto_qtypes[_NVFP4_QTYPE_NAME]
HANDLER_PRIORITY = 1

_NVFP4_LAYOUT_LEGACY = "legacy"
_NVFP4_LAYOUT_TENSORCORE = "tensorcore"

_NVFP4_BACKEND_AUTO = "auto"
_NVFP4_BACKEND_COMFY = "comfy"
_NVFP4_BACKEND_LIGHTX2V = "lightx2v"
_NVFP4_BACKEND_TRITON = "triton"  # weight-only Triton kernels for every product (GPUs without FP4 tensor cores)

_NVFP4_KERNEL_LOGGED = False
_NVFP4_FALLBACK_LOGGED = False
_NVFP4_TRITON_LOGGED = False
_TRITON_W4A16 = None
_NVFP4_LOAD_LOGGED = False
_NVFP4_KERNEL_AVAILABLE = False
_NVFP4_KERNEL_CHECKED = False
_NVFP4_KERNEL_BACKEND = None
_NVFP4_AVAILABLE_BACKENDS = ()
_NVFP4_LOGGED_BACKENDS = set()
_NVFP4_ACT_SCALE_CACHE = {}

_NVFP4_SPLIT_FIELDS = {
    "weight": 0,
    "bias": 0,
    "weight_scale": 0,
    "weight_scale_2": 0,
    "pre_quant_scale": 0,
    "input_scale": 0,
    "input_global_scale": 0,
    "alpha": 0,
    "input_absmax": 0,
    "weight_global_scale": 0,
    "output_scale": 0,
}

_NVFP4_BACKEND = os.environ.get("WGP_NVFP4_BACKEND", _NVFP4_BACKEND_AUTO).strip().lower()

def _normalize_nvfp4_backend(name):
    if name is None:
        return _NVFP4_BACKEND_AUTO
    norm = str(name).strip().lower()
    if norm in ("", "auto", "default"):
        return _NVFP4_BACKEND_AUTO
    if norm in ("comfy", "comfy-kitchen", "comfy_kitchen", "ck"):
        return _NVFP4_BACKEND_COMFY
    if norm in ("lightx2v", "lightx2v_kernel", "lightx2v-kernel", "lx"):
        return _NVFP4_BACKEND_LIGHTX2V
    if norm in ("triton", "w4a16"):
        return _NVFP4_BACKEND_TRITON
    if norm in ("off", "none", "fallback", "disable", "disabled", "pytorch"):
        return "fallback"
    return norm


def _split_or_share_nvfp4_scale(src, *, dim, split_sizes, context):
    if src is None or not torch.is_tensor(src):
        return None
    total = sum(split_sizes)
    if src.numel() == 1:
        return [src] * len(split_sizes)
    if src.dim() > dim and src.size(dim) == total:
        return torch.split(src, split_sizes, dim=dim)
    if src.ndim > 1 and src.size(1) == total:
        return torch.split(src, split_sizes, dim=1)
    return [src] * len(split_sizes)


def split_fused_weights(state_dict, fused_split_map, quantization_map=None, allowed_bases=None, default_dtype=None, verboseLevel=1):
    from mmgp import offload
    return offload.sd_split_linear(
        state_dict,
        fused_split_map,
        split_fields=dict(_NVFP4_SPLIT_FIELDS),
        split_handlers={
            "weight_scale": _split_or_share_nvfp4_scale,
            "weight_scale_2": _split_or_share_nvfp4_scale,
            "pre_quant_scale": _split_or_share_nvfp4_scale,
            "input_scale": _split_or_share_nvfp4_scale,
            "input_global_scale": _split_or_share_nvfp4_scale,
            "alpha": _split_or_share_nvfp4_scale,
            "input_absmax": _split_or_share_nvfp4_scale,
            "weight_global_scale": _split_or_share_nvfp4_scale,
            "output_scale": _split_or_share_nvfp4_scale,
        },
        verboseLevel=verboseLevel,
        allowed_bases=allowed_bases,
        return_split_bases=True,
    )


_NVFP4_BACKEND = _normalize_nvfp4_backend(_NVFP4_BACKEND)


def _nvfp4_backend_candidates():
    if _NVFP4_BACKEND == _NVFP4_BACKEND_AUTO:
        return [_NVFP4_BACKEND_LIGHTX2V, _NVFP4_BACKEND_COMFY]
    if _NVFP4_BACKEND in (_NVFP4_BACKEND_COMFY, _NVFP4_BACKEND_LIGHTX2V):
        return [_NVFP4_BACKEND]
    return []


def _nvfp4_backend_label(backend):
    if backend == _NVFP4_BACKEND_LIGHTX2V:
        return "WGPKernels nvfp4" if _wgn is not None else "lightx2v v2" if _lx_v2 else "lightx2v"
    if backend == _NVFP4_BACKEND_COMFY:
        return "comfy-kitchen"
    return backend


def _nvfp4_lightx2v_device_ok(device):
    force = os.environ.get("WGP_NVFP4_LIGHTX2V_FORCE", "").strip().lower()
    if force in ("1", "true", "yes", "y"):
        return True
    try:
        props = torch.cuda.get_device_properties(device)
    except Exception:
        return False
    return props.major >= 12


def set_nvfp4_backend(name):
    global _NVFP4_BACKEND, _NVFP4_KERNEL_CHECKED, _NVFP4_KERNEL_AVAILABLE, _NVFP4_KERNEL_BACKEND
    global _NVFP4_KERNEL_LOGGED, _NVFP4_LOAD_LOGGED
    global _NVFP4_AVAILABLE_BACKENDS
    _NVFP4_BACKEND = _normalize_nvfp4_backend(name)
    _NVFP4_KERNEL_CHECKED = False
    _NVFP4_KERNEL_AVAILABLE = False
    _NVFP4_KERNEL_BACKEND = None
    _NVFP4_AVAILABLE_BACKENDS = ()
    _NVFP4_LOGGED_BACKENDS.clear()
    _NVFP4_KERNEL_LOGGED = False
    _NVFP4_LOAD_LOGGED = False


def _nvfp4_note_kernel(backend):
    global _NVFP4_KERNEL_LOGGED
    if backend not in _NVFP4_LOGGED_BACKENDS:
        label = _nvfp4_backend_label(backend)
        print(f"NVFP4: using {label} kernel")
        _NVFP4_LOGGED_BACKENDS.add(backend)
        _NVFP4_KERNEL_LOGGED = True


def _nvfp4_note_fallback():
    global _NVFP4_FALLBACK_LOGGED
    global _NVFP4_KERNEL_LOGGED
    if not _NVFP4_FALLBACK_LOGGED:
        if _NVFP4_KERNEL_LOGGED:
            print("NVFP4: linear fallback needed on some weights")
        else:
            print("NVFP4: linear fallback")
        _NVFP4_FALLBACK_LOGGED = True

def _nvfp4_note_reset():
    global _NVFP4_FALLBACK_LOGGED
    global _NVFP4_KERNEL_LOGGED
    _NVFP4_KERNEL_LOGGED = False
    _NVFP4_FALLBACK_LOGGED = False
    _NVFP4_LOGGED_BACKENDS.clear()

def _nvfp4_note_load_backend():
    global _NVFP4_LOAD_LOGGED
    _init_nvfp4_kernel_support()  # when NVFP4 weights load, never during compilation: the probe keeps a kernel workspace in VRAM
    if _NVFP4_LOAD_LOGGED:
        return
    _NVFP4_LOAD_LOGGED = True
    if _NVFP4_KERNEL_AVAILABLE:
        label = ", ".join(_nvfp4_backend_label(b) for b in _NVFP4_AVAILABLE_BACKENDS)
        print(f"NVFP4: kernels available ({label}); selection follows weight packing and compatibility.")
    else:
        print("NVFP4: kernels unavailable; using fallback.")


def _check_nvfp4_kernel_support(device, backend):
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    if backend == _NVFP4_BACKEND_COMFY:
        if not _ck_cuda_available:
            return False
        if not hasattr(_ck_cuda, "scaled_mm_nvfp4"):
            return False
        if not hasattr(_ck_cuda, "quantize_nvfp4"):
            return False
        major, minor = torch.cuda.get_device_capability(device)
        if (major, minor) < (10, 0):
            return False
        # Exercise the installed binary and cuBLAS, not just its Python exports.
        with torch.inference_mode():
            scale = torch.ones((), device=device, dtype=torch.float32)
            for dtype in (torch.float16, torch.bfloat16):
                x = torch.full((16, 128), 6.0, device=device, dtype=dtype)
                packed, blocks = _ck_cuda.quantize_nvfp4(x, scale)
                out = _ck_cuda.scaled_mm_nvfp4(
                    packed, packed, scale, scale, blocks, blocks, out_dtype=dtype)
                if out.shape != (16, 16) or out.dtype != dtype or not (out == 4608).all().item():
                    return False
        return True
    if backend == _NVFP4_BACKEND_LIGHTX2V:
        if not _lx_gemm_available:
            return False
        if not _nvfp4_lightx2v_device_ok(device):
            return False
        if _wgn is not None:
            return _wgn.supported(device)
        if not (hasattr(torch.ops, "lightx2v_kernel") and hasattr(torch.ops.lightx2v_kernel, "cutlass_scaled_nvfp4_mm_sm120")):
            return False
        if not hasattr(torch.ops.lightx2v_kernel, "scaled_nvfp4_quant_sm120"):
            return False
        major, minor = torch.cuda.get_device_capability(device)
        return (major, minor) >= (12, 0)
    return False


def _init_nvfp4_kernel_support():
    global _NVFP4_KERNEL_AVAILABLE, _NVFP4_KERNEL_CHECKED, _NVFP4_KERNEL_BACKEND
    global _NVFP4_AVAILABLE_BACKENDS
    if _NVFP4_KERNEL_CHECKED:
        return
    if torch.compiler.is_compiling():
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    _NVFP4_KERNEL_CHECKED = True
    _NVFP4_KERNEL_AVAILABLE = False
    _NVFP4_KERNEL_BACKEND = None
    available = []
    _NVFP4_AVAILABLE_BACKENDS = ()
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    for backend in _nvfp4_backend_candidates():
        try:
            if _check_nvfp4_kernel_support(device, backend):
                available.append(backend)
        except Exception:
            continue
    _NVFP4_AVAILABLE_BACKENDS = tuple(available)
    _NVFP4_KERNEL_AVAILABLE = bool(available)
    _NVFP4_KERNEL_BACKEND = available[0] if available else None


def _supports_nvfp4_kernel(device):
    if device.type != "cuda":
        return False
    if not _NVFP4_KERNEL_CHECKED:
        _init_nvfp4_kernel_support()
    return _NVFP4_KERNEL_AVAILABLE


def _is_fake_tensor(tensor):
    return isinstance(tensor, _TorchFakeTensor)


def _nvfp4_layout(weight):
    return getattr(weight, "_layout", _NVFP4_LAYOUT_LEGACY)


def _nvfp4_select_backend(input, weight):
    layout = _nvfp4_layout(weight)
    order = ((_NVFP4_BACKEND_LIGHTX2V, _NVFP4_BACKEND_COMFY) if layout == _NVFP4_LAYOUT_LEGACY or _lx_v2
             else (_NVFP4_BACKEND_COMFY, _NVFP4_BACKEND_LIGHTX2V))
    k, n = input.shape[-1], weight.size(0)
    for backend in order:
        if backend not in _NVFP4_AVAILABLE_BACKENDS:
            continue
        if backend == _NVFP4_BACKEND_LIGHTX2V:
            if k % 32 == 0 and n % 32 == 0:
                return backend
        elif k % (64 if layout == _NVFP4_LAYOUT_LEGACY else 32) == 0 and n % 8 == 0:
            return backend
    return None


def _nvfp4_can_use_kernel(input, weight):
    if not torch.is_tensor(input):
        return False
    if not getattr(weight, "_allow_kernel", True):
        return False
    if not _supports_nvfp4_kernel(input.device):
        return False
    backend = _nvfp4_select_backend(input, weight)
    if backend is None:
        return False
    if weight._data.shape[1] * 2 != input.shape[-1]:
        return False
    if weight._block_size != 16:
        return False
    if not torch.is_tensor(weight._input_global_scale) or not torch.is_tensor(weight._alpha):
        return False
    # a non-finite input scale was refused when the weight was created (create: _allow_kernel), so no check here: a device sync on
    # every call of a streamed weight otherwise (its GPU copy is a new tensor at each load)
    return not getattr(weight._input_global_scale, "is_meta", False)


def _nvfp4_get_act_scale(device):
    act_scale = _NVFP4_ACT_SCALE_CACHE.get(device)
    if act_scale is None:
        act_scale = torch.tensor(1.0, device=device, dtype=torch.float32)
        _NVFP4_ACT_SCALE_CACHE[device] = act_scale
    return act_scale


def _nvfp4_swap_nibbles(tensor):
    return ((tensor & 0x0F) << 4) | ((tensor & 0xF0) >> 4)


_ROW_SLICE_BYTES = 64 << 20  # scratch of the activation rows quantized and multiplied at a time: FP4 values and block scales
_ROW_SLICE_MIN = 16384  # rows per FP4 GEMM, which lose tensor core throughput on fewer rows


def _nvfp4_rows(x2d, out_shape, out_dtype, quantize, gemm, source=None, out=None):
    """gemm(quantize(x), out rows) (FP4 activations multiplied into their rows of the output) by slices of 128-row tiles when x2d
    spans two or more: the FP4 copy of x2d never exceeds one slice. Its scales are per block of 16 values of a row with a fixed
    tensor scale, so the slices quantize as the whole tensor does. source: the rows quantize reads instead of x2d's (the packed rows
    of a fused SwiGLU, x2d their gate half); out: the output when given."""
    rows, k = x2d.shape
    step = max(_ROW_SLICE_MIN, _ROW_SLICE_BYTES // (k // 2 + k // 16) // 128 * 128)
    step = -(-rows // (max(1, rows // step) * 128)) * 128  # slices of even size, none below the minimum
    for start in range(0, rows, step):
        prepared = quantize((x2d if source is None else source)[start:start + step])
        if out is None:  # allocated once the temporaries of the first quantization are released
            out = torch.empty(out_shape, dtype=out_dtype, device=x2d.device)
        gemm(prepared, out[start:start + step])
        del prepared
    return out


def _kitchen_scaled_mm_nvfp4(out, qx, weight_fp4, qx_scale, weight_scale, alpha, bias):
    """comfy-kitchen 0.2.35 scaled_mm_nvfp4 (cuBLAS FP4 GEMM) written to out, rows of a larger output (the wrapper allocates its own)."""
    wrap = _ck_cuda._wrap_for_dlpack
    bias = torch.empty(0, device=qx.device, dtype=torch.float16) if bias is None else bias
    _ck_cuda._C.cublas_gemm_blockwise_fp4(wrap(weight_fp4), wrap(weight_scale.view(torch.uint8)), wrap(qx), wrap(qx_scale.view(torch.uint8)),
                                          wrap(out), _ck_cuda.DTYPE_TO_CODE[out.dtype], wrap(bias), wrap(_ck_cuda.get_cublas_workspace()),
                                          False, wrap(alpha), torch.cuda.current_stream(qx.device).cuda_stream)


def _nvfp4_linear_cuda_comfy(input, weight, bias=None):
    _nvfp4_note_kernel(_NVFP4_BACKEND_COMFY)
    x2d = input.reshape(-1, input.shape[-1])
    if not x2d.is_floating_point():
        x2d = x2d.to(torch.float16)
    orig_dtype = x2d.dtype
    if orig_dtype not in (torch.float16, torch.bfloat16):
        x2d = x2d.to(torch.float16)
        out_dtype = torch.float16
    else:
        out_dtype = orig_dtype
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    weight_fp4 = weight._data
    weight_scale = weight._scale
    input_scale = weight._input_global_scale
    alpha = weight._alpha
    layout = _nvfp4_layout(weight)
    device = x2d.device
    if weight_fp4.device != device:
        weight_fp4 = weight_fp4.to(device)
    if weight_scale.device != device:
        weight_scale = weight_scale.to(device)
    if input_scale.device != device:
        input_scale = input_scale.to(device)
    if alpha.device != device:
        alpha = alpha.to(device)
    if bias is not None and torch.is_tensor(bias) and bias.dtype != out_dtype:
        bias = bias.to(out_dtype)
    hi_first = True
    if layout == _NVFP4_LAYOUT_TENSORCORE:
        act_scale = input_scale.to(torch.float32)
        alpha = act_scale * alpha.to(torch.float32)
    else:
        alpha = alpha * input_scale
        act_scale = _nvfp4_get_act_scale(device)
        if _ck_hi_first:  # activations in the weights' nibble order (low nibble first) instead of a swapped copy of the weights
            hi_first = False
        else:
            weight_fp4 = _nvfp4_swap_nibbles(weight_fp4)
    alpha = alpha.to(torch.float32).reshape(1)
    # cuBLAS takes the activations padded to 16 rows, written to the output rows padded the same way
    out = _nvfp4_rows(x2d, (-(-x2d.shape[0] // 16) * 16, weight.size(0)), out_dtype,
                      lambda x: _ck_cuda.quantize_nvfp4(x, act_scale, 0.0, x.shape[0] % 16 != 0, *(() if hi_first else (False,))),
                      lambda q, out: _kitchen_scaled_mm_nvfp4(out[:q[0].shape[0]], q[0], weight_fp4, q[1], weight_scale, alpha, bias))[:x2d.shape[0]]
    if out.dtype != orig_dtype:
        out = out.to(orig_dtype)
    return out.reshape(*input.shape[:-1], weight.size(0))


def _nvfp4_linear_cuda_lightx2v(input, weight, bias=None):
    _nvfp4_note_kernel(_NVFP4_BACKEND_LIGHTX2V)
    x2d = input.reshape(-1, input.shape[-1])
    if not x2d.is_floating_point():
        x2d = x2d.to(torch.float16)
    orig_dtype = x2d.dtype
    if orig_dtype not in (torch.float16, torch.bfloat16):
        x2d = x2d.to(torch.float16)
        out_dtype = torch.float16
    else:
        out_dtype = orig_dtype
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    weight_fp4 = weight._data
    weight_scale = weight._scale
    input_scale = weight._input_global_scale
    alpha = weight._alpha
    layout = _nvfp4_layout(weight)
    device = x2d.device
    if weight_fp4.device != device:
        weight_fp4 = weight_fp4.to(device)
    if weight_scale.device != device:
        weight_scale = weight_scale.to(device)
    if not weight_fp4.is_contiguous():
        weight_fp4 = weight_fp4.contiguous()
    if not weight_scale.is_contiguous():
        weight_scale = weight_scale.contiguous()
    if input_scale.device != device:
        input_scale = input_scale.to(device)
    if alpha.device != device:
        alpha = alpha.to(device)
    if input_scale.dtype != torch.float32:
        input_scale = input_scale.to(torch.float32)
    if alpha.dtype != torch.float32:
        alpha = alpha.to(torch.float32)
    if _lx_v2:
        return _nvfp4_linear_cuda_lightx2v_v2(input, x2d, out_dtype, orig_dtype, weight_fp4, weight_scale, input_scale, alpha, layout, weight.size(0), bias)
    if bias is not None and torch.is_tensor(bias):
        if bias.dtype != torch.bfloat16:
            bias = bias.to(torch.bfloat16)
        if not bias.is_contiguous():
            bias = bias.contiguous()
    if layout == _NVFP4_LAYOUT_TENSORCORE:
        quant_scale = torch.reciprocal(torch.clamp(input_scale, min=1e-8))
        alpha = alpha * input_scale
    else:
        quant_scale = input_scale

    def quantize(x):
        qx, qx_scale = _lx_gemm.scaled_nvfp4_quant(x, quant_scale)
        if layout == _NVFP4_LAYOUT_TENSORCORE:  # nibbles of the uint8 activations swapped in place: one temporary
            low = qx & 0x0F
            qx.bitwise_right_shift_(4).bitwise_or_(low.bitwise_left_shift_(4))
            del low
        return qx.contiguous(), qx_scale.contiguous()

    # the op behind lightx2v's cutlass_scaled_nvfp4_mm, which allocates its own BF16 output
    out = _nvfp4_rows(x2d, (x2d.shape[0], weight.size(0)), torch.bfloat16, quantize,
                      lambda q, out: torch.ops.lightx2v_kernel.cutlass_scaled_nvfp4_mm_sm120.default(out, q[0], weight_fp4, q[1], weight_scale, alpha, bias))
    if out.dtype != orig_dtype:
        out = out.to(orig_dtype)
    return out.reshape(*input.shape[:-1], weight.size(0))


def _nvfp4_lx_quantize_v2(x, input_scale, layout, alpha=None):
    """FP4 activations and their tiled block scales in the weights' nibble order (0.0.3 quantizer: it writes the scale padding itself).
    Tensorcore weights store the per-tensor decode scale, inverted in the kernel as torch.reciprocal(torch.clamp(s, min=1e-8)) is.
    alpha (tensorcore, WGPKernels): the GEMM's alpha * input_scale made by the same launch, returned third (None otherwise)."""
    rows, k = x.shape
    q = torch.empty((rows, k // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty((-(-rows // 128) * 128, -(-(k // 16) // 4) * 4), dtype=torch.float8_e4m3fn, device=x.device)
    tensorcore = layout == _NVFP4_LAYOUT_TENSORCORE
    folded = torch.empty(1, dtype=torch.float32, device=x.device) if alpha is not None and tensorcore and _wgn is not None else None
    _lx_quantize_v2_into(q, x, scales, input_scale, tensorcore, tensorcore, alpha, folded)
    return q, scales, folded


def _nvfp4_linear_cuda_lightx2v_v2(input, x2d, out_dtype, orig_dtype, weight_fp4, weight_scale, input_scale, alpha, layout, n, bias):
    fold = layout == _NVFP4_LAYOUT_TENSORCORE and _wgn is not None  # alpha * input_scale formed by the quantizer: no launch of its own
    if layout == _NVFP4_LAYOUT_TENSORCORE and not fold:
        alpha = alpha * input_scale
    if bias is not None and bias.dtype != out_dtype:
        bias = bias.to(out_dtype)
    out = _nvfp4_rows(x2d, (x2d.shape[0], n), out_dtype, lambda x: _nvfp4_lx_quantize_v2(x, input_scale, layout, alpha if fold else None),
                      lambda q, out: _lx_mm_v2(out, q[0], weight_fp4, q[1], weight_scale, alpha if q[2] is None else q[2], bias))
    if out.dtype != orig_dtype:
        out = out.to(orig_dtype)
    return out.reshape(*input.shape[:-1], n)


def _nvfp4_linear_cuda(input, weight, bias=None):
    if _nvfp4_select_backend(input, weight) == _NVFP4_BACKEND_LIGHTX2V:
        return _nvfp4_linear_cuda_lightx2v(input, weight, bias=bias)
    return _nvfp4_linear_cuda_comfy(input, weight, bias=bias)


def _triton_w4a16():
    """The weight-only Triton kernels (GPUs without FP4 tensor cores), None when Triton is unavailable or the backend disables them."""
    global _TRITON_W4A16
    if _TRITON_W4A16 is None:
        _TRITON_W4A16 = False
        if _NVFP4_BACKEND not in ("pytorch", "fallback"):
            try:
                from shared.kernels import nvfp4_w4a16_triton
                _TRITON_W4A16 = nvfp4_w4a16_triton
            except ImportError:
                pass
    return _TRITON_W4A16 or None


def _nvfp4_note_triton():
    global _NVFP4_TRITON_LOGGED
    if not _NVFP4_TRITON_LOGGED:
        _NVFP4_TRITON_LOGGED = True
        print("NVFP4: Triton W4A16 kernels (weight-only, no FP4 tensor cores on this GPU)")


# GPUs without FP4 tensor cores: the weight-only Triton kernels take every call (nvfp4_w4a16_triton: few rows by _w4a16_kernel, more by
# _w4a16_split_kernel, within 1.09-1.22x the time of cuBLAS on unpacked weights on an RTX 5090, and more precise); dequantization + matmul
# (where Triton is missing) makes a 16-bit copy of each layer at each call, up to 180 MB, which a nearly full GPU pays for dearly.


def _nvfp4_swiglu_linear(h, weight, bias, out):
    """The linear of silu(gate) * value for rows [gate | value] of h (BF16, contiguous), as the separate passes give it (WanGP's Triton SwiGLU, then the
    lightx2v v2 path of this linear: its row slices, quantizer and GEMM), the activation made and quantized in one pass (WGPKernels). out: the output
    rows when given (the GEMM writes them)."""
    h2, k, n = h.reshape(-1, h.shape[-1]), weight.shape[1], weight.size(0)
    device, tensorcore = h.device, weight._layout == _NVFP4_LAYOUT_TENSORCORE
    weight_fp4, weight_scale = weight._data.to(device).contiguous(), weight._scale.to(device).contiguous()
    input_scale, alpha = weight._input_global_scale.to(device, torch.float32), weight._alpha.to(device, torch.float32)
    bias = None if bias is None else bias.to(torch.bfloat16)
    y = _nvfp4_rows(h2[:, :k], (h2.shape[0], n), torch.bfloat16, lambda rows: _wgn.swiglu_quantize(rows, input_scale, tensorcore, tensorcore, alpha if tensorcore else None),
                    lambda q, rows: _lx_mm_v2(rows, q[0], weight_fp4, q[1], weight_scale, alpha if q[2] is None else q[2], bias), source=h2,
                    out=None if out is None else out.view(-1, n))
    return y.view(*h.shape[:-1], n)


def fused_input(module, x, act):
    """quant_router.fused_input: an NVFP4 linear takes act 'swiglu' (x holding rows [gate | value], BF16) where its WGPKernels path runs, the activation made
    and quantized in one pass with the bits of the separate passes (no LoRA on the module, no pre-quantization scale)."""
    weight = getattr(module, "weight", None)
    if (act != "swiglu" or _wgn is None or not isinstance(weight, NVFP4WeightTensor) or weight._pre_quant_scale is not None
            or getattr(module, "_nvfp4_two_term", False)):  # fused producer only supplies the first term
        return False
    from mmgp.offload import lora_active
    from shared.kernels.dispatch import cuda_inference
    if (not cuda_inference(x) or x.dim() < 2 or not x.is_contiguous() or x.shape[-1] != 2 * weight.shape[1] or lora_active(module)):  # autograd off: no_grad or inference mode
        return False
    gate = x[..., :weight.shape[1]]
    return _nvfp4_can_use_kernel(gate, weight) and _nvfp4_select_backend(gate, weight) == _NVFP4_BACKEND_LIGHTX2V


def fused_linear(module, x, input_act=None, act_weight=None, act_eps=0.0, residual=None, residual_scale=None, out=None):
    """quant_router.fused_linear for an input fused_input accepted: module(act(x)) through the module's call (its hooks run), into out without residual,
    else added to residual (times residual_scale) as residual.add_ / addcmul_ of the output, returned."""
    weight = module.weight
    weight._wangp_nvfp4_swiglu = (out if residual is None else None,)
    try:
        y = module(x)
    finally:
        del weight._wangp_nvfp4_swiglu
    if residual is None:
        return y
    return residual.add_(y) if residual_scale is None else residual.addcmul_(y, residual_scale)


@torch.compiler.disable()
def _nvfp4_linear(input, weight, bias=None, op=None):
    fusion = weight.__dict__.get("_wangp_nvfp4_swiglu")  # fused_linear's call: input holds the SwiGLU's rows [gate | value]
    if fusion is not None:
        return _nvfp4_swiglu_linear(input, weight, bias, fusion[0])
    if _nvfp4_can_use_kernel(input, weight):
        if _is_fake_tensor(input):
            return input.new_empty((*input.shape[:-1], weight.size(0)))
        return _nvfp4_linear_cuda(input, weight, bias=bias)
    if _is_fake_tensor(input):
        return input.new_empty((*input.shape[:-1], weight.size(0)))
    triton_w4a16 = _triton_w4a16() if torch.is_tensor(input) and weight._pre_quant_scale is None else None
    if triton_w4a16 is not None and triton_w4a16.supported(weight, input) and weight._data.device == input.device:
        _nvfp4_note_triton()
        return triton_w4a16.linear(input, weight, bias)
    _nvfp4_note_fallback()

    if torch.is_tensor(input):
        qweight = weight.dequantize(dtype=input.dtype, device=input.device)
        bias_arg = bias
        if bias_arg is not None and torch.is_tensor(bias_arg):
            if bias_arg.device != input.device or bias_arg.dtype != input.dtype:
                bias_arg = bias_arg.to(device=input.device, dtype=input.dtype)
        return torch.nn.functional.linear(input, qweight, bias=bias_arg)

    return torch.nn.functional.linear(input, weight.dequantize(), bias=bias)


def _is_float8_dtype(dtype):
    return "float8" in str(dtype).lower() or "f8" in str(dtype).lower()

_FP4_LUT_BASE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_FP4_LUT_CACHE = {}
_FP4_BYTE_LUT_CACHE = {}


_DEQUANT_SLICE_BYTES = 32 << 20  # temporaries of the portable dequantization for one slice of rows


def _get_fp4_lut(device, dtype):
    key = (device, dtype)
    lut = _FP4_LUT_CACHE.get(key)
    if lut is None:
        lut = _FP4_LUT_BASE.to(device=device, dtype=dtype)
        _FP4_LUT_CACHE[key] = lut
    return lut


def _get_fp4_byte_lut(device, dtype):
    key = (device, dtype)
    byte_lut = _FP4_BYTE_LUT_CACHE.get(key)
    if byte_lut is None:
        lut16 = _get_fp4_lut(device, dtype)
        b = torch.arange(256, device=device, dtype=torch.int32)
        byte_lut = torch.empty((256, 2), device=device, dtype=dtype)
        byte_lut[:, 0] = lut16[b & 0x0F]
        byte_lut[:, 1] = lut16[b >> 4]
        _FP4_BYTE_LUT_CACHE[key] = byte_lut
    return byte_lut


def _deswizzle_nvfp4_scale(scale, in_features, block_size=16, dtype=None):
    k_groups = in_features // block_size
    if scale.shape[1] < k_groups:
        raise RuntimeError(
            f"NVFP4 scale shape mismatch: expected at least {k_groups} groups, got {scale.shape[1]}"
        )
    if scale.shape[1] > k_groups:
        scale = scale[:, :k_groups]

    m, _ = scale.shape
    m_tiles = (m + 128 - 1) // 128
    f = block_size * 4
    k_tiles = (in_features + f - 1) // f
    tmp = scale if dtype is None else scale.to(dtype)
    tmp = tmp.reshape(1, m_tiles, k_tiles, 32, 4, 4)
    tmp = tmp.permute(0, 1, 4, 3, 2, 5)
    out = tmp.reshape(m_tiles * 128, k_tiles * 4)
    return out[:m, :k_groups]


def _dequantize_nvfp4_weight(
    weight_u8,
    weight_scale,
    input_global_scale,
    alpha,
    dtype,
    device,
    block_size=16,
    layout=_NVFP4_LAYOUT_LEGACY,
):
    if weight_u8.device != device:
        weight_u8 = weight_u8.to(device)
    scale = weight_scale if weight_scale.device == device else weight_scale.to(device)
    if alpha.device != device:
        alpha = alpha.to(device)
    if input_global_scale.device != device:
        input_global_scale = input_global_scale.to(device)
    # Kitchen's dequantize_nvfp4 contract: contiguous input, rows and unpacked columns in multiples of 16, FP32/FP16/BF16 output
    if (layout == _NVFP4_LAYOUT_TENSORCORE and device.type == "cuda" and _ck_cuda_available and weight_u8.shape[0] % 16 == 0
            and weight_u8.shape[1] % 8 == 0 and weight_u8.is_contiguous() and dtype in (torch.float32, torch.float16, torch.bfloat16)):
        return _ck_cuda.dequantize_nvfp4(weight_u8, alpha.to(torch.float32), scale, output_type=dtype)

    m, k_bytes = weight_u8.shape
    if scale.shape[0] < m:
        raise RuntimeError(f"NVFP4 scale row mismatch: expected at least {m} rows, got {scale.shape[0]}")
    # FP4 value * block scale is exact in FP32 (FP64 for an FP64 output); the per-tensor factor rounds it once more, then the output dtype
    compute = torch.promote_types(dtype, torch.float32)
    byte_lut = _get_fp4_byte_lut(device, compute)
    if layout == _NVFP4_LAYOUT_TENSORCORE:
        byte_lut = byte_lut.flip(1)  # tensorcore packing stores the first value of a byte in its high nibble
        factor = alpha.to(compute)
    else:
        factor = alpha.to(compute) * input_global_scale.to(compute)
    block_scale = _deswizzle_nvfp4_scale(scale, k_bytes * 2, block_size=block_size)[:m]
    out = torch.empty((m, k_bytes * 2), dtype=dtype, device=device)
    step = max(1, _DEQUANT_SLICE_BYTES // (k_bytes * (4 + 2 * compute.itemsize)))  # int32 indices and two compute values per packed byte
    for start in range(0, m, step):
        rows = min(step, m - start)
        values = torch.nn.functional.embedding(weight_u8[start:start + rows].to(torch.int32), byte_lut).view(rows, -1, block_size)
        values.mul_(block_scale[start:start + rows].to(compute).unsqueeze(-1))
        torch.mul(values.view(rows, -1), factor, out=out[start:start + rows])
        del values
    return out


def _collect_nvfp4_specs(state_dict):
    specs = []
    for key, tensor in state_dict.items():
        if not key.endswith(".weight"):
            continue
        if tensor.dtype != torch.uint8:
            continue
        base = key[:-7]
        scale_key = base + ".weight_scale"
        if scale_key not in state_dict:
            continue
        if not _is_float8_dtype(state_dict[scale_key].dtype):
            continue

        weight_scale_2_key = base + ".weight_scale_2"
        input_scale_key = base + ".input_scale"
        if weight_scale_2_key in state_dict:
            specs.append(
                {
                    "name": base,
                    "weight": tensor,
                    "weight_scale": state_dict[scale_key],
                    "weight_scale_2": state_dict[weight_scale_2_key],
                    "pre_quant_scale": state_dict.get(base + ".pre_quant_scale", None),
                    "input_scale": state_dict.get(input_scale_key, None),
                    "bias": state_dict.get(base + ".bias", None),
                    "layout": _NVFP4_LAYOUT_TENSORCORE,
                }
            )
            continue

        input_global_key = base + ".input_global_scale"
        alpha_key = base + ".alpha"
        input_absmax_key = base + ".input_absmax"
        weight_global_scale_key = base + ".weight_global_scale"
        if input_global_key not in state_dict or alpha_key not in state_dict:
            if input_absmax_key not in state_dict or weight_global_scale_key not in state_dict:
                continue
            input_absmax = state_dict[input_absmax_key]
            weight_global_scale = state_dict[weight_global_scale_key]
            input_global_scale = (2688.0 / input_absmax).to(torch.float32)
            alpha = 1.0 / (input_global_scale * weight_global_scale.to(torch.float32))
        else:
            input_global_scale = state_dict[input_global_key]
            alpha = state_dict[alpha_key]
        specs.append(
            {
                "name": base,
                "weight": tensor,
                "weight_scale": state_dict[scale_key],
                "pre_quant_scale": state_dict.get(base + ".pre_quant_scale", None),
                "input_global_scale": input_global_scale,
                "alpha": alpha,
                "bias": state_dict.get(base + ".bias", None),
                "layout": _NVFP4_LAYOUT_LEGACY,
            }
        )
    return specs


def detect_nvfp4_state_dict(state_dict):
    return len(_collect_nvfp4_specs(state_dict)) > 0


def describe_nvfp4_state_dict(state_dict, max_names=8):
    specs = _collect_nvfp4_specs(state_dict)
    names = [spec["name"] for spec in specs]
    return {"count": len(names), "names": names[:max_names]}


def convert_nvfp4_to_quanto(state_dict, default_dtype=None, verboseLevel=1):
    specs = _collect_nvfp4_specs(state_dict)
    if not specs:
        return {"state_dict": state_dict, "quant_map": {}}
    _nvfp4_note_load_backend()
    quant_map = {}
    for spec in specs:
        # A calibrated table has the checkpoint's tensor-core layout. Use
        # it before splitting fused projections, without touching mapped data.
        key = spec["name"] + ".weight_nvfp4_scale"
        if key in state_dict:
            scale = state_dict[key]
            weight = spec["weight"]
            if (spec.get("layout") != _NVFP4_LAYOUT_TENSORCORE or weight.ndim != 2
                    or scale.dtype != torch.float8_e4m3fn or scale.shape != spec["weight_scale"].shape
                    or scale.shape != (weight.shape[0], weight.shape[1] // 8) or not scale.is_contiguous()):
                raise ValueError(f"Invalid calibrated NVFP4 scales for {spec['name']}")
            state_dict[spec["name"] + ".weight_scale"] = state_dict.pop(key)
        state_dict.pop(spec["name"] + ".comfy_quant", None)
        qcfg = {"weights": "nvfp4", "activations": "none"}
        quant_map[spec["name"]] = qcfg
        quant_map[spec["name"] + ".weight"] = qcfg
    return {"state_dict": state_dict, "quant_map": quant_map}


def cpu_compute_supported(tensor):
    """Whether linears with this weight compute on the CPU in its storage when MMGP leaves their block there (cpuCompute)."""
    from shared.kernels import cpu_linear
    return isinstance(tensor, NVFP4WeightTensor) and cpu_linear.supported(tensor)


def detect_quantization_label_from_filename(filename, verboseLevel=0):
    if filename and "nvfp4" in str(filename).lower():
        from shared.utils.checkpoint_quantization import shard_format
        if shard_format(filename) == "nvfp4":
            return "NVFP4"
    return ""


def detect(state_dict, verboseLevel=1):
    matched = detect_nvfp4_state_dict(state_dict)
    details = describe_nvfp4_state_dict(state_dict) if matched else {}
    return {"matched": matched, "kind": "nvfp4" if matched else "none", "details": details}


def convert_to_quanto(state_dict, default_dtype, verboseLevel=1, detection=None):
    if detection is not None and not detection.get("matched", False):
        return {"state_dict": state_dict, "quant_map": {}}
    _nvfp4_note_reset()    
    return convert_nvfp4_to_quanto(state_dict, default_dtype=default_dtype, verboseLevel=verboseLevel)


def rms_modulate_kinds(rows):
    """quant_router.rms_modulate_kinds: {'nvfp4'} where WGPKernels make NVFP4 inputs from these rows' norm and modulation in one pass."""
    return {"nvfp4"} if _wgn is not None and _wgn.rms_modulate_supported(rows) else set()


def rms_modulate_prepare(form, rows, eps, scale, shift, span, first, want_rows):
    """quant_router.rms_modulate_prepare of an 'nvfp4' form (the row projection's fused_form): (the 16-bit rows or None, prepare()'s tuple), else None."""
    if form[0] != "nvfp4":
        return None
    q, scales, y = _wgn.rms_modulate_quantize(rows, eps, scale, shift, span, form[1].float(), form[2], form[2], first, want_rows)
    return y, (q, scales, rows.shape[0], rows.dtype, 0)


def rms_modulate_prepare_many(forms, rows, eps, scale, shift, span, first, want_rows):
    """quant_router.rms_modulate_prepare_many: the 'nvfp4' forms of one layout (input scales of linears reading the same rows) by groups of up to 4 per pass over
    the rows, bit for bit rms_modulate_prepare's: {form: (the 16-bit rows or None, prepare()'s tuple)}."""
    made = {}
    for tensorcore in (False, True):
        group = [form for form in forms if form[0] == "nvfp4" and form[2] == tensorcore]
        for start in range(0, len(group) if len(group) > 1 else 0, 4):
            part = group[start:start + 4]
            pairs, y = _wgn.rms_modulate_quantize_many(rows, eps, scale, shift, span, [form[1].float() for form in part], tensorcore, tensorcore, first, want_rows)
            made.update({form: (y, (q, scales, rows.shape[0], rows.dtype, 0)) for form, (q, scales) in zip(part, pairs)})
    return made


class _NVFP4RowProjection:
    @staticmethod
    def supports(module, x):
        weight = getattr(module, "weight", None)
        return isinstance(weight, NVFP4WeightTensor) and not _is_fake_tensor(x) and x.dtype in (torch.float16, torch.bfloat16)

    @staticmethod
    def key(module):
        weight = module.weight
        backend = _nvfp4_select_backend(weight, weight) if _nvfp4_can_use_kernel(weight, weight) else None
        scale = weight._input_global_scale if backend != _NVFP4_BACKEND_COMFY or weight._layout == _NVFP4_LAYOUT_TENSORCORE else None
        # A tensorcore checkpoint without activation calibration has the same
        # unit input scale for all projections. MMGP gives each scalar its own
        # storage. Use the load-time default to share one prepared activation
        # without reading or comparing CUDA scalars during graph capture.
        if weight._layout == _NVFP4_LAYOUT_TENSORCORE and getattr(module, "_nvfp4_unit_input", False):
            scale = "unit"
        # A mixed group must never share the single-term activation with an opted-in projection.
        kind = "nvfp4_rows_pair" if getattr(module, "_nvfp4_two_term", False) else "nvfp4_rows"
        return kind, backend, weight._layout, weight.dtype, scale, weight._pre_quant_scale

    @staticmethod
    def prepare(module, x):
        weight = module.weight
        if weight._pre_quant_scale is not None:
            x = x * weight._pre_quant_scale.to(x.dtype)
        kind, backend = _NVFP4RowProjection.key(module)[:2]
        if backend is None:
            return x
        x = x.contiguous()
        if kind == "nvfp4_rows_pair" and backend == _NVFP4_BACKEND_LIGHTX2V and x.dtype == torch.bfloat16 and x.shape[0]:
            return _two_term.quantize(x), None, x.shape[0], x.dtype, 0
        if backend == _NVFP4_BACKEND_COMFY:
            tensorcore = weight._layout == _NVFP4_LAYOUT_TENSORCORE
            scale = weight._input_global_scale.float() if tensorcore else _nvfp4_get_act_scale(x.device)
            q, scales = _ck_cuda.quantize_nvfp4(x, scale, 0.0, x.shape[0] % 16 != 0, *(() if tensorcore or not _ck_hi_first else (False,)))
        elif _lx_v2:
            q, scales, _ = _nvfp4_lx_quantize_v2(x, weight._input_global_scale.float(), weight._layout)
        else:
            scale = weight._input_global_scale.float()
            if weight._layout == _NVFP4_LAYOUT_TENSORCORE:
                scale = torch.reciprocal(torch.clamp(scale, min=1e-8))
            q, scales = _lx_gemm.scaled_nvfp4_quant(x, scale)
            if weight._layout == _NVFP4_LAYOUT_TENSORCORE:
                q = _nvfp4_swap_nibbles(q)
        return q, scales, x.shape[0], x.dtype, 0

    @staticmethod
    def fused_form(module, rows):
        """('nvfp4', input scale, tensorcore): the form in which an mmgp RowSource that makes this module's prepared input itself (fused_kinds, e.g.
        shared.kernels.ops.rms_norm_modulate_source: WGPKernels' fused producers) gives its rows, prepare()'s codes and scales; None off that path."""
        weight = module.weight
        k = weight.shape[1]
        if (_wgn is None or weight._pre_quant_scale is not None or getattr(module, "_nvfp4_two_term", False)
                or _NVFP4RowProjection.key(module)[1] != _NVFP4_BACKEND_LIGHTX2V
                or rows > max(_ROW_SLICE_MIN, _ROW_SLICE_BYTES // (k // 2 + k // 16) // 128 * 128)):  # one GEMM, as the module's call (_nvfp4_rows)
            return None
        return "nvfp4", weight._input_global_scale, weight._layout == _NVFP4_LAYOUT_TENSORCORE

    @staticmethod
    def block_prepared(module, q, scales, dtype):
        """The prepared input a fused form's source made (its fill_prepared gives prepare()'s tuple)."""
        return q

    @staticmethod
    def slice_input(prepared, start, stop):
        """Rows of the input (offload.linear_input_rows): the quantized rows from the 128-row block holding `start` (the swizzled block
        scales store 128 rows together, the GEMM takes rows by 16), and the offset of `start` in it: rows() trims its output to them."""
        if torch.is_tensor(prepared):
            return prepared[start:stop]
        q, scales, rows, dtype, offset = prepared
        start, stop = start + offset, stop + offset
        first = start // 128 * 128
        values, factors = slice(first, -(-stop // 16) * 16), slice(first, -(-stop // 128) * 128)
        if scales is None:
            a, sa, b, sb = q
            return (a[values], sa[factors], b[values], sb[factors]), None, stop - start, dtype, start - first
        return q[values], scales[factors], stop - start, dtype, start - first

    rows_into = True  # rows() writes into a given output (offload.linear_rows(..., out=)) where it computes the module's whole output

    @staticmethod
    def head_loop_unit(module):
        weight, bias = module.weight, module.bias
        # A complete 128-channel slab contains all its swizzled scale tiles.
        if (weight.shape[0] % 128 or not weight._data.is_contiguous() or not weight._scale.is_contiguous()
                or weight._scale.shape[0] != weight.shape[0] or weight._data.device != weight._scale.device
                or bias is not None and (not bias.is_contiguous() or bias.device != weight.device)
                or _NVFP4RowProjection.key(module)[1] is None):
            return 0
        return 128

    @staticmethod
    def loop_projection(module):
        from shared.kernels.row_loop_triton import copy_rows_at
        unit = _NVFP4RowProjection.head_loop_unit(module)
        if not unit:
            return None
        key = _NVFP4RowProjection.key(module)
        weight, bias = module.weight, module.bias

        def stage(counter, width):
            data = copy_rows_at(weight._data, counter, 0, width, width)
            scales = copy_rows_at(weight._scale.view(weight.shape[0], -1), counter, 0, width, width)
            scales = scales.view(width, *weight._scale.shape[1:])
            biases = None if bias is None else copy_rows_at(bias.view(-1, 1), counter, 0, width, width).view(-1)

            def project(prepared, start, stop, out=None):
                b = None if biases is None else biases[start:stop]
                result = _NVFP4RowProjection._native_rows(module, prepared.prepared[key], key[1], data[start:stop],
                                                          scales[start:stop], b, out)
                # The last input range may be padded to a multiple of 16 rows.
                if out is not None and result.data_ptr() != out.data_ptr():
                    return out.copy_(result)
                return result

            project.rows_into = key[1] == _NVFP4_BACKEND_LIGHTX2V and _lx_v2
            return project

        stage.unit = unit
        return stage

    @staticmethod
    def rows(module, prepared, start, stop, out=None):
        weight = module.weight
        # Swizzled block scales store contiguous groups of 128 output rows.
        first, last = start // 128 * 128, min((stop + 127) // 128 * 128, weight.shape[0])
        data = weight._data[first:last]
        scales = weight._scale[first:(last + 127) // 128 * 128]
        bias = None if module.bias is None else module.bias[first:last]
        backend = _NVFP4RowProjection.key(module)[1]
        if backend is None:
            triton_w4a16 = _triton_w4a16() if weight._pre_quant_scale is None else None
            if triton_w4a16 is not None and triton_w4a16.supported(weight, prepared) and (last - first) % 128 == 0:
                _nvfp4_note_triton()
                out = triton_w4a16.linear(prepared, triton_w4a16.RowSlice(weight, first, last), bias)
            else:
                dense = _dequantize_nvfp4_weight(data, scales, weight._input_global_scale, weight._alpha, prepared.dtype, prepared.device, layout=weight._layout)
                out = torch.nn.functional.linear(prepared, dense, bias)
        else:
            target = out if first == start and last == stop else None
            out = _NVFP4RowProjection._native_rows(module, prepared, backend, data, scales, bias, target)
        return out[:, start - first:stop - first]

    @staticmethod
    def _native_rows(module, prepared, backend, data, scales, bias, out):
        weight = module.weight
        q, qs, rows, dtype, offset = prepared
        input_scale, alpha = weight._input_global_scale, weight._alpha
        if qs is None:
            if out is None or offset or rows != q[0].shape[0] or out.dtype != dtype or not out.is_contiguous():
                out = torch.empty((q[0].shape[0], data.shape[0]), dtype=dtype, device=q[0].device)
            _two_term.linear(out, q, data.contiguous(), scales.contiguous(), alpha.float(),
                             None if bias is None else bias.to(dtype).contiguous())
            return out[offset:offset + rows]
        if backend == _NVFP4_BACKEND_COMFY:
            if weight._layout == _NVFP4_LAYOUT_TENSORCORE:
                out = _ck_cuda.scaled_mm_nvfp4(q, data, input_scale.float(), alpha.float(), qs, scales,
                                              bias=None if bias is None else bias.to(dtype), out_dtype=dtype)
            else:
                out = _ck_cuda.scaled_mm_nvfp4(q, data if _ck_hi_first else _nvfp4_swap_nibbles(data), _nvfp4_get_act_scale(q.device), input_scale,
                                              qs, scales, bias=None if bias is None else bias.to(dtype), out_dtype=dtype,
                                              alpha=(alpha * input_scale).float())
        elif _lx_v2:
            alpha = alpha.float()
            if weight._layout == _NVFP4_LAYOUT_TENSORCORE and not getattr(module, "_nvfp4_unit_input", False):
                alpha = alpha * input_scale.float()
            into = out is not None and offset == 0 and rows == q.shape[0] and out.dtype == dtype
            out = out if into else torch.empty((q.shape[0], data.shape[0]), dtype=dtype, device=q.device)
            _lx_mm_v2(out, q.contiguous(), data.contiguous(), qs.contiguous(), scales.contiguous(), alpha, None if bias is None else bias.to(dtype).contiguous())
        else:
            alpha = alpha.float()
            if weight._layout == _NVFP4_LAYOUT_TENSORCORE:
                alpha = alpha * input_scale.float()
            out = _lx_gemm.cutlass_scaled_nvfp4_mm(q.contiguous(), data.contiguous(), qs.contiguous(), scales.contiguous(),
                                                   alpha=alpha, bias=None if bias is None else bias.to(torch.bfloat16).contiguous())
        return out[offset:offset + rows].to(dtype)


from mmgp import offload

_NVFP4_ROW_PROJECTION = _NVFP4RowProjection()
offload.register_row_projection(_NVFP4_ROW_PROJECTION)


def _native_preparation(module, dtype):
    weight = getattr(module, "weight", None)
    if (not _lx_v2 or not isinstance(weight, NVFP4WeightTensor) or weight._pre_quant_scale is not None
            or not weight._data.is_cuda or dtype not in (torch.float16, torch.bfloat16)):
        return 0
    kind, backend = _NVFP4_ROW_PROJECTION.key(module)[:2]
    if backend != _NVFP4_BACKEND_LIGHTX2V:
        return 0
    pair = kind == "nvfp4_rows_pair" and dtype == torch.bfloat16
    return (2 if pair else 1) if module.in_features % (256 if pair else 64) == 0 else 0


def _packed_terms(prepared):
    q, s = prepared[:2]
    return q if s is None else (q, s)


def _prepared_terms(terms, rows, dtype):
    if len(terms) == 4:
        return tuple(terms), None, rows, dtype, 0
    return terms[0], terms[1], rows, dtype, 0


class _NativePackedRows(_NVFP4RowProjection):
    """Keep complete swizzled 128-row scale slabs. Only the final slab needs padding."""
    @staticmethod
    def supports(module, x):
        return _NVFP4_ROW_PROJECTION.supports(module, x) and bool(_native_preparation(module, x.dtype))

    @staticmethod
    def prepare_into(module, prepared, x, start, rows, into=None):
        parts = _packed_terms(_NVFP4_ROW_PROJECTION.prepare(module, x))
        if prepared is None:
            tensors = [t.new_empty((rows if i % 2 == 0 else -(-rows // 128)*128, t.shape[1]))
                       if i or into is None else into for i, t in enumerate(parts)]
            prepared = _prepared_terms(tensors, rows, x.dtype)
        for dest, part in zip(_packed_terms(prepared), parts):
            dest[start:start+len(part)].copy_(part)
        return prepared

    @staticmethod
    def prepare_into_at(module, prepared, x, counter, first, step):
        parts = _packed_terms(_NVFP4_ROW_PROJECTION.prepare(module, x))
        for dest, part in zip(_packed_terms(prepared), parts):
            offload.store_rows_at(dest.view(torch.uint8), part.view(torch.uint8), counter, first, step)

    @staticmethod
    def prepare_in_place(module, x):
        if not x.is_contiguous() or not len(x):
            return None
        rows, k = x.shape
        memory = x.view(torch.uint8).flatten()
        # A second term has its own allocation. Writing it beside the first
        # before consuming all the activations could overwrite unread rows.
        into = memory[:rows*k//2].view(rows, k//2)
        step = max(128, (16 << 20) // k // 128 * 128)
        prepared = None
        for start in range(0, rows, step):
            prepared = _NativePackedRows.prepare_into(module, prepared, x[start:start+step], start, rows, into)
        return prepared, memory[rows*k//2:]


offload.register_row_projection(_NativePackedRows())


def column_input(module, rows, dtype, device, segments=None, residual=None, lora_rows=None):
    terms = _native_preparation(module, dtype)
    if not terms or not rows or device.type != "cuda" or torch.compiler.is_compiling():
        return None
    from shared.kernels import int8_backend
    from .columns import PackedColumns
    if not int8_backend.COLUMN_INPUT:
        return None
    loras = int8_backend.column_loras(module, lora_rows)
    if loras is False:
        return None
    k = module.in_features
    # Each 128 x 64 activation tile has one 512-byte scale slab. Store the
    # slabs in their native swizzle, side by side for successive head groups.
    blocks = -(-rows // 128)
    layout = [(rows, k//2, torch.uint8), (blocks, k//64*512, torch.uint8)] * terms

    def pack(x):
        values = _packed_terms(_NVFP4_ROW_PROJECTION.prepare(module, x))
        return tuple(t.view(torch.uint8).view(blocks, -1) if i % 2 else t for i, t in enumerate(values))

    def project(buffers, first, last, out):
        values = [t.view(torch.float8_e4m3fn).view(blocks*128, -1) if i % 2 else t for i, t in enumerate(buffers)]
        prepared = _prepared_terms(values, rows, dtype)
        part = _NVFP4_ROW_PROJECTION.slice_input(prepared, first, last)
        return _NVFP4_ROW_PROJECTION.rows(module, part, 0, module.out_features, out)

    return PackedColumns(module, rows, dtype, loras, 256 if terms == 2 else 64, layout, pack, project)


class Int8TensorwiseEmbedding(torch.nn.Embedding):
    def __init__(self, module, output_dtype):
        super().__init__(module.num_embeddings, module.embedding_dim, module.padding_idx, module.max_norm, module.norm_type,
                         module.scale_grad_by_freq, module.sparse, device=module.weight.device, dtype=module.weight.dtype)
        self.register_buffer("weight_scale", torch.empty((module.num_embeddings, 1), device=module.weight.device, dtype=torch.float32))
        self.output_dtype = output_dtype
        self._lock_dtype = torch.int8
        self.requires_grad_(False)

    def forward(self, input):
        weight = torch.nn.functional.embedding(input, self.weight, self.padding_idx, self.max_norm, self.norm_type,
                                                self.scale_grad_by_freq, self.sparse).to(self.output_dtype)
        scale = torch.nn.functional.embedding(input, self.weight_scale).to(self.output_dtype)
        return weight.mul_(scale)


def _is_int8_tensorwise(config):
    if not torch.is_tensor(config) or config.dtype != torch.uint8 or config.numel() > 256:
        return False
    try:
        return ast.literal_eval(bytes(config.tolist()).decode()).get("format") == "int8_tensorwise"
    except (SyntaxError, ValueError, UnicodeDecodeError):
        return False


def apply_pre_quantization(model, state_dict, quantization_map, default_dtype=None, verboseLevel=1):
    for key in [key for key in state_dict if key.endswith(".comfy_quant") and _is_int8_tensorwise(state_dict[key])]:
        name = key.removesuffix(".comfy_quant")
        module = model.get_submodule(name)
        if not isinstance(module, torch.nn.Embedding):
            raise ValueError(f"Unsupported tensorwise INT8 module: {name}")
        scale = state_dict.get(name + ".weight_scale")
        if scale is None or tuple(scale.shape) != (module.num_embeddings, 1):
            raise ValueError(f"Invalid tensorwise INT8 embedding scale: {name}")
        parent_name, child_name = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), child_name, Int8TensorwiseEmbedding(module, default_dtype))
        state_dict.pop(key)
    return quantization_map, []


def _nvfp4_qfallback(callable, *args, **kwargs):
    args, kwargs = pytree.tree_map_only(NVFP4WeightTensor, lambda x: x.dequantize(), (args, kwargs or {}))
    return callable(*args, **kwargs)


class NVFP4WeightTensor(QTensor):
    def prepared_input_bytes(self, module, rows, dtype):
        """MMGP preparation key and bytes for native row GEMMs writing into the caller's destination.
        No scalar reads. Each term has its own codes and its own 128-row tiled block scales."""
        key = _NVFP4RowProjection.key(module)
        if (key[1] != _NVFP4_BACKEND_LIGHTX2V or not _lx_v2 or self._pre_quant_scale is not None
                or dtype not in (torch.float16, torch.bfloat16) or getattr(module, "_mm_lora_data", None)):
            return None
        width = self.shape[1]
        terms = 2 if key[0] == "nvfp4_rows_pair" and dtype == torch.bfloat16 else 1
        scales = -(-rows // 128) * 128 * -(-(width // 16) // 4) * 4
        return key, terms * (rows * (width // 2) + scales)

    @property
    def prefix_row_alignment(self):
        # Native GEMMs preserve a prefix ending on a complete tile of
        # activation scales. Other backends keep their original row count.
        return 128 if self.batch_mlp_segments and _lx_v2 else None

    @property
    def batch_mlp_segments(self):
        # Both projections use per-row activation blocks with the checkpoint's fixed scale.
        return _nvfp4_can_use_kernel(self, self) and _nvfp4_select_backend(self, self) == _NVFP4_BACKEND_LIGHTX2V

    @staticmethod
    def create(
        weight_u8,
        weight_scale,
        size,
        stride,
        dtype,
        input_global_scale=None,
        alpha=None,
        input_scale=None,
        weight_scale_2=None,
        pre_quant_scale=None,
        device=None,
        requires_grad=False,
        layout=_NVFP4_LAYOUT_LEGACY,
        allow_kernel=True,
    ):
        if input_global_scale is None and input_scale is not None:
            input_global_scale = input_scale
        if alpha is None and weight_scale_2 is not None:
            alpha = weight_scale_2
        if layout == _NVFP4_LAYOUT_LEGACY and (weight_scale_2 is not None or input_scale is not None):
            layout = _NVFP4_LAYOUT_TENSORCORE
        if input_global_scale is None or alpha is None:
            raise ValueError("NVFP4WeightTensor.create requires input_global_scale/alpha or input_scale/weight_scale_2")
        if torch.is_tensor(input_global_scale):
            try:
                if not torch.isfinite(input_global_scale).all():
                    allow_kernel = False
            except Exception:
                allow_kernel = False
        device = weight_u8.device if device is None else device
        if weight_u8.device != device:
            weight_u8 = weight_u8.to(device)
        if weight_scale.device != device:
            weight_scale = weight_scale.to(device)
        if input_global_scale.device != device:
            input_global_scale = input_global_scale.to(device)
        if alpha.device != device:
            alpha = alpha.to(device)
        if pre_quant_scale is not None and pre_quant_scale.device != device:
            pre_quant_scale = pre_quant_scale.to(device)
        return NVFP4WeightTensor(
            qtype=_NVFP4_QTYPE,
            axis=0,
            size=size,
            stride=stride,
            weight_u8=weight_u8,
            weight_scale=weight_scale,
            input_global_scale=input_global_scale,
            alpha=alpha,
            pre_quant_scale=pre_quant_scale,
            allow_kernel=allow_kernel,
            dtype=dtype,
            requires_grad=requires_grad,
            layout=layout,
        )

    @staticmethod
    def __new__(
        cls,
        qtype,
        axis,
        size,
        stride,
        weight_u8,
        weight_scale,
        input_global_scale,
        alpha,
        dtype,
        pre_quant_scale=None,
        allow_kernel=True,
        requires_grad=False,
        layout=_NVFP4_LAYOUT_LEGACY,
    ):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            size,
            strides=stride,
            dtype=dtype,
            device=weight_u8.device,
            requires_grad=requires_grad,
        )

    def __init__(
        self,
        qtype,
        axis,
        size,
        stride,
        weight_u8,
        weight_scale,
        input_global_scale,
        alpha,
        dtype,
        pre_quant_scale=None,
        requires_grad=False,
        layout=_NVFP4_LAYOUT_LEGACY,
        allow_kernel=True,
    ):
        super().__init__(qtype, axis)
        self._data = weight_u8
        self._scale = weight_scale
        self._input_global_scale = input_global_scale
        self._alpha = alpha
        self._pre_quant_scale = pre_quant_scale
        self._block_size = 16
        self._layout = layout
        self._allow_kernel = allow_kernel

    def __repr__(self):
        return f"NVFP4WeightTensor(shape={tuple(self.shape)}, dtype={self.dtype}, device={self.device}, layout={self._layout})"

    __str__ = __repr__

    def dequantize(self, dtype=None, device=None):
        if dtype is None:
            dtype = self.dtype
        if device is None:
            device = self.device
        return _dequantize_nvfp4_weight(
            weight_u8=self._data,
            weight_scale=self._scale,
            input_global_scale=self._input_global_scale,
            alpha=self._alpha,
            dtype=dtype,
            device=device,
            block_size=self._block_size,
            layout=self._layout,
        )

    def get_quantized_subtensors(self):
        if self._layout == _NVFP4_LAYOUT_TENSORCORE:
            subtensors = [
                ("weight_u8", self._data),
                ("weight_scale", self._scale),
                ("weight_scale_2", self._alpha),
                ("input_scale", self._input_global_scale),
            ]
        else:
            subtensors = [
                ("weight_u8", self._data),
                ("weight_scale", self._scale),
                ("input_global_scale", self._input_global_scale),
                ("alpha", self._alpha),
            ]
        if self._pre_quant_scale is not None:
            subtensors.append(("pre_quant_scale", self._pre_quant_scale))
        return subtensors

    def set_quantized_subtensors(self, sub_tensors):
        if isinstance(sub_tensors, dict):
            sub_map = sub_tensors
        else:
            sub_map = {name: tensor for name, tensor in sub_tensors}
        data = sub_map.get("weight_u8", sub_map.get("data"))
        if data is not None:
            self._data = data
        if "weight_scale" in sub_map and sub_map["weight_scale"] is not None:
            self._scale = sub_map["weight_scale"]
        if "input_scale" in sub_map and sub_map["input_scale"] is not None:
            self._input_global_scale = sub_map["input_scale"]
        elif "input_global_scale" in sub_map and sub_map["input_global_scale"] is not None:
            self._input_global_scale = sub_map["input_global_scale"]
        if "weight_scale_2" in sub_map and sub_map["weight_scale_2"] is not None:
            self._alpha = sub_map["weight_scale_2"]
        elif "alpha" in sub_map and sub_map["alpha"] is not None:
            self._alpha = sub_map["alpha"]
        if "pre_quant_scale" in sub_map:
            self._pre_quant_scale = sub_map["pre_quant_scale"]

    def __tensor_flatten__(self):
        inner_tensors = ["_data", "_scale", "_input_global_scale", "_alpha"]
        if self._pre_quant_scale is not None:
            inner_tensors.append("_pre_quant_scale")
        meta = {
            "qtype": self._qtype.name,
            "axis": str(self._axis),
            "size": str(list(self.size())),
            "stride": str(list(self.stride())),
            "dtype": str(self.dtype),
            "layout": self._layout,
            "allow_kernel": "1" if self._allow_kernel else "0",
        }
        return inner_tensors, meta

    @staticmethod
    def __tensor_unflatten__(inner_tensors, meta, outer_size, outer_stride):
        qtype = _quanto_qtypes[meta["qtype"]]
        axis = ast.literal_eval(meta["axis"])
        size = ast.literal_eval(meta["size"])
        stride = ast.literal_eval(meta["stride"])
        dtype_str = meta.get("dtype", "torch.float16")
        if dtype_str.startswith("torch."):
            dtype_name = dtype_str.split(".", 1)[1]
            dtype = getattr(torch, dtype_name, torch.float16)
        else:
            dtype = getattr(torch, dtype_str, torch.float16)
        layout = meta.get("layout", _NVFP4_LAYOUT_LEGACY)
        allow_kernel = str(meta.get("allow_kernel", "1")).strip().lower() not in ("0", "false", "no")
        return NVFP4WeightTensor(
            qtype=qtype,
            axis=axis,
            size=size,
            stride=stride,
            weight_u8=inner_tensors["_data"],
            weight_scale=inner_tensors["_scale"],
            input_global_scale=inner_tensors["_input_global_scale"],
            alpha=inner_tensors["_alpha"],
            pre_quant_scale=inner_tensors.get("_pre_quant_scale"),
            allow_kernel=allow_kernel,
            dtype=dtype,
            layout=layout,
        )

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.linear:
            input = args[0] if len(args) > 0 else kwargs.get("input", None)
            weight = args[1] if len(args) > 1 else kwargs.get("weight", None)
            bias = args[2] if len(args) > 2 else kwargs.get("bias", None)
            if isinstance(weight, NVFP4WeightTensor):
                return _nvfp4_linear(input, weight, bias=bias)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    @classmethod
    def __torch_dispatch__(cls, op, types, args, kwargs=None):
        op = op.overloadpacket
        if op is torch.ops.aten.linear:
            input = args[0]
            weight = args[1]
            bias = args[2] if len(args) > 2 else None
            if isinstance(weight, NVFP4WeightTensor):
                return _nvfp4_linear(input, weight, bias=bias, op=op)
        if op is torch.ops.aten.detach:
            t = args[0]
            return NVFP4WeightTensor.create(
                weight_u8=op(t._data),
                weight_scale=op(t._scale),
                input_global_scale=op(t._input_global_scale),
                alpha=op(t._alpha),
                pre_quant_scale=op(t._pre_quant_scale) if t._pre_quant_scale is not None else None,
                allow_kernel=getattr(t, "_allow_kernel", True),
                size=t.size(),
                stride=t.stride(),
                dtype=t.dtype,
                device=t.device,
                requires_grad=t.requires_grad,
                layout=t._layout,
            )
        if op in (torch.ops.aten._to_copy, torch.ops.aten.to):
            t = args[0]
            dtype = kwargs.pop("dtype", t.dtype) if kwargs else t.dtype
            device = kwargs.pop("device", t.device) if kwargs else t.device
            if dtype != t.dtype:
                return t.dequantize(dtype=dtype, device=device)
            out_data = op(t._data, device=device, **(kwargs or {}))
            out_scale = op(t._scale, device=device, **(kwargs or {}))
            out_igs = op(t._input_global_scale, device=device, **(kwargs or {}))
            out_alpha = op(t._alpha, device=device, **(kwargs or {}))
            out_pre_quant_scale = op(t._pre_quant_scale, device=device, **(kwargs or {})) if t._pre_quant_scale is not None else None
            return NVFP4WeightTensor.create(
                weight_u8=out_data,
                weight_scale=out_scale,
                input_global_scale=out_igs,
                alpha=out_alpha,
                pre_quant_scale=out_pre_quant_scale,
                allow_kernel=getattr(t, "_allow_kernel", True),
                size=t.size(),
                stride=t.stride(),
                dtype=t.dtype,
                device=device,
                requires_grad=t.requires_grad,
                layout=t._layout,
            )
        return _nvfp4_qfallback(op, *args, **(kwargs or {}))


class QLinearNVFP4(QModuleMixin, torch.nn.Linear):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        device=None,
        dtype=None,
        weights=None,
        activations=None,
        optimizer=None,
        quantize_input=True,
    ):
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            device=device,
            dtype=dtype,
            weights=weights,
            activations=activations,
            optimizer=optimizer,
            quantize_input=quantize_input,
        )
        self._nvfp4_default_dtype = dtype

    @classmethod
    def qcreate(
        cls,
        module,
        weights,
        activations=None,
        optimizer=None,
        device=None,
    ):
        if torch.is_tensor(module.weight) and module.weight.dtype.is_floating_point:
            weight_dtype = module.weight.dtype
        elif torch.is_tensor(getattr(module, "bias", None)) and module.bias.dtype.is_floating_point:
            weight_dtype = module.bias.dtype
        else:
            weight_dtype = torch.float16
        return cls(
            module.in_features,
            module.out_features,
            module.bias is not None,
            device=device,
            dtype=weight_dtype,
            weights=weights,
            activations=activations,
            optimizer=optimizer,
            quantize_input=True,
        )

    def set_default_dtype(self, dtype):
        self._nvfp4_default_dtype = dtype

    @property
    def qweight(self):
        if self.weight_qtype == _NVFP4_QTYPE:
            return self.weight
        return super().qweight

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        pre_quant_scale = getattr(self.qweight, "_pre_quant_scale", None)
        if pre_quant_scale is not None:
            input = input * pre_quant_scale.to(device=input.device, dtype=input.dtype)
        qweight = self.qweight
        if getattr(qweight, "_mm_cpu_compute", False) and qweight._data.device.type == "cpu":  # a block that MMGP leaves on the CPU (cpuCompute)
            from shared.kernels import cpu_linear
            return cpu_linear.linear(qweight, input, self.bias, input.dtype)
        if (getattr(self, "_nvfp4_two_term", False) and input.dtype == torch.bfloat16 and input.numel() and not _is_fake_tensor(input)
                and input.device == qweight._data.device and _nvfp4_can_use_kernel(input, qweight)
                and _nvfp4_select_backend(input, qweight) == _NVFP4_BACKEND_LIGHTX2V):
            x = input.reshape(-1, input.shape[-1]).contiguous()
            data, scales, alpha = qweight._data.contiguous(), qweight._scale.contiguous(), qweight._alpha.float()
            bias = None if self.bias is None else self.bias.to(x.dtype).contiguous()
            y = _nvfp4_rows(x, (len(x), len(data)), x.dtype, _two_term.quantize,
                             lambda pair, out: _two_term.linear(out, pair, data, scales, alpha, bias))
            return y.view(*input.shape[:-1], len(data))
        return torch.nn.functional.linear(input, qweight, bias=self.bias)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        if self.weight_qtype != _NVFP4_QTYPE:
            return super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            )

        weight_key = prefix + "weight"
        scale_key = prefix + "weight_scale"
        scale2_key = prefix + "weight_scale_2"
        pre_quant_scale_key = prefix + "pre_quant_scale"
        igs_key = prefix + "input_global_scale"
        alpha_key = prefix + "alpha"
        input_absmax_key = prefix + "input_absmax"
        weight_global_scale_key = prefix + "weight_global_scale"
        bias_key = prefix + "bias"
        input_scale_key = prefix + "input_scale"
        output_scale_key = prefix + "output_scale"

        weight_u8 = state_dict.pop(weight_key, None)
        weight_scale = state_dict.pop(scale_key, None)
        weight_scale_2 = state_dict.pop(scale2_key, None)
        pre_quant_scale = state_dict.pop(pre_quant_scale_key, None)
        input_global_scale = state_dict.pop(igs_key, None)
        alpha = state_dict.pop(alpha_key, None)
        input_absmax = state_dict.pop(input_absmax_key, None)
        weight_global_scale = state_dict.pop(weight_global_scale_key, None)
        bias = state_dict.pop(bias_key, None)
        input_scale = state_dict.pop(input_scale_key, None)
        output_scale = state_dict.pop(output_scale_key, None)

        if weight_u8 is None:
            missing_keys.append(weight_key)
        if weight_scale is None:
            missing_keys.append(scale_key)
        layout = _NVFP4_LAYOUT_LEGACY
        allow_kernel = True
        self._nvfp4_unit_input = input_scale is None and weight_scale_2 is not None
        if weight_scale_2 is not None or input_scale is not None:
            layout = _NVFP4_LAYOUT_TENSORCORE
            if weight_scale_2 is None:
                missing_keys.append(scale2_key)
            if input_scale is None:
                if torch.is_tensor(weight_scale_2):
                    input_scale = torch.ones((), dtype=torch.float32, device=weight_scale_2.device)
                elif torch.is_tensor(weight_u8):
                    input_scale = torch.ones((), dtype=torch.float32, device=weight_u8.device)
                else:
                    input_scale = torch.ones((), dtype=torch.float32)
        else:
            if input_global_scale is None or alpha is None:
                if input_absmax is not None and weight_global_scale is not None:
                    input_global_scale = (2688.0 / input_absmax).to(torch.float32)
                    alpha = 1.0 / (input_global_scale * weight_global_scale.to(torch.float32))
                else:
                    if input_global_scale is None:
                        missing_keys.append(igs_key)
                    if alpha is None:
                        missing_keys.append(alpha_key)

        target_dtype = self._nvfp4_default_dtype or self.weight.dtype
        if layout == _NVFP4_LAYOUT_TENSORCORE:
            if weight_u8 is not None and weight_scale is not None and weight_scale_2 is not None and input_scale is not None:
                nvfp4_weight = NVFP4WeightTensor.create(
                    weight_u8=weight_u8,
                    weight_scale=weight_scale,
                    input_global_scale=input_scale,
                    alpha=weight_scale_2,
                    pre_quant_scale=pre_quant_scale,
                    allow_kernel=allow_kernel,
                    size=self.weight.size(),
                    stride=self.weight.stride(),
                    dtype=target_dtype,
                    device=weight_u8.device,
                    requires_grad=False,
                    layout=layout,
                )
                self.weight = torch.nn.Parameter(nvfp4_weight, requires_grad=False)
        else:
            if weight_u8 is not None and weight_scale is not None and input_global_scale is not None and alpha is not None:
                nvfp4_weight = NVFP4WeightTensor.create(
                    weight_u8=weight_u8,
                    weight_scale=weight_scale,
                    input_global_scale=input_global_scale,
                    alpha=alpha,
                    pre_quant_scale=pre_quant_scale,
                    size=self.weight.size(),
                    stride=self.weight.stride(),
                    dtype=target_dtype,
                    device=weight_u8.device,
                    requires_grad=False,
                    layout=layout,
                )
                self.weight = torch.nn.Parameter(nvfp4_weight, requires_grad=False)

        if bias is not None:
            if target_dtype is not None and bias.dtype != target_dtype:
                bias = bias.to(target_dtype)
            self.bias = torch.nn.Parameter(bias)

        if torch.is_tensor(weight_u8):
            scale_device = weight_u8.device
        elif torch.is_tensor(self.weight):
            scale_device = self.weight.device
        elif torch.is_tensor(bias):
            scale_device = bias.device
        else:
            scale_device = torch.device("cpu")

        if input_scale is not None:
            self.input_scale = input_scale.to(scale_device)
        else:
            if not hasattr(self, "input_scale") or self.input_scale.is_meta:
                scale_dtype = self.input_scale.dtype if hasattr(self, "input_scale") else torch.float32
                self.input_scale = torch.ones((), dtype=scale_dtype, device=scale_device)

        if output_scale is not None:
            self.output_scale = output_scale.to(scale_device)
        else:
            if not hasattr(self, "output_scale") or self.output_scale.is_meta:
                scale_dtype = self.output_scale.dtype if hasattr(self, "output_scale") else torch.float32
                self.output_scale = torch.ones((), dtype=scale_dtype, device=scale_device)

        return


def validate_nvfp4_kernel(
    state_dict=None,
    checkpoint_path=None,
    device=None,
    max_layers=4,
    seed=0,
    batch_size=2,
    dtype=torch.bfloat16,
    verbose=True,
):
    """Compare kernel vs fallback outputs for a few NVFP4 layers."""
    if state_dict is None:
        if checkpoint_path is None:
            raise ValueError("state_dict or checkpoint_path is required")
        from mmgp import safetensors2

        state_dict = {}
        with safetensors2.safe_open(checkpoint_path, framework="pt", device="cpu", writable_tensors=False) as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)

    specs = _collect_nvfp4_specs(state_dict)
    if not specs:
        return {"ok": False, "reason": "no nvfp4 weights found"}

    candidates = sorted(specs, key=lambda spec: spec["weight"].numel())
    if isinstance(max_layers, int) and max_layers > 0:
        candidates = candidates[:max_layers]

    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    results = []
    with torch.no_grad():
        for spec in candidates:
            weight = spec["weight"]
            layout = spec.get("layout", _NVFP4_LAYOUT_LEGACY)
            in_features = weight.shape[1] * 2
            bias = spec.get("bias")

            if layout == _NVFP4_LAYOUT_TENSORCORE:
                input_scale = spec.get("input_scale")
                tensor_scale = spec.get("weight_scale_2")
            else:
                input_scale = spec.get("input_global_scale")
                tensor_scale = spec.get("alpha")

            if input_scale is None or tensor_scale is None:
                results.append({"name": spec["name"], "layout": layout, "kernel": False, "reason": "missing scales"})
                continue

            nvfp4_weight = NVFP4WeightTensor.create(
                weight_u8=weight,
                weight_scale=spec["weight_scale"],
                input_global_scale=input_scale,
                alpha=tensor_scale,
                size=(weight.shape[0], in_features),
                stride=(in_features, 1),
                dtype=dtype,
                device=device,
                requires_grad=False,
                layout=layout,
            )

            x = torch.randn(batch_size, in_features, device=device, dtype=dtype)
            pre_quant_scale = spec.get("pre_quant_scale")
            if pre_quant_scale is not None:
                x = x * pre_quant_scale.to(device=device, dtype=dtype)
            if bias is not None:
                bias = bias.to(device=device, dtype=dtype)

            kernel_ok = _nvfp4_can_use_kernel(x, nvfp4_weight)
            y_kernel = _nvfp4_linear_cuda(x, nvfp4_weight, bias=bias) if kernel_ok else None
            x_ref = x
            if (
                layout == _NVFP4_LAYOUT_TENSORCORE
                and _ck_cuda_available
                and device.type == "cuda"
                and torch.is_tensor(input_scale)
            ):
                input_scale_fp32 = input_scale.to(device=device, dtype=torch.float32)
                pad_16x = (x.shape[0] % 16) != 0
                qx, qx_scale = _ck_cuda.quantize_nvfp4(x, input_scale_fp32, 0.0, pad_16x)
                x_ref = _ck_cuda.dequantize_nvfp4(qx, input_scale_fp32, qx_scale, output_type=dtype)
                if pad_16x:
                    x_ref = x_ref[: x.shape[0]]
            y_ref = torch.nn.functional.linear(
                x_ref,
                nvfp4_weight.dequantize(dtype=dtype, device=device),
                bias,
            )

            if y_kernel is None:
                results.append({"name": spec["name"], "layout": layout, "kernel": False})
                continue

            diff = (y_kernel - y_ref).float()
            results.append(
                {
                    "name": spec["name"],
                    "layout": layout,
                    "kernel": True,
                    "max_abs": diff.abs().max().item(),
                    "mean_abs": diff.abs().mean().item(),
                }
            )

    if verbose:
        print("NVFP4 kernel validation:")
        for entry in results:
            if not entry.get("kernel"):
                print(f"  {entry['name']}: kernel skipped ({entry.get('reason', 'incompatible')})")
                continue
            print(
                f"  {entry['name']}: max_abs={entry['max_abs']:.6f} mean_abs={entry['mean_abs']:.6f}"
            )

    return {"ok": True, "results": results}


# ----------------------------------------------------------------------------------------------------------------------------------------
# Routed experts in NVFP4 rows

from shared.kernels.cpu_experts import NVFP4_ROWS, RowScaledExpertFormat


class Nvfp4RowExperts(RowScaledExpertFormat):
    """Routed experts in NVFP4 whose block scales follow their rows (not the 128x4 tiles of the NVFP4 linears): w13_weight uint8
    [experts, 2 * intermediate, hidden / 2], rows alternating gate and up (up rows only without a gate), and w2_weight uint8 [experts, hidden, intermediate / 2], two
    E2M1 codes per byte with the even column in the low nibble; w13_weight_scale and w2_weight_scale E4M3 [experts, rows, columns / 16];
    w13_factor and w2_factor float32 [experts, 1]. A weight is its E2M1 value times its block scale times the factor of its expert."""
    name, native, kind, block = "nvfp4_rows", NVFP4_ROWS, 0, 16

    def tensors(self, experts, hidden, intermediate, gated=True, blocks=None):
        rows, fp8 = (2 if gated else 1) * intermediate, torch.float8_e4m3fn
        return {"w13_weight": ((experts, rows, hidden // 2), torch.uint8), "w2_weight": ((experts, hidden, intermediate // 2), torch.uint8),
                "w13_weight_scale": ((experts, rows, hidden // 16), fp8), "w2_weight_scale": ((experts, hidden, intermediate // 16), fp8),
                "w13_factor": ((experts, 1), torch.float32), "w2_factor": ((experts, 1), torch.float32)}

    def matches(self, tensors):
        weight, scale = tensors["w13_weight"], tensors["w13_weight_scale"]
        return weight.dtype == torch.uint8 and _is_float8_dtype(scale.dtype) and weight.shape[-1] == 8 * scale.shape[-1] and tensors["w13_factor"].dtype == torch.float32

    def dequantize_matrix(self, weight, scale, factor):
        codes = weight.long()
        table = _get_fp4_lut(weight.device, torch.float32)
        values = torch.stack((table[codes & 15], table[codes >> 4]), -1).view(weight.shape[0], -1, 16)
        return (values * scale.float()[:, :, None] * factor.float()).view(weight.shape[0], -1)

    # With experts out of VRAM, the experts the GPU keeps leave the tensor cores (whose sums a CPU cannot reproduce) for the float32 chains of the GGUF kernels'
    # precise kernels (forward_precise_nvfp4_stage), which the CPU computes bit for bit for the others (cpu_linear, experts_exact.inc): a token's result then
    # does not depend on where its experts are. With every expert in VRAM (RoutedExperts._resident_pass) the tensor-core kernels keep the pass, 20 to 40 % faster
    # (RTX 5090: 947 / 596 / 1333 tokens/s against 768 / 499 / 959 for these sums): on a card that holds every expert only part of the time (24 GB), the
    # tokens can change when the last experts enter or leave VRAM. Keeping this format's float32 CPU kernels there instead was slower (525 / 316 / 890
    # tokens/s against 899 / 529 / 1170) and no more stable.
    pair_column = 1  # an expert the CPU computes: no address for its w2 rows
    PRECISE_PLAN = (4, 1)  # rows per block of the gate / up launch and of the down launch (the results do not depend on it; RTX 5090, 1 / 4 / 8 rows: 26 / 41 / 84 us a pass, (8, 1) 26 / 52 / 81, (16, 1) 24 / 44 / 89)

    def exact_pairs(self, bank, device):
        if not bank.gated or bank.caps or bank.rotation or bank.hidden % 256 or bank.intermediate % 256 or tuple(bank.blocks) != (16, 16):
            return False
        try:
            from llamacpp_gguf_cuda import routed_iq
        except ImportError:
            return False
        from shared.kernels import cpu_linear
        return getattr(routed_iq, "supports_precise_nvfp4", lambda: False)() and cpu_linear.rows_exact_supported()

    def gpu_stage(self, bank, stage, x, ids, probabilities, pointers, out, mid, pairs=None):
        from llamacpp_gguf_cuda import routed_iq
        return routed_iq.forward_precise_nvfp4_stage(stage, x, ids, probabilities, pointers, bank.intermediate, out, mid, self.PRECISE_PLAN, pairs)

    def cpu_job(self, bank, payload, resident, out, tokens, topk, threads, share=None, share_rows=0, exact=False):
        if not exact:
            return super().cpu_job(bank, payload, resident, out, tokens, topk, threads, share, share_rows)
        import ctypes
        from mmgp import expert_compute
        from shared.kernels import cpu_linear
        w13, w2, s13, s2, f13, f2 = self._addresses(bank)
        threads = expert_compute.cpu_threads()  # (cpu_threads() below doubles the workers of this format's own library)
        kind = cpu_linear.NVFP4_ROWS
        job = cpu_linear.MoeJob(gate=w13, up=0, down=w2, payload=payload, resident=resident, usage=bank.usage.data_ptr(), out=out, gate_type=kind, up_type=kind, down_type=kind, tokens=tokens, h=bank.hidden,
                                i=bank.intermediate, experts=bank.num_experts, topk=topk, threads=threads, tail_rank=0, status=0, share=None, share_rows=0, gate_cap=0., up_cap=0., exact=1,
                                rows=(ctypes.c_void_p * 4)(s13, s2, f13, f2))
        return job, cpu_linear.moe_host_function()

    def exact_doorbell(self, device):
        from shared.kernels import cpu_linear, host_doorbell
        return (host_doorbell, cpu_linear.moe_server_function()) if host_doorbell.supported(device) else None

    def pass_shares(self):
        # not where decoding passes are exact (exact_pairs): the share of a prompt pass is computed by the float32 kernels of the CPU, whose sums are not the GPU's
        from mmgp import expert_compute
        try:
            from llamacpp_gguf_cuda import routed_iq
        except ImportError:
            routed_iq = None
        return not (expert_compute.EXACT_PAIRS and getattr(routed_iq, "supports_precise_nvfp4", lambda: False)())


from mmgp.expert_compute import ExpertFormat


class Nvfp4ColumnExperts(ExpertFormat):
    """Routed SwiGLU experts in NVFP4 stored by input rows (the device layout of MAGI-2's checkpoints), one matrix each for gate, up and
    down: codes uint8 W_gate / W_up [experts, hidden, intermediate / 2] and W_down [experts, intermediate, hidden / 2], element 2j of a row
    in the high nibble of byte j; E4M3 block scales (bytes) *_bscale [experts, rows / 16, columns], one per 16 rows of a column; a float32
    scale per expert and matrix *_scale [experts, 1]. A weight is its E2M1 value times its block scale times its scale. GPU passes of many
    rows only (RoutedExperts.dense_pass: each expert dequantized to BF16, the product rounded once, as the checkpoint's own kernels do);
    no CPU or decoding kernels."""
    name = "nvfp4_columns"
    MATRICES = ("W_gate", "W_up", "W_down")

    def tensors(self, experts, hidden, intermediate, gated=True, blocks=None):
        if not gated:
            return None
        shapes = dict(zip(self.MATRICES, ((hidden, intermediate), (hidden, intermediate), (intermediate, hidden))))
        declared = {name: ((experts, k, n // 2), torch.uint8) for name, (k, n) in shapes.items()}
        declared.update({name + "_bscale": ((experts, k // 16, n), torch.uint8) for name, (k, n) in shapes.items()})
        declared.update({name + "_scale": ((experts, 1), torch.float32) for name in self.MATRICES})
        return declared

    def matches(self, tensors):
        codes, bscale = tensors["W_gate"], tensors["W_gate_bscale"]
        return codes.dtype == bscale.dtype == torch.uint8 and codes.shape[-2] == 16 * bscale.shape[-2] and tensors["W_gate_scale"].dtype == torch.float32

    def blocks(self, hidden, intermediate, tensors):
        return 16, 16

    def dequantize(self, bank, tensors):
        from shared.kernels.expert_dequant_triton import nvfp4_columns_reference
        gate, up, down = (nvfp4_columns_reference(tensors[name][None], tensors[name + "_bscale"][None], tensors[name + "_scale"])[0] for name in self.MATRICES)
        return torch.cat((gate.t(), up.t())), down.t()

    def dequantize_experts(self, bank, pointers, experts):
        from shared.kernels import expert_dequant_triton
        return expert_dequant_triton.nvfp4_columns(pointers, experts, bank.hidden, bank.intermediate)


def _tiled_bank_geometry(bank):
    return (bank.dense_pass and bank.activation == "swiglu7" and bank.gated and bank.hidden == 512
            and bank.intermediate == 2048 and 0 < bank.num_experts <= 256)


def _single_term_available(bank):
    supported = getattr(_two_term, "single_supported", None)
    return (supported is not None and _wgn is not None and _tiled_bank_geometry(bank) and _native_experts_enabled()
            and _supports_nvfp4_kernel(torch.device("cuda")) and _NVFP4_BACKEND_LIGHTX2V in _NVFP4_AVAILABLE_BACKENDS
            and supported(torch.cuda.current_device()))


def _single_term_workspace(bank, topk):
    if _single_term_available(bank):
        return _tiled_workspace(bank, topk, 1)


class Nvfp4TiledExperts(ExpertFormat):
    """Stacked tensor-core NVFP4 matrices, high nibble first, with independently tiled scales per expert.
    The first matrix contains all gate rows then all up rows. Keep the two matrices mapped in their file layout."""
    name = "nvfp4_tiled"

    def dense_pass(self, bank, x, ids, probabilities, order):
        # A transformer opting into correction overrides this factory on its own banks only.
        if x.is_cuda and x.dtype == torch.bfloat16 and x.shape[0] and _single_term_available(bank):
            return _TiledPass(x, ids, probabilities, order, getattr(bank, "max_prefill_rows", None), terms=1)

    dense_pass.workspace = _single_term_workspace

    def tensors(self, experts, hidden, intermediate, gated=True, blocks=None):
        if not gated or hidden % 128 or intermediate % 128:
            return None
        fields = {}
        for name, rows, cols in (("W_gate_up", 2 * intermediate, hidden), ("W_down", hidden, intermediate)):
            fields[name] = ((experts, rows, cols // 2), torch.uint8)
            fields[name + "_scale"] = ((experts, rows, cols // 16), torch.float8_e4m3fn)
            fields[name + "_scale_2"] = ((experts, 1), torch.float32)
        return fields

    def matches(self, tensors):
        return all(tensors[name].dtype == torch.uint8 and tensors[name + "_scale"].dtype == torch.float8_e4m3fn
                   and tensors[name + "_scale_2"].dtype == torch.float32 for name in ("W_gate_up", "W_down"))

    def blocks(self, hidden, intermediate, tensors):
        return 16, 16

    def dequantize(self, bank, tensors):
        def matrix(name):
            weight = tensors[name]
            scale = tensors[name + "_scale_2"]
            return _dequantize_nvfp4_weight(weight, tensors[name + "_scale"], torch.ones_like(scale), scale,
                                            torch.float32, weight.device, layout=_NVFP4_LAYOUT_TENSORCORE)
        return matrix("W_gate_up"), matrix("W_down")

    def dequantize_experts(self, bank, pointers, experts):
        from shared.kernels.expert_dequant_triton import nvfp4_tiled
        return nvfp4_tiled(pointers, experts, bank.hidden, bank.intermediate)


EXPERT_FORMATS = (Nvfp4RowExperts(), Nvfp4ColumnExperts(), Nvfp4TiledExperts())


def enable_two_term(transformer):
    """Opt in the eligible modules of this transformer before profiling. Weights can be replaced during offload.
    Never set policy on a weight, a shared expert format, the kernel library or the process."""
    from mmgp.expert_compute import RoutedExperts
    linears, banks = [], []
    for module in transformer.modules():
        if isinstance(module, RoutedExperts):
            if isinstance(module.format, Nvfp4TiledExperts) and _tiled_bank_geometry(module):
                banks.append(module)
        elif getattr(module, "_nvfp4_unit_input", False):
            w = module.weight
            if (isinstance(w, NVFP4WeightTensor) and w._layout == _NVFP4_LAYOUT_TENSORCORE and w._pre_quant_scale is None
                    and w._block_size == 16 and w.shape[1] % 256 == 0 and w.shape[0] % 32 == 0):
                linears.append(module)
    if not linears and not banks:
        return
    if (_wgn is None or _two_term is None or not _supports_nvfp4_kernel(torch.device("cuda"))
            or _NVFP4_BACKEND_LIGHTX2V not in _NVFP4_AVAILABLE_BACKENDS or not _two_term.supported(torch.cuda.current_device())):
        tqdm.write("NVFP4 two-term kernels unavailable. Keeping the current NVFP4 computation.")
        return
    for module in linears:
        module._nvfp4_two_term = True
        module._mm_requires_native_linear_forward = True
    for bank in banks:
        bank._native_dense_pass = _two_term_experts
    tqdm.write(f"NVFP4 two-term correction enabled for {len(linears)} projections and {len(banks)} tiled expert banks.")


def _native_experts_enabled():
    from shared.kernels import kernel_policy
    return kernel_policy.allow_approximate()


def _two_term_experts(bank, x, ids, probabilities, order):
    if (_native_experts_enabled() and x.is_cuda and x.dtype == torch.bfloat16 and x.shape[0]
            and isinstance(bank.format, Nvfp4TiledExperts) and _tiled_bank_geometry(bank)):
        return _TiledPass(x, ids, probabilities, order, getattr(bank, "max_prefill_rows", None), terms=2)


def _two_term_workspace(bank, topk):
    if _native_experts_enabled():
        return _tiled_workspace(bank, topk, 2)


def _tiled_workspace(bank, topk, terms):
    from mmgp.expert_plan import Workspace
    h, d = bank.hidden, bank.intermediate
    # Each term has one scale per 16 values. Both terms share the outer
    # factors and pair indices. The native pass shrinks its internal batch
    # to fit the persistent state within the ordinary prefill budget.
    packed = terms * (h // 2 + h // 16) + 4 + 4 * topk
    pair = 2 * max(h, d) + terms * (d // 2 + d // 16) + 4 + 4 + 1  # intermediate, packed terms, factor, index and tiles
    return Workspace(inputs=2 * h, routing=12 * topk, packed=packed, output=4 * h,
                     scratch=pair * topk + 4 * h, fixed=16 * bank.num_experts + 4096)


_two_term_experts.workspace = _two_term_workspace


class _TiledPass:
    """MMGP supplies one pointer table per resident or streamed batch. Sum only the selected experts of each batch."""
    def __init__(self, x, ids, probabilities, order, max_rows=None, *, terms):
        self.options = {} if terms == 2 else {"terms": 1}  # original two-term builds have no terms argument
        self.x, self.ids, self.probs = x.contiguous(), ids.contiguous(), probabilities.float().contiguous()
        self.max_rows = max_rows
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            from shared.kernels.expert_dense_triton import captured_order
            self.order = captured_order(order, x.device)
        else:
            self.order = torch.as_tensor(order, dtype=torch.long, device="cpu").to(x.device, non_blocking=True)
        self.result = None
        self.prepared = None

    def run(self, pointers, start=0, stop=None):
        rows = self.order[start:stop]
        if not rows.numel():
            return
        if rows.numel() != len(pointers):
            selected = pointers.index_select(0, rows)
            pointers = torch.zeros_like(pointers).index_copy_(0, rows, selected)
        # MMGP keeps codes, block scales and factor together per matrix. The kernel pairs the matrices by field.
        table = torch.stack([pointers[:, col] for col in (0, 3, 1, 4, 2, 5)], dim=1)
        if self.result is None and rows.numel() < self.order.numel():
            prepare = getattr(_two_term, "swiglu7_pass", None)
            if prepare is not None:
                self.prepared = prepare(self.x, self.ids, self.probs, table, self.max_rows, **self.options)
        if self.prepared is not None:
            self.result = self.prepared.run(table)
            return
        if self.max_rows and len(self.x) > self.max_rows:
            # Keep the expert reduction order and its FP32 accumulator. Bound the scratch
            # for routed pairs independently of the length of the sequence.
            first = self.result is None
            if first:
                self.result = torch.empty_like(self.x, dtype=torch.float32)
            for i in range(0, len(self.x), self.max_rows):
                span = slice(i, i + self.max_rows)
                y = _two_term.swiglu7_prefill(self.x[span], self.ids[span], self.probs[span], table, **self.options)
                if first:
                    self.result[span].copy_(y)
                else:
                    self.result[span].add_(y)
                del y
            return
        y = _two_term.swiglu7_prefill(self.x, self.ids, self.probs, table, **self.options)
        if self.result is None:
            self.result = y
        else:
            self.result.add_(y)

    def finish(self):
        self.prepared = None
        return self.result if self.result is not None else torch.zeros_like(self.x, dtype=torch.float32)


ROUTED_INT8_INPUT = False


def routed_linear(module, ids, x_list):
    """Row-packed experts. Keep full activation precision and decode only the selected rows."""
    from . import routed_rows as rr
    x = x_list.pop().contiguous()
    fuse = module.can_fuse(x)
    native = (fuse and rr._FP4_CONVERSION and "unpack" not in rr._DISABLED
              and rr.dispatch.capability(x.device.index) in ((12, 0), (12, 1)))
    table = None if native else _get_fp4_lut(x.device, torch.float32)
    return module.project_rows(ids, x, None, table, x.new_empty(len(ids), module.n), fuse)
