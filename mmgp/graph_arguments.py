# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Packed kernel fields that can alias a CUDA address. The native walker reads this same rule table.
Only a field known to hold integers can be skipped. PyTorch leaves unused fields uninitialized, and they
often repeat a live address from the host stack, so a rule covers them too. For an unresolved hit decline
the whole recording, even if it might be a real pointer. Never leave a possible pointer bound to the previous block.
"""
import ctypes
import struct


class _Rule(ctypes.Structure):
    # Match an argument (its exact size unless 0) and a half-open byte interval within it, then check the kernel symbol.
    _fields_ = [("symbol", ctypes.c_char_p), ("argument", ctypes.c_uint), ("size", ctypes.c_uint),
                ("begin", ctypes.c_uint), ("end", ctypes.c_uint), ("kind", ctypes.c_uint)]


AMBIGUOUS, POINTER, SCALAR = -1, 0, 1
# The symbol and size fix the layout, its contents must be verified first, or a number stands where the compiler chose: decline.
# In closed-source blocks that also hold addresses, only decline the words that read as a division constant.
_INTEGERS, _OFFSET_CALCULATOR, _NUMBER, _RECIPROCAL = range(4)
_CALCULATOR = 4 + 25 * 12 + 25 * 4  # bytes of an OffsetCalculator that do not depend on the number of operands
# Kernel functions by their mangled name and length, so that a longer name cannot match.
# cuda/detail/TensorInfo.cuh with 32-bit indices, by argument: the data pointer, then uint32 sizes[25] and strides[25] and int dims.
_TENSOR_INFO = {
    b"21indexSelectSmallIndexI": (0, 1, 2), b"19indexFuncSmallIndexI": (0, 1, 2), b"19indexFuncLargeIndexI": (0, 1, 2),
    b"16triu_tril_kernelI": (0, 1), b"10gatherTopKI": (0, 6, 8), b"18radixSortKVInPlaceI": (0, 4), b"20bitonicSortKVInPlaceI": (0, 4),
    b"22grid_sampler_2d_kernelI": (1, 2, 3), b"22grid_sampler_3d_kernelI": (1, 2, 3),
}
# Operations whose lambda only captures numbers: the argument's size and the bytes they take. The upper half of a float is padding.
_SCALARS = {
    b"19addcmul_cuda_kernelE": (16, 8), b"19addcdiv_cuda_kernelE": (16, 8), b"18masked_fill_kernelE": (16, 8),
    b"18lerp_scalar_kernelE": (16, 8), b"17leaky_relu_kernelE": (16, 8), b"19launch_clamp_scalarE": (24, 16),
}
# CUDALoops.cuh: the calculator of n operands, their n data pointers, then the captured numbers (and dtypes in gpu_kernel_impl).
_CAPTURES = {n: (_CALCULATOR + 100 * (n - 1) + 7) // 8 * 8 + 8 * n for n in range(1, 6)}
# With the smallest size nothing may be captured, and the word is stale: only the functors that store a scalar are listed.
_FUNCTORS = {b"11FillFunctorI": 1, b"13AUnaryFunctorI": 2, b"13BUnaryFunctorI": 2, b"21CUDAFunctorOnSelf_addI": 2, b"22CUDAFunctorOnOther_addI": 2,
             b"15CUDAFunctor_addI": 3, b"14CompareFunctorI": 3, b"16CompareEqFunctorI": 3}
# cuDNN convolutions, by the arguments that take a parameter block.
_CONVOLUTIONS = {b"convolve": (7, 8), b"5cudnn3cnn": (0, 1, 7, 10, 11), b"_xmma_fprop_": (0,), b"_xmma_dgrad_": (0,), b"_xmma_depthwise_convolution_": (0,)}
_rules = [
    # ATen/cuda/detail/OffsetCalculator.cuh: dims, 25 uint32 IntDividers, then 25 uint32 strides per operand.
    # Only the first 25 strides are certain. The number of operands, their pointers and the functor vary.
    _Rule(b"gpu_kernel_impl_nocast", 1, 0, 0, _CALCULATOR, _OFFSET_CALCULATOR),
    # The other lambdas that start with a calculator.
    *(_Rule(b"15gpu_kernel_implI", 1, size, 0, _CALCULATOR, _OFFSET_CALCULATOR) for size in (536, 648)),
    *(_Rule(b"24index_elementwise_kernelI", 1, size, 0, _CALCULATOR, _OFFSET_CALCULATOR) for size in (520, 544, 648, 1240)),
    *(_Rule(b"34_scatter_gather_elementwise_kernelI", 1, size, 0, _CALCULATOR, _OFFSET_CALCULATOR) for size in (560, 664)),
    # ATen/native/cuda/Shape.cu, CatArrInputTensorMetadata: 128 input pointers (64 with strides), then only
    # uint32 offsets, sizes and strides and bool flags. Argument 2 holds the output's uint32 sizes and strides.
    _Rule(b"CatArrayBatchedCopy", 1, 2720, 128 * 8, 2720, _INTEGERS),
    _Rule(b"CatArrayBatchedCopy", 1, 3392, 64 * 8, 3392, _INTEGERS),
    _Rule(b"CatArrayBatchedCopy", 2, 32, 0, 32, _INTEGERS),
    # ATen/native/cuda/MemoryAccess.cuh, LoadWithCast<N> and StoreWithCast<1>: N int8 dtypes and their padding, then N uint32 element
    # sizes. With one operand both take 8 bytes, the only such arguments that are not addresses.
    *(_Rule(b"27unrolled_elementwise_kernelI", 5, (n + 3) // 4 * 4 + 4 * n, 0, (n + 3) // 4 * 4 + 4 * n, _INTEGERS) for n in range(1, 8)),
    _Rule(b"27unrolled_elementwise_kernelI", 6, 8, 0, 8, _INTEGERS),
    *(_Rule(name, argument, 216, 8, 216, _INTEGERS) for name, arguments in _TENSOR_INFO.items() for argument in arguments),
    *(_Rule(name, 1, size, 0, end, _INTEGERS) for name, (size, end) in _SCALARS.items()),
    # ATen/native/cuda/Reduce.cuh, ReduceOp: two bool flags, their padding and int noutputs end the struct.
    *(_Rule(b"13reduce_kernelI", 0, size, size - 8, size, _INTEGERS) for size in (1040, 1048, 1056, 1064)),
    _Rule(b"12cross_kernelI", 4, 604, 0, 604, _INTEGERS),  # OffsetCalculator<3>, whole
    # FlashAttention 2, flash.h, Flash_fwd_params: the int dimensions and float scales, then the page size, dropout, window and soft cap.
    *(_Rule(name, 0, 472, begin, end, _INTEGERS) for begin, end in ((176, 224), (368, 400))
      for name in (b"16flash_fwd_kernelI", b"24flash_fwd_splitkv_kernelI", b"32flash_fwd_splitkv_combine_kernelI")),
    *(_Rule(name, 1, size, _CAPTURES[n], size, _NUMBER) for n in range(1, 5)
      for name, smallest in ((b"22gpu_kernel_impl_nocastI", 24), (b"15gpu_kernel_implI", 16)) for size in range(_CAPTURES[n] + smallest, _CAPTURES[n + 1] + 16, 8)),
    *(_Rule(name, 1, _CAPTURES[n] + 16, _CAPTURES[n], _CAPTURES[n] + 8, _NUMBER) for name, n in _FUNCTORS.items()),
    *(_Rule(name, argument, 0, 0, 1 << 16, _RECIPROCAL) for name, arguments in _CONVOLUTIONS.items() for argument in arguments),
]
RULES = (_Rule * (len(_rules) + 1))(*_rules)  # the last entry stays null


def _divider(raw, at):
    # ATen/cuda/detail/IntegerDivider.cuh, IntDivider<unsigned int>.
    divisor, multiplier, shift = struct.unpack_from("<III", raw, at)
    return (0 < divisor < 1 << 31 and shift == (divisor - 1).bit_length()
            and multiplier == (((1 << shift) - divisor) << 32) // divisor + 1)


def _reciprocal(value):
    # The multiplier and shift of a division by less than 2^24, which rounds up, or all ones: no element of 16 bits or more is there.
    multiplier, power = value & 0xffffffff, 1 << 32 + (value >> 32)
    if multiplier == 0xffffffff:
        return True
    if multiplier < 1 << 31 or value >> 32 >= 24:
        return False
    divisor = -(-power // multiplier)
    return -(-power // divisor) == multiplier


def classify(name, index, raw, offset, value):
    """Classify a range hit using the original bytes, before any adjacent words are changed."""
    size = len(raw)
    for rule in RULES:
        if not rule.symbol:
            break
        if (index != rule.argument or (size != rule.size and (rule.size or size == 8)) or not rule.begin <= offset < rule.end
                or rule.symbol not in name):
            continue
        if rule.kind == _RECIPROCAL and not _reciprocal(value):
            continue
        if rule.kind in (_NUMBER, _RECIPROCAL):
            return AMBIGUOUS
        if rule.kind == _OFFSET_CALCULATOR:
            dims, = struct.unpack_from("<I", raw)
            if size < rule.end or not 1 <= dims <= 25 or not all(_divider(raw, 4 + 12 * i) for i in range(dims)):
                return AMBIGUOUS
        return SCALAR
    if size == 8:
        return POINTER
    # Other layouts: adjacent small integers, or either aligned pair of a complete divider.
    if ((value >> 32 < 1 << 24 and (value & 0xffffffff) < 1 << 24)
            or (offset >= 4 and _divider(raw, offset - 4))
            or (offset + 12 <= size and _divider(raw, offset))):
        return AMBIGUOUS
    return POINTER
