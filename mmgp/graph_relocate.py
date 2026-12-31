# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A CUDA graph moved to new addresses instead of captured again: in a graph's template (cudaGraph_t), every pointer into the old range of a
moved tensor (a block's weights in another buffer: another slot, a buffer of their own, a reload) is rewritten to its new place. Kernel
nodes: each parameter's bytes as the driver lays them out (cuFuncGetParamInfo, CUDA 12.4), structs included, read as 8-byte words (CUDA
aligns pointers to 8 bytes in a parameter). Copy and memset nodes: their device addresses. Child graphs and the bodies of conditional nodes
(mmgp.graph_loop): their own nodes. Nothing is changed unless every node can be read: a kernel whose parameters the driver cannot describe,
or a node of a kind that may hold an address in a way not handled here, makes relocate() give up (None), and the caller captures again.
The recording stays intact. A PatchPlan can redirect kernel arguments on its executable directly. The general path updates a relocated copy."""
import bisect
import ctypes
import os
import platform
import sys
import weakref
from functools import lru_cache

import torch

from . import graph_arguments

_KERNEL, _MEMCPY, _MEMSET, _HOST, _CHILD, _EMPTY, _WAIT, _RECORD, _SIGNAL, _SEMA_WAIT, _ALLOC, _FREE, _BATCH, _CONDITIONAL = range(14)
_SAFE = {_HOST, _EMPTY, _WAIT, _RECORD, _SIGNAL, _SEMA_WAIT, _ALLOC, _FREE}  # nodes holding no device address of a tensor they read
_DEVICE, _UNIFIED = 2, 4  # CUmemorytype of a device address in a copy
_lib = None  # None: not loaded yet, False: unavailable, else the driver library


class _KernelParams(ctypes.Structure):  # CUDA_KERNEL_NODE_PARAMS_v2
    _fields_ = [("func", ctypes.c_void_p), ("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint), ("gridDimZ", ctypes.c_uint), ("blockDimX", ctypes.c_uint),
                ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint), ("sharedMemBytes", ctypes.c_uint), ("kernelParams", ctypes.POINTER(ctypes.c_void_p)),
                ("extra", ctypes.POINTER(ctypes.c_void_p)), ("kern", ctypes.c_void_p), ("ctx", ctypes.c_void_p)]


class _MemsetParams(ctypes.Structure):  # CUDA_MEMSET_NODE_PARAMS
    _fields_ = [("dst", ctypes.c_uint64), ("pitch", ctypes.c_size_t), ("value", ctypes.c_uint), ("elementSize", ctypes.c_uint), ("width", ctypes.c_size_t),
                ("height", ctypes.c_size_t)]


class _Memcpy3D(ctypes.Structure):  # CUDA_MEMCPY3D
    _fields_ = [("srcXInBytes", ctypes.c_size_t), ("srcY", ctypes.c_size_t), ("srcZ", ctypes.c_size_t), ("srcLOD", ctypes.c_size_t), ("srcMemoryType", ctypes.c_int),
                ("srcHost", ctypes.c_void_p), ("srcDevice", ctypes.c_uint64), ("srcArray", ctypes.c_void_p), ("reserved0", ctypes.c_void_p), ("srcPitch", ctypes.c_size_t),
                ("srcHeight", ctypes.c_size_t), ("dstXInBytes", ctypes.c_size_t), ("dstY", ctypes.c_size_t), ("dstZ", ctypes.c_size_t), ("dstLOD", ctypes.c_size_t),
                ("dstMemoryType", ctypes.c_int), ("dstHost", ctypes.c_void_p), ("dstDevice", ctypes.c_uint64), ("dstArray", ctypes.c_void_p), ("reserved1", ctypes.c_void_p),
                ("dstPitch", ctypes.c_size_t), ("dstHeight", ctypes.c_size_t), ("WidthInBytes", ctypes.c_size_t), ("Height", ctypes.c_size_t), ("Depth", ctypes.c_size_t)]


class _ConditionalParams(ctypes.Structure):  # CUDA_CONDITIONAL_NODE_PARAMS
    _fields_ = [("handle", ctypes.c_uint64), ("type", ctypes.c_int), ("size", ctypes.c_uint), ("graph_out", ctypes.POINTER(ctypes.c_void_p)), ("ctx", ctypes.c_void_p)]


class _NodeParams(ctypes.Structure):  # CUgraphNodeParams: type, reserved, a union of 29 long longs, reserved
    _fields_ = [("type", ctypes.c_int), ("reserved0", ctypes.c_int * 3), ("union", ctypes.c_longlong * 29), ("reserved2", ctypes.c_longlong)]


def _driver():
    global _lib
    if _lib is None:
        _lib = False
        if torch.version.cuda is None or not torch.cuda.is_available():
            return False
        try:
            lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        except OSError:
            return False
        version = ctypes.c_int()
        if lib.cuDriverGetVersion(ctypes.byref(version)) or version.value < 12040:  # cuFuncGetParamInfo
            return False
        p, size = ctypes.c_void_p, ctypes.c_size_t
        signatures = {"cuGraphGetNodes": [p, p, ctypes.POINTER(size)], "cuGraphNodeGetType": [p, ctypes.POINTER(ctypes.c_int)],
                      "cuGraphKernelNodeGetParams_v2": [p, ctypes.POINTER(_KernelParams)], "cuGraphKernelNodeSetParams_v2": [p, ctypes.POINTER(_KernelParams)],
                      "cuFuncGetParamInfo": [p, size, ctypes.POINTER(size), ctypes.POINTER(size)], "cuKernelGetFunction": [ctypes.POINTER(p), p],
                      "cuGraphChildGraphNodeGetGraph": [p, ctypes.POINTER(p)], "cuGraphNodeGetParams": [p, ctypes.POINTER(_NodeParams)],
                      "cuGraphMemsetNodeGetParams": [p, ctypes.POINTER(_MemsetParams)], "cuGraphMemsetNodeSetParams": [p, ctypes.POINTER(_MemsetParams)],
                      "cuGraphMemcpyNodeGetParams": [p, ctypes.POINTER(_Memcpy3D)], "cuGraphMemcpyNodeSetParams": [p, ctypes.POINTER(_Memcpy3D)],
                      "cuGraphClone": [ctypes.POINTER(p), p], "cuGraphDestroy": [p]}
        try:
            for name, arguments in signatures.items():
                getattr(lib, name).argtypes = arguments
        except AttributeError:  # a driver without one of these entry points
            return False
        _lib = lib
    return _lib


def available():
    """Whether graphs can be relocated here (a CUDA driver of 12.4 or later)."""
    return bool(_driver())


class _Map:
    """Old address ranges -> their new starts, for the addresses they contain."""

    def __init__(self, moves, *, include_unchanged=False):
        ranges = sorted((start, start + nbytes, new - start) for start, nbytes, new in moves if nbytes)
        merged = []
        for start, end, delta in ranges:  # overlapping ranges (views of one buffer) must move together
            if merged and start < merged[-1][1]:
                if merged[-1][2] != delta:
                    raise ValueError("overlapping tensors moved apart")
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end, delta])
        # A view that stayed put still constrains a move of its parent. Only discard it after checking aliases.
        self.ranges = merged if include_unchanged else [span for span in merged if span[2]]
        self.starts = [span[0] for span in self.ranges]

    def __call__(self, address):
        index = bisect.bisect_right(self.starts, address) - 1
        if index >= 0:
            start, end, delta = self.ranges[index]
            if address < end:
                return address + delta
        return None


def _nodes(lib, graph):
    count = ctypes.c_size_t()
    if lib.cuGraphGetNodes(graph, None, ctypes.byref(count)):
        return None
    nodes = (ctypes.c_void_p * count.value)()
    if count.value and lib.cuGraphGetNodes(graph, nodes, ctypes.byref(count)):
        return None
    return list(nodes)


def _function(lib, params):
    if params.func:
        return params.func
    function = ctypes.c_void_p()
    return function.value if params.kern and not lib.cuKernelGetFunction(ctypes.byref(function), params.kern) else None


def _kernel_name(lib, function):
    name = ctypes.c_char_p()
    if hasattr(lib, "cuFuncGetName") and not lib.cuFuncGetName(ctypes.byref(name), ctypes.c_void_p(function)):
        return name.value or b""
    return b""


def _kernel_patch(lib, node, remap):
    """The new parameters of a kernel node ((params, buffers kept alive), or () when none moved), None when they cannot be read."""
    params = _KernelParams()
    if lib.cuGraphKernelNodeGetParams_v2(node, ctypes.byref(params)):
        return None
    function = _function(lib, params)
    if function is None or not params.kernelParams:  # (the extra form: a packed buffer whose layout is not known)
        return None
    values, changed, index, name = [], 0, 0, None
    offset, size = ctypes.c_size_t(), ctypes.c_size_t()
    while True:
        status = lib.cuFuncGetParamInfo(function, index, ctypes.byref(offset), ctypes.byref(size))
        if status == 1:  # CUDA_ERROR_INVALID_VALUE at the end of the parameter list
            break
        if status or not size.value or not params.kernelParams[index]:
            return None
        raw = ctypes.string_at(params.kernelParams[index], size.value)
        updated = bytearray(raw)
        for word in range(0, len(raw) - 7, 8):
            value = int.from_bytes(raw[word:word + 8], "little")
            new = remap(value)
            if new is not None:
                if name is None:
                    name = _kernel_name(lib, function)
                kind = graph_arguments.classify(name, index, raw, word, value)
                if kind == graph_arguments.AMBIGUOUS:
                    return None
                if kind == graph_arguments.SCALAR:
                    continue
                updated[word:word + 8] = new.to_bytes(8, "little")
                changed += 1
        values.append(bytes(updated))
        index += 1
    if not changed:
        return ()
    buffers = [ctypes.create_string_buffer(value, max(len(value), 1)) for value in values]
    pointers = (ctypes.c_void_p * len(buffers))(*(ctypes.cast(buffer, ctypes.c_void_p).value for buffer in buffers))
    patched = _KernelParams.from_buffer_copy(params)
    patched.kernelParams, patched.extra = ctypes.cast(pointers, ctypes.POINTER(ctypes.c_void_p)), None
    return (patched, (buffers, pointers)), changed


def _collect(lib, graph, remap, patches, depth=0):
    """The patches of a graph and of the graphs it holds: [(kind, node, params, kept)]; the pointers rewritten, None when a node cannot be read."""
    nodes = _nodes(lib, graph)
    if nodes is None or depth > 8:
        return None
    rewritten = 0
    for node in nodes:
        kind = ctypes.c_int()
        if lib.cuGraphNodeGetType(node, ctypes.byref(kind)):
            return None
        kind = kind.value
        if kind == _KERNEL:
            found = _kernel_patch(lib, node, remap)
            if found is None:
                return None
            if found:
                (params, kept), changed = found
                patches.append((_KERNEL, node, params, kept))
                rewritten += changed
        elif kind == _MEMSET:
            params = _MemsetParams()
            if lib.cuGraphMemsetNodeGetParams(node, ctypes.byref(params)):
                return None
            new = remap(params.dst)
            if new is not None:
                params.dst = new
                patches.append((_MEMSET, node, params, None))
                rewritten += 1
        elif kind == _MEMCPY:
            params = _Memcpy3D()
            if lib.cuGraphMemcpyNodeGetParams(node, ctypes.byref(params)):
                return None
            changed = 0
            for side in ("src", "dst"):
                if getattr(params, side + "MemoryType") in (_DEVICE, _UNIFIED):
                    new = remap(getattr(params, side + "Device"))
                    if new is not None:
                        setattr(params, side + "Device", new)
                        changed += 1
            if changed:
                patches.append((_MEMCPY, node, params, None))
                rewritten += changed
        elif kind == _CHILD:
            child = ctypes.c_void_p()
            if lib.cuGraphChildGraphNodeGetGraph(node, ctypes.byref(child)):
                return None
            found = _collect(lib, child.value, remap, patches, depth + 1)
            if found is None:
                return None
            rewritten += found
        elif kind == _CONDITIONAL:
            params = _NodeParams()
            if lib.cuGraphNodeGetParams(node, ctypes.byref(params)):
                return None
            conditional = _ConditionalParams.from_buffer(params.union)
            for body in range(conditional.size):
                found = _collect(lib, conditional.graph_out[body], remap, patches, depth + 1)
                if found is None:
                    return None
                rewritten += found
        elif kind not in _SAFE:  # batched memory operations and kinds added later: not read here
            return None
    return rewritten


@lru_cache(maxsize=1)
def _native_library():
    if os.environ.get("MMGP_GRAPH_NATIVE_RELOCATE", "1") == "0" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None
    if sys.platform == "win32":
        suffix = "win_amd64.dll"
    elif sys.platform.startswith("linux"):
        suffix = f"linux_{platform.machine().lower()}.so"
    else:
        return None
    try:
        return ctypes.CDLL(os.path.join(os.path.dirname(__file__), "allocator", "graph_relocate_" + suffix))
    except OSError:
        return None


@lru_cache(maxsize=1)
def _native():
    """Optional native graph walker. The entry points match Driver in allocator/graph_relocate.cpp."""
    try:
        # Older helpers do not know every kind of rule: they would keep or move words that must decline.
        scan = _native_library().mmgp_relocate_clone_v3
        scan.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
        lib = _driver()
        names = ("cuGraphGetNodes", "cuGraphNodeGetType", "cuGraphKernelNodeGetParams_v2", "cuGraphKernelNodeSetParams_v2",
                 "cuKernelGetFunction", "cuFuncGetParamInfo", "cuGraphMemsetNodeGetParams", "cuGraphMemsetNodeSetParams",
                 "cuGraphMemcpyNodeGetParams", "cuGraphMemcpyNodeSetParams", "cuGraphNodeGetParams")
        entries = [ctypes.cast(getattr(lib, name), ctypes.c_void_p).value for name in names]
        entries.extend((ctypes.cast(getattr(lib, "cuFuncGetName", None), ctypes.c_void_p).value, ctypes.addressof(graph_arguments.RULES)))
        table = (ctypes.c_void_p * len(entries))(*entries)
    except (OSError, AttributeError):
        return None
    return scan, table


@lru_cache(maxsize=1)
def _patch_api():
    native = _native()
    if native is None:
        return None
    p = ctypes.c_void_p
    try:
        lib = _native_library()
        setter = _driver().cuGraphExecKernelNodeSetParams_v2
        make = lib.mmgp_patch_plan_v4
        make.argtypes = (p, p, p, p, ctypes.c_size_t, p, ctypes.POINTER(p), ctypes.POINTER(ctypes.c_int))
        apply = lib.mmgp_patch_exec_v1
        apply.argtypes = (p, p, p)
        destroy = lib.mmgp_patch_destroy_v1
        destroy.argtypes, destroy.restype = (p,), None
    except (OSError, AttributeError):
        return None
    return native[1], setter, make, apply, destroy, True


class PatchPlan:
    """One immutable recording's kernel arguments. Each binding owns just the current range starts."""
    def __init__(self, ranges, uses, pointer, nodes, apply, destroy, conditional=False):
        self.conditional = conditional
        self.spans = tuple((start, end) for start, end, _ in ranges)
        self.uses = tuple(uses)
        self.starts = (ctypes.c_uint64 * len(ranges))(*(start for start, _ in self.spans))
        self.pointer, self.nodes, self.apply = pointer, nodes, apply
        weakref.finalize(self, destroy, pointer)

    def bind(self, moves):
        if not moves:
            return self.starts
        try:
            ranges = _Map(moves, include_unchanged=True).ranges
        except ValueError:
            return None
        if len(ranges) != len(self.spans) or any((a, b) != span for (a, b, _), span in zip(ranges, self.spans)):
            return None
        return type(self.starts)(*(a + delta for a, _, delta in ranges))

    def moves(self, starts):
        return [(a, b - a, target) for (a, b), target, count in zip(self.spans, starts, self.uses) if count]


def patch_plan(graph, weights):
    """Scan all captured weight ranges once, including ranges that do not move on the first switch."""
    api = _patch_api()
    if api is None:
        return None
    table, setter, make, apply, destroy, supports_conditional = api
    ranges = _Map(((start, size, start) for start, size in weights), include_unchanged=True).ranges
    if not ranges:
        return None
    packed = (ctypes.c_uint64 * (3 * len(ranges)))(*(v for span in ranges for v in span))
    uses = (ctypes.c_size_t * len(ranges))()
    pointer = ctypes.c_void_p()
    conditional = ctypes.c_int()
    extra = (ctypes.byref(conditional),) if supports_conditional else ()
    nodes = make(table, setter, graph, packed, len(ranges), uses, ctypes.byref(pointer), *extra)
    if nodes:
        return PatchPlan(ranges, uses, pointer, nodes, apply, destroy, bool(conditional.value))
    return None


def relocated(graph, moves):
    """A copy of the template graph (a cudaGraph_t handle, unchanged) rewritten for moves [(old start, bytes, new start)], and the number of
    addresses rewritten; None when the graph cannot be copied or read whole. The caller destroys the copy (destroy). The old ranges must be
    addresses the graph was captured with: memory alive during its capture, which no other pointer of the graph can be in (ranges a graph was
    moved to by an earlier relocation may hold its own buffers' addresses)."""
    lib = _driver()
    copy = ctypes.c_void_p()
    if not lib or lib.cuGraphClone(ctypes.byref(copy), graph):
        return None
    try:
        native = _native()
        if native is not None:
            moves = tuple(moves)  # the fallback may need to iterate a second time
            try:
                ranges = _Map(moves).ranges
            except ValueError:
                lib.cuGraphDestroy(copy)
                return None
            scan, table = native
            packed = (ctypes.c_uint64 * (3 * len(ranges)))(*(v for span in ranges for v in span))
            count = scan(table, copy, packed, len(ranges)) if ranges else 0
            if count >= 0:
                return copy, count
            # The fast path edits a disposable clone as it scans. Start over on a clean copy for unsupported nodes.
            lib.cuGraphDestroy(copy)
            copy = ctypes.c_void_p()
            if lib.cuGraphClone(ctypes.byref(copy), graph):
                return None
        count = relocate(copy, moves)
    except BaseException:
        destroy(copy)
        raise
    if count is None:
        destroy(copy)
        return None
    return copy, count


def references(graph, ranges):
    """Whether the template graph (a cudaGraph_t handle, unchanged) reads an address in ranges [(start, bytes)]: kernel parameters,
    memset and memcpy nodes, child and conditional graphs; None when it cannot be read whole."""
    lib = _driver()
    if not lib:
        return None
    # Merge nested views too: a lookup past the end of the last view can still be inside its parent.
    remap = _Map(((start, nbytes, start) for start, nbytes in ranges), include_unchanged=True)
    found = _collect(lib, graph, remap, [])
    return None if found is None else found > 0


def destroy(graph):
    """Destroys a graph made by relocated."""
    _driver().cuGraphDestroy(graph)


def relocate(graph, moves):
    """Rewrites the template graph (a cudaGraph_t handle) in place for moves [(old start, bytes, new start)]: the number of addresses rewritten,
    or None when the graph cannot be read whole (nothing is changed then). The old ranges must be addresses the graph was captured with (see
    relocated)."""
    lib = _driver()
    if not lib:
        return None
    try:
        remap = _Map(moves)
    except ValueError:
        return None
    if not remap.ranges:
        return 0
    patches = []
    rewritten = _collect(lib, graph, remap, patches)
    if rewritten is None:
        return None
    setters = {_KERNEL: lib.cuGraphKernelNodeSetParams_v2, _MEMSET: lib.cuGraphMemsetNodeSetParams, _MEMCPY: lib.cuGraphMemcpyNodeSetParams}
    for kind, node, params, _ in patches:
        if setters[kind](node, ctypes.byref(params)):
            raise RuntimeError(f"[mmgp] CUDA graph relocation: a node could not be rewritten (kind {kind}) after it was read")
    return rewritten
