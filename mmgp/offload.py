# Copyright (c) 2024-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)

#

import torch
import gc
import bisect
import collections
import time
import functools
import sys
import os
import json
import inspect
import psutil
import builtins
import math
import re
import fnmatch
import traceback
from contextlib import contextmanager
from contextvars import ContextVar
from concurrent.futures import ThreadPoolExecutor, Future
import ctypes
import threading
import itertools
import weakref
import numpy
from accelerate import init_empty_weights
from tqdm import tqdm
from functools import wraps
import functools
import types
import inspect

from mmgp import safetensors2, runtime, row_views, pinned, memory_pressure, import_hooks
from .auto_preload import finished_input_block, single_pass_encoder
from .read_ahead import MAX_RANGES, COLD_PIECE, cold_ranges, prefetch_ranges
from . import read_ahead
from . import diagnostics, lora_schedule
from mmgp import __version__, profile_type
from .quant_router import (
    QLinearQuantoRouter,
    apply_pre_quantization,
    cache_quantization_for_file,
    checkpoint_linear_classes,
    detect_and_convert,
    detect_safetensors_format,
    sd_split_linear,
    split_linear_modules,
    split_fused_weights,
    get_extension_handler,
    normalize_extension_path,
)
from optimum.quanto import freeze,  qfloat8, qint2, qint4 , qint8, quantize, QModuleMixin, QLinear, QTensor,  quantize_module, register_qmodule
# support for Embedding module quantization that is not supported by default by quanto
@register_qmodule(torch.nn.Embedding)
class QEmbedding(QModuleMixin, torch.nn.Embedding):
    bias = None
    @classmethod
    def qcreate(cls, module, weights, activations = None, optimizer = None, device = None):
        module.bias = None
        return cls( module.num_embeddings, module.embedding_dim, module.padding_idx , module.max_norm, module.norm_type, module.scale_grad_by_freq, module.sparse, dtype=module.weight.dtype, device=device, weights=weights,
                    activations=activations, optimizer=optimizer, quantize_input=True)      
    @classmethod
    def from_module(cls, module, weights = None, activations = None, optimizer = None):
        qmodule = super().from_module(module, weights, activations, optimizer)
        if "embed_scale" in module._buffers:
            qmodule.register_buffer("embed_scale", module._buffers["embed_scale"], persistent="embed_scale" not in module._non_persistent_buffers_set)
        elif hasattr(module, "embed_scale"):
            qmodule.embed_scale = module.embed_scale
        return qmodule
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output = torch.nn.functional.embedding( input, self.qweight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse )
        embed_scale = getattr(self, "embed_scale", None)
        if torch.is_tensor(embed_scale):
            embed_scale = embed_scale.to(device=output.device, dtype=output.dtype)
        return output if embed_scale is None else output * embed_scale



def _compiler_disabled(fn):
    """torch.compiler.disable() resolved at the first call after torch._dynamo has loaded: applied when the method is defined, it would load
    the compiler (with sympy and networkx) with mmgp. Before torch._dynamo loads nothing is compiling, and the method runs as it is."""
    disabled = None
    @wraps(fn)
    def wrapper(*args, **kwargs):
        nonlocal disabled
        if disabled is None:
            if "torch._dynamo" not in sys.modules:
                return fn(*args, **kwargs)
            disabled = torch._dynamo.disable(fn)
        return disabled(*args, **kwargs)
    return wrapper


def cudacontext(device):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with torch.device(device):
                return func(*args, **kwargs)
        return wrapper
    return decorator

    return _orig_get_parameter_device(parameter)

def _patch_transformers_device(mu):
    # a module's _force_device is its device (applied when transformers loads modeling_utils: importing it here would load most of transformers)
    if hasattr(mu, "get_parameter_device"): # Transfomers v4
        _orig_get_parameter_device = mu.get_parameter_device
        def _patched_get_parameter_device(parameter):
            forced = getattr(parameter, "_force_device", None)
            if forced is not None:
                return torch.device(forced)
            return _orig_get_parameter_device(parameter)
        mu.get_parameter_device = _patched_get_parameter_device
    _orig_device = mu.ModuleUtilsMixin.device.fget # Transfomers v5
    def _device(self):
        forced = getattr(self, "_force_device", None)
        if forced is not None:
            return torch.device(forced)
        return _orig_device(self)
    mu.ModuleUtilsMixin.device = property(_device)

import_hooks.after_import("transformers.modeling_utils", _patch_transformers_device)


shared_state = {}

def get_cache(cache_name):
    all_cache = shared_state.get("_cache",  None)
    if all_cache is None:
        all_cache = {}
        shared_state["_cache"]=  all_cache
    cache = all_cache.get(cache_name, None)
    if cache is None:
        cache = {}
        all_cache[cache_name] = cache
    return cache

def clear_caches():
    all_cache = shared_state.get("_cache",  None)
    if all_cache is not None:
        all_cache.clear()


mmm = safetensors2.mmm

default_verboseLevel = 1

ONE_MB =  1048576
sizeofhalffloat = torch.bfloat16.itemsize
sizeofint8 = torch.int8.itemsize

physical_memory= psutil.virtual_memory().total # the RAM MMGP plans with: a RAM budget's when one is set (virtual_gpu.install_ram)
from . import virtual_gpu
machine_memory = virtual_gpu.ram_state.get("machine", physical_memory) # the machine's RAM, of which the reserved RAM may take a share

class clock:
    def __init__(self):
        self.start_time = 0
        self.end_time = 0

    @classmethod
    def start(cls):
        self = cls()        
        self.start_time =time.time()
        return self        

    def stop(self):
        self.stop_time =time.time()  

    def time_gap(self):
        return self.stop_time - self.start_time
    
    def format_time_gap(self):
        return f"{self.stop_time - self.start_time:.2f}s"

# useful functions to move a group of tensors (to design custom offload patches)
def move_tensors(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    elif isinstance(obj, dict):
        _dict = {}
        for k, v in obj.items():
            _dict[k] = move_tensors(v, device)
        return _dict
    elif isinstance(obj, list):
        _list = []
        for v in obj:
            _list.append(move_tensors(v, device))
        return _list
    else:
        raise TypeError("Tensor or list / dict of tensors expected")
def _get_module_name(v):
    return v.__module__.lower()


def _compute_verbose_level(level):
    if level <0:        
        level = safetensors2.verboseLevel = default_verboseLevel
    safetensors2.verboseLevel = level
    return level

def _get_perc_reserved_mem_max(perc_reserved_mem_max = 0):
    perc_reserved_mem_max = float(perc_reserved_mem_max or 0)
    if perc_reserved_mem_max <=0:
        perc_reserved_mem_max = float(os.getenv("perc_reserved_mem_max", 0) or 0)

    if perc_reserved_mem_max <= 0: # a shared-memory GPU's VRAM is memory of its own: the RAM backs nothing of it (RTX Spark: 77 % of it locked, the driver refusing nothing)
        perc_reserved_mem_max = 0.40 if os.name == 'nt' and not runtime.shared_memory() else 0.6
    return perc_reserved_mem_max
    
def _get_max_reservable_memory(perc_reserved_mem_max = 0):
    # a share of the machine's RAM (a safeguard: the system needs the rest), within a RAM budget
    return min(perc_reserved_mem_max * machine_memory, physical_memory)

def _detect_main_towers(model, min_floors = 5, extra_towers = ()):
    cur_blocks_prefix = None
    towers_modules= []
    towers_names= []

    floors_modules= []
    tower_name = None


    for submodule_name, submodule in model.named_modules():  

        if submodule_name=='':
            continue

        if cur_blocks_prefix != None:
            if submodule_name.startswith(cur_blocks_prefix):
                depth_prefix = cur_blocks_prefix.split(".")
                depth_name = submodule_name.split(".")
                level  =  depth_name[len(depth_prefix)-1]                        
                pre , num = _extract_num_from_str(level)

                if num != cur_blocks_seq: 
                    floors_modules.append(submodule)

                cur_blocks_seq = num
            else:
                if len(floors_modules) >= min_floors or floors_modules and tower_name.rstrip(".") in extra_towers:
                    towers_modules += floors_modules
                    towers_names.append(tower_name)
                tower_name = None
                floors_modules= []
                cur_blocks_prefix, cur_blocks_seq = None, -1

        if cur_blocks_prefix == None:
            pre , num = _extract_num_from_str(submodule_name)
            if isinstance(submodule, (torch.nn.ModuleList)):  
                cur_blocks_prefix, cur_blocks_seq = pre + ".",  -1
                tower_name = submodule_name + "." 
            elif num >=0:
                cur_blocks_prefix, cur_blocks_seq = pre, num
                tower_name = submodule_name[ :-1]  
                floors_modules.append(submodule)

    if len(floors_modules) >= min_floors or floors_modules and tower_name.rstrip(".") in extra_towers:
        towers_modules += floors_modules
        towers_names.append(tower_name)

    return towers_names, towers_modules



def _get_model(model_path):
    if os.path.isfile(model_path):
        return model_path
    
    from pathlib import Path
    _path = Path(model_path).parts
    _filename = _path[-1]
    _path = _path[:-1]
    if len(_path)<=1:
        raise Exception("file not found")
    else:
        try:
            from huggingface_hub import  hf_hub_download #snapshot_download,    
            repoId=  os.path.join(*_path[0:2] ).replace("\\", "/")

            if len(_path) > 2:
                _subfolder = os.path.join(*_path[2:] )
                model_path = hf_hub_download(repo_id=repoId,  filename=_filename,  subfolder=_subfolder)
            else:
                model_path = hf_hub_download(repo_id=repoId,  filename=_filename)
        except:
           model_path = None 
    return model_path



def _remove_model_wrapper(model):
    if not model._modules is None:
        if len(model._modules)!=1:
            return model
    sub_module = model._modules[next(iter(model._modules))]
    if hasattr(sub_module,"config") or hasattr(sub_module,"base_model"):
        return sub_module
    return model  

 

def _move_to_pinned_tensor(source_tensor, big_tensor, offset, length, copier=None):
    dtype= source_tensor.dtype
    shape = source_tensor.shape
    if not source_tensor.is_contiguous(): # copied in place, without the contiguous intermediate a reshape would make
        t = big_tensor[offset: offset + length].view(dtype).view(shape)
        t.copy_(source_tensor)
        return t
    if len(shape) > 0 :
        t = source_tensor.view(torch.uint8)
        t = torch.reshape(t, (length,))
    else:
        # Preserve raw bytes for 0-dim tensors (scalar buffers like embed_scale).
        t = source_tensor.view(1).view(torch.uint8)
        t = torch.reshape(t, (length,))
    # magic swap !
    if copier is None:
        big_tensor[offset: offset + length] = t 
    else:
        copier.copy(big_tensor.data_ptr() + offset, t, length)
    t = big_tensor[offset: offset + length]
    t = t.view(dtype)
    t = torch.reshape(t, shape)
    return t

class _PinningMemoryError(RuntimeError):
    """Allocation or host-registration failure, distinct from loading callbacks and copy errors."""


def _transpose_to(dst, source):
    """source (rows, columns) written as (columns, rows) at the address dst. By tiles that stay in the cache, about 1.6x faster than column by
    column. numpy releases the GIL while it copies; a PyTorch copy here would start a thread team per call."""
    rows, columns = source.shape
    integers = {1: torch.uint8, 2: torch.uint16, 4: torch.uint32}[source.element_size()]
    array = source.view(integers).numpy()
    buffer = (ctypes.c_char * (rows * columns * array.itemsize)).from_address(dst)
    out = numpy.ndarray((columns, rows), dtype=array.dtype, buffer=buffer)
    for row in range(0, rows, 4096):
        part = array[row:row + 4096]
        for column in range(0, columns, 64):
            out[column:column + 64, row:row + 4096] = part[:, column:column + 64].T


class _PinningCopier:
    # Copies a model into its pinned blocks on several threads while the next blocks are allocated. Each block's copies are awaited
    # before the block two allocations later, which reports the block as pinned. A source is released as soon as it is copied, which
    # frees its RAM if it is not mapped from a file.
    def __init__(self):
        self.device = torch.cuda.current_device()
        self.executor = ThreadPoolExecutor(max_workers=_staging_copy_threads(), thread_name_prefix="mmgp_pinning", initializer=torch.cuda.set_device, initargs=(self.device,))
        self.blocks = collections.OrderedDict()
        self.lock_guard = threading.Lock()

    def copy(self, dst, source, length):
        futures = self.blocks[next(reversed(self.blocks))]
        holder, left = [source], [(length + STAGING_CHUNK_SIZE - 1) // STAGING_CHUNK_SIZE]
        # a source mapped from a checkpoint: its pages leave the working set once copied, rather than when its whole view of the file is
        # released (the end of the pinning, or never if a part of the view is not pinned). A page it shares with a source copied later comes
        # back and leaves again with that one
        mapped = _mapped_pages([(source.data_ptr(), length)])
        def copied(_):
            with self.lock_guard:
                left[0] -= 1
                done = left[0] == 0
            if done:
                holder.clear()
                if mapped:
                    _drop_mapped_pages(mapped)
        for offset in range(0, length, STAGING_CHUNK_SIZE):
            future = self.executor.submit(ctypes.memmove, dst + offset, source.data_ptr() + offset, min(STAGING_CHUNK_SIZE, length - offset))
            future.add_done_callback(copied)
            futures.append(future)

    def transpose(self, dst, source):
        # source (rows, columns) written as (columns, rows) at dst, on a copy thread: a joined LoRA factor, read once and copied once
        length = source.numel() * source.element_size()
        cold = cold_ranges([(source.data_ptr(), length)])
        if cold:
            prefetch_ranges(cold)
        mapped = _mapped_pages([(source.data_ptr(), length)])

        def transposed():
            _transpose_to(dst, source)
            if mapped:
                _drop_mapped_pages(mapped)
        self.blocks[next(reversed(self.blocks))].append(self.executor.submit(transposed))

    def start_block(self, block_no):
        self.blocks[block_no] = []

    def wait(self, keep=0):
        done = []
        while len(self.blocks) > keep:
            block_no, futures = self.blocks.popitem(last=False)
            for future in futures:
                future.result()
            done.append(block_no)
        return done

    def lock(self, block, owner):
        # locks a filled block of normal RAM in place, from a copy thread so that a failure leaves no CUDA error pending in the main thread
        owner.registration = pinned.Registration(owner.base, block.data_ptr(), block.numel(), self.device, flags=MODEL_REGISTER_FLAGS, kind="model")
        self.lock_error = self.executor.submit(owner.registration.register).result()
        return owner.registration.registered

    def close(self):
        try:
            self.wait()
        finally:
            self.executor.shutdown()


_spare_buffers = [] # shared-memory GPU: (bytes, tensor, owner) of the locked buffers whose blocks went back to VRAM, kept locked for the next
# blocks moving out of VRAM: locking new RAM costs from 10 ms to 0.5 s per 200 MB (when Windows must first find the RAM), unlocking waits
# for all the GPU work queued, against 5 to 10 ms for the copy into a spare. A spare is a whole buffer or a piece of one: a larger buffer is
# split between smaller blocks (two 200 MB blocks of a language model in the 465 MB buffer of a text encoder's block) and its pieces merge
# back as they are freed (owner.pieces: the pieces of a buffer, in use or spare). They count in the reserved RAM (pinned.total_bytes), and
# only whole buffers are unlocked: released first when it or the RAM is short (_release_spares), trimmed at parks and releases (_trim_spares)

SPARE_SPLIT_MIN = 64 << 20 # a spare larger than a block by this much is split: the block takes its start, the rest stays a spare

def _pieces(owner):
    return getattr(owner, "pieces", 1)

def _piece(owner, start, nbytes):
    # the tensor of nbytes of a locked buffer from start (bytes from the buffer's beginning)
    return torch.from_numpy(owner)[start:start + nbytes]

def _offset(spare):
    return spare[1].data_ptr() - spare[2].ctypes.data

def _drop_spare(spare):
    # by identity: list.remove compares tuples, and the tensors of two spares of the same size cannot be compared
    del _spare_buffers[next(index for index, other in enumerate(_spare_buffers) if other is spare)]

def _find_spare(nbytes, whole=False):
    # the smallest spare of nbytes or more (whole: only whole buffers, for a block that may be unlocked alone), None if there is none
    return builtins.min((spare for spare in _spare_buffers if nbytes <= spare[0] and (not whole or _pieces(spare[2]) == 1)), key=lambda spare: spare[0], default=None)

def _take_spare(nbytes, split=True):
    # (bytes, tensor, owner) of a spare for nbytes, split when it is larger by SPARE_SPLIT_MIN (split False: a whole buffer, never split, for
    # a block holding weights made at load, which is unlocked rather than freed when it leaves reserved RAM). None if there is none. No
    # unlock to make room for new RAM, which would wait for all the GPU work queued (a load's transfers) and block the other threads
    found = _find_spare(nbytes, whole=not split)
    if found is None:
        return None
    _drop_spare(found)
    if split and found[0] - nbytes >= SPARE_SPLIT_MIN:
        owner, start = found[2], _offset(found)
        owner.pieces = _pieces(owner) + 1
        _spare_buffers.append((found[0] - nbytes, _piece(owner, start + nbytes, found[0] - nbytes), owner))
        return nbytes, _piece(owner, start, nbytes), owner
    return found

def _give_spare(nbytes, tensor, owner):
    # a buffer or a piece back among the spares, merged with the spare pieces of its buffer next to it
    start = original = tensor.data_ptr() - owner.ctypes.data
    merged = True
    while merged and _pieces(owner) > 1:
        merged = False
        for other in _spare_buffers:
            if other[2] is owner and (_offset(other) + other[0] == start or start + nbytes == _offset(other)):
                _drop_spare(other)
                start, nbytes, merged = builtins.min(start, _offset(other)), nbytes + other[0], True
                owner.pieces -= 1
                break
    _spare_buffers.append((nbytes, tensor if start == original and nbytes == tensor.numel() else _piece(owner, start, nbytes), owner))

def _laid_out(items):
    # items of a pinned buffer laid out from 0 at 256-byte offsets (as offload._plan_block_buffer): new item lists, and the page-rounded bytes
    out, offset = [], 0
    for p, names, _, sources, followers in items:
        offsets = []
        for source in sources:
            offset = -(-offset // 256) * 256
            offsets.append(offset)
            offset += source.numel() * source.element_size()
        out.append([p, names, offsets, sources, followers])
    return out, -(-offset // pinned.PAGE) * pinned.PAGE

def _records_on_spares(planned):
    # a block leaving VRAM for the first time: its items packed into the spare buffers on hand (the largest items first, each into the first
    # spare with room, the largest spares first), one record per spare used, the items left in one record on new RAM. A 465 MB block of a
    # text encoder then takes the 200-240 MB buffers that the blocks of a language model coming back to VRAM just left, instead of locking
    # new RAM (80 to 660 ms per block). [planned] when one spare holds it whole, or the spares would take less than SPARE_SPLIT_MIN of it
    if not _spare_buffers or _find_spare(planned.nbytes) is not None:
        return [planned]
    bins, left = [(capacity, []) for capacity in sorted((spare[0] for spare in _spare_buffers), reverse=True)], []
    for item in sorted(planned.items, key=lambda item: -builtins.sum(source.numel() * source.element_size() for source in item[3])):
        target = next((group for capacity, group in bins if _laid_out(group + [item])[1] <= capacity), None)
        (left if target is None else target).append(item)
    groups = [group for _, group in bins if group]
    if builtins.sum(_laid_out(group)[1] for group in groups) < SPARE_SPLIT_MIN:
        return [planned] # too little of it in spares to be worth a record of their own
    return [_PinnedBuffer.planned(*_laid_out(group)) for group in groups + ([left] if left else [])]

def _records_apart(planned, private):
    # a block leaving VRAM for the first time: its weights made at load (private: its offload.vram_only items, their only copy in VRAM) in a
    # buffer of their own, first, as pinning at load lays them out: unlocked in place when the block leaves reserved RAM, their RAM staying
    # theirs. Its checkpoint's weights packed into the spare buffers on hand (_records_on_spares), freed then. A few KB of the first (the H3
    # text encoder's) lock their own RAM rather than take a whole spare
    made = {id(p) for _, _, p, _ in private}
    groups = [[item for item in planned.items if (id(item[0]) in made) == own] for own in (True, False)]
    records = [_PinnedBuffer.planned(*_laid_out(groups[0]))] if groups[0] else []
    if records:
        records[0].spare = records[0].nbytes >= SPARE_SPLIT_MIN
    return records + (_records_on_spares(_PinnedBuffer.planned(*_laid_out(groups[1]))) if groups[1] else [])

def _new_reserved_bytes(records, whole=None):
    # the reserved RAM that filling records from VRAM adds: none for those a spare holds (counted in reserved RAM already), as _take_spare
    # gives them out (whole: the record that takes a whole spare buffer, never a piece)
    free, new = [(spare[0], _pieces(spare[2]) == 1) for spare in _spare_buffers], 0
    for record in records:
        split = record is not whole
        fitting = [entry for entry in free if record.spare and record.nbytes <= entry[0] and (split or entry[1])]
        if not fitting:
            new += record.nbytes
            continue
        entry = builtins.min(fitting)
        free.remove(entry)
        if split and entry[0] - record.nbytes >= SPARE_SPLIT_MIN:
            free.append((entry[0] - record.nbytes, False))
    return new

def _release_spares(fits=None):
    # the spare buffers go back to the system, the largest first, until fits() (all of them without it): the bytes released. A piece of a
    # buffer whose other pieces are in use stays: its buffer is unlocked whole
    released = 0
    for spare in sorted(_spare_buffers, key=lambda spare: -spare[0]):
        if fits is not None and fits():
            break
        if _pieces(spare[2]) > 1:
            continue
        _drop_spare(spare)
        spare[2].registration.close() # at a quiet point: unlocking waits for the GPU
        released += spare[0]
    return released

_move_timing = {"lock": None} # verbose 2: (allocation, locking) times of the new RAM of a block's move out of VRAM (None: a spare buffer)

SPARE_BUFFERS_MAX = 2 << 30 # the spare buffers kept while a model is parked: at least this much, more if the parked models need it to come back

def _trim_spares():
    # the release rules of the spare buffers, at a park or a release, where the GPU is idle (never between two moves: unlocking waits for the
    # GPU, including the transfers queued by a load): all of them when no offload object is parked (no block will leave VRAM for another
    # model's sake before a new park), else what the parked models will not need to come back. Locked RAM holding nothing is RAM no other
    # program can use
    if not _spare_buffers:
        return 0
    parked = [manager for manager in builtins.list(_managers) if manager.parked and manager.models is not None]
    if not parked:
        return _release_spares()
    # what the parked models need to come back: the blocks they read in place from reserved RAM move to VRAM, and the room they and their
    # work take there sends as much of the others out of VRAM, into spares (a cold buffer costs its lock plus a first GPU access, about
    # 30 ms each per 465 MB, against 5 ms for a copy into a spare). E.g. Deepy and H3 swap 2.8 GB one way, 1.9 GB the other
    keep = builtins.max(SPARE_BUFFERS_MAX, builtins.sum(builtins.sum(manager.blocks_of_modules_sizes[entry] for entry in manager.in_place_views)
                        + builtins.max((manager._work_room(model_id) for model_id in manager.active_models_ids), default=0) for manager in parked))
    return _release_spares(lambda: builtins.sum(spare[0] for spare in _spare_buffers) <= keep)

CACHE_GROWTH_MIN = 256 << 20 # a cache declared with runtime.reserved_cache grows by this much at least: each resize starts it empty and locks its RAM again
CACHE_SIZE_MAX = 4 << 30 # and to this size at most: shrinking it unlocks its RAM, which waits for the GPU work queued (25 GB: 3.7 s in a model's pass)

def _caches_of(manager=None):
    # (offload object, cache) of the caches declared with runtime.reserved_cache whose module an offload object manages (manager's only, with it)
    found = []
    for module_ref, cache_ref in builtins.list(runtime._reserved_caches):
        module, cache = module_ref(), cache_ref()
        owner = None if module is None or cache is None else runtime._owner(module)
        if owner is not None and (manager is None or owner[0] is manager):
            found.append((owner[0], cache))
    return found

def _shrink_caches(fits, caller):
    # shared-memory GPU, the lowest priority of reserved RAM: the caches grown into it go back to their base size until fits(), those of the
    # parked or idle objects (not in use) and the caller's (on its thread, at a quiet point). The bytes released
    released, shrunk = 0, {}
    for manager, cache in _caches_of():
        if fits():
            break
        if cache.reserved_bytes > cache.base_bytes and (manager is caller or manager.parked or not manager.active_models_ids):
            before = cache.reserved_bytes
            cache.resize(cache.base_bytes)
            released += before - cache.reserved_bytes
            count, total = shrunk.get(manager, (0, 0))
            shrunk[manager] = (count + 1, total + before - cache.reserved_bytes)
    for manager, (count, total) in shrunk.items():
        manager._trace(f"Reserved RAM short: {count} caches grown into it back to their base size ({total / ONE_MB:0.0f} MB released, lowest priority)")
    return released


class _PinnedBuffer:
    """A buffer of a model pinned for good (_pin_to_memory, with ranks): the tensors of one block (its rank), either all copied from a
    checkpoint mapping or all made at load. While its model does not run, the pinned pool of another offload object can take its room
    (_PinnedPool._reclaim_pinned):
    - checkpoint copies are freed, their tensors back on their views of the file (kept: their pages, out of the working set, cost no RAM),
      and filled again from them when the model loads (refill);
    - tensors made at load cannot be read again: they are only unlocked, their RAM staying the model's, and locked again (lock).
    items: [parameter, names of its inner tensors (None: a plain tensor), offsets in the buffer, sources (views of the file, mapped only),
    tied parameters that follow it]."""
    __slots__ = ("rank", "mapped", "tensor", "owner", "items", "nbytes", "state", "vram_only", "spare")

    def __init__(self, key, tensor, owner):
        (self.rank, self.mapped), self.tensor, self.owner, self.items, self.nbytes, self.state = key, tensor, owner, [], tensor.numel(), "locked"
        self.vram_only = None # shared-memory GPU, a parked block: its weights made at load (offload.vram_only), of which it holds the only copy
        self.spare = False # shared-memory GPU, a buffer made for a block moving out of VRAM: kept locked when freed, for the next one (_spare_buffers)

    @staticmethod
    def _repoint(item, tensors):
        p, names, _, _, followers = item
        for target in [p, *followers]:
            if names is None:
                target.data = tensors[0]
            else:
                _set_quantized_subtensors(target, dict(zip(names, tensors)))

    def free(self):
        # at a quiet point: unlocking waits for the GPU
        for item in self.items:
            self._repoint(item, item[3])
        self.release_buffer()
        self.state = "freed"

    def release_buffer(self):
        # its locked RAM goes: kept locked for the next block moving out of VRAM (spare), or unlocked
        if self.spare:
            _give_spare(self.nbytes, self.tensor, self.owner)
        else:
            self.owner.registration.close()
        self.tensor = self.owner = None

    def _locked_block(self, split=True):
        # (tensor, owner) of nbytes of locked RAM: a spare (no lock to pay; split: a piece of a larger one), else RAM locked now; None if refused
        spare = _take_spare(self.nbytes, split) if self.spare else None
        if spare is not None:
            self.nbytes = spare[0]
            _move_timing["lock"] = None # a spare: nothing to lock
            return spare[1], spare[2]
        started = time.perf_counter()
        try:
            tensor, owner = pinned.block(self.nbytes)
        except (MemoryError, RuntimeError):
            return None
        allocated = time.perf_counter()
        owner.registration = pinned.lock(owner.base, tensor.data_ptr(), self.nbytes, "model", MODEL_REGISTER_FLAGS)
        _move_timing["lock"] = (allocated - started, time.perf_counter() - allocated)
        return None if owner.registration is None else (tensor, owner)

    def unlock(self):
        self.owner.registration.close()
        self.state = "unlocked"

    def lock(self):
        registration = pinned.lock(self.owner.base, self.tensor.data_ptr(), self.nbytes, "model", MODEL_REGISTER_FLAGS)
        if registration is None:
            return False
        self.owner.registration, self.state = registration, "locked"
        return True

    @classmethod
    def deferred(cls, key, nbytes):
        """A buffer whose block is pinned at its first run instead of at load (offload._pin_ahead): its items laid out, no RAM taken until
        refill reads them, by the drive straight into it where they are not in RAM (read_ahead.fill)."""
        record = cls.__new__(cls)
        (record.rank, record.mapped), record.tensor, record.owner, record.items, record.nbytes, record.state = key, None, None, [], nbytes, "deferred"
        record.vram_only, record.spare = None, False
        return record

    def refill(self, helpers=None, *, pending=None):
        # helpers: threads that share the copies, which read the parts not in RAM by the drive where it can (read_ahead.fill)
        if self.spare: # a buffer made for a block moving out of VRAM: a spare, or RAM locked before the copy
            locked = self._locked_block()
            if locked is None:
                return False # its tensors stay on their sources
            tensor, owner = locked
            moved = [[_move_to_pinned_tensor(source, tensor, offset, source.numel() * source.element_size()) for source, offset in zip(item[3], item[2])] for item in self.items]
        else:
            tensor, owner = pinned.block(self.nbytes)
            copier = None if helpers is None else _FillCopier(helpers)
            moved = [[_move_to_pinned_tensor(source, tensor, offset, source.numel() * source.element_size(), copier) for source, offset in zip(item[3], item[2])] for item in self.items]
            if copier is not None:
                copier.flush() # the views above are filled now, before the buffer is locked and its parameters repointed
            owner.registration = pinned.lock(owner.base, tensor.data_ptr(), self.nbytes, "model", MODEL_REGISTER_FLAGS)
            if owner.registration is None:
                return False # its tensors stay on their views of the file
        if pending is None:
            for item, tensors in zip(self.items, moved):
                self._repoint(item, tensors)
        else:
            pending.extend(zip(self.items, moved))
        _drop_mapped_pages(_mapped_pages([(source.data_ptr(), source.numel() * source.element_size()) for item in self.items for source in item[3]]))
        self.tensor, self.owner, self.state = tensor, owner, "locked"
        return True

    @classmethod
    def planned(cls, items, nbytes):
        """A buffer for a block that has none (shared-memory GPU: a streamed block that VRAM cannot hold, read in place, its overflow; or a
        parked block leaving VRAM), its items laid out, filled from their sources (refill) or from VRAM (fill_from_vram); free() puts its
        parameters back on their sources (the views of the file, or RAM made at load)."""
        record = cls.__new__(cls)
        record.rank, record.mapped, record.tensor, record.owner, record.items, record.nbytes, record.state = 0, True, None, None, items, nbytes, "freed"
        record.vram_only, record.spare = None, True
        return record

    def fill_from_vram(self, vram, split=True):
        """Pinned from the VRAM copies of its tensors, vram: per item, the CUDA tensors of its inner names in order. A copy within the memory
        of a shared-memory GPU instead of a read of the file. split: it may take a piece of a larger spare buffer (not for weights made at
        load, unlocked alone when they leave reserved RAM). False if the RAM or the registration is refused."""
        locked = self._locked_block(split)
        if locked is None:
            return False
        tensor, owner = locked
        moved = []
        for item, sources in zip(self.items, vram):
            tensors = []
            for source, offset in zip(sources, item[2]):
                length = source.numel() * source.element_size()
                target = tensor[offset:offset + length]
                target.copy_(source.reshape(-1).view(torch.uint8)) # blocking: the RAM is read once the copy is done
                tensors.append(target.view(source.dtype).view(source.shape))
            moved.append(tensors)
        for item, tensors in zip(self.items, moved):
            self._repoint(item, tensors)
        self.tensor, self.owner, self.state = tensor, owner, "locked"
        return True


class _FillCopier:
    """The copier of _move_to_pinned_tensor for a buffer filled from its checkpoint views (_PinnedBuffer.refill): it collects the copies,
    then flush() makes them together. The parts a drive must read are read by it straight into the buffer, all requests in flight at once
    (read_ahead.split_reads, where its drive is read directly); the rest is copied by the helpers (_staging_copy_threads of them, as the
    pinning at load: copies from a mapping wait on page faults more than on the RAM), what a drive must read of it read ahead in large
    requests across the tensors (_copy_runs), the pages of the mapping dropped as they are copied. Tensor by tensor, the drive would wait at
    the end of each one."""

    def __init__(self, helpers):
        self.helpers, self.copies, self.sources = helpers, [], []

    def copy(self, dst, source, length):
        self.copies.append((dst, source.data_ptr(), length))
        self.sources.append(source)  # alive until copied

    def flush(self):
        rest, _ = read_ahead.split_reads(self.copies, True, False, True)  # locked RAM keeps them, not the file cache: what is in it is read from it
        if rest:
            _copy_runs(0, [(src, nbytes, dst, None) for dst, src, nbytes in sorted(rest, key=lambda copy: copy[1])], self.helpers, threads=_staging_copy_threads(), drop=True)
        self.copies, self.sources = [], []


class _InPlaceDemotion:
    """memory_pressure client of an offload object on a shared-memory GPU while its models run: its blocks in VRAM move to reserved RAM,
    read in place from there (offload._demote_to_reserved), on the thread that runs them; parked, reclaim_parked moves them first."""

    def __init__(self, manager):
        self.manager = weakref.ref(manager)

    def on_pressure(self, need, parked=False):
        manager = self.manager()
        if parked or manager is None or manager.models is None or threading.get_ident() != manager.in_place_thread:
            return 0
        return manager._demote_to_reserved(need, running=True)


class _ReadAheadPinningCopier(_PinningCopier):
    # Copies in batches of COLD_PIECE (small tensors included): the parts of a batch that a drive must read are read ahead in large requests
    # before its copies are submitted, at most two batches ahead of the copy threads, which would fault them in 64 KiB reads. A batch found in
    # RAM is submitted at once.
    def __init__(self):
        super().__init__()
        self.buffered, self.outstanding = collections.deque(), collections.deque()
        self.buffered_bytes = 0

    def _flush(self):
        if self.buffered and not read_ahead.mapped_copies():  # the test switch: through the file cache, nothing copied from the mapping
            left = {src for _, src, _ in read_ahead.split_reads([(dst, source.data_ptr(), count) for dst, source, count in self.buffered], False, False)[0]}
            self.buffered = collections.deque(item for item in self.buffered if item[1].data_ptr() in left)
        if not self.buffered:
            self.buffered_bytes = 0
            return
        cold = cold_ranges([(source.data_ptr(), count) for _, source, count in self.buffered])
        if cold:
            while len(self.outstanding) > 1:
                for future in self.outstanding.popleft():
                    future.result()
            prefetch_ranges(cold)
        futures = self.blocks[next(reversed(self.blocks))]
        first = len(futures)
        while self.buffered:
            dst, source, count = self.buffered.popleft()
            super().copy(dst, source, count)
            del source
        if cold:
            self.outstanding.append(futures[first:])
        self.buffered_bytes = 0

    def copy(self, dst, source, length):
        offset = 0
        while offset < length:
            count = min(COLD_PIECE - self.buffered_bytes, length - offset)
            self.buffered.append((dst + offset, source[offset:offset + count], count))
            self.buffered_bytes += count
            offset += count
            if self.buffered_bytes == COLD_PIECE or len(self.buffered) >= MAX_RANGES:
                self._flush()

    def start_block(self, block_no):
        self._flush()
        super().start_block(block_no)

    def wait(self, keep=0):
        self._flush()
        done = super().wait(keep)
        while self.outstanding and builtins.all(future.done() for future in self.outstanding[0]):
            self.outstanding.popleft()
        return done

    def close(self):
        try:
            super().close()
        finally:
            self.outstanding.clear()


def _safetensors_load_file(file_path, writable_tensors = False, expert_rows=None):
    from collections import OrderedDict
    sd = OrderedDict()    

    with safetensors2.safe_open(file_path, framework="pt", device="cpu", writable_tensors =writable_tensors) as f:
        if expert_rows and not writable_tensors and read_ahead._native_cache and read_ahead.direct_mode() == "auto":
            from .checkpoint_rows import load_rows
            rows = load_rows(f, expert_rows)
            if rows is not None:
                return rows, f.metadata()
        for k in f.keys():
            sd[k] = f.get_tensor(k)
        metadata = f.metadata()

    return sd, metadata

def _force_load_buffer(p):
    # To do : check if buffer was persistent and transfer state, or maybe swap keep already this property ?
    q = _make_buffer(p.clone())
    torch.utils.swap_tensors(p, q)
    del q

def _force_load_parameter(p):
    q = _make_parameter(p.clone(), requires_grad=p.requires_grad)
    torch.utils.swap_tensors(p, q)
    del q

def _make_buffer(tensor):
    if torch.is_inference_mode_enabled():
        with torch.inference_mode(False):
            return torch.nn.Buffer(tensor)
    return torch.nn.Buffer(tensor)

def _make_parameter(tensor, requires_grad=False):
    if torch.is_inference_mode_enabled():
        with torch.inference_mode(False):
            return torch.nn.Parameter(tensor, requires_grad=requires_grad)
    return torch.nn.Parameter(tensor, requires_grad=requires_grad)

_graph_serials = itertools.count(1)

_graph_serial_tensors = weakref.WeakValueDictionary()  # serial -> its tensor while alive (graphs kept between generations)

def _graph_serial(tensor):
    # a number given once to a tensor object, never reused: the CUDA graph keys of the blocks name their tensors by it
    serial = tensor.__dict__.get("_mm_graph_serial", None)
    if serial is None:
        serial = tensor._mm_graph_serial = next(_graph_serials)
        _graph_serial_tensors[serial] = tensor
    return serial

def _graph_weights_alive(weights_key):
    # the tensors a weights key of _graph_weights_key names are all alive: its graphs may replay again
    return builtins.all(serial is None or serial in _graph_serial_tensors for serial in weights_key[0])

_placement_generation = 0  # counts the tensors MMGP installed in modules (blocks loaded or unloaded): weights keys that depend only on them

def _learned_successor(history, entry_name=None):
    # the block expected after the end of a tower, entry_name having just come after it: the one that came last, or, when the last two cycles of
    # its successors agree with a period of 2 to 4, the one that period gives (a CFG pair whose first pass alone runs the embedders, a head
    # run for each branch of a joint pass, a refiner at the last step of two)
    if entry_name is not None:
        history.append(entry_name)
    for period in (1, 2, 3, 4):
        if len(history) >= 2 * period and builtins.all(history[-i] == history[-i - period] for i in range(1, period + 1)):
            return history[-period]
    return history[-1] if history else None

def _install_tensor(module, name, tensor):
    # registers the way nn.Module._apply does: no wrapper object, no __setattr__ checks, and a buffer keeps its persistence
    global _placement_generation
    _placement_generation += 1
    if name in module._parameters:
        module._parameters[name] = tensor
    else:
        module._buffers[name] = tensor

def _copy_inner(source, target):
    # the plain tensors inside a tensor subclass (e.g. quantized: data and scales) copied into those of a tensor of the same class and layout
    if type(source) is torch.Tensor or not hasattr(source, "__tensor_flatten__"):  # also a subclass holding its own storage (as_subclass)
        target.as_subclass(torch.Tensor).copy_(source.as_subclass(torch.Tensor), non_blocking=True)
        return
    for name in source.__tensor_flatten__()[0]:
        _copy_inner(getattr(source, name), getattr(target, name))

def _unwrap_quantized_tensor(tensor):
    if hasattr(tensor, "_data") and torch.is_tensor(tensor._data):
        return tensor._data
    return tensor

def _qtensor_get_quantized_subtensors(self):
    subtensors = []
    if getattr(self, "_qtype", None) in (qint2, qint4):
        data = _unwrap_quantized_tensor(self._data)
        subtensors.append(("data", data))
        if hasattr(self, "_scale_shift") and self._scale_shift is not None:
            subtensors.append(("scale_shift", self._scale_shift))
        else:
            if hasattr(self, "_scale") and self._scale is not None:
                subtensors.append(("scale", self._scale))
            if hasattr(self, "_shift") and self._shift is not None:
                subtensors.append(("shift", self._shift))
        return subtensors

    if hasattr(self, "_data"):
        data = _unwrap_quantized_tensor(self._data)
        subtensors.append(("data", data))
    if hasattr(self, "_scale") and self._scale is not None:
        subtensors.append(("scale", self._scale))
    return subtensors

def _qtensor_set_quantized_subtensors(self, sub_tensors):
    if isinstance(sub_tensors, dict):
        sub_map = sub_tensors
    else:
        sub_map = {name: tensor for name, tensor in sub_tensors}

    data = sub_map.get("data", None)
    if data is not None:
        if hasattr(self, "_data") and hasattr(self._data, "_data") and torch.is_tensor(self._data._data):
            self._data._data = data
        else:
            self._data = data

    if getattr(self, "_qtype", None) in (qint2, qint4):
        if "scale_shift" in sub_map and sub_map["scale_shift"] is not None:
            self._scale_shift = sub_map["scale_shift"]
        else:
            if "scale" in sub_map and sub_map["scale"] is not None:
                self._scale = sub_map["scale"]
            if "shift" in sub_map and sub_map["shift"] is not None:
                self._shift = sub_map["shift"]
    else:
        if "scale" in sub_map and sub_map["scale"] is not None:
            self._scale = sub_map["scale"]

if not hasattr(QTensor, "get_quantized_subtensors"):
    QTensor.get_quantized_subtensors = _qtensor_get_quantized_subtensors
if not hasattr(QTensor, "set_quantized_subtensors"):
    QTensor.set_quantized_subtensors = _qtensor_set_quantized_subtensors

def _is_mapped(tensor):
    # a parameter kept in mapped RAM (runtime.map_in_ram, mapped.py): outside the blocks, the base, the budgets and the pinning
    return getattr(tensor, "_mm_mapped", False)

def _to_cpu(model):
    # model.to("cpu"), the mapped parameters (CUDA views of their RAM) left in place
    held = [(module, name, p) for module in model.modules() for name, p in module._parameters.items() if p is not None and _is_mapped(p)]
    for module, name, _ in held:
        module._parameters[name] = None
    try:
        return model.to("cpu")
    finally:
        for module, name, p in held:
            module._parameters[name] = p

def _cpu_modules(model):
    # The modules kept in RAM: those computed on the CPU (runtime.lookup_on_cpu) whose tensors are plain, a quantized table keeping the
    # GPU path of its qtype, whose kernels and rotations need not run on the CPU; and those that never run (runtime.unused). A tensor they
    # share with a module computed on the GPU would be moved there by its loads: an error, not a silent table in VRAM or a head run on the CPU.
    plain = lambda tensor: type(tensor.data) is torch.Tensor
    names = tuple(name for name, module in model.named_modules() if getattr(module, "_mm_unused", False)
                  or getattr(module, "_mm_on_cpu", False) and builtins.all(map(plain, itertools.chain(module.parameters(), module.buffers()))))
    if not names:
        return names
    cpu_objects = {id(module) for name in names for module in model.get_submodule(name).modules()}
    shared = {p.data_ptr() for name in names for p in model.get_submodule(name).parameters() if p.numel()}
    tied = [name for name, module in model.named_modules() if id(module) not in cpu_objects and any(plain(p) and p.data_ptr() in shared for p in module.parameters(recurse=False))]
    if tied:
        raise ValueError(f"Module(s) {tied} share the weights of a module kept in RAM: mark them with runtime.lookup_on_cpu or runtime.unused as well")
    return names

def _get_quantized_subtensors(p):
    getter = getattr(p, "get_quantized_subtensors", None)
    if getter is None:
        return None
    sub_tensors = getter()
    if not sub_tensors:
        return None
    if isinstance(sub_tensors, dict):
        sub_tensors = list(sub_tensors.items())
    out = []
    for name, tensor in sub_tensors:
        if tensor is None:
            continue
        if torch.is_tensor(tensor):
            out.append((name, tensor))
    return out if out else None

def _set_quantized_subtensors(p, sub_tensors):
    setter = getattr(p, "set_quantized_subtensors", None)
    if setter is None:
        return False
    setter(sub_tensors)
    return True

def _subtensors_nbytes(sub_tensors):
    return sum(torch.numel(t) * t.element_size() for _, t in sub_tensors)

def _get_tensor_ref(p):
    # the address that tied tensors share. A tensor without elements has none (data_ptr() is 0, even on a view of a buffer): it shares nothing
    sub_tensors = _get_quantized_subtensors(p)
    if sub_tensors:
        for _, t in sub_tensors:
            ref = t.data_ptr()
            del sub_tensors
            return ref or id(p)
        del sub_tensors
    return p.data_ptr() or id(p)

BIG_TENSOR_MAX_SIZE = 2**28 # 256 MB
BLOCK_ALIGN = 512 # alignment of the tensors packed in pinned memory and in the VRAM buffer of a block: that of the CUDA caching allocator

def _block_aligned(nbytes):
    return (nbytes + BLOCK_ALIGN - 1) // BLOCK_ALIGN * BLOCK_ALIGN
BIG_TENSOR_MIN_SIZE = 2**26 # 64 MB
RESERVED_RAM_MIN_AVAILABLE = BIG_TENSOR_MAX_SIZE # 2**27 # 128 MB
STAGING_CHUNK_SIZE = 2**24 # 16 MB: plain tensors cross the pinned staging slots in chunks of this size
STAGING_MIN_SIZE = 2**20 # 1 MB: smaller pageable tensors keep the driver copy
STAGING_MAX_SIZE = BIG_TENSOR_MAX_SIZE # quantized tensors are staged whole (their inner tensors must stay complete), larger ones keep the driver copy
STAGING_PARALLEL_MIN_SIZE = 2**22 # 4 MB: smaller copies stay on one thread
PREFETCH_VRAM_SHARE = 0.05 # blocks prefetched beyond the next one must fit in this share of the VRAM


def _staging_copy_threads():
    # copy threads while the main thread waits: a third of the CPUs this process may use (first touch of mapped weights is fault bound, warm copies RAM bound)
    cpus = len(psutil.Process().cpu_affinity()) if hasattr(psutil.Process, "cpu_affinity") else os.cpu_count() or 1
    return max(1, min(8, cpus // 3))


def _plain_data(t):
    # a tensor whose bytes are its data: a plain tensor, or a subclass without inner tensors that only adds attributes (a GGUF source
    # tensor: its type and shape of blocks), rebuilt around its staged copy with its class and attributes (_PinnedStager._pinned_copy)
    return isinstance(t, torch.Tensor) and not hasattr(t, "__tensor_flatten__")

def _staging_leaves(t, plain=lambda t: type(t) is torch.Tensor):
    # plain inner tensors of a (possibly nested) traceable tensor subclass, or None if it cannot be rebuilt from them. plain=_plain_data:
    # with the subclasses that only add attributes, which only the stager's copy rebuilds (block buffers, rings and kept tensors do not)
    if plain(t):
        return [t] if t.is_contiguous() else None
    if not hasattr(t, "__tensor_flatten__"):
        return None
    leaves = []
    for name in t.__tensor_flatten__()[0]:
        inner = _staging_leaves(getattr(t, name), plain)
        if inner is None:
            return None
        leaves += inner
    return leaves

def _staging_nbytes(t):
    return (t.numel() * t.element_size() + 63) // 64 * 64

def _same_moved_tensor(a, b):
    if type(a) is not type(b):
        return False
    if _plain_data(a):
        a, b = a.as_subclass(torch.Tensor), b.as_subclass(torch.Tensor)
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))
    names, meta = a.__tensor_flatten__()
    names_b, meta_b = b.__tensor_flatten__()
    try:
        same_meta = names == names_b and meta == meta_b and a.size() == b.size() and a.stride() == b.stride()
    except Exception:
        return False
    return same_meta and builtins.all(_same_moved_tensor(getattr(a, name), getattr(b, name)) for name in names)


class _PinnedStager:
    """Moves pageable weights to the GPU through two small reusable pinned slots.
    A CUDA copy from pageable RAM goes through a driver staging buffer on the calling thread and cannot overlap GPU work.
    Staging here (CPU copy into pinned memory, then an asynchronous DMA) is faster, and overlaps compute when run by the prefetch thread.
    The CPU copies are memmoves on plain threads: torch's parallel copy_ occupies every core (and keeps its threads spinning), which
    starves the main thread that launches the model kernels. A copy runs on one thread while the main thread is busy (checking again every
    STAGING_CHUNK_SIZE bytes) and its remainder is split across the copy threads as soon as the main thread waits for it, since copying
    mapped weights touched for the first time is bound by page faults (much faster in parallel).
    Quantized tensors are rebuilt around pinned copies of their inner tensors and moved with their own .to(); the first tensor of
    each class is checked against the driver copy and classes that do not match keep the driver copy."""

    def __init__(self):
        self.slots = [pinned.Buffer("staging", STAGING_CHUNK_SIZE) for _ in range(2)]
        self.base_ring = None
        self.events, self.slot_no, self.checked_classes, self.enabled, self.helpers = [None, None], 0, {}, True, None
        self.counts = [0, 0, 0] # bytes read directly by the drive, copied from RAM or the file cache, of them on several threads (verbose traces)
        self.copy_threads = _staging_copy_threads()

    def _memmove(self, dst, src, nbytes, parallel):
        offset = 0
        while offset < nbytes:
            remaining = nbytes - offset
            if self.copy_threads > 1 and remaining >= STAGING_PARALLEL_MIN_SIZE and parallel():
                self.counts[2] += remaining
                if self.helpers is None:
                    self.helpers = ThreadPoolExecutor(max_workers=self.copy_threads - 1, thread_name_prefix="mmgp_staging")
                # what a drive must read is read ahead in pieces, the next one while the threads copy the current one (they would fault it in
                # 64 KiB reads)
                cold = cold_ranges([(src + offset, remaining)])
                step = COLD_PIECE if cold else remaining
                if cold:
                    prefetch_ranges([(src + offset, src + offset + min(step, remaining))])
                for piece in range(offset, nbytes, step):
                    length = min(step, nbytes - piece)
                    part = (length + self.copy_threads - 1) // self.copy_threads
                    futures = [self.helpers.submit(ctypes.memmove, dst + piece + start, src + piece + start, min(part, length - start)) for start in range(part, length, part)]
                    if cold and piece + length < nbytes:
                        prefetch_ranges([(src + piece + length, src + min(nbytes, piece + length + step))])
                    ctypes.memmove(dst + piece, src + piece, part)
                    for future in futures:
                        future.result()
                return
            length = min(STAGING_CHUNK_SIZE, remaining)
            ctypes.memmove(dst + offset, src + offset, length)
            offset += length

    def release_base_ring(self):
        if self.base_ring is not None:
            self.base_ring.close()
            self.base_ring = None

    def release(self):
        self.release_base_ring()
        if self.helpers is not None:
            self.helpers.shutdown(wait=True)
            self.helpers = None
        for slot in self.slots:
            slot.release()
        self.events = [None, None]

    def _acquire(self, nbytes):
        slot_no = self.slot_no = self.slot_no ^ 1
        if self.events[slot_no] is not None:
            self.events[slot_no].synchronize()
            self.events[slot_no] = None
        with torch.inference_mode(False): # the slots are written by the main thread and the prefetch thread, whatever their inference mode
            slot = self.slots[slot_no].get(nbytes) # exact multiples of STAGING_CHUNK_SIZE, an outgrown slot unlocked at the next quiet point
        if slot is None:
            self.enabled = False
            print("Unable to lock RAM for staged transfers, pageable weights will be copied with slower transfers")
        return slot

    def _release(self):
        self.events[self.slot_no] = torch.cuda.Event()
        self.events[self.slot_no].record()

    def _copy_in(self, dst, src, nbytes, source, parallel, file=None, mapped=True):
        # nbytes from src to dst. In a checkpoint view, the segments a drive must read are read by it straight to dst (source:
        # read_ahead.direct_source; the sectors around dst free to write) or through the file cache (file: read_ahead.file_source, buffered
        # reads). The others, in RAM, are read through the file cache too, unless mapped: copied from the mapping, which keeps their pages in
        # the working set. All after the direct reads: they write over the sectors' edges those wrote too
        if source is None:
            read_ahead.forget_cold(src, nbytes)
        runs = [] if source is None and (file is None or not mapped) else read_ahead.uncached_runs(src, nbytes) if source is not None else read_ahead.disk_runs(src, nbytes)
        direct = 0
        if source is not None and runs:
            if builtins.all(read_ahead.read_direct(dst + start - src, (source[0], source[1] + start - src), end - start) for start, end in runs):
                direct = builtins.sum(end - start for start, end in runs)
            else:
                runs = [] # direct reads turned off by an error of the system: all copied
        self.counts[0] += direct
        self.counts[1] += nbytes - direct
        position, cached = src, []
        for start, end in [*runs, (src + nbytes, src + nbytes)]:
            if start > position and (file is None or mapped):
                self._memmove(dst + position - src, position, start - position, parallel)
            elif start > position:
                cached.append((dst + position - src, (file[0], file[1] + position - src), start - position))
            if end > start and not direct:  # a drive must read it: through the file cache
                cached.append((dst + start - src, (file[0], file[1] + start - src), end - start))
            position = end
        if cached and not read_ahead.read_cached(cached):
            for target, (_, offset), length in cached:
                self._memmove(target, src + offset - file[1], length, parallel)

    @staticmethod
    def _slot_layout(leaves, direct):
        # the offsets of the leaves in a slot and their direct sources (direct: allowed): a leaf read directly starts at its offset's place in
        # its sector, after the sectors of the leaf before (its read writes whole sectors); the others at 64-byte offsets. With the slot's size
        layout, end = [], 0
        for leaf in leaves:
            nbytes = leaf.numel() * leaf.element_size()
            source = read_ahead.direct_source(leaf.data_ptr(), nbytes, True) if direct else None  # (towards VRAM: what the file cache does not keep)
            if source is not None and source[1] % read_ahead.SECTOR % leaf.element_size() == 0:
                offset = -(-end // read_ahead.SECTOR) * read_ahead.SECTOR + source[1] % read_ahead.SECTOR
            else:
                source, offset = None, -(-end // 64) * 64
            layout.append((offset, source))
            end = offset + nbytes
        return layout, -(-end // read_ahead.SECTOR) * read_ahead.SECTOR

    def _pinned_copy(self, t, slot, layout, parallel, mapped=True):
        if _plain_data(t):
            nbytes = t.numel() * t.element_size()
            offset, source = next(layout)
            view = slot[offset:offset + nbytes].view(t.dtype).view(t.shape)
            self._copy_in(view.data_ptr(), t.data_ptr(), nbytes, source, parallel, read_ahead.file_source(t.data_ptr(), nbytes) if read_ahead.cached_reads() else None, mapped)
            if type(t) is not torch.Tensor: # its class and attributes back (a GGUF source tensor's type and shape of blocks)
                view = view.as_subclass(type(t))
                view.__dict__.update(t.__dict__)
            return view
        names, meta = t.__tensor_flatten__()
        inner = {name: self._pinned_copy(getattr(t, name), slot, layout, parallel, mapped) for name in names}
        return type(t).__tensor_unflatten__(inner, meta, t.size(), t.stride())

    def to_gpu(self, p, parallel=lambda: True, trust_pinned=True, out=None, direct=None, mapped=True):
        # trust_pinned False: a model of the pinned pool, which locks its blocks in place by the whole pages of their tensors. A tensor may
        # then report pinned while its last page is not, and the driver refuses its asynchronous copy ("invalid argument"): every tensor
        # crosses the slots. out: the GPU tensor of p at an earlier load, kept in VRAM (offload.kept_tensors): it receives the copy.
        # direct: the parts not in RAM may be read by the drive straight into the slots (read_ahead): the weights stay in VRAM (a preload, a
        # block kept), or always on a GPU sharing the system's memory (None: only there). mapped False: what is in RAM is read through the
        # file cache (buffered reads, where in use) instead of copied from the mapping: its pages stay out of the working set
        t = p.data if type(p) is torch.nn.Parameter else p
        direct = bool(direct) or _direct_everywhere()
        def driver_copy():
            if out is not None and type(t) is not torch.Tensor: # its inner tensors copied one by one
                _copy_inner(t, out)
                return out
            return p.to("cuda", non_blocking=True) if out is None else out.copy_(t, non_blocking=True)
        if not self.enabled:
            return driver_copy()
        if type(t) is torch.Tensor:
            nbytes = t.numel() * t.element_size()
            if not t.is_contiguous() or trust_pinned and t.is_pinned():
                return driver_copy()
            file = read_ahead.file_source(t.data_ptr(), nbytes) if read_ahead.cached_reads() else None # in a checkpoint view: read through the file cache
            if trust_pinned and nbytes < STAGING_MIN_SIZE and (mapped or file is None): # a small weight: the driver's copy, unless its mapping may not be read
                return driver_copy()
            dst = torch.empty(t.shape, dtype=t.dtype, device="cuda") if out is None else out
            dst_bytes = dst.reshape(-1).view(torch.uint8)
            source = read_ahead.direct_source(t.data_ptr(), nbytes, True) if direct else None # the parts not in RAM read by the drive into the slots
            chunk = STAGING_CHUNK_SIZE if source is None and file is None else read_ahead.DIRECT_CHUNK
            for offset in range(0, nbytes, chunk):
                length = min(chunk, nbytes - offset)
                slot = self._acquire(length if source is None else length + 2 * read_ahead.SECTOR)
                if slot is None:
                    return driver_copy()
                start = 0 if source is None else (source[1] + offset) % read_ahead.SECTOR # the data after its sector's start
                self._copy_in(slot.data_ptr() + start, t.data_ptr() + offset, length, None if source is None else (source[0], source[1] + offset), parallel,
                              None if file is None else (file[0], file[1] + offset), mapped)
                dst_bytes[offset:offset + length].copy_(slot[start:start + length], non_blocking=True)
                self._release()
            return dst
        def subclass_copy(source): # into out, its inner tensors one by one (a tensor kept in VRAM), else a new GPU tensor
            if out is None:
                return source.to("cuda", non_blocking=True)
            _copy_inner(source, out)
            return out
        leaves = _staging_leaves(t, _plain_data)
        cls = type(t)
        if leaves is None or self.checked_classes.get(cls) is False or trust_pinned and builtins.all(leaf.is_pinned() for leaf in leaves):
            return subclass_copy(p if out is None else t)
        nbytes = sum(_staging_nbytes(leaf) for leaf in leaves)
        if trust_pinned and nbytes < STAGING_MIN_SIZE or nbytes > STAGING_MAX_SIZE:
            return subclass_copy(p if out is None else t)
        layout, nbytes = self._slot_layout(leaves, direct)
        slot = self._acquire(nbytes)
        if slot is None:
            return subclass_copy(p if out is None else t)
        q = subclass_copy(self._pinned_copy(t, slot, iter(layout), parallel, mapped)) # from the slot: its inner tensors staged, read directly where they can be
        self._release()
        return q if out is not None else self.checked(p, q)

    def checked(self, p, q):
        # q: p moved from a pinned copy. The first tensor of each class is compared with the driver copy, which replaces it if they differ.
        cls = type(p.data if type(p) is torch.nn.Parameter else p)
        same = self.checked_classes.get(cls, None)
        if cls is torch.Tensor or same:
            return q
        if same is None:
            q_ref = p.to("cuda", non_blocking=True)
            same = self.checked_classes[cls] = _same_moved_tensor(q, q_ref)
            if not same:
                print(f"Staged transfers are disabled for tensors of type '{cls.__name__}' as they do not match a direct copy")
                return q_ref
        return q if same else p.to("cuda", non_blocking=True)


CACHED_BLOCK_VIEWS = True # swapped blocks move into fixed VRAM slots whose tensor views are built once per block and slot
GRAPH_CACHE_RAM_SHARE = 0.10  # available RAM, as a share of the RAM planned with, under which the graphs kept for unloaded models go (purge_kept)
PIN_AT_LOAD = os.environ.get("MMGP_PIN_AT_LOAD", "0") == "1"  # comparison switch: the models pinned for good are copied and locked when the offload object is made, before any of them runs (the rule until 2026-12), instead of block by block at their first run (offload._pins_ahead)
HELD_BLOCKS = os.environ.get("MMGP_HELD_BLOCKS", "1") != "0"  # comparison switch: blocks kept in VRAM of graphed models on held buffers (_held_blocks)
BASE_RING = os.environ.get("MMGP_BASE_RING", "1") != "0"  # comparison switch: packed transfers of model bases
PROGRESSIVE_RESTORE = os.environ.get("MMGP_PROGRESSIVE_RESTORE", "1") != "0"
RING_COPY_THREADS = 3 # copies into the staging ring: 2-4 threads reach the RAM bandwidth, more do not help
SLOT_RANKS_FOLLOW = os.environ.get("MMGP_SLOT_RANKS", "1") != "0"  # comparison switch: the slots of the streamed blocks of graphed models follow the blocks kept in VRAM (_slot_of; False: those of their first pass)
RING_TWO_WHEN_SHORT = os.environ.get("MMGP_LOADING_PLAN", "1") != "0"  # comparison switch: a staging ring of the blocks loaded ahead and the one running (two at least) while the reserved RAM cannot hold all the blocks streamed
COPY_BOUND = 0.1 # the staging copies hold a pass back if the copier waits for the GPU during less than this share of it
RING_DEFAULT_BLOCKS = 3 # default size of the staging ring, in largest blocks to stage
CPU_COMPUTE_MAX_ROWS = 8 # cpuCompute: the longest block calls (rows of their input) computed on the CPU, beyond which the block is streamed
CPU_COMPUTE_MIN_SIZE = 2**20 # cpuCompute: smaller weights stay in VRAM with the base of the model
CPU_COMPUTE_PINNING_RAM_SHARE = 0.25 # cpuComputePinning "auto": never more than this share of the RAM pinned for a model
CPU_COMPUTE_SAMPLES = 16 # cpuCompute: blocks computed on the CPU, at a row count, whose median time decides (after a pass of warm-up per model)
CPU_COMPUTE_TIMED = 4 # cpuCompute: one block computed on the CPU in this many is timed alone (the others start while the GPU ends the work before)
CPU_COMPUTE_CLIMB_PASSES = 5 # cpuCompute: short calls timed per count of streamed blocks tried (their median), after one left to settle
CPU_COMPUTE_CLIMB_GAIN = 0.03 # cpuCompute: a count of streamed blocks replaces the current one when its passes are this much shorter, and by twice their noise
CPU_COMPUTE_MIN_SHARE = 0.2 # cpuCompute: a CPU slower than the link is not tried at the rates' balance when that gives it less than this share
                            # of the blocks out of VRAM: overlapped perfectly, it would shorten their transfers by that share at most, less than
                            # the trial costs (MTP verification on a 4-core DDR4 PC: 1.4 against 12.5 GB/s, 10%)
CPU_COMPUTE_RECHECK = 256 # cpuCompute: short calls after which a settled choice is tried again (a count of streamed blocks against its neighbours, the CPU after it was slower than the transfers)
BASE_SMALL_MODULE_SIZE = STAGING_MIN_SIZE # modules of the blocks of the towers with fewer bytes of their own join the base of their model (0: none)
BASE_SMALL_MODULES_SHARE = 0.05 # unless they weigh more than this share of the towers
BASE_BLOCKS_OUTSIDE_TOWERS = False # in a model with main towers, the blocks outside them (a Sequential, a list of fewer layers than a tower) join its base
COVERING_BUDGET_BLOCKS = True # a budget covering a model with towers preloads every block, released under pressure (False: loaded whole, as a budget of 0)
PRELOAD_BLOCKS_OUTSIDE_TOWERS = True # a fixed budget preloads the blocks outside the towers first, as the dynamic preload ranks them (False: streamed at every pass)
_pcie_bytes_per_second = None


def _pcie_probe():
    # host to device bandwidth from pinned memory, measured once (best of 3 copies of 32 MB): low while blocks stream on the link, or when it
    # runs at a bad moment (3.4 instead of 26 GB/s at a load under VRAM pressure on the 4090, 3.3 to 12.3 GB/s on a PCIe 3 PC)
    global _pcie_bytes_per_second
    if _pcie_bytes_per_second is None:
        source, owner = pinned.block(32 << 20) # locked whatever the budget: unlocked once measured
        if owner is not None:
            owner.registration = pinned.lock(owner.base, source.data_ptr(), source.numel(), "probe")
            if owner.registration is None:
                raise RuntimeError("Unable to lock 32 MB of RAM to measure the transfer speed to the GPU")
        target = torch.empty_like(source, device="cuda")
        start, end, best = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), None
        for _ in range(3):
            start.record()
            target.copy_(source, non_blocking=True)
            end.record()
            end.synchronize()
            best = start.elapsed_time(end) if best is None else min(best, start.elapsed_time(end))
        _pcie_bytes_per_second = source.numel() / (best / 1000)
        del source, owner, target
    return _pcie_bytes_per_second

PCIE_TIMED_TRANSFERS = 8 # one block transfer in this many is timed on the transfer stream: the best recent ones give the link's rate
_pcie_timed = collections.deque(maxlen=64) # (bytes, start event, end event) of timed block transfers, the oldest dropped
_pcie_observed = 0.0


def _pcie_rate():
    # bytes per second from host to device: the probe's figure, or the best block transfer timed so far if faster (blocks cross one at a
    # time on the transfer stream, from pinned memory or the staging ring)
    global _pcie_observed
    while _pcie_timed and _pcie_timed[0][2].query():
        nbytes, start, end = _pcie_timed.popleft()
        _pcie_observed = builtins.max(_pcie_observed, nbytes / (start.elapsed_time(end) / 1000))
    return builtins.max(_pcie_probe(), _pcie_observed)


def _cuda_graphs():
    from . import cuda_graphs
    return cuda_graphs


def _pace_block(model_id, args, kwargs):
    queue = runtime._block_queue.get()
    if queue is not None and not _cuda_graphs().recording() and not torch.cuda.is_current_stream_capturing():
        queue.before(model_id, _call_rows(args, kwargs))


def _call_rows(args, kwargs):
    # rows of a block call: those of its first tensor argument (or the first tensor of a list argument), its last dimension apart
    for value in (*args, *kwargs.values()):
        if isinstance(value, (list, tuple)):
            value = next((item for item in value if torch.is_tensor(item)), None)
        if torch.is_tensor(value) and value.ndim:
            return value.numel() // max(1, value.shape[-1])
    return 0

class _PassClimb:
    # cpuCompute: how many of the blocks out of VRAM the CPU computes during short calls. The rates' balance leaves out the GPU work of the
    # other blocks, which also lies on the CPU's path (a block computed on the CPU waits for the work queued before it): the count moves to a
    # neighbour while the median of the timed passes drops, tries both directions, settles, and tries again later. It is kept when the blocks
    # out of VRAM change (the dynamic preload's plans), only its passes timed again.
    def __init__(self):
        self.value, self.low, self.high = 0, 0, 0
        self.trial, self.base, self.direction, self.failed = None, None, -1, set()  # streaming more first: the balance leaves the CPU's path short
        self.jump, self.jumping = 0, False  # a first trial this far (all streamed from the balance, or the balance from all streamed), before the neighbours
        self.samples, self.skip, self.idle, self.noise = [], 1, 0, 0
        self.anchor = None  # (blocks out of VRAM, candidates to stream) when its passes were last timed

    def rebase(self):
        # the blocks out of VRAM changed: a trial running is dropped, the jump included (it runs once per row count, a jump not started yet
        # stays), and the passes are timed again
        self.trial, self.jumping, self.samples, self.skip = None, False, [], 1

    def current(self):
        return self.value if self.trial is None else self.trial

    def bound(self, low, high):
        self.low, self.high = low, high
        self.value = min(max(self.value, low), high)
        if self.trial is not None and not low <= self.trial <= high:
            self.trial = None
            self.failed.add(self.direction)

    def add(self, seconds):
        # a pass timed at current()
        if self.skip:  # the first pass of a count still uses blocks prefetched for the previous one
            self.skip -= 1
            return False
        if self.trial is None and len(self.failed) == 2:
            self.idle += 1
            if self.idle < CPU_COMPUTE_RECHECK:
                return False
            self.idle, self.failed = 0, set()
        self.samples.append(seconds)
        if len(self.samples) < CPU_COMPUTE_CLIMB_PASSES:
            return False
        median, before = sorted(self.samples)[len(self.samples) // 2], self.current()
        noise = sorted(abs(seconds - median) for seconds in self.samples)[len(self.samples) // 2] / median  # median absolute deviation, relative
        self.samples = []
        if self.trial is None:
            self.base, self.noise = median, noise
        elif median < self.base * (1 - builtins.max(CPU_COMPUTE_CLIMB_GAIN, 2 * builtins.max(noise, self.noise))):
            self.value, self.base, self.noise, self.failed = self.trial, median, noise, set() if self.jumping else {-self.direction}
        elif not self.jumping: # a jump that loses leaves both neighbours to try
            self.failed.add(self.direction)
            self.direction = -self.direction
        self.trial, self.jumping = None, False
        if self.jump and self.low <= self.value + self.jump <= self.high:
            self.trial, self.jump, self.jumping, self.skip = self.value + self.jump, 0, True, 1
            return True
        self.jump = 0
        while self.direction not in self.failed:
            if self.low <= self.value + self.direction <= self.high:
                self.trial = self.value + self.direction
                break
            self.failed.add(self.direction)
            self.direction = -self.direction
        self.skip = 1
        return self.current() != before


class _RingCancelled(Exception):
    pass

RING_RUN_GAP = 4095 # tensors at most this apart in memory are copied together with the bytes between them, which lie in their pages

def _ring_layout(items, by_storage=False):
    # Places the plain inner tensors of items in one buffer, each at a BLOCK_ALIGN boundary like a separate CUDA allocation (GPU kernels
    # rely on it). Tensors stored at such distances from each other, as in the pinned tensors of mmgp, form runs that one copy moves. With
    # by_storage, a run stays within one storage, which a tensor can then view. Returns the runs (source, size, offset in the buffer, a
    # tensor of the run), the offset of each tensor by address and the size of the buffer.
    leaves = {}
    for _, t in items:
        for leaf in _staging_leaves(t):
            leaves.setdefault((leaf.untyped_storage().data_ptr() if by_storage else 0, leaf.data_ptr(), leaf.numel() * leaf.element_size()), leaf)
    return _packed_layout(leaves)

def _packed_layout(leaves):
    # _ring_layout of {(storage key, address, bytes): tensor or None}
    runs, offsets, end = [], {}, 0
    for (storage, ptr, nbytes), leaf in sorted(leaves.items(), key=lambda entry: entry[0]):
        if not runs or runs[-1][4] != storage or (ptr - runs[-1][0]) % BLOCK_ALIGN or ptr > runs[-1][0] + runs[-1][1] + RING_RUN_GAP:
            runs.append([ptr, 0, _block_aligned(end), leaf, storage])
        run = runs[-1]
        run[1] = max(run[1], ptr + nbytes - run[0])
        offsets[ptr] = run[2] + ptr - run[0]
        end = run[2] + run[1]
    return [tuple(run[:4]) for run in runs], offsets, _block_aligned(end)

def _leaf_sizes(p):
    # sizes of the plain tensors of a parameter or buffer, aligned as pinning packs them
    sub_tensors = _get_quantized_subtensors(p)
    return [_block_aligned(t.numel() * t.element_size()) for _, t in sub_tensors] if sub_tensors else [_block_aligned(p.data.numel() * p.data.element_size())]

def _copy_dropped(dst, src, size):
    # a part of a copy from a checkpoint mapping into reserved RAM, on a copy thread: the whole pages it read leave the working set at once,
    # while the other threads copy (as the pinning at load did); the pages it shares with the next part are left to the caller's drop
    ctypes.memmove(dst, src, size)
    start, end = -(-src // PAGE_SIZE) * PAGE_SIZE, (src + size) // PAGE_SIZE * PAGE_SIZE
    if end > start:
        _drop_mapped_pages(_mapped_pages([(start, end - start)]))

def _copy_runs(base, runs, helpers, direct=False, mapped=True, uncached=False, threads=RING_COPY_THREADS, drop=False):
    # copies the runs of a ring layout to base, a large run split evenly across the threads helpers; weights that a drive must read
    # (RAM cannot keep the model) are read ahead in pieces, the next piece while the threads copy the current one from RAM, instead of being
    # faulted in 64 KiB reads by the threads. direct: the parts of the runs not in RAM may be read by the drive straight to base, not
    # through the file cache. mapped False: nothing of the runs is to stay in the working set (their destination keeps them, or they are
    # not read again soon): what is in RAM is read through the file cache too, where buffered reads are in use (read_ahead.split_reads).
    # uncached: runs that the file cache does not keep until their next read (towards VRAM), see read_ahead.direct_source. drop: the pages
    # of the mapping copied leave the working set on the copy threads (_copy_dropped)
    copy = _copy_dropped if drop else ctypes.memmove
    warm = True
    if direct or read_ahead.cached_reads(): # what the file reads take, all requests in flight together; the rest below, from memory
        requests = [(base + offset, src, size) for src, size, offset, _ in runs]
        rest, _ = read_ahead.split_reads(requests, direct, mapped, uncached)
        warm = rest == requests  # a file read, even a buffered one, is not a sample of RAM bandwidth
        runs = sorted((src, nbytes, dst - base, None) for dst, src, nbytes in rest)
    if not cold_ranges([(src, size) for src, size, _, _ in runs if size >= STAGING_PARALLEL_MIN_SIZE]):
        futures = []
        for src, size, offset, _ in runs:
            if size < STAGING_PARALLEL_MIN_SIZE:
                ctypes.memmove(base + offset, src, size)
            else:
                part = (size + threads - 1) // threads
                futures += [helpers.submit(copy, base + offset + start, src + start, min(part, size - start)) for start in range(0, size, part)]
        for future in futures:
            future.result()
        return warm
    pieces = [(base + offset + start, src + start, min(COLD_PIECE, size - start)) for src, size, offset, _ in runs for start in range(0, size, COLD_PIECE)]
    prefetch_ranges([(pieces[0][1], pieces[0][1] + pieces[0][2])])
    for index, (dst, src, size) in enumerate(pieces):
        part = size if size < STAGING_PARALLEL_MIN_SIZE else (size + threads - 1) // threads
        futures = [helpers.submit(copy, dst + start, src + start, min(part, size - start)) for start in range(0, size, part)]
        if index + 1 < len(pieces):
            _, next_src, next_size = pieces[index + 1]
            prefetch_ranges([(next_src, next_src + next_size)])
        for future in futures:
            future.result()

PRELOAD_PRIORITY = ("transformer", "transformer2") # the co-tenants that take the VRAM preload first (then the others in their order)


def _cotenant_groups(model_ids, cotenants):
    """The groups of models kept in VRAM together: the maximal sets whose models are all co-tenants of each other (both ways; a model that
    may stay beside any other, "*", joins none), of two models or more."""
    friends = {a: {b for b in model_ids if b != a and isinstance(cotenants.get(a), (list, tuple)) and b in cotenants[a]
                   and isinstance(cotenants.get(b), (list, tuple)) and a in cotenants[b]} for a in model_ids}
    groups = []

    def extend(group, candidates, excluded): # Bron-Kerbosch: a handful of models
        if not candidates and not excluded:
            if len(group) > 1:
                groups.append(group)
            return
        for model_id in list(candidates):
            extend(group | {model_id}, candidates & friends[model_id], excluded & friends[model_id])
            candidates = candidates - {model_id}
            excluded = excluded | {model_id}

    extend(set(), set(model_ids), set())
    return groups


def _preload_floors(model_ids, sizes, requested, preload, cotenants, priority):
    """The budget of each model once the VRAM preload applies (bytes; 0: the whole model). A model alone gets the larger of its budget
    and the preload (0 stays 0). The models of a group kept in VRAM together (_cotenant_groups) share the preload as a total instead: each
    keeps its own budget, and what the preload leaves beyond those goes to them in priority order (priority, else PRELOAD_PRIORITY, then
    their order), each up to its size; the first one also gets what remains beyond its size (every block preloaded: room for state kept
    in VRAM, mmgp.state_ring). A model in several groups gets the smallest of its shares.
    Also returns the share of the preload of each whole model (budget 0): its expert copies take what it leaves beyond the model."""
    floors = {model_id: requested[model_id] if requested[model_id] == 0 or preload == 0 else max(requested[model_id], preload) for model_id in model_ids}
    whole = {model_id: preload for model_id in model_ids if requested[model_id] == 0}
    if preload == 0:
        return floors, whole
    order = list(priority or PRELOAD_PRIORITY)
    shares = {}
    for group in _cotenant_groups(model_ids, cotenants):
        members = sorted(group, key=lambda model_id: (order.index(model_id) if model_id in order else len(order), model_ids.index(model_id)))
        held = {model_id: sizes[model_id] if requested[model_id] == 0 else min(requested[model_id], sizes[model_id]) for model_id in members}
        remaining = preload - builtins.sum(held.values())
        for model_id in members:
            extra = max(0, min(remaining, sizes[model_id] - held[model_id]))
            held[model_id] += extra
            remaining -= extra
        if remaining > 0:
            held[members[0]] += remaining
        for model_id in members:
            shares[model_id] = min(shares.get(model_id, held[model_id]), held[model_id])
    for model_id, share in shares.items():
        floors[model_id] = 0 if requested[model_id] == 0 else max(requested[model_id], share)
        if requested[model_id] == 0:
            whole[model_id] = share
    return floors, whole


def _evenly(entries):
    # entries reordered so that every prefix of them is spread evenly (bit-reversed positions): a pinning that stops where the reserved RAM
    # runs out, and the pinned pool that takes back the last ones first while their model does not run, both leave the pinned blocks spread
    bits = builtins.max(1, (len(entries) - 1).bit_length())
    return [entry for _, entry in sorted((int(format(i, f"0{bits}b")[::-1], 2), entry) for i, entry in enumerate(entries))]

def _spread(entries, ratio):
    # an even share of each run of numbered blocks: the n-th block of a run is kept iff int((n + 1) * ratio) > int(n * ratio)
    runs = {}
    for entry in entries:
        pre, num = _extract_num_from_str(entry)
        runs.setdefault(pre, []).append((num, entry))
    return [entry for run in runs.values() for n, (_, entry) in enumerate(sorted(run)) if int((n + 1) * ratio) > int(n * ratio)]

def _plain_leaves(t):
    # the plain tensors that make t: itself, or the inner tensors of a tensor subclass (a quantized weight)
    if type(t) is torch.Tensor:
        return [t]
    names, _ = t.__tensor_flatten__()
    return [leaf for name in names for leaf in _plain_leaves(getattr(t, name))]

def _same_leaves(old, new):
    # two layouts of a block's items ((index, tensor) pairs) whose tensors have the same inner tensors (dtypes and shapes), wherever they live
    signature = lambda t: [(leaf.dtype, leaf.shape) for leaf in _staging_leaves(t)]
    return len(old) == len(new) and builtins.all(i == j and signature(t) == signature(u) for (i, t), (j, u) in builtins.zip(old, new))

def _ring_view(t, base, offsets, start):
    # t rebuilt on views of base (a ring region or a VRAM buffer) from start, at the offsets of its plain inner tensors
    if type(t) is torch.Tensor:
        offset = start + offsets[t.data_ptr()]
        with torch.inference_mode(False):  # .view(dtype) in inference mode gives an inference tensor, which later loads cannot copy_ into outside it
            return base[offset:offset + t.numel() * t.element_size()].view(t.dtype).view(t.shape)
    names, meta = t.__tensor_flatten__()
    return type(t).__tensor_unflatten__({name: _ring_view(getattr(t, name), base, offsets, start) for name in names}, meta, t.size(), t.stride())

def _ring_chunks(layout, chunk, part):
    # Cut the packed destination, not individual weights. A run can span several chunks and the alignment gaps need no source reads.
    runs, _, nbytes = layout
    i = 0
    for start in range(0, nbytes, chunk):
        end, parts = min(start + chunk, nbytes), []
        while i < len(runs):
            source, size, offset, leaf = runs[i]
            if offset >= end:
                break
            left, right = max(start, offset), min(end, offset + size)
            # A single 16 MiB run would be one synchronous file-cache read. Feed the existing read workers together,
            # without splitting off tails below the minimum size of a direct read.
            while right - left >= 2 * part:
                parts.append((source + left - offset, part, left - start, leaf))
                left += part
            parts.append((source + left - offset, right - left, left - start, leaf))
            if offset + size > end:
                break
            i += 1
        yield start, end - start, parts


class _StagingRing:
    """Pinned ring through which the blocks that are not pinned reach the GPU. A copier thread copies the next blocks into it, in their
    order of use and as far ahead as the ring holds them: this CPU copy, bound by the RAM bandwidth, overlaps the processing of the blocks
    before them, and their transfers then run at pinned speed. Each block takes one region of the ring, freed in block order once the
    transfer that read it has completed. The ring is normal RAM locked in place, much faster than allocating pinned memory."""

    class Region(list):
        __slots__ = ("ram_seconds",)

    def __init__(self, size):
        self.size = size
        self.regions = collections.deque() # [start, end, event of the transfer that reads it, None until issued], in block order
        self.cond = threading.Condition()
        self.jobs = collections.OrderedDict() # entry name -> future of (region, parameters, layout), in block order
        self.cancelled = False
        self.waiting, self.waited = False, 0.0 # whether the copier waits for a region now (the GPU has not taken what is staged), the seconds it waited so
        device = torch.cuda.current_device()
        self.copier = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mmgp_ring", initializer=torch.cuda.set_device, initargs=(device,))
        self.helpers = ThreadPoolExecutor(max_workers=RING_COPY_THREADS, thread_name_prefix="mmgp_ring_copy")
        with torch.inference_mode(False):
            # pages of its own (a large numpy allocation), back to the system when the ring goes: the RAM allocator would keep the block in its
            # cache (rings come and go with the pinned pool), and PyTorch's allocator may put other tensors on its last page
            ram = numpy.empty(size + 4096, dtype=numpy.uint8)
            start = -ram.ctypes.data % 4096
            self.buffer = torch.from_numpy(ram[start:start + size])
        # locked by the copier thread, so that a failure leaves its CUDA error pending in that thread and not in the main thread
        self.registration = pinned.Registration(self.buffer, self.buffer.data_ptr(), size, device, kind="ring")
        try:
            error = self.copier.submit(self.registration.register).result()
            if int(error) != 0:
                raise RuntimeError(torch.cuda.cudart().cudaGetErrorString(error))
        except BaseException:
            self.copier.shutdown()
            self.helpers.shutdown()
            raise

    def _fit(self, nbytes):
        # start of a free range of nbytes after the last region, or None
        if not self.regions:
            return 0
        first, last_start, last_end = self.regions[0][0], self.regions[-1][0], self.regions[-1][1]
        if last_start >= first: # the regions occupy [first, last_end)
            return last_end if last_end + nbytes <= self.size else 0 if nbytes <= first else None
        return last_end if last_end + nbytes <= first else None # they occupy [first, size) and [0, last_end)

    def _reserve(self, nbytes):
        with self.cond:
            while True:
                if self.cancelled:
                    raise _RingCancelled()
                while self.regions and self.regions[0][2] is not None and self.regions[0][2].query():
                    self.regions.popleft()
                start = self._fit(nbytes)
                if start is not None:
                    region = self.Region((start, start + nbytes, None))
                    region.ram_seconds = 0
                    self.regions.append(region)
                    return region
                transfer = self.regions[0][2]
                self.waiting, start = True, time.perf_counter()
                try:
                    if transfer is None:
                        self.cond.wait() # the transfer of the oldest region is not issued yet
                    else:
                        self.cond.release()
                        try:
                            transfer.synchronize()
                        finally:
                            self.cond.acquire()
                finally:
                    self.waiting, self.waited = False, self.waited + time.perf_counter() - start

    def copy_base(self, stream, buffer, layout, direct, mapped):
        # A base may be much larger than the ring. Fill the next region while the GPU reads the last one. No scheduled
        # block may be waiting for this same caller to issue its transfer, or a wrap of the ring would deadlock.
        chunk = min(STAGING_CHUNK_SIZE, self.size // (2 * BLOCK_ALIGN) * BLOCK_ALIGN)
        part = max(read_ahead.DIRECT_MIN, chunk // read_ahead.DIRECT_DEPTH) if direct or read_ahead.cached_reads() else chunk
        with torch.cuda.stream(stream):
            for start, length, runs in _ring_chunks(layout, chunk, part):
                event = torch.cuda.Event(blocking=True)
                region = self._reserve(length)
                try:
                    _copy_runs(self.buffer.data_ptr() + region[0], runs, self.helpers, direct, mapped, True)
                    buffer[start:start + length].copy_(self.buffer[region[0]:region[1]], non_blocking=True)
                finally:
                    event.record(stream)
                    self.release(region, event)

    def _stage(self, items, layout, pooled=None, state=(), direct=False, mapped=True):
        if pooled is not None and (pooled.result() or layout[2] > self.size):
            return None, items, layout # it entered the pinned pool instead (its transfers read it there), or, refused, does not fit in the ring: moved as a block that is not staged
        nbytes = 0 if layout is None else layout[2]
        # the pageable state records attached to the block (mmgp.state_ring) follow its parameters in its region: region[3] says where
        runs = []
        for ring, block, source, generation in state:
            runs.append((source.data_ptr(), source.numel(), -(-nbytes // BLOCK_ALIGN) * BLOCK_ALIGN, (ring, block, generation)))
            nbytes = runs[-1][2] + source.numel()
        region = self._reserve(nbytes)
        if layout is not None:
            # Time only the weight copy. Waiting for the GPU to return a region
            # is backpressure, and the optional state has its own cost.
            start = time.perf_counter()
            if _copy_runs(self.buffer.data_ptr() + region[0], layout[0], self.helpers, direct, mapped, True):
                region.ram_seconds = time.perf_counter() - start
        if runs:
            _copy_runs(self.buffer.data_ptr() + region[0], runs, self.helpers)
            region.append([(ring, block, generation, offset, size) for _, size, offset, (ring, block, generation) in runs])
        return region, items, layout

    def schedule(self, entry_name, items, layout, pooled=None, state=(), direct=False, mapped=True):
        # pooled: the future of the block's entry into the pinned pool, which replaces its copy into the ring (made if it could not enter);
        # state: the pageable state records attached to the block, staged after its parameters (layout None: the state alone, its
        # parameters being pinned); direct: its parts not in RAM may be read by the drive into the ring (read_ahead); mapped False: its parts
        # in RAM are read through the file cache, not copied from the mapping (_copy_runs)
        if entry_name not in self.jobs:
            self.jobs[entry_name] = self.copier.submit(self._stage, items, layout, pooled, state, direct, mapped)

    def take(self, entry_name):
        # the region (None for a block now in the pinned pool), parameters and layout of a block about to be transferred, None if it was not
        # scheduled; the blocks scheduled before it are skipped and their regions freed
        if entry_name not in self.jobs:
            return None
        while True:
            name, future = self.jobs.popitem(last=False)
            if name == entry_name:
                return future.result()
            self.release(future.result()[0], torch.cuda.Event()) # an event never recorded counts as completed

    def release(self, region, transfer):
        if region is None:
            return
        with self.cond:
            region[2] = transfer
            self.cond.notify_all()

    def reset(self):
        # drops the staged blocks; the caller has synchronized the device, so no transfer reads the ring anymore
        with self.cond:
            self.cancelled = True
            self.cond.notify_all()
        for future in self.jobs.values():
            future.cancel()
        for future in self.jobs.values():
            try:
                future.result()
            except Exception:
                pass
        self.jobs.clear()
        with self.cond:
            self.regions.clear()
            self.cancelled = False

    def close(self):
        if self.buffer is None:
            return
        self.reset()
        try:
            if not self.registration.close():
                raise RuntimeError(f"Unable to release the staging ring: {self.registration.error}")
        finally:
            self.copier.shutdown(wait=True)
            self.helpers.shutdown(wait=True)
        self.buffer = None


PAGE_SIZE = 4096
# cudaHostRegister flags of the RAM pinned for model weights: 2 (mapped, the GPU can read it in place) once an offload object reads weights in
# place (integrated GPUs, offload.all(inPlaceWeights)), else 0
MODEL_REGISTER_FLAGS = 0
IN_PLACE_MIN_ROWS = 64 # a block read in place whose 16-bit matrices get calls of at most this many rows goes to VRAM (_check_in_place_rows)
IN_PLACE_PROMOTE_HEADROOM = 2 << 30 # shared-memory GPU: VRAM left free when blocks move to VRAM (_fill_vram) for a model whose working memory
# was not measured yet; once measured, its peak and this reserve (or a tenth of the peak if larger): what is short later is taken from the
# parked models as allocations need it
IN_PLACE_WORK_RESERVE = 512 << 20
_work_measures = {} # (model class, model id) -> the largest working memory (VRAM beside the weights) measured while it ran (_work_switch)
_work_phase = None # (offload object, model id, working memory at its start): the model of a shared-memory GPU whose working memory is measured

def _needs_gc(need):
    from . import allocator
    if allocator.active != "vmm" or not gc.isenabled() or sys.exc_info()[0] is not None:
        return True
    if psutil.virtual_memory().available < POOL_RAM_FLOOR:
        return True
    stats = allocator.stats()
    if stats["spilled"] or stats["driver_spilled"]:
        return True
    return allocator.room() < need + memory_pressure.HEADROOM


def _vmm_active():
    from . import allocator
    return allocator.active == "vmm"


def _direct_everywhere():
    # a GPU sharing the system's memory reads every checkpoint part not in RAM directly (no file cache copy beside the weights); elsewhere
    # only the uses whose destination keeps the weights do (read_ahead.DIRECT_MODES)
    from . import runtime
    return runtime.shared_memory()
POOL_RAM_FLOOR =max(4 << 30, physical_memory // 10) # the pinned pool grows while the system keeps this much RAM available (as the VRAM allocator before it spills)
POOL_DROPS_IDLE_PAGES = True # comparison switch: below that floor, when a model loads, is pinned or enters the pool, the checkpoint pages of the models of the other offload objects that do not run leave the working set (_drop_idle_pages)
POOL_RECLAIMS_PINNED = True # comparison switch: what is still short then comes from the RAM pinned for good of the idle models of other offload objects (_reclaim_pinned)
DROP_ONCE_PER_GENERATION_PAGES = True # after each transfer of a block of a model that runs once or twice per generation, the checkpoint pages it read leave the working set (when the RAM is short)
ONCE_PER_GENERATION_MODELS = ("text_encoder", "text_encoder_2", "vae") # unless the model sets _mm_pinned_pool (e.g. a language model registered as a text encoder)
DROP_UNREFERENCED_PAGES = True # comparison switch: once the models are profiled, the checkpoint pages that nothing reads any more (sources of the copies made at load) leave the working set


def _stream_floor(manager, model_id):
    return builtins.max(POOL_RAM_FLOOR, getattr(manager.models[model_id], "_mm_stream_floor", 0))


if os.name == "nt":
    class _RegionInformation(ctypes.Structure): # WIN32_MEMORY_REGION_INFORMATION
        _fields_ = [("AllocationBase", ctypes.c_size_t), ("AllocationProtect", ctypes.c_ulong), ("Flags", ctypes.c_ulong), ("RegionSize", ctypes.c_size_t), ("CommitSize", ctypes.c_size_t)]
    _query_region = ctypes.WinDLL("kernelbase", use_last_error=True).QueryVirtualMemoryInformation
    _query_region.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_RegionInformation), ctypes.c_size_t, ctypes.c_void_p)
    _query_region.restype = ctypes.c_int
    _virtual_unlock = ctypes.WinDLL("kernel32", use_last_error=True).VirtualUnlock
    _virtual_unlock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    _mapped_file_name = ctypes.WinDLL("psapi", use_last_error=True).GetMappedFileNameW
    _mapped_file_name.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_ulong)

def _auto_preload():
    from . import auto_preload
    return auto_preload

def _spread_share(entries, sizes, room, fixed=()):
    """Those of entries (in the order they run) that take room bytes, spread evenly over them with the ones of fixed, which have theirs: at each entry,
    it is taken if those taken so far are behind their share."""
    free = [entry for entry in entries if entry not in fixed]
    mean = builtins.sum(sizes[entry] for entry in free) / builtins.max(1, builtins.len(free))
    share, taken, done = builtins.min(1.0, (builtins.len(entries) - builtins.len(free) + (room / mean if mean else 0)) / builtins.max(1, builtins.len(entries))), [], 0
    for index, entry in enumerate(entries):
        if entry in fixed:
            done += 1
        elif share * (index + 0.5) - done >= 0.5 - 1e-9 and sizes[entry] <= room:
            taken.append(entry)
            room -= sizes[entry]
            done += 1
    for entry in entries: # what the rounding left
        if entry not in fixed and entry not in taken and sizes[entry] <= room:
            taken.append(entry)
            room -= sizes[entry]
    return taken

def _drop_mapped_pages(ranges):
    # the pages of a checkpoint mapping that a copy has read stay in the process' working set beside the copy, counted as used RAM, until
    # Windows trims them under pressure (a read-only mapping included): dropped at once (VirtualUnlock on pages that are not locked), they
    # wait on the standby list, available, and come back without reading the drive if the mapping is read again soon. On Linux the available
    # memory already counts the pages of mapped files. About 75 ms per GiB of pages read, whatever the call (unmapping the view costs as
    # much): the system takes each page out of the working set. On a thread of its own it was slower, the copy threads reading the next
    # blocks waiting for it
    if os.name == "nt":
        for start, end in ranges:
            _virtual_unlock(start, end - start)

_PRIVATE, _MAPPED_FILE, _MAPPED_PAGE_FILE = 0x1, 0x2, 0x8 # WIN32_MEMORY_REGION_INFORMATION flags

def _allocation(pointer):
    # (start, end, flags) of the allocation holding pointer (a view of a file or of shared memory, private RAM), (0, 0, 0) for none: the record of
    # the allocation itself (Windows 10 1607 and later). VirtualQuery instead walks the page table from the address to the end of the range of
    # pages alike: 0.4-0.7 s from the start of a 51 GiB view of a checkpoint whose pages were read, on the thread that asks
    info = _RegionInformation()
    if not _query_region(ctypes.c_void_p(-1), pointer, 0, ctypes.byref(info), ctypes.sizeof(info), None) or not info.AllocationBase: # MemoryRegionInfo
        return 0, 0, 0
    return info.AllocationBase, info.AllocationBase + info.RegionSize, info.Flags

def _mapped_pages(leaves):
    # the pages of the tensors (address, bytes) mapped from a checkpoint file, to drop once copied: rounded out to whole pages, a range per
    # run of tensors that follow each other in a view of the file (one call each). A page shared with a tensor not read yet, dropped, comes
    # back from the standby list without reading the drive when that tensor is read (and is dropped again with it). Windows only
    if os.name != "nt":
        return []
    ranges, region = [], (0, 0, None)
    for pointer, nbytes in sorted(leaves):
        if not region[0] <= pointer < region[1]:
            start, end, flags = _allocation(pointer)
            region = (start, end, start if end and not flags & _PRIVATE else None) # not private: its view
        if region[2] is None or nbytes == 0:
            continue
        start, end = pointer // PAGE_SIZE * PAGE_SIZE, (pointer + nbytes + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE
        if ranges and ranges[-1][2] == region[2] and start <= ranges[-1][1]: # one call never spans two views
            ranges[-1][1] = max(ranges[-1][1], end)
        else:
            ranges.append([start, end, region[2]])
    return [(start, end) for start, end, _ in ranges]

def _tensor_spans(t):
    # (address, bytes) of the memory a CPU tensor reads, through the inner tensors of a traceable tensor subclass
    if type(t) is torch.Tensor:
        if t.device.type != "cpu" or t.numel() == 0:
            return []
        return [(t.data_ptr(), (1 + builtins.sum((size - 1) * stride for size, stride in builtins.zip(t.shape, t.stride()))) * t.element_size())]
    if not hasattr(t, "__tensor_flatten__"):
        return []
    return [span for name in t.__tensor_flatten__()[0] for span in _tensor_spans(getattr(t, name))]

def _lora_spans(model):
    # (address, bytes) of the factors in RAM of a model's LoRAs (their copies in VRAM apart)
    return [span for module in (getattr(model, "_loras_model_data", None) or {}).values() for name, data in module.items() if not name.endswith("_GPU")
            for item in data if torch.is_tensor(item) for span in _tensor_spans(item)]

def _unreferenced_pages(spans):
    # the pages of the checkpoint views that the tensors (address, bytes) read, outside all of them: read at load for copies (fused
    # projections, conversions, tables copied into locked RAM, pinned copies), never read again, yet in the working set until Windows trims
    # them. A page shared with a tensor stays. Dropping pages that are not in the working set costs almost nothing. Windows only
    if os.name != "nt":
        return []
    views, ends, region = {}, {}, (0, 0, None)
    for pointer, nbytes in sorted(spans):
        if not region[0] <= pointer < region[1]:
            start, end, flags = _allocation(pointer)
            region = (start, end, start if flags & (_MAPPED_FILE | _MAPPED_PAGE_FILE) else None) # a view
            ends[start] = end
        if region[2] is not None and nbytes:
            views.setdefault(region[2], []).append((pointer // PAGE_SIZE * PAGE_SIZE, (pointer + nbytes + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE))
    ranges, name = [], ctypes.create_unicode_buffer(260)
    for base, used in views.items():
        if not _mapped_file_name(ctypes.c_void_p(-1), base, name, 260): # a view of a file, not of shared memory
            continue
        end = ends[base]
        position = base
        for start, stop in sorted(used):
            if start > position:
                ranges.append((position, start))
            position = builtins.max(position, stop)
        if position < end:
            ranges.append((position, end))
    return ranges

_file_mappings = {} # Windows: the allocation base of a view of a whole file -> a read-only mapping of that file (its handle), or None for a view of part of a file

def file_mapping(address):
    """For an address in a view of a whole file mapped here (Windows): the handle of a read-only mapping of that file, which another process may duplicate and map
    (the copy helper of the GPU's share of the experts, mmgp.experts._Level2), and the address's offset in the file. None for other memory, or for a view of part of a
    file, whose offset in the file is not known here."""
    if os.name != "nt":
        return None
    base, end, flags = _allocation(address)
    if not flags & _MAPPED_FILE:
        return None
    if base not in _file_mappings:
        _file_mappings[base] = _map_whole_file(base, end)
    mapping = _file_mappings[base]
    return None if mapping is None else (mapping, address - base)

def _map_whole_file(base, end):
    import ctypes.wintypes as wt
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes, kernel32.CreateFileW.restype = [ctypes.c_wchar_p, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE], wt.HANDLE
    kernel32.CreateFileMappingW.argtypes, kernel32.CreateFileMappingW.restype = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.DWORD, ctypes.c_wchar_p], wt.HANDLE
    kernel32.GetFileSizeEx.argtypes, kernel32.CloseHandle.argtypes = [wt.HANDLE, ctypes.POINTER(ctypes.c_int64)], [wt.HANDLE]
    name = ctypes.create_unicode_buffer(1024)
    if not _mapped_file_name(ctypes.c_void_p(-1), base, name, 1024):
        return None
    file = kernel32.CreateFileW("\\\\?\\GLOBALROOT" + name.value, 0x80000000, 0x7, None, 3, 0, None) # GENERIC_READ, any sharing, OPEN_EXISTING (an NT device path)
    if file in (None, wt.HANDLE(-1).value):
        return None
    size, mapping = ctypes.c_int64(0), None
    # the view holds the file's last byte: it covers the whole file, from its start (a view never reaches past the file's end)
    if kernel32.GetFileSizeEx(file, ctypes.byref(size)) and size.value and end - base >= size.value:
        mapping = kernel32.CreateFileMappingW(file, None, 0x02, 0, 0, None) or None # PAGE_READONLY
    kernel32.CloseHandle(file)
    return mapping

def close_file_mappings():
    """Once no helper maps them (the checkpoints may be unloaded, and another file mapped at the same address)."""
    if os.name == "nt":
        close = ctypes.WinDLL("kernel32").CloseHandle
        close.argtypes = [ctypes.c_void_p]
        for mapping in _file_mappings.values():
            if mapping is not None:
                close(mapping)
    _file_mappings.clear()

def _private_memory(pointers):
    # whether each address (in increasing order) lies in RAM the process allocated (PyTorch's allocators, the heap), rather than in a mapping
    # of a file (a checkpoint). One query per region of memory: each call from a thread waits for the GIL on return, a few ms while the main
    # thread runs a model
    if os.name == "nt":
        private, region = [], (0, 0, False)
        for pointer in pointers:
            if not region[0] <= pointer < region[1]:
                start, end, flags = _allocation(pointer)
                region = (start, end, bool(flags & _PRIVATE))
            private.append(region[2])
        return private
    regions = []
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split()
            start, end = (int(value, 16) for value in fields[0].split("-"))
            regions.append((start, end, fields[4] == "0")) # no inode: anonymous memory
    regions.sort()
    starts = [region[0] for region in regions]
    found = [bisect.bisect_right(starts, pointer) - 1 for pointer in pointers]
    return [index >= 0 and pointer < regions[index][1] and regions[index][2] for index, pointer in zip(found, pointers)]


class _PoolEntry:
    # a block in the pinned pool: its locked RAM (registrations), the pinned sources of its VRAM buffer as [(offset, uint8 tensor)] for the
    # layout it was made for, the bytes it locks, its page ranges locked in place and its plain tensors as (address, bytes)
    __slots__ = ("model_id", "registrations", "sources", "layout", "nbytes", "in_place", "leaves", "leave")

    def __init__(self, model_id, registrations, sources, layout, nbytes, in_place, leaves, leave=None):
        self.model_id, self.registrations, self.sources, self.layout, self.nbytes, self.in_place, self.leaves, self.leave = model_id, registrations, sources, layout, nbytes, in_place, leaves, leave

    def close(self):
        # unlocks (waits for the work queued on the GPU) and frees its buffer; tensors locked in place stay the model's, in pageable RAM
        if self.leave is not None:  # its owner stops reading it first
            self.leave()
            self.leave = None
        for registration in self.registrations:
            registration.close()
        self.registrations, self.sources = [], None


# How a block enters the pinned pool, made once for its layout: the page ranges to lock in place [(start, end, storages)] and their sources
# [(offset in the block's VRAM buffer, uint8 tensor)], the runs copied into a buffer of locked RAM of its own (_copy_runs), the size of that
# buffer, its pieces [(offset in the VRAM buffer, offset in the buffer, bytes)], the bytes locked and the plain tensors as (address, bytes)
_PoolPlan = collections.namedtuple("_PoolPlan", "layout ranges sources runs copy_nbytes pieces nbytes leaves mapped fill leave added block flags", defaults=(None, None, None, None, 0)) # mapped: the pages of the
# tensors mapped from a checkpoint file [(start, end)] (_mapped_pages), dropped from the working set once copied. fill(buffer, helpers), if not None, fills the buffer instead of the runs;
# leave(), if not None, is called before the entry's RAM goes; added, if not None, the RAM the entry takes from the system's available RAM (copy_nbytes: a fill that drops as much of its sources from the working
# set takes less, none when they all were there); block(nbytes), if not None, makes the buffer instead of pinned.block (e.g. pinned.shared_block); flags: of the
# buffer's registration (2: mapped for the GPU, which reads it in place)


class _PinnedPool:
    """Reserved RAM shared by the blocks that the running models stream at each pass (offload.all(pinPool=...)), instead of RAM pinned for
    good for each model, which a model keeps even while it does not run. A block enters when it is first transferred (or, during the short
    calls of cpuCompute, when the balance of the CPU and the PCIe link wants it streamed): the pages that its tensors in private RAM (made at
    load: concatenations, quantization) fill are locked in place, the rest (tensors mapped from a checkpoint file, whose locking in place is
    slow) copied into locked RAM of its own. Its transfers then read pinned memory: full speed, no copy through the staging ring. The pool takes the
    blocks out of VRAM spread evenly, up to the reserved RAM that the pinned models and the staging rings leave, while the system keeps
    POOL_RAM_FLOOR available; the blocks it cannot take cross the staging ring. Entries leave only at quiet points (unlocking waits for all
    the work queued on the GPU): when a model is loaded, the entries of the models that do not run go if its own needs and theirs exceed the
    room or the available RAM is short, and those of the other models of its offload object as far as they would make the object's entries
    larger than those of its largest model (pinning that model for good would lock as much); the models unloaded with the RAM short; an
    offload object released. Shared by the offload objects of the process (e.g. a language model and an image model)."""

    def __init__(self):
        self.entries = weakref.WeakKeyDictionary() # offload object -> {entry name: _PoolEntry}
        self.used = weakref.WeakKeyDictionary() # offload object -> {model id: when it was last loaded}
        self.wholes = weakref.WeakKeyDictionary() # offload object -> {model id: bytes of all its blocks the pool takes, when it was last loaded}
        self.pending = {} # (id of the offload object, entry name) -> (future of its preparation, bytes it may lock)
        self.guard = threading.Lock()
        self.executor = self.helpers = None
        self.version = 0 # changes when an entry is added or leaves
        self.epoch = 0 # changes at each quiet point
        self.full = False # a preparation found no room (reserved RAM, available RAM, a lock refused): no growth until the next quiet point
        self.clock = 0
        self.dropped_epoch = -1 # the quiet point after which the idle models of other offload objects last dropped their pages (_drop_idle_pages)
        self.shortfalls = weakref.WeakKeyDictionary() # offload object -> bytes of blocks of its running models refused since its last quiet point (reclaim_for)

    def entry(self, manager, entry_name):
        entries = self.entries.get(manager)
        return None if entries is None else entries.get(entry_name)

    def involved(self, manager, entry_name):
        return self.entry(manager, entry_name) is not None or (id(manager), entry_name) in self.pending

    def reserved(self):
        with self.guard:
            return builtins.sum(nbytes for _, nbytes in self.pending.values())

    def stats(self):
        # {model id: (blocks, bytes locked, of which in place)} of the entries (any thread)
        result = {}
        with self.guard:
            entries = [entry for entries in list(self.entries.values()) for entry in entries.values()]
        for entry in entries:
            blocks, nbytes, in_place = result.get(entry.model_id, (0, 0, 0))
            result[entry.model_id] = (blocks + 1, nbytes + entry.nbytes, in_place + builtins.sum(end - start for start, end in entry.in_place))
        return result

    @staticmethod
    def plan(items, layout):
        """How a block enters the pool (made once, at profile time: on the pool's thread or while a model runs, each Python or torch call waits
        for the GIL, a few ms). In place, the whole pages that a tensor in private RAM fills: a page it shares with other objects is never
        locked (its later tenants, e.g. short-lived tensors, would pass for pinned memory, and their copies to the GPU would no longer wait
        for the transfer before the memory is reused). Copied into locked RAM of its own: the tensors mapped from a checkpoint file (locking
        them in place is slow) and the ends of the others. Parts that lie the same distance apart in their source and in the block's VRAM
        buffer (layout) are copied together."""
        leaves = {}
        for _, t in items:
            for leaf in _staging_leaves(t):
                leaves.setdefault((leaf.data_ptr(), leaf.numel() * leaf.element_size()), leaf)
        keys = sorted(leaves)
        ranges, in_place, copied, mapped = [], [], [], [] # [start, end, storages]; [offset in the VRAM buffer, address, bytes, storage]; (address of the tensor, of the part, bytes)
        for key, private in builtins.zip(keys, _private_memory([pointer for pointer, _ in keys])):
            start, end = (key[0] + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE, (key[0] + key[1]) // PAGE_SIZE * PAGE_SIZE
            if not private or end <= start:
                copied.append((key[0], key[0], key[1]))
                if not private:
                    mapped.append(key)
                continue
            storage = leaves[key].untyped_storage()
            if ranges and start == ranges[-1][1]:
                ranges[-1][1] = end
                ranges[-1][2].append(storage)
            else:
                ranges.append([start, end, [storage]])
            in_place.append([layout[1][key[0]] + start - key[0], start, end - start, storage])
            copied += [part for part in ((key[0], key[0], start - key[0]), (key[0], end, key[0] + key[1] - end)) if part[2]]
        runs, offsets, copy_nbytes = _packed_layout({(0, part, nbytes): None for _, part, nbytes in copied})
        def merged(pieces, same):  # pieces sorted by offset in the VRAM buffer: [offset, source, bytes, owner]
            out = []
            for piece in sorted(pieces, key=lambda piece: piece[:3]):
                last = out[-1] if out else None
                if last is not None and same(last, piece) and 0 <= piece[1] - last[1] - last[2] == piece[0] - last[0] - last[2] <= RING_RUN_GAP:
                    last[2] = piece[1] + piece[2] - last[1]
                else:
                    out.append(piece)
            return out
        with torch.inference_mode(False):
            sources = [(offset, torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage, src - storage.data_ptr(), (nbytes,)))
                       for offset, src, nbytes, storage in merged(in_place, lambda a, b: a[3].data_ptr() == b[3].data_ptr())]
        pieces = merged([[layout[1][pointer] + part - pointer, offsets[part], nbytes, None] for pointer, part, nbytes in copied], lambda a, b: True)
        copy_nbytes = (copy_nbytes + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE if copied else 0
        return _PoolPlan(layout, [(start, end, storages) for start, end, storages in ranges], sources, runs, copy_nbytes, [tuple(piece[:3]) for piece in pieces],
                         builtins.sum(end - start for start, end, _ in ranges) + copy_nbytes, tuple(keys), _mapped_pages(mapped))

    def prepare(self, manager, model_id, entry_name, plan, direct=True):
        """The future of a block's entry, made on the pool's thread from its plan: True once it is in, False if it could not enter. direct
        False: the staging ring copies the same block from its mapping in this pass, so the entry is copied from there too (read by the
        drive itself as well, the block would be read twice)."""
        key = (id(manager), entry_name)
        with self.guard:
            found = self.pending.get(key)
            if found is None:
                if self.executor is None:
                    self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mmgp_pool", initializer=torch.cuda.set_device, initargs=(torch.cuda.current_device(),))
                    self.helpers = ThreadPoolExecutor(max_workers=RING_COPY_THREADS, thread_name_prefix="mmgp_pool_copy")
                found = self.pending[key] = (self.executor.submit(self._prepare, manager, model_id, entry_name, plan, manager.max_reservable_memory, direct), plan.nbytes)
        return found[0]

    def _prepare(self, manager, model_id, entry_name, plan, cap, direct=True):
        # on the pool's thread: the copy and the locks of a block, refused if the reserved RAM, the available RAM or a lock refuses it (e.g. 712,
        # a page already locked by someone else)
        registrations, device = [], torch.cuda.current_device()
        try:
            reserved, added = pinned.fits(plan.nbytes, cap), plan.copy_nbytes if plan.added is None else plan.added
            floor = _stream_floor(manager, model_id)
            if reserved and psutil.virtual_memory().available - added < floor:
                self._drop_idle_pages(manager, floor + added)
                if psutil.virtual_memory().available - added < floor: # the pages of its own experts in VRAM, before refusing
                    for residency in manager.expert_residency.values():
                        residency.release_copied_pages(wait=True)
            if reserved and psutil.virtual_memory().available - added >= floor:  # also for an entry locked in place: under the floor its pages stay the system's to trim
                for start, end, storages in plan.ranges:
                    registration = pinned.Registration(storages, start, end - start, device, kind="pool")
                    if int(registration.register()) != 0:
                        break
                    registrations.append(registration)
                else:
                    if plan.copy_nbytes:
                        buffer, owner = (plan.block or pinned.block)(plan.copy_nbytes)
                        if plan.fill is not None:
                            plan.fill(buffer, self.helpers)
                        else:
                            _copy_runs(buffer.data_ptr(), plan.runs, self.helpers, direct=direct, mapped=False, uncached=True)  # locked RAM that keeps them, not the file cache
                            _drop_mapped_pages(plan.mapped)
                        registration = pinned.Registration(owner, buffer.data_ptr(), plan.copy_nbytes, device, flags=plan.flags, kind="pool")
                        if int(registration.register()) == 0:
                            registrations.append(registration)
            if len(registrations) == len(plan.ranges) + bool(plan.copy_nbytes):
                with torch.inference_mode(False):
                    sources = plan.sources + [(offset, buffer[start:start + nbytes]) for offset, start, nbytes in plan.pieces]
                entry = _PoolEntry(model_id, registrations, sources, plan.layout, plan.nbytes, [(start, end) for start, end, _ in plan.ranges], plan.leaves, plan.leave)
                with self.guard:
                    self.entries.setdefault(manager, {})[entry_name] = entry
                    self.version += 1
                return True
            for registration in registrations: # refused: nothing of the block stays locked (a rare wait for the GPU)
                registration.close()
            if not self.full and manager.verboseLevel >= 1:
                tqdm.write(f"Pinned pool full ({builtins.sum(value[1] for value in self.stats().values())/ONE_MB:0.0f} MB): the other blocks of '{model_id}' cross the staging ring")
            with self.guard:
                self.shortfalls[manager] = self.shortfalls.get(manager, 0) + plan.nbytes
            self.full = True
            return False
        finally:
            with self.guard:
                del self.pending[(id(manager), entry_name)]

    def release(self, manager, entry_names):
        # at a quiet point: the entries leave (each unlock waits for the work queued on the GPU)
        with self.guard:
            entries = self.entries.get(manager, {})
            leaving = [entries.pop(entry_name) for entry_name in entry_names]
        for entry_name, entry in builtins.zip(entry_names, leaving):
            entry.close()
            manager.staged_entries.pop(entry_name, None)
        self.version += 1

    def make_room(self, manager, model_id=None, need=0, whole=0, ring=0, ram=0):
        """A quiet point (the GPU has finished the work of the models unloaded), before model_id runs if not None: the entries of the models
        that do not run leave, those of the models used least recently first and their last entered first (those left stay spread evenly),
        while the room left is short of need (the bytes the pool may still lock for model_id) and ring (those of the staging ring its blocks
        cross until they enter), the system's available RAM is under POOL_RAM_FLOOR or, for the other models of manager, its entries and need
        exceed the largest whole (the bytes of all the blocks the pool takes for a model, model_id's being whole): a text encoder's entries
        leave when its transformer runs, a few of the transformer's when the text encoder runs again. Entries whose block's tensors were
        replaced leave too. Then, if the available RAM is short of need, ring and ram (the checkpoint pages its transfers will read), whatever
        the memory profile, the idle models of the other offload objects drop their checkpoint pages (_drop_idle_pages)."""
        self.full, self.epoch = False, self.epoch + 1
        pinned.collect() # the locked buffers retired since the last quiet point (outgrown staging slots) are unlocked
        largest = math.inf
        if model_id is not None:
            self.clock += 1
            self.used.setdefault(manager, {})[model_id] = self.clock
            wholes = self.wholes.setdefault(manager, {})
            wholes[model_id] = whole
            largest = builtins.max(wholes.values())
            stale = [entry_name for entry_name, entry in self.entries.get(manager, {}).items() if entry.model_id == model_id and not set(entry.leaves) <= manager._pool_leaves(entry_name)]
            if stale:
                self.release(manager, stale)
                manager.block_items = {key: found for key, found in manager.block_items.items() if key[0] not in stale}
        idle = {} # the models that do not run: not loaded, or loaded in a parked offload object (offload.park), which gives way to the others
        for other, entries in list(self.entries.items()):
            for entry_name, entry in list(entries.items()):
                if other.idle(entry.model_id) and (other is not manager or entry.model_id != model_id):
                    idle.setdefault((self.used.get(other, {}).get(entry.model_id, 0), id(other)), (other, entry.model_id, []))[2].append(entry_name)
        held = builtins.sum(entry.nbytes for entry in self.entries.get(manager, {}).values())
        released = {}
        for key in sorted(idle):
            other, other_model, entry_names = idle[key]
            for entry_name in reversed(entry_names):
                room = pinned.room(manager.max_reservable_memory) - self.reserved()
                if room >= need + ring and psutil.virtual_memory().available >= POOL_RAM_FLOOR and (other is not manager or held + need <= largest):
                    break
                nbytes = self.entries[other][entry_name].nbytes
                self.release(other, [entry_name])
                released[(id(other), other_model)] = released.get((id(other), other_model), 0) + nbytes
                held -= nbytes if other is manager else 0
        if released and manager.verboseLevel >= 1:
            tqdm.write(f"Pinned pool: released {', '.join(f'{nbytes/ONE_MB:0.0f} MB of {other_model}' for (_, other_model), nbytes in released.items())}" + (f" for '{model_id}'" if model_id is not None else " (RAM short)"))
        if need + ring + ram and psutil.virtual_memory().available < POOL_RAM_FLOOR + need + ring + ram:
            self._drop_idle_pages(manager, POOL_RAM_FLOOR + need + ring + ram)
        if model_id is not None:
            with self.guard:
                refused = self.shortfalls.pop(manager, 0) # blocks refused while it last ran: the preload decides those out of VRAM during the run
            if need or refused:
                self._reclaim_pinned(manager, builtins.max(need + ring, refused))
        elif ring and not torch.cuda.is_current_stream_capturing(): # a staging ring made for blocks that stream (_create_ring)
            self._reclaim_pinned(manager, ring)

    def reclaim_for(self, manager):
        # On the main thread, at the transfer of a block of a running model of manager after blocks of it were refused for room (between two
        # quiet points: a model kept loaded from one request to the next has none): the reclaim of a quiet point, once (unlocking waits for
        # the work queued on the GPU), then the pool may grow again
        with self.guard:
            refused = self.shortfalls.pop(manager, 0)
        if refused and self._reclaim_pinned(manager, refused):
            self.full, self.epoch = False, self.epoch + 1

    def _reclaim_pinned(self, manager, need):
        # Still short of need after the idle entries and pages, at this quiet point: the buffers pinned for good of the idle models of the
        # other offload objects (e.g. a video model's transformer while a language model runs) give the rest, their last ranked first (the
        # blocks left pinned stay spread evenly). A buffer copied from a checkpoint is freed (RAM and reserved RAM); one made at load, only
        # unlocked (reserved RAM: its RAM stays the model's), while the reserved RAM alone is short. They come back when their model loads.
        # Before any of them, the reserved RAM promised to those models' blocks pinned at their first run (offload._unpromise).
        if not POOL_RECLAIMS_PINNED:
            return 0
        budget_short = need - (pinned.room(manager.max_reservable_memory) - self.reserved()) if manager.max_reservable_memory > 0 else 0
        ram_short = POOL_RAM_FLOOR + need - psutil.virtual_memory().available
        if budget_short <= 0 and ram_short <= 0:
            return 0
        if _spare_buffers or runtime._reserved_caches: # shared-memory GPU: the locked buffers kept for reuse go first (they hold nothing), then the caches grown into reserved RAM
            fits = lambda: (manager.max_reservable_memory <= 0 or need <= pinned.room(manager.max_reservable_memory) - self.reserved()) and POOL_RAM_FLOOR + need <= psutil.virtual_memory().available
            released = _release_spares(fits)
            released += _shrink_caches(fits, manager)
            budget_short = need - (pinned.room(manager.max_reservable_memory) - self.reserved()) if manager.max_reservable_memory > 0 else 0
            ram_short = POOL_RAM_FLOOR + need - psutil.virtual_memory().available
            if budget_short <= 0 and ram_short <= 0:
                return released
        idle = [(other, model_id, model) for other in list(_managers) if other is not manager and other.models is not None
                for model_id, model in other.models.items() if model_id not in other.active_models_ids and not getattr(model, "_mm_in_place", False)  # read in place: views of that RAM
                and not getattr(model, "_mm_keep_in_ram", False)]  # kept in reserved RAM: never given back
        victims = [(record.rank, other, model_id, record) for other, model_id, model in idle for record in getattr(model, "_mm_pinned_buffers", ()) if record.state == "locked"]
        reclaimed = {}
        for other, model_id, _ in idle: # first what frees nothing: the reserved RAM promised to their blocks that have not run yet
            if budget_short <= 0:
                break
            given = other._unpromise(model_id, budget_short)
            if given:
                budget_short, reclaimed[(other, model_id)] = budget_short - given, given
        with torch.inference_mode(False):
            for _, other, model_id, record in sorted(victims, key=lambda victim: victim[0], reverse=True):
                if budget_short <= 0 and ram_short <= 0:
                    break
                if ram_short > 0 and record.mapped:
                    record.free()
                    ram_short -= record.nbytes
                elif budget_short > 0:
                    record.unlock() # locked again in place at its next load, without a copy
                else:
                    continue
                budget_short -= record.nbytes
                reclaimed[(other, model_id)] = reclaimed.get((other, model_id), 0) + record.nbytes
        for other, model_id in reclaimed:
            other._pinning_changed(model_id)
        if reclaimed and manager.verboseLevel >= 1:
            tqdm.write(f"Pinned pool: {', '.join(f'{nbytes/ONE_MB:0.0f} MB pinned for {model_id}' for (_, model_id), nbytes in reclaimed.items())} given back while it does not run")
        return builtins.sum(reclaimed.values())

    def _drop_idle_pages(self, manager, target):
        # The available RAM is short for a model of manager (when it loads or is pinned, in any memory profile, or when its block is refused
        # by the pool): the checkpoint pages read by the models of the other offload objects that do not run, or are parked (e.g. a language
        # model kept loaded beside a video model, whose pages stay in the working set until Windows trims them, which it hardly does) leave
        # it, until target bytes are available, once per quiet point. On the standby list they count as available and come back without
        # reading the drive while they stay there; their experts' pages follow (an idle language model's). The idle models of manager are left to its own policy (_drops_pages). Windows only:
        # elsewhere the available RAM already counts these pages
        if not POOL_DROPS_IDLE_PAGES or self.dropped_epoch == self.epoch:
            return
        self.dropped_epoch = self.epoch
        before, dropped = psutil.virtual_memory().available, set()
        for other in [other for other in list(_managers) if other is not manager]:
            for entry in list(other.blocks_of_modules):
                model_id = entry.split("/", 1)[0]
                if model_id in other.active_models_ids and not other.parked or model_id in other.pages_dropped or getattr(other.models[model_id], "_mm_keep_in_ram", False):  # dropped already, since it last ran; kept in RAM
                    continue
                ranges = other._mapped_pages(entry)
                if ranges:
                    _drop_mapped_pages(ranges)
                    dropped.add((other, model_id))
                    if psutil.virtual_memory().available >= target:
                        break
            else:
                for model_id in {model_id for owner, model_id in dropped if owner is other}:
                    other.pages_dropped.add(model_id)  # all of its pages: none left to drop until it runs again (gpu_load)
                # then the experts of its models: the pages their passes read through the mapping (a language model's decoding), bank by bank
                for model_id, residency in list(other.expert_residency.items()):
                    if model_id in other.active_models_ids and not other.parked or (model_id, "experts") in other.pages_dropped or getattr(other.models[model_id], "_mm_keep_in_ram", False) in ("experts", "hot"):
                        continue
                    for bank in residency.banks:
                        ranges = _mapped_pages([span for name in bank.expert_tensor_names for span in _tensor_spans(getattr(bank, name).data)])
                        if ranges:
                            _drop_mapped_pages(ranges)
                            dropped.add((other, model_id))
                            if psutil.virtual_memory().available >= target:
                                break
                    else:
                        other.pages_dropped.add((model_id, "experts"))
                        continue
                    break
                else:
                    continue
            break
        if dropped and manager.verboseLevel >= 1:
            available = psutil.virtual_memory().available
            tqdm.write(f"The RAM is short: the checkpoint pages read by {', '.join(sorted(repr(model_id) for _, model_id in dropped))}, which do not run, "
                       f"left the working set: {(available - before) / ONE_MB:0.0f} MB more available ({available / ONE_MB:0.0f} MB)")

    def close(self, manager):
        # an offload object is released: its preparations end (those queued and not started are dropped: the drive would read the rest of a
        # model that leaves), its entries leave
        with self.guard:
            pending = [(key, future) for key, (future, _) in self.pending.items() if key[0] == id(manager)]
            for key, future in pending:
                if future.cancel():
                    del self.pending[key]
        for _, future in pending:
            if not future.cancelled():
                future.result()
        with self.guard:
            leaving = self.entries.pop(manager, {})
        for entry in leaving.values():
            entry.close()
        self.used.pop(manager, None)
        self.wholes.pop(manager, None)
        self.version += 1

_pool = _PinnedPool()
_managers = weakref.WeakSet() # the offload objects of the process (_PinnedPool._drop_idle_pages)
# The reserved RAM promised to the buffers pinned when their block first runs (offload.pins_ahead and those being filled), of every offload
# object: their plan gave it to them (_pin_models) but none of it is locked before their model runs, so that whatever locks reserved RAM
# in between (LoRAs, experts, a text encoder that runs first, a state ring, another object's pool) counts it as taken (pinned.fits, pinned.room)
pinned.promised = lambda: builtins.sum(manager.promised for manager in builtins.list(_managers))
_activity = 0.0 # time.monotonic() of the last load or unload of a model or of LoRAs in the process (trim_idle)

def _active():
    global _activity
    _activity = time.monotonic()


def _plain_lora(lora_data):
    # LoRA and diff adapters have no effect at scaling 0 (their forwards skip them); DoRA and LoKr adapters steer the forward path
    return lora_data[3] is None and (len(lora_data) < 6 or lora_data[5].get("type", "lora") != "lokr")


def _prefetch_thread(device):
    # the prefetch thread: its VRAM shortages are released by the thread waiting for its transfers (memory_pressure.wait), which runs the blocks
    torch.cuda.set_device(device)
    memory_pressure.helper_thread()

def _run_in_grad_modes(inference_mode, grad_enabled, fn, *args):
    with torch.inference_mode(inference_mode), torch.set_grad_enabled(grad_enabled):
        return fn(*args)

def _pageable_nbytes(p):
    sub_tensors = _get_quantized_subtensors(p)
    tensors = [t for _, t in sub_tensors] if sub_tensors else [p.data if type(p) is torch.nn.Parameter else p]
    return sum(t.numel() * t.element_size() for t in tensors if not t.is_pinned())

def _extract_tie_weights_from_sd(sd , sd_name, verboseLevel =1):
    tied_weights = {}
    tied_weights_count = 0
    tied_weights_total = 0
    tied_weights_last = None
    ref_cache = {}

    for n, p in sd.items():
        ref = _get_tensor_ref(p)
        match = ref_cache.get(ref, None)
        if match != None:
            match_name, match_size = match
            tied_weights_count += 1
            tied_weights_total += match_size
            if verboseLevel >=1:
                tied_weights_last = f"{match_name} <-> {n}"
            tied_weights[n] = match_name
        else:
            length = torch.numel(p.data) * p.data.element_size() 
            ref_cache[ref] = (n, length)
        
    if verboseLevel >=2 and tied_weights_count > 0:
        if tied_weights_count == 1:
            print(f"Tied weights of {tied_weights_total/ONE_MB:0.2f} MB detected: {tied_weights_last}")
        else:
            print(f"Found {tied_weights_count} tied weights for a total of {tied_weights_total/ONE_MB:0.2f} MB, last : {tied_weights_last}")
    return tied_weights

def _lora_pin_cap(model):
    # A wrapper can collect LoRA targets from several managed models. They share the process's pinned bytes and promises.
    sub_loras = getattr(model, "_subloras", None) or ()
    targets = (model, *(sub_loras.values() if isinstance(sub_loras, dict) else sub_loras))
    caps = [owner[0].max_reservable_memory for target in targets if (owner := runtime._owner(target)) is not None]
    return min(caps, default=None)


def _pin_sd_to_memory(sd, sd_name, tied_weights = None, gig_tensor_size = BIG_TENSOR_MAX_SIZE, verboseLevel = 1, transposed = {}, cap=None):
    # the tensors of the state dicts (LoRAs) moved into buffers of locked RAM of their own, as far as the reserved RAM budget allows: each
    # tensor is swapped in place with its pinned copy (its tied names follow it), which frees its source. transposed: id -> tensor to store
    # transposed (_prepare_joined_loras): they are written so directly, and leave this dictionary
    names_list = sd_name if isinstance(sd, list) else [sd_name]

    if 0 < pinned.limit_bytes <= pinned.total_bytes:
        if  verboseLevel>=1 :
            print(f"Unable to pin data of '{','.join(names_list)}' to reserved RAM as there is no reserved RAM left. Transfer speed from RAM to VRAM will may be slower.")
        return

    
    if isinstance(sd, list):
        new_sd = {}
        for i, sub_sd,  in enumerate(sd):
            for k, v in sub_sd.items():
                new_sd[str(i) + "#" + k] =v
        sd = new_sd
        del new_sd
        sub_sd = None

    if isinstance(tied_weights, list):
        new_tied_weights = {}
        for i, sub_tied_weights,  in enumerate(tied_weights):
            for k, v in sub_tied_weights.items():
                new_tied_weights[str(i) + "#" + k] = str(i) + "#" + v
        tied_weights = new_tied_weights
        del new_tied_weights
        sub_tied_weights = None

    current_big_tensor_size = 0
    big_tensor_no  = 0
    big_tensors_sizes = []
    tensor_map_indexes = []
    total_tensor_bytes = 0

    for n, p in sd.items():
        if tied_weights == None or not n in tied_weights :
            length = torch.numel(p.data) * p.data.element_size() 

            if current_big_tensor_size + length > gig_tensor_size :
                big_tensors_sizes.append(current_big_tensor_size)
                current_big_tensor_size = 0
                big_tensor_no += 1

            itemsize = p.data.dtype.itemsize
            if current_big_tensor_size % itemsize:
                current_big_tensor_size += itemsize - current_big_tensor_size % itemsize
            tensor_map_indexes.append((big_tensor_no, current_big_tensor_size, length  ))
            current_big_tensor_size += length

            total_tensor_bytes += length
  
    big_tensors_sizes.append(current_big_tensor_size)

    big_tensors, owners = [], []
    last_big_tensor = 0
    total = 0
    planned = 0 # page-rounded bytes of the blocks, locked only once they are filled
    incomplete_pinning = False
    if cap is None:  # standalone state dict, without an offload object's configured budget
        cap = _get_max_reservable_memory(_get_perc_reserved_mem_max())
    for size in big_tensors_sizes:
        rounded = -(-size // pinned.PAGE) * pinned.PAGE
        try:
            current_big_tensor, owner = pinned.block(rounded) if pinned.fits(planned + rounded, cap) else (None, None)
        except (MemoryError, RuntimeError):
            pinned.refused(planned + rounded)
            current_big_tensor = None
        if current_big_tensor is None:
            incomplete_pinning = True
            print(f"Unable to pin more tensors for '{sd_name}' as the maximum reservable memory has been reached ({total/ONE_MB:.2f} MB). Transfer speed from RAM to VRAM may be slower.")
            break
        big_tensors.append(current_big_tensor[:size])
        owners.append(owner)
        last_big_tensor += 1
        total += size
        planned += rounded

    # as for models (_pin_to_memory): copied by threads, which read what a drive must read ahead, fault the new pages and release the sources
    # (locking the pages first would commit them one by one in the driver); then locked in place, which takes about 1 ms per 256 MB
    copier = _ReadAheadPinningCopier()
    copier.start_block(0)
    try:
        tensor_no = 0
        tied = {} if tied_weights is None else tied_weights
        for n, p  in sd.items():
            if n not in tied:
                big_tensor_no, offset, length = tensor_map_indexes[tensor_no]
                if big_tensor_no>=0 and big_tensor_no < last_big_tensor:
                    current_big_tensor = big_tensors[big_tensor_no]
                    length = torch.numel(p.data) * p.data.element_size()
                    if transposed.pop(id(p), None) is not None:
                        copier.transpose(current_big_tensor.data_ptr() + offset, p.data)
                        q = current_big_tensor[offset:offset + length].view(p.dtype).view(p.shape[1], p.shape[0])
                    else:
                        q = _move_to_pinned_tensor(p.data, current_big_tensor, offset, length, copier)
                    torch.utils.swap_tensors(p, q)
                    del q
                tensor_no += 1
            del p
    finally:
        copier.close()
    for current_big_tensor, owner, size in zip(big_tensors, owners, big_tensors_sizes):
        if owner is not None: # refused: its tensors stay in normal RAM
            owner.registration = pinned.lock(owner.base, current_big_tensor.data_ptr(), -(-size // pinned.PAGE) * pinned.PAGE, "lora")
            if owner.registration is None:
                pinned.refused(size)
                incomplete_pinning = True
    for n, q_name in tied.items(): # once their targets are pinned (or, beyond the budget, left where they were), wherever they come in sd
        sd[n].data = sd[q_name].data


    if verboseLevel >=1:
        if incomplete_pinning :
            if len(names_list) > 1:
                print(f"'{','.join(names_list)}' were partially pinned to reserved RAM: {last_big_tensor} large blocks spread across {total/ONE_MB:.2f} MB")
            else:
                print(f"'{','.join(names_list)}' was partially pinned to reserved RAM: {last_big_tensor} large blocks spread across {total/ONE_MB:.2f} MB")
        else:
            if len(names_list) > 1:
                print(f"'{','.join(names_list)}' were pinned entirely to reserved RAM: {last_big_tensor} large blocks spread across {total/ONE_MB:.2f} MB")
            else:
                print(f"'{','.join(names_list)}' was pinned entirely to reserved RAM: {last_big_tensor} large blocks spread across {total/ONE_MB:.2f} MB")


    return 


def _pin_to_memory(model, model_id, partialPinning = False, pinnedPEFTLora = True, big_tensor_size = BIG_TENSOR_MAX_SIZE, perc_reserved_mem_max = 0,verboseLevel = 1, loading_callback=None, ranks = None, defer = False):
    # ranks: id of each tensor to pin -> its priority (lowest first, pinning stops where the reserved RAM runs out); all of them if None.
    # defer (with ranks): the buffers copied from a checkpoint mapping are only laid out (_PinnedBuffer.deferred), filled when their block
    # first runs (offload._pin_ahead) instead of now; those of weights made at load, which no file gives back, are locked now

    if 0 < pinned.limit_bytes <= pinned.total_bytes:

        if  verboseLevel>=1 :
            print(f"Unable to pin data of '{model_id}' to reserved RAM as there is no reserved RAM left. Transfer speed from RAM to VRAM may be slower.")
        return
    
    if partialPinning and ranks is None:
        towers_names, _ = _detect_main_towers(model)


    perc_reserved_mem_max = _get_perc_reserved_mem_max(perc_reserved_mem_max)
    max_reservable_memory = _get_max_reservable_memory(perc_reserved_mem_max) 

    current_big_tensor_size = 0
    big_tensor_no  = 0
    big_tensors_sizes, big_tensors_keys, current_key = [], [], None # keys: (rank, copied from a checkpoint mapping) of each buffer, with ranks
    tensor_map_indexes = []
    total_tensor_bytes = 0

    params_dict = {} #  OrderedDict
    for k, sub_module in model.named_modules():
        include = True
        if partialPinning and ranks is None:
            include = any(k.startswith(pre) for pre in towers_names)
        if include and not pinnedPEFTLora and ".lora_" in k:
            include = False

        if include:
            # tensors without elements have no bytes to pin (alone in a buffer, the driver would refuse to lock it)
            params_dict.update( { k + '.' + n : (p,  False) for n, p in sub_module.named_parameters(recurse=False) if (ranks is None or id(p) in ranks) and not _is_mapped(p) and p.numel() }  )
            params_dict.update( { k + '.' + n : (b,  True) for n, b in sub_module.named_buffers(recurse=False) if (ranks is None or id(b) in ranks) and b.numel() }  )
    origins = {}
    if ranks is not None:
        # blocks of their own (a rank is an entry): those copied from a checkpoint mapping first, then those made at load, in buffers apart
        # (reclaim: the first are freed and copied again from their views, the others only unlocked)
        leaves = {id(p): [tensor.data_ptr() for _, tensor in (_get_quantized_subtensors(p) or [(None, p.data)]) if tensor.numel()] for _, (p, _) in params_dict.items()}
        pointers = sorted({pointer for values in leaves.values() for pointer in values})
        private = dict(zip(pointers, _private_memory(pointers)))
        origins = {key: not builtins.all(private[pointer] for pointer in values) for key, values in leaves.items()}
        del leaves, pointers, private
        params_dict = dict(sorted(params_dict.items(), key=lambda item: (ranks[id(item[1][0])], not origins[id(item[1][0])])))
        # (deferred buffers: how their checkpoint is read is decided as they fill, read_ahead.split_reads: by its drive, through the file
        # cache, or from its mapping)

    if  verboseLevel>=1 and not defer: # (deferred: one line once its reserved RAM is planned, below)
        if partialPinning:
            if len(params_dict) == 0:
                print(f"Unable to apply Partial of '{model_id}' as no isolated main structures were found")
            else:
                print(f"Partial pinning of data of '{model_id}' to reserved RAM")
        else:
            print(f"Pinning data of '{model_id}' to reserved RAM")

    if len(params_dict) == 0:
        return

    ref_cache = {}
    tied_weights = {}
    tied_weights_count = 0
    tied_weights_total = 0
    tied_weights_last = None

    for n, (p, is_buffer) in params_dict.items():
        ref = _get_tensor_ref(p)
        match = ref_cache.get(ref, None)
        if match != None:
            match_name, match_size = match
            tied_weights[n] = match_name
            if not is_buffer or verboseLevel >= 2: # shared buffers (the scalar scales of split projections) are not tied weights
                tied_weights_count += 1
                tied_weights_total += match_size
                if verboseLevel >=1:
                    tied_weights_last = f"{match_name} <-> {n}"
        else:
            sub_tensors = _get_quantized_subtensors(p)
            if sub_tensors:
                if builtins.all(t.is_pinned() for _, t in sub_tensors):
                    params_dict[n] = (None, False)
                    del sub_tensors
                    continue
                length = builtins.sum(_block_aligned(t.numel() * t.element_size()) for _, t in sub_tensors) # each inner tensor aligned
            else:
                if p.data.is_pinned():
                    params_dict[n] = (None, False)
                    continue
                length = torch.numel(p.data) * p.data.element_size()

            ref_cache[ref] = (n, length)
            key = None if ranks is None else (ranks[id(p)], origins[id(p)])
            if current_big_tensor_size != 0 and (current_big_tensor_size + length > big_tensor_size or key != current_key):
                big_tensors_sizes.append(current_big_tensor_size)
                big_tensors_keys.append(current_key)
                current_big_tensor_size = 0
                big_tensor_no += 1
            current_key = key

            del sub_tensors
            current_big_tensor_size = _block_aligned(current_big_tensor_size) # aligned as a CUDA allocation: a block can move as one buffer
            tensor_map_indexes.append((big_tensor_no, current_big_tensor_size, length  ))
            current_big_tensor_size += length

            total_tensor_bytes += length
    if verboseLevel >=1 and tied_weights_count > 0:
        if  tied_weights_count == 1:
            print(f"Tied weights of {tied_weights_total/ONE_MB:0.2f} MB detected: {tied_weights_last}")
        else:
            print(f"Found {tied_weights_count} tied weights for a total of {tied_weights_total/ONE_MB:0.2f} MB, last : {tied_weights_last}")
              

    big_tensors_sizes.append(current_big_tensor_size)
    big_tensors_keys.append(current_key)
    if not pinned.LOCKS_RAM: # driver pinned memory: blocks of at least BIG_TENSOR_MIN_SIZE (locked RAM is exact)
        big_tensors_sizes = [max(size, BIG_TENSOR_MIN_SIZE) for size in big_tensors_sizes]

    if total_tensor_bytes == 0:
        return

    pinning_total = now_bytes = 0 # the buffers copied and locked now, which the pinning phase counts: not those filled when their block first runs
    planned_bytes = pinned.total_bytes + pinned.promised() # (promised: the buffers of the models pinned before it that fill when their blocks run)
    for size, key in zip(big_tensors_sizes, big_tensors_keys):
        planned_bytes += size
        if max_reservable_memory > 0 and planned_bytes >= max_reservable_memory:
            break
        if not (defer and key[1]):
            pinning_total, now_bytes = pinning_total + 1, now_bytes + size
    if defer and now_bytes < BIG_TENSOR_MIN_SIZE:
        pinning_total = 0 # a few small tensors made at load: no pinning phase worth showing

    big_tensors = []
    total = deferred_bytes = 0 # deferred: the bytes of the buffers pinned when their block first runs
    registered = 0
    

    failed_planned_allocation = False
    if loading_callback is not None: loading_callback.check_abort()
    gc.collect()
    dummy_pinned_tensor = None
    if not pinned.LOCKS_RAM: # driver pinned memory: RESERVED_RAM_MIN_AVAILABLE of it kept free for the pinned allocations made after
        try:
            dummy_pinned_tensor = torch.empty( RESERVED_RAM_MIN_AVAILABLE, dtype= torch.uint8, pin_memory=True, device="cpu")
        except (MemoryError, RuntimeError) as error:
            flush_torch_caches()
            print(f"Unable to allocate the reserved RAM probe: {error}")
            return

    last_allocated_big_tensor = -1
    tensor_no = 0
    copier = _ReadAheadPinningCopier()
    owners = []
    records, items = [], {} # with ranks: a _PinnedBuffer per buffer, and the item of each pinned name (its tied names follow it)
    pinned_now = 0
    def report_pinned(blocks):
        nonlocal total, registered, pinned_now
        for block_no in blocks:
            if owners[block_no] is not None:
                if not copier.lock(big_tensors[block_no], owners[block_no]): # its tensors stay in normal RAM
                    total -= big_tensors[block_no].numel()
                    raise _PinningMemoryError(f"cudaHostRegister failed: {copier.lock_error}")
                registered += big_tensors[block_no].numel()
            if big_tensors[block_no] is not None: # (not a buffer filled when its block first runs)
                pinned_now += 1
                if loading_callback is not None and pinning_total: loading_callback.report("Pinning", pinned_now, pinning_total, model_id)
    try:
        for n, (p, is_buffer) in params_dict.items():
            if p is None: continue
            q_name = tied_weights.get(n,None)
            if q_name != None:
                q , _ = params_dict[q_name]
                sub_tensors = _get_quantized_subtensors(q)
                if sub_tensors:
                    sub_map = {name: tensor for name, tensor in sub_tensors}
                    _set_quantized_subtensors(p, sub_map)
                    del sub_map, sub_tensors
                else:
                    p.data = q.data
                if q_name in items:
                    items[q_name][4].append(p)
                q = None
            else:

                big_tensor_no, offset, length = tensor_map_indexes[tensor_no]
                if last_allocated_big_tensor <  big_tensor_no:
                    if loading_callback is not None: loading_callback.check_abort()
                    last_allocated_big_tensor += 1
                    size = big_tensors_sizes[last_allocated_big_tensor]
                    try:
                        if max_reservable_memory > 0 and ( (pinned.total_bytes + pinned.promised() + total + deferred_bytes - registered + size) >= max_reservable_memory):
                            dummy_pinned_tensor = None
                            failed_planned_allocation = True
                            # This buffer exceeds the plan's cap. No allocation or lock failed.
                            # Lowering the process-wide limit here would let a later staging
                            # allocation invalidate earlier promises that still fit the cap.
                            break

                        report_pinned(copier.wait(keep=1)) # the copies of the block two allocations back are done: it can be locked
                        if defer and big_tensors_keys[last_allocated_big_tensor][1]: # read when its block first runs: no RAM taken now
                            current_big_tensor, owner = None, None
                            records.append(_PinnedBuffer.deferred(big_tensors_keys[last_allocated_big_tensor], size))
                            deferred_bytes += size
                        else:
                            try:
                                current_big_tensor, owner = pinned.block(size)
                            except (MemoryError, RuntimeError) as error:
                                raise _PinningMemoryError(f"allocation of {size/ONE_MB:.2f} MB failed: {error}") from error
                            if ranks is not None and owner is not None:
                                records.append(_PinnedBuffer(big_tensors_keys[last_allocated_big_tensor], current_big_tensor, owner))
                            total += size
                        big_tensors.append(current_big_tensor)
                        owners.append(owner)
                        copier.start_block(last_allocated_big_tensor)
                        if len(big_tensors) == 1 and loading_callback is not None and pinning_total: # the phase starts with its first block: a model none of whose blocks can be allocated reports nothing
                            loading_callback.report("Pinning", 0, pinning_total, model_id)
                    except _PinningMemoryError as error:
                        print(f"Unable to pin more tensors for this model ({total/ONE_MB:.2f} MB): {error}")
                        dummy_pinned_tensor = None
                        failed_planned_allocation = True
                        pinned.limit_bytes = pinned.total_bytes + total - registered
                        flush_torch_caches()
                        break

                current_big_tensor = big_tensors[big_tensor_no]

                if is_buffer :
                    _force_load_buffer(p) # otherwise potential memory leak
                record = records[big_tensor_no] if records else None
                sub_tensors = _get_quantized_subtensors(p)
                if sub_tensors:
                    sub_offset = offset
                    new_subs, offsets = {}, []
                    sources = [tensor for _, tensor in sub_tensors] if record is not None and record.mapped else None # views of the file, kept
                    for name, tensor in sub_tensors:
                        length = torch.numel(tensor) * tensor.element_size()
                        new_subs[name] = tensor if current_big_tensor is None else _move_to_pinned_tensor(tensor, current_big_tensor, sub_offset, length, copier) # deferred: on its view until its block runs
                        offsets.append(sub_offset)
                        sub_offset += _block_aligned(length)
                        tensor = None
                    _set_quantized_subtensors(p, new_subs)
                    if record is not None:
                        record.items.append(items.setdefault(n, [p, list(new_subs), offsets, sources or [], []]))
                    del new_subs, sub_tensors, sources
                else:
                    length = torch.numel(p.data) * p.data.element_size()
                    source = p.data if record is not None and record.mapped else None # a view of the file, kept; a private source is freed
                    if current_big_tensor is not None: # deferred: on its view until its block runs
                        p.data = _move_to_pinned_tensor(p.data, current_big_tensor, offset, length, copier)
                    if record is not None:
                        record.items.append(items.setdefault(n, [p, None, [offset], [] if source is None else [source], []]))
                    source = None

                tensor_no += 1
            del p
        try:
            report_pinned(copier.wait())
        except _PinningMemoryError as error:
            print(f"Unable to lock more RAM for this model ({total/ONE_MB:.2f} MB): {error}")
            failed_planned_allocation = True
            pinned.limit_bytes = pinned.total_bytes + total - registered
    finally:
        copier.close() # also on cancellation: no copy may still write into blocks being freed
    del dummy_pinned_tensor,tied_weights, ref_cache
    for record in records:
        if record.state != "deferred":
            registration = getattr(record.owner, "registration", None)
            record.state = "locked" if registration is not None and registration.registered else "unlocked"
    if records:
        model._mm_pinned_buffers = getattr(model, "_mm_pinned_buffers", []) + records
    del records, items
    model._pinned_bytes = registered if pinned.LOCKS_RAM else total
    model._pinned_bytes_by_owner = pinned.LOCKS_RAM
    if not pinned.LOCKS_RAM: # legacy driver-allocated blocks retain their model-level accounting
        pinned.account(total, "model")
    del params_dict
    gc.collect()

    if verboseLevel >=1:
        if deferred_bytes:
            print(f"Reserved RAM planned for '{model_id}': {deferred_bytes/ONE_MB:.0f} MB, pinned as it first runs" + (f" ({total/ONE_MB:.0f} MB of weights made at load pinned now)" if total >= ONE_MB else ""))
        elif failed_planned_allocation and not total:
            tqdm.write(f"'{model_id}' was not pinned to reserved RAM. Its weights will load from ordinary RAM.")
        elif partialPinning or failed_planned_allocation:
            tqdm.write(f"The model was partially pinned to reserved RAM: {pinned_now} large blocks spread across {total/ONE_MB:.2f} MB")
        else:
            print(f"The whole model was pinned to reserved RAM: {last_allocated_big_tensor + 1} large blocks spread across {total/ONE_MB:.2f} MB")

    model._already_pinned = True


    return 
def change_dtype(model, new_dtype, exclude_buffers = False):
    for submodule_name, submodule in model.named_modules():  
        if hasattr(submodule, "_lock_dtype"):
            continue
        for n, p in submodule.named_parameters(recurse = False):
            if isinstance(p, QTensor) or _is_mapped(p):
                continue
            if p.data.dtype != new_dtype:
                p.data = p.data.to(new_dtype)

        if not exclude_buffers:
            for p in submodule.buffers(recurse=False):
                if isinstance(p, QTensor):
                    continue
                if p.data.dtype != new_dtype:
                    p.data = p.data.to(new_dtype)

    return model
            
def _extract_num_from_str(num_in_str):
    size = len(num_in_str)
    for i in range(size):
        if not num_in_str[-i-1:].isnumeric():
            if i == 0:
                return num_in_str, -1
            else:             
                return num_in_str[: -i],  int(num_in_str[-i:])                    
    return  "", -1 if size == 0 else int(num_in_str)

def  _quantize_dirty_hack(model):
    # dirty hack: add a hook on state_dict() to return a fake non quantized state_dict if called by Lora Diffusers initialization functions
    # This hook belongs to the quantized model, even outside a manager. Neither a saved
    # bound method nor a partial bound to the model may keep it alive via its own __dict__.
    original = model.state_dict
    if isinstance(original, types.MethodType):
        original = weakref.WeakMethod(original)
    from collections import OrderedDict
    import traceback

    def state_dict_for_lora(*args, **kwargs):
        method = original() if isinstance(original, weakref.WeakMethod) else original
        if method is None:
            raise ReferenceError("The quantized model has been released")
        real_sd = method(*args, **kwargs)
        fakeit = False
        stack = traceback.extract_stack(f=None, limit=5)
        for frame in stack:
            if "_lora_" in frame.name:
                fakeit = True
                break

        if not fakeit:
            return real_sd
        sd = OrderedDict()
        for k in real_sd:
            v = real_sd[k]
            if k.endswith("._data"):
                k = k[:len(k)-6]
            sd[k] = v
        return sd

    model.state_dict = state_dict_for_lora

def _quantization_map(model):
    from optimum.quanto import quantization_map
    return quantization_map(model)

def _set_module_by_name(parent_module, name, child_module):
    module_names = name.split(".")
    if len(module_names) == 1:
        setattr(parent_module, name, child_module)
    else:
        parent_module_name = name[: name.rindex(".")]
        parent_module = parent_module.get_submodule(parent_module_name)
        setattr(parent_module, module_names[-1], child_module)

def _quantize_submodule(
    model: torch.nn.Module,
    name: str,
    module: torch.nn.Module,
    weights = None,
    activations = None,
    optimizer = None,
    linear_cls = None,
):
    create = linear_cls.from_module if linear_cls is not None and isinstance(module, torch.nn.Linear) else quantize_module
    qmodule = create(module, weights=weights, activations=activations, optimizer=optimizer)
    if qmodule is not None:
        _set_module_by_name(model, name, qmodule)
        qmodule.name = name
        for name, param in module.named_parameters():
            # Save device memory by clearing parameters
            setattr(module, name, None)
            del param

def _requantize(model: torch.nn.Module, state_dict: dict, quantization_map: dict, default_dtype=None):
    quantized_names = set(quantization_map.keys())

    def _is_quantized_param(param_name):
        if param_name in quantized_names:
            return True
        if "." in param_name:
            return param_name.rsplit(".", 1)[0] in quantized_names
        return False

    # change dtype of current meta model parameters because 'requantize' won't update the dtype on non quantized parameters
    for k, p in model.named_parameters():
        if _is_quantized_param(k) or k not in state_dict:
            continue
        p_in_file = state_dict[k]
        if not (p_in_file.data.dtype.is_floating_point or p_in_file.data.dtype.is_complex):
            continue
        if p.data.dtype != p_in_file.data.dtype:
            p.data = p.data.to(p_in_file.data.dtype)

    # rebuild quanto objects
    direct_linears = checkpoint_linear_classes()
    for name, m in model.named_modules():
        qconfig = quantization_map.get(name, None)
        if qconfig is not None:
            weights = qconfig["weights"]
            if weights == "none":
                weights = None
            activations = qconfig["activations"]
            if activations == "none":
                activations = None
            _quantize_submodule(model, name, m, weights=weights, activations=activations,
                                linear_cls=direct_linears.get(getattr(weights, "name", weights)))
            if default_dtype is not None:
                new_module = model.get_submodule(name)
                setter = getattr(new_module, "set_default_dtype", None)
                if callable(setter):
                    setter(default_dtype)

    model._quanto_map = quantization_map

    _quantize_dirty_hack(model)



def _quantize_exclude_modules(model_to_quantize, quantize_exclude, verboseLevel=1):
    if quantize_exclude is None:
        return []
    if isinstance(quantize_exclude, str):
        quantize_exclude = [quantize_exclude]

    matched = []
    pattern_matches = {pattern: False for pattern in quantize_exclude}
    for submodule_name, submodule in model_to_quantize.named_modules():
        if submodule_name == "":
            continue
        candidates = [submodule_name]
        candidates += [f"{submodule_name}.{name}" for name, _ in submodule.named_parameters(recurse=False)]
        candidates += [f"{submodule_name}.{name}" for name, _ in submodule.named_buffers(recurse=False)]
        module_matches = False
        for pattern in quantize_exclude:
            if any(fnmatch.fnmatchcase(candidate, pattern) for candidate in candidates):
                pattern_matches[pattern] = True
                module_matches = True
        if module_matches:
            matched.append(submodule_name)

    if verboseLevel >= 1 and len(matched) > 0:
        print(f"User excluded {len(matched)} modules from quantization")
    if verboseLevel >= 2:
        missing = [pattern for pattern, did_match in pattern_matches.items() if not did_match]
        if len(missing) > 0:
            print(f"User quantization exclude patterns not matched: {missing}")
    return matched


def _unique_list(values):
    unique = []
    seen = set()
    for value in values:
        if value not in seen:
            unique.append(value)
            seen.add(value)
    return unique


def _quantize(model_to_quantize, weights=qint8, verboseLevel = 1, threshold = 2**31, model_id = 'Unknown', quantize_exclude = None):
    
    total_size =0
    total_excluded = 0
    exclude_list = []
    submodule_size = 0
    submodule_names = []
    cur_blocks_prefix = None
    prev_blocks_prefix = None

    if hasattr(model_to_quantize, "_quanto_map"):
        for k, entry in model_to_quantize._quanto_map.items():
            weights  =  entry["weights"]
            print(f"Model '{model_id}' is already quantized to format '{weights}'")
            return False
        print(f"Model '{model_id}' is already quantized")
        return False

    print(f"Quantization of model '{model_id}' started to format '{weights}'")

    tower_names ,_  = _detect_main_towers(model_to_quantize)
    tower_names = [ n[:-1] for n in tower_names]


    cache_ref = {}
    tied_weights= {}
    reversed_tied_weights= {}

    for submodule_name, submodule in model_to_quantize.named_modules():  
        if isinstance(submodule, QModuleMixin):
            if verboseLevel>=1:
                print("No quantization to do as model is already quantized")
            return False

        size = 0
        for n, p in submodule.named_parameters(recurse = False):
            ref = _get_tensor_ref(p)
            match = cache_ref.get(ref, None)
            if match != None:
                tied_weights[submodule_name]=  (n, ) + match
                entries = reversed_tied_weights.get( match, [])
                reversed_tied_weights[match] = entries + [ (p, submodule_name,n)]
            else:
                cache_ref[ref] = (submodule_name, n)
                size  += torch.numel(p.data) * sizeofhalffloat

        for p in submodule.buffers(recurse=False):
            size  += torch.numel(p.data) * sizeofhalffloat

        already_added = False
        if hasattr(submodule, "_lock_dtype"):
            submodule_size += size
            submodule_names.append(submodule_name)
            already_added = True

        if not any(submodule_name.startswith(pre) for pre in tower_names):
            flush = False
            if cur_blocks_prefix == None or not submodule_name.startswith(cur_blocks_prefix):
                cur_blocks_prefix = submodule_name + "."
                flush = True                    

            if flush :
                if submodule_size <= threshold :
                    exclude_list += submodule_names
                    if verboseLevel >=2 and submodule_size >0:
                        print(f"Excluded size {submodule_size/ONE_MB:.1f} MB: {prev_blocks_prefix} : {submodule_names}")
                    total_excluded += submodule_size

                submodule_size = 0
                submodule_names = []
            prev_blocks_prefix = cur_blocks_prefix
            if not already_added:
                submodule_size += size
                submodule_names.append(submodule_name)
        total_size += size

    if submodule_size >0  : 
        exclude_list += submodule_names
        if verboseLevel >=2:
            print(f"Excluded size {submodule_size/ONE_MB:.1f} MB: {prev_blocks_prefix} : {submodule_names}")
        total_excluded += submodule_size


    perc_excluded =total_excluded/ total_size if total_size >0 else 1
    if verboseLevel >=2:
        if total_excluded == 0:
            print(f"Can't find any module to exclude from quantization, full model ({total_size/ONE_MB:.1f} MB) will be quantized")
        else:
            print(f"Total Excluded {total_excluded/ONE_MB:.1f} MB of {total_size/ONE_MB:.1f} that is {perc_excluded*100:.2f}%")
    if perc_excluded >= 0.20:
        if verboseLevel >=2:
            print(f"Too many modules are excluded, there is something wrong with the selection, switch back to full quantization.")
        exclude_list = None


    user_exclude_list = _quantize_exclude_modules(model_to_quantize, quantize_exclude, verboseLevel=verboseLevel)
    # the modules read in place from mapped RAM keep their tensors
    user_exclude_list += [name for name, module in model_to_quantize.named_modules() if builtins.any(_is_mapped(p) for p in module.parameters(recurse=False))]
    if exclude_list is None:
        exclude_list = list(tied_weights) + user_exclude_list
    else:
        exclude_list += list(tied_weights) + user_exclude_list
    exclude_list = _unique_list(exclude_list)
    quantize(model_to_quantize, weights= weights, exclude= exclude_list)


    # quantize(model_to_quantize,weights, include= [ "*1.block.attn.to_out*"]) #" 

    # for name, m in model_to_quantize.named_modules():
    #     if exclude_list is None or not any( name == module_name for module_name in exclude_list):
    #         _quantize_submodule(model_to_quantize, name, m, weights=weights, activations=None, optimizer=None)


    # force to read non quantized parameters so that their lazy tensors and corresponding mmap are released
    # otherwise we may end up keeping in memory both the quantized and the non quantize model
    named_modules = {n:m for n,m in model_to_quantize.named_modules()}

    for module_name, module in named_modules.items():
        # do not read quantized weights (detected them directly or behind an adapter)
        if isinstance(module, QModuleMixin) or hasattr(module, "base_layer") and  isinstance(module.base_layer, QModuleMixin): 
            if hasattr(module, "bias") and module.bias is not None:
                _force_load_parameter(module.bias)
        else:
            tied_w = tied_weights.get(module_name, None)
            for n, p in module.named_parameters(recurse = False):
                if _is_mapped(p): # already in its own RAM (a copy would end in VRAM)
                    continue
                if tied_w != None and n == tied_w[0]:
                    if isinstance( named_modules[tied_w[1]], QModuleMixin) :
                        setattr(module, n, None) # release refs of tied weights if source is going to be quantized
                    # otherwise don't force load as it will be loaded in the source anyway
                else:
                    _force_load_parameter(p)
                    entries =  reversed_tied_weights.get( (module_name, n), [])
                    for tied_weight, tied_module_name, tied_weight_name in entries:
                        if n == tied_weight_name:
                             tied_weight.data = p.data

                del p #  del p if not it will still contain a ref to a tensor when leaving the loop
        for b in module.buffers(recurse = False):
            _force_load_buffer(b) 
            del b


    freeze(model_to_quantize)
    torch.cuda.empty_cache()
    gc.collect()       

    for tied_module, (tied_weight, src_module, src_weight) in tied_weights.items():  
        p = getattr(named_modules[src_module], src_weight)
        if isinstance(p, QTensor):
            setattr(named_modules[tied_module], tied_weight, p ) # copy refs to quantized sources

    del named_modules

    quantization_map = _quantization_map(model_to_quantize)

    model_to_quantize._quanto_map = quantization_map

    if hasattr(model_to_quantize, "_already_pinned"):
        delattr(model_to_quantize, "_already_pinned")

    _quantize_dirty_hack(model_to_quantize)

    print(f"Quantization of model '{model_id}' done")

    return True
def load_loras_into_model(model, lora_path, lora_multi = None, activate_all_loras = True, check_only = False, ignore_model_variations = False, pinnedLora = False, maxReservedLoras = -1, split_linear_modules_map = None, preprocess_sd = None, verboseLevel = -1, keep_loras = 0):
    # keep_loras: the first LoRAs loaded before stay as they are (the caller checked that they are the first files of lora_path, unchanged); the
    # others are removed and the rest of lora_path is loaded
    # A file whose metadata says lora_rows = model is a LoRA the model applies itself to rows of its choice (own_lora): loaded, kept and
    # unloaded as the others, but off wherever the model does not turn it on, and never joined with them
    verboseLevel = _compute_verbose_level(verboseLevel)
    _active()
    if pinnedLora and runtime.shared_memory():
        pinnedLora = False # shared-memory GPU: the LoRAs go to VRAM with their blocks, a locked RAM copy would be a second one

    loras_model_data = getattr(model, "_loras_model_data", None)
    if loras_model_data == None:
        merged_loras_model_data = {}
        merged_loras_shortcuts = {}
        sub_loras = {}
        for submodule_name, submodule in model.named_modules():
            if submodule is model:
                continue
            sub_model_data = getattr(submodule, "_loras_model_data", None)
            if sub_model_data:
                # A module here would register the parent as a child of its own LoRA targets.
                submodule._lora_owner = weakref.ref(model)
                sub_loras[submodule_name] = submodule
                for k, v in sub_model_data.items():
                    if k not in merged_loras_model_data:
                        merged_loras_model_data[k] = v
            sub_shortcuts = getattr(submodule, "_loras_model_shortcuts", None)
            if sub_shortcuts:
                prefix = f"{submodule_name}." if submodule_name else ""
                for k, v in sub_shortcuts.items():
                    merged_key = k
                    if prefix:
                        if k:
                            merged_key = f"{prefix}{k}"
                        else:
                            merged_key = submodule_name
                    if merged_key not in merged_loras_shortcuts:
                        merged_loras_shortcuts[merged_key] = v
        if merged_loras_model_data:
            model._loras_model_data = merged_loras_model_data
            if merged_loras_shortcuts:
                model._loras_model_shortcuts = merged_loras_shortcuts
            model._subloras = sub_loras
            loras_model_data = merged_loras_model_data
        else:
            raise Exception(f"No Loras has been declared for this model while creating the corresponding offload object")
    
    kept = list(model._loras_adapters or {})[:keep_loras] if keep_loras and not check_only else []
    if not check_only:
        unload_loras_from_model(model, keep=set(kept))
    own = {name: value for name, value in (getattr(model, "_loras_internal", None) or {}).items() if name in kept}

    modules_dict = {k: v for k,v in model.named_modules()}
    module_names = {v: k for k, v in modules_dict.items()}

    CrLf = '\r\n'
    error_msg = ""
    def append(source, text ):
        if len(source) == 0:
            return text
        else:
            return source + CrLf + text
    
    def trunc(text, sz):
        text = str(text)
        if len(text) < sz:
            return text
        else:
            return text[0:sz] + '...'
    
    def _state_dict_size_mb(state_dict):
        total_bytes = 0
        for v in state_dict.values():
            if torch.is_tensor(v):
                total_bytes += v.numel() * v.element_size()
        return total_bytes / (1024 * 1024)

    def _split_lokr_output_sizes(split_sizes, w1, w2):
        if w1 is None or w2 is None:
            return None
        rows2 = int(w2.shape[0])
        if rows2 <= 0:
            return None
        out_rows = int(w1.shape[0]) * rows2
        if sum(split_sizes) != out_rows:
            return None
        reduced = []
        for sz in split_sizes:
            if sz % rows2 != 0:
                return None
            reduced.append(sz // rows2)
        if sum(reduced) != int(w1.shape[0]):
            return None
        return reduced

    def _split_lokr_chunked_if_needed(parent_prefix, mapped_modules, split_sizes, w1, w2, new_state_dict, lokr_split_chunks):
        if w1 is None or w2 is None:
            return False
        out_rows = int(w1.shape[0]) * int(w2.shape[0])
        if sum(split_sizes) != out_rows:
            return False
        start = 0
        for sub_name, sub_size in zip(mapped_modules, split_sizes):
            target_base = parent_prefix + sub_name
            if target_base + ".lokr_w1" not in new_state_dict:
                new_state_dict[target_base + ".lokr_w1"] = w1
            if target_base + ".lokr_w2" not in new_state_dict:
                new_state_dict[target_base + ".lokr_w2"] = w2
            lokr_split_chunks[target_base] = (start, start + sub_size)
            start += sub_size
        return True

    def _split_lokr_key(module_name, module_data, state_dict, new_state_dict, lokr_split_chunks):
        name_parts = module_name.split(".")
        if len(name_parts) < 2:
            return module_name
        split_map = split_linear_modules_map.get(name_parts[-2], None)
        if split_map is None:
            return module_name
        mapped_modules = split_map.get("mapped_modules", None)
        split_sizes = split_map.get("split_sizes", None)
        if not mapped_modules or not split_sizes:
            return module_name

        parent_module_name = ".".join(name_parts[:-1])
        is_w1 = module_name.endswith(".lokr_w1")
        sibling_suffix = ".lokr_w2" if is_w1 else ".lokr_w1"
        sibling_tensor = state_dict.get(parent_module_name + sibling_suffix, None)
        w1 = module_data if is_w1 else sibling_tensor
        w2 = sibling_tensor if is_w1 else module_data
        reduced_split = _split_lokr_output_sizes(split_sizes, w1, w2)
        parent_prefix = parent_module_name[:-len(name_parts[-2])]
        if reduced_split is None:
            if _split_lokr_chunked_if_needed(parent_prefix, mapped_modules, split_sizes, w1, w2, new_state_dict, lokr_split_chunks):
                return None
            return module_name

        if is_w1:
            chunks = torch.split(module_data, reduced_split, dim=0)
            suffix = ".lokr_w1"
        else:
            chunks = [module_data] * len(mapped_modules)
            suffix = ".lokr_w2"
        for sub_name, sub_data in zip(mapped_modules, chunks):
            new_state_dict[parent_prefix + sub_name + suffix] = sub_data
        return None

    def _build_lokr_chunk_specs(chunk, m2):
        start, end = int(chunk[0]), int(chunk[1])
        if end <= start or m2 <= 0:
            return []
        s_row, s_col = divmod(start, m2)
        e_row, e_col = divmod(end, m2)
        if s_row == e_row:
            return [(s_row, s_row + 1, s_col, e_col)]

        specs = []
        mid_start_row = s_row
        if s_col > 0:
            specs.append((s_row, s_row + 1, s_col, m2))
            mid_start_row += 1
        if mid_start_row <= e_row - 1:
            specs.append((mid_start_row, e_row, 0, m2))
        if e_col > 0:
            specs.append((e_row, e_row + 1, 0, e_col))
        return specs

    def _ensure_adapter_meta(loras_module_data, adapter_name):
        data = loras_module_data.get(adapter_name, None)
        if data is None:
            data = [None, None, None, None, 1., {}]
            loras_module_data[adapter_name] = data
        return data, data[5] 

    def _to_dtype_cached(tensor, dtype, cast_cache):
        if tensor is None or tensor.dtype == dtype:
            return tensor
        key = (_get_tensor_ref(tensor), dtype)
        cached = cast_cache.get(key, None)
        if cached is None:
            cached = tensor.to(dtype)
            cast_cache[key] = cached
        return cached

    if not isinstance(lora_path, list):
        lora_path = [lora_path]
    
    if lora_multi is None:
        lora_multi = [1. for _ in lora_path]
    try:
        max_reserved_loras_mb = float(maxReservedLoras)
    except Exception:
        max_reserved_loras_mb = -1
    if max_reserved_loras_mb is None:
        max_reserved_loras_mb = -1
    pinned_total_mb = 0.0
    loras_nos = []
    loras_multi = []
    new_lora_path = []
    errors  = []
    adapters = {}
    adapter_no = 1 + builtins.max(int(name) for name in kept) if kept else 0
    pinned_sd_list = []
    pinned_names_list = []
    pinned_tied_weights_list = []
    for i, path in enumerate(lora_path):
        if i < len(kept):
            if model._loras_adapters[kept[i]] != path:
                raise ValueError(f"Lora '{path}' is not the Lora {i + 1} that was kept ('{model._loras_adapters[kept[i]]}')")
            adapters[kept[i]] = path
            loras_nos.append(kept[i])
            new_lora_path.append(path)
            loras_multi.append(1.0 if i > (len(lora_multi) -1) else lora_multi[i])
            continue
        adapter_name = str(adapter_no)
        error_msg = ""
        if not os.path.isfile(path):
            error_msg = f"Lora '{path}' was not found"
            errors.append((path, error_msg))
            print(error_msg)
            continue
        fail = False
        skip = False
        tied_weights = None
        state_dict, metadata = _safetensors_load_file(path, writable_tensors=False)
        own_rows = metadata is not None and metadata.get("lora_rows") == "model"
        if metadata is not None and "alpha" in metadata:
            try:
                header_alpha = float(metadata["alpha"])
                if not math.isfinite(header_alpha):
                    raise ValueError("Non-finite alpha")
            except (TypeError, ValueError, OverflowError):
                tqdm.write(f"Ignoring invalid LoRA header alpha in '{path}'.")
            else:
                # Preprocessors may fuse projections and bake alpha into their factors.
                # Supply missing scalars first, preserving explicit per-module values.
                for key in list(state_dict):
                    match = re.fullmatch(r"(.*)\.lora[._](?:[AB]|down|up)(?:(?:\.[^.]+)?\.weight)?", key)
                    if match is not None:
                        alpha_key = match[1] + ".alpha"
                        if alpha_key not in state_dict:
                            state_dict[alpha_key] = torch.tensor(header_alpha, dtype=torch.float64, device="cpu")
        if preprocess_sd != None:
            state_dict = preprocess_sd(state_dict)

        clean_up = False
        first_key = next(iter(state_dict), None)
        if first_key is  None:
            msg = f"Empty Lora '{path}'"
            error_msg = append(error_msg, msg) 
            fail = True
        else:
            prefixes = ("diffusion_model.", "transformer.")
            pos = first_key.find(".")
            prefix = first_key[0:pos+1]
            if prefix in prefixes:
                new_state_dict = {}
                for k, v in state_dict.items():
                    for candidate in prefixes:
                        if k.startswith(candidate):
                            k = k[len(candidate) :]
                            break
                    new_state_dict[k] = v
                state_dict = new_state_dict
                del new_state_dict

            src_suffixes = (".default.weight", ".lora.A.weight", ".lora.B.weight", ".lora.down.weight", ".lora.up.weight")
            tgt_suffixes = (".weight", ".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight")
            new_sd = {}
            for k,v in state_dict.items():
                for src, tgt in zip(src_suffixes, tgt_suffixes):
                    if k.endswith(src):
                        k = k[:-len(src)] + tgt
                        break
                new_sd[k] = v
            state_dict = new_sd
            del new_sd,k,v

        if not fail:
            lokr_split_chunks = {}
            if split_linear_modules_map != None:
                new_state_dict = {}
                suffixes = [(".alpha", -2, False), (".lora_B.weight", -3, True), (".lora_A.weight", -3, False), (".lora_up.weight", -3, True), (".lora_down.weight", -3, False),(".dora_scale", -2, False),]
                for module_name, module_data in state_dict.items():
                    if module_name.endswith(".lokr_w1") or module_name.endswith(".lokr_w2"):
                        module_name = _split_lokr_key(module_name, module_data, state_dict, new_state_dict, lokr_split_chunks)
                        if module_name is not None: new_state_dict[module_name] = module_data
                    else:
                        name_parts = module_name.split(".")
                        for suffix, pos, any_split in suffixes:
                            if not module_name.endswith(suffix) or (map := split_linear_modules_map.get(name_parts[pos], None)) is None:
                                continue
                            parent_module_name = ".".join(name_parts[:pos])
                            sub_data = torch.split(module_data, map["split_sizes"], dim=0) if any_split else (module_data,) * len(map["mapped_modules"])
                            for sub_name, subdata in zip(map["mapped_modules"], sub_data):
                                new_state_dict[parent_module_name + "." + sub_name + suffix] = subdata
                            break
                        else:
                            new_state_dict[module_name] = module_data
                state_dict = new_state_dict
                del new_state_dict
            clean_up = True

            keys = list(state_dict.keys())
            dtype_cast_cache = {}

            lora_alphas = {}
            for k in keys:
                if k.endswith(".alpha"):
                    alpha_value = state_dict.pop(k)
                    if torch.is_tensor(alpha_value):
                        alpha_value = float(alpha_value.item())
                    lora_alphas[k] = alpha_value

            invalid_keys = []
            unexpected_keys = []
            new_state_dict = {}
            dora_found = False
            lokr_found = False
            for k in list(state_dict.keys()):
                v = state_dict.pop(k)
                lora_A = lora_B = diff_b = diff = lora_key = dora_scale = lokr_w1 = lokr_w2 = None
                adapter_type = "lora"
                if k.endswith(".diff"):
                    diff = v
                    module_name = k[ : -5]
                    adapter_type = "diff"
                elif k.endswith(".diff_b"):
                    diff_b = v
                    module_name = k[ : -7]
                    adapter_type = "lora"
                elif k.endswith(".dora_scale"):
                    dora_scale = v
                    module_name = k[ : -11]
                    adapter_type = "dora"
                elif k.endswith(".lokr_w1"):
                    lokr_w1 = v
                    module_name = k[ : -8]
                    adapter_type = "lokr"
                elif k.endswith(".lokr_w2"):
                    lokr_w2 = v
                    module_name = k[ : -8]
                    adapter_type = "lokr"
                else:
                    pos = k.rfind(".lora_")
                    if pos <=0:
                        invalid_keys.append(k)
                        continue
                    module_name = k[ : pos]
                    lora_key = k[ pos+1:]
                    if lora_key in ("lora_A.weight", "lora_down.weight"):
                        lora_A = v
                    elif lora_key in ("lora_B.weight", "lora_up.weight"):
                        lora_B = v
                    else:
                        invalid_keys.append(k)
                        continue

                module =  modules_dict.get(module_name, None)
                if module == None:
                    unexpected_keys.append(k)
                    continue
                module_shape = module.weight.shape
                rank = None
                if lora_A != None:
                    rank = lora_A.shape[0] 
                    if module_shape[1] != v.shape[1]:
                        if ignore_model_variations:
                            skip = True
                        else:
                            msg = f"Lora '{path}/{module_name}': Lora A dimension is not compatible with model '{_get_module_name(model)}' (model = {module_shape[1]}, lora A = {v.shape[1]}). It is likely this Lora has been made for another version of this model."
                            error_msg = append(error_msg, msg) 
                            fail = True
                        break
                    v = lora_A = _to_dtype_cached(lora_A, module.weight.dtype, dtype_cast_cache)
                elif lora_B != None:
                    rank = lora_B.shape[1] 
                    if module_shape[0] != v.shape[0]:
                        if ignore_model_variations:
                            skip = True
                        else:
                            msg = f"Lora '{path}/{module_name}': Lora B dimension is not compatible with model '{_get_module_name(model)}' (model = {module_shape[0]}, lora B = {v.shape[0]}). It is likely this Lora has been made for another version of this model."
                            error_msg = append(error_msg, msg) 
                            fail = True
                        break
                    v = lora_B = _to_dtype_cached(lora_B, module.weight.dtype, dtype_cast_cache)
                elif diff != None:
                    lora_B = diff
                    if module_shape != v.shape:
                        if ignore_model_variations:
                            skip = True
                        else:
                            msg = f"Lora '{path}/{module_name}': Lora shape is not compatible with model '{_get_module_name(model)}' (model = {module_shape}, lora = {v.shape}). It is likely this Lora has been made for another version of this model."
                            error_msg = append(error_msg, msg) 
                            fail = True
                        break
                    v = lora_B = _to_dtype_cached(lora_B, module.weight.dtype, dtype_cast_cache)
                elif diff_b != None:
                    rank = diff_b.shape[0] 
                    if not hasattr(module, "bias"):
                        pass
                    if module.bias == None:
                        msg = f"Lora '{path}': Lora Basis is defined while it doesnt exist in model '{_get_module_name(model)}'. It is likely this Lora has been made for another version of this model."
                        fail = True
                        break
                    else:
                        module_shape = module.bias.shape
                        if module_shape != v.shape:
                            if ignore_model_variations:
                                skip = True
                            else:
                                msg = f"Lora '{path}': Lora Basis dimension is not compatible with model '{_get_module_name(model)}' (model = {module_shape[0]}, lora Basis = {v.shape[0]}). It is likely this Lora has been made for another version of this model."
                                error_msg = append(error_msg, msg) 
                                fail = True
                            break
                    v = diff_b = _to_dtype_cached(diff_b, module.weight.dtype, dtype_cast_cache)
                elif dora_scale != None:
                    rank = dora_scale.shape[1] 
                    if module_shape[0] != v.shape[0]:
                        if ignore_model_variations:
                            skip = True
                        else:
                            msg = f"Lora '{path}': Dora Scale dimension is not compatible with model '{_get_module_name(model)}' (model = {module_shape[0]}, dora scale = {v.shape[0]}). It is likely this Dora has been made for another version of this model."
                            error_msg = append(error_msg, msg) 
                            fail = True
                        break
                    v = dora_scale = _to_dtype_cached(dora_scale, module.weight.dtype, dtype_cast_cache)
                elif lokr_w1 is not None:
                    out_dim, in_dim = int(module_shape[0]), int(module_shape[1])
                    m1, n1 = int(lokr_w1.shape[0]), int(lokr_w1.shape[1])
                    lokr_chunk = lokr_split_chunks.get(module_name, None) 
                    if lokr_chunk is None:
                        invalid = m1 <= 0 or n1 <= 0 or out_dim % m1 != 0 or in_dim % n1 != 0
                    else:
                        invalid = m1 <= 0 or n1 <= 0 or (lokr_chunk[1] - lokr_chunk[0]) != out_dim or in_dim % n1 != 0
                    if invalid:
                        if ignore_model_variations:
                            skip = True
                        else:
                            msg = f"Lora '{path}/{module_name}': LoKr W1 dimension is not compatible with model '{_get_module_name(model)}' (model = {module_shape}, lokr_w1 = {v.shape})."
                            error_msg = append(error_msg, msg)
                            fail = True
                        break
                    v = lokr_w1 = _to_dtype_cached(lokr_w1, module.weight.dtype, dtype_cast_cache)
                elif lokr_w2 is not None:
                    out_dim, in_dim = int(module_shape[0]), int(module_shape[1])
                    m2, n2 = int(lokr_w2.shape[0]), int(lokr_w2.shape[1])
                    lokr_chunk = lokr_split_chunks.get(module_name, None) 
                    if lokr_chunk is None:
                        invalid = m2 <= 0 or n2 <= 0 or out_dim % m2 != 0 or in_dim % n2 != 0
                    else:
                        invalid = m2 <= 0 or n2 <= 0 or (lokr_chunk[1] - lokr_chunk[0]) != out_dim or in_dim % n2 != 0
                    if invalid:
                        if ignore_model_variations:
                            skip = True
                        else:
                            msg = f"Lora '{path}/{module_name}': LoKr W2 dimension is not compatible with model '{_get_module_name(model)}' (model = {module_shape}, lokr_w2 = {v.shape})."
                            error_msg = append(error_msg, msg)
                            fail = True
                        break
                    v = lokr_w2 = _to_dtype_cached(lokr_w2, module.weight.dtype, dtype_cast_cache)
                if not check_only:
                    new_state_dict[k] = v
                    v = None
                    loras_module_data = loras_model_data.get(module, None)
                    assert loras_module_data is not None
                    loras_adapter_data, meta = _ensure_adapter_meta(loras_module_data, adapter_name)
                    if adapter_type in ("dora", "lokr", "diff"):
                        meta["type"] = adapter_type
                    elif "type" not in meta:
                        meta["type"] = "lora"
                    if adapter_type == "lokr":
                        lokr_found = True
                        if lokr_chunk is not None: meta["lokr_chunk"] = lokr_chunk
                    elif adapter_type == "dora":
                        dora_found = True
                    if lora_A != None:
                        loras_adapter_data[0] = lora_A
                    elif lora_B != None:
                        loras_adapter_data[1] = lora_B 
                    elif dora_scale != None:
                        loras_adapter_data[3] = dora_scale 
                    elif lokr_w1 is not None:
                        loras_adapter_data[0] = lokr_w1
                    elif lokr_w2 is not None:
                        loras_adapter_data[1] = lokr_w2
                    else:
                        loras_adapter_data[2] = diff_b 
                    if rank != None and lora_key is not None and "lora" in lora_key:
                        alpha_key = k[:-len(lora_key)] + "alpha"
                        alpha = lora_alphas.get(alpha_key, None)
                        if alpha is not None: loras_adapter_data[4] = alpha / rank 
            lora_A = lora_B = diff = diff_b = v = loras_module_data = loras_adapter_data = lora_alphas = dora_scale = lokr_w1 = lokr_w2 = dtype_cast_cache = None

            if len(invalid_keys)  > 0:
                msg = f"Lora '{path}' contains non Lora keys '{trunc(invalid_keys,200)}'"
                error_msg = append(error_msg, msg) 
                fail = True
            if len(unexpected_keys)  > 0:
                msg = f"Lora '{path}' contains unexpected module keys, it is likely that this Lora is for a different model : '{trunc(unexpected_keys,200)}'"
                error_msg = append(error_msg, msg) 
                fail = True
            if (not fail) and (not check_only) and dora_found and lokr_found:
                msg = f"Lora '{path}': LoKr cannot be mixed with DoRA on the same module."
                error_msg = append(error_msg, msg)
                fail = True
            if (not fail) and lokr_found:
                for module, loras_module_data in loras_model_data.items():
                    if adapter_name not in loras_module_data: continue
                    loras_adapter_data, meta = _ensure_adapter_meta(loras_module_data, adapter_name)
                    adapter_type = meta.get("type", "lora")
                    if adapter_type != "lokr": continue
                    w1, w2 = loras_adapter_data[0], loras_adapter_data[1]
                    if w1 is not None and w2 is not None:
                        lokr_chunk = meta.get("lokr_chunk", None)
                        effective_chunk = lokr_chunk if lokr_chunk is not None else (0, int(w1.shape[0]) * int(w2.shape[0]))
                        meta["lokr_specs"] = _build_lokr_chunk_specs(effective_chunk, int(w2.shape[0]))
                        module_shape = module.weight.shape
                        if lokr_chunk is None:
                            invalid = int(module_shape[0]) != int(w1.shape[0]) * int(w2.shape[0]) or int(module_shape[1]) != int(w1.shape[1]) * int(w2.shape[1])
                        else:
                            invalid = int(module_shape[0]) != (lokr_chunk[1] - lokr_chunk[0]) or int(module_shape[1]) != int(w1.shape[1]) * int(w2.shape[1])
                        if invalid:
                            module_name = module_names.get(module, type(module).__name__)
                            msg = f"Lora '{path}/{module_name}': LoKr factors are not compatible with model shape (model = {module_shape}, lokr_w1 = {tuple(w1.shape)}, lokr_w2 = {tuple(w2.shape)})."
                            error_msg = append(error_msg, msg)
                            fail = True
                            break
            if (not fail) and (not check_only):
                alias_owners = {}
                for module, loras_module_data in loras_model_data.items():
                    loras_adapter_data = loras_module_data.get(adapter_name, None)
                    if loras_adapter_data is None:
                        continue
                    module_name = module_names.get(module, None)
                    if module_name is None:
                        continue
                    for slot in range(min(4, len(loras_adapter_data))):
                        tensor = loras_adapter_data[slot]
                        if not torch.is_tensor(tensor):
                            continue
                        key = (slot, _get_tensor_ref(tensor))
                        owner_name = alias_owners.get(key, None)
                        if owner_name is None:
                            alias_owners[key] = module_name
                        else:
                            loras_adapter_data[slot] = owner_name + "#" + str(slot)
            if (not fail) and (not check_only) and pinnedLora:
                tied_weights = _extract_tie_weights_from_sd(new_state_dict, path, verboseLevel=max(0, verboseLevel))
        if fail or skip:
            if fail:
                errors.append((path, error_msg))
                print(error_msg)
            if clean_up and not check_only:
                for _, loras_module_data in loras_model_data.items():
                    if adapter_name in loras_module_data:
                        del loras_module_data[adapter_name]

        else:
            if not check_only:
                # model._loras_tied_weights[adapter_name] = tied_weights
                if pinnedLora:
                    if max_reserved_loras_mb < 0:
                        pinned_sd_list.append(new_state_dict)
                        pinned_names_list.append(path)
                        pinned_tied_weights_list.append(tied_weights)
                    else:
                        lora_size_mb = _state_dict_size_mb(new_state_dict)
                        if pinned_total_mb + lora_size_mb <= max_reserved_loras_mb:
                            pinned_sd_list.append(new_state_dict)
                            pinned_names_list.append(path)
                            pinned_tied_weights_list.append(tied_weights)
                            pinned_total_mb += lora_size_mb

            del state_dict 


            adapters[adapter_name] = path
            loras_nos.append(adapter_name)
            new_lora_path.append(path)        
            loras_multi.append(1.0 if i > (len(lora_multi) -1) else lora_multi[i])
            if own_rows and not check_only:
                if builtins.any(data[0] is None or data[1] is None or data[2] is not None or data[3] is not None or data[5].get("type", "lora") != "lora"
                                for table in loras_model_data.values() if (data := table.get(adapter_name)) is not None):
                    raise ValueError(f"Lora '{path}': a LoRA applied by the model to rows of its choice must hold low-rank factors only (no bias or weight difference, DoRA or LoKr)")
                own[adapter_name] = 1.0
            adapter_no += 1
            if verboseLevel >=1:
                if check_only:
                    print(f"Lora '{path}' was found for model '{_get_module_name(model)}'")
                else:
                    print(f"Lora '{path}' was loaded in model '{_get_module_name(model)}'")
    
    model._loras_errors = errors
    if not check_only:
        model._loras_internal = own
        transposed = _prepare_joined_loras(loras_model_data, own) if len(adapters) > 1 else {}
        # each LoRA in locked RAM of its own, released with it when a later load no longer uses it
        if pinned_sd_list:
            cap = _lora_pin_cap(model)
            for sd, name, tied_weights in zip(pinned_sd_list, pinned_names_list, pinned_tied_weights_list):
                _pin_sd_to_memory(sd, name, tied_weights, transposed=transposed, cap=cap)
        _transpose_in_ram(transposed)
        model._loras_adapters = adapters
        if DROP_UNREFERENCED_PAGES: # what the load read of the LoRA files for copies (factors of split projections, conversions, pinned copies) is not read again
            _drop_mapped_pages(_unreferenced_pages(_lora_spans(model)))
    if activate_all_loras:
        activate_loras(model, loras_nos, loras_multi)
    return new_lora_path


def merge_dicts(A, B):
    for key, value in A.items():
        if isinstance(value, dict):
            if key not in B or not isinstance(B[key], dict):
                B[key] = value  # Copy entire dict reference from A
            else:
                merge_dicts(value, B[key])  # Recurse into both dicts
        else:
            B[key] = value  # Copy non-dict value from A to B


def sync_models_loras(model, model2):
    merge_dicts(model._loras_model_shortcuts , model2._loras_model_shortcuts)
    model2._loras_active_adapters = model._loras_active_adapters 
    model2._loras_adapters = model._loras_adapters
    model2._loras_scaling = model._loras_scaling 
    model2._loras_internal = getattr(model, "_loras_internal", None)
    model2._lora_step_no = getattr(model, "_lora_step_no", 0)
    _select_joined_loras(model2)

def unload_loras_from_model(model, keep=()):
    # keep: names of adapters whose LoRAs stay in RAM (their copies in VRAM go, as for the others: a load makes them again)
    if model is None: return
    if not hasattr(model, "_loras_model_data"): return
    model._loras_single = None
    if keep:
        for v in model._loras_model_data.values():
            for name in [name for name in v if name not in keep]:
                del v[name]
        for v in model._loras_model_shortcuts.values():
            for name in [name for name in v if name not in keep]:
                del v[name]
        model._loras_active_adapters = [name for name in model._loras_active_adapters if name in keep]
        model._loras_scaling = {name: value for name, value in (model._loras_scaling or {}).items() if name in keep}
        model._loras_adapters = {name: path for name, path in model._loras_adapters.items() if name in keep}
        model._loras_internal = {name: value for name, value in (getattr(model, "_loras_internal", None) or {}).items() if name in keep}
        model._loras_errors = None
        return
    for _, v in model._loras_model_data.items():
        v.clear()
    for _, v in model._loras_model_shortcuts.items():
        v.clear()

    model._loras_active_adapters = []
    model._loras_scaling = dict()
    model._loras_tied_weights = dict()
    model._loras_errors = None
    model._loras_adapters = None
    model._loras_scaling = None
    model._loras_internal = {}


def _lora_root(model):
    while True:
        target = getattr(model, "_lora_owner", None)
        if isinstance(target, weakref.ReferenceType):
            target = target()
        if target is None or target is model:
            return model
        model = target


class _OwnLoraOff(float):
    """The multiplier 0 of a LoRA the model applies itself, outside its rows: told apart from a multiplier 0 that a caller sets."""


_OWN_LORA_OFF = _OwnLoraOff(0.0)


def own_lora(model, file_name):
    """The adapter of a loaded LoRA that the model applies itself to rows of its choice, found by its file's name; None when no such
    file is loaded. Its file says so in its metadata (lora_rows = model): it is downloaded, loaded, pinned, kept and unloaded as any LoRA,
    with the multipliers given for it, but it is off wherever the model does not turn it on (internal_lora around layer calls made on
    its rows alone, or an InternalLoraRows given to the functions that project a whole input), so that every other row runs as without
    it, and its factors go to VRAM with their blocks whatever the model set when they are loaded."""
    model = _lora_root(model)
    internal = getattr(model, "_loras_internal", None)
    if internal:
        for name, path in (model._loras_adapters or {}).items():
            if name in internal and os.path.basename(path).lower() == file_name.lower():
                return name
    return None


def own_lora_multiplier(model, name):
    """The multiplier, at the current step, of a LoRA the model applies itself (own_lora): the one given for it when it was loaded or activated."""
    model = _lora_root(model)
    value = model._loras_internal[name]
    return float(value[getattr(model, "_lora_step_no", 0)] if isinstance(value, builtins.list) else value)


@contextmanager
def internal_lora(model, name, multiplier=None):
    """Turns a LoRA the model applies itself (own_lora) on for the layer calls made inside (the rows it applies to: a range of tokens
    projected apart), at its own multiplier or the one given; 0 turns it off inside a range that has it on."""
    model = _lora_root(model)
    scaling = model._loras_scaling
    previous = scaling[name]
    scaling[name] = model._loras_internal[name] if multiplier is None else multiplier
    try:
        yield
    finally:
        scaling[name] = previous


_ROWS = "\0rows"  # LinearInput.lora[(module, _ROWS)]: the product of a model's own LoRA on some rows (_RangedProduct)


class InternalLoraRows:
    """The rows [start, stop) of the inputs of a model's layers, flattened to (rows, features), that a LoRA the model applies itself
    (own_lora) applies to, at its multiplier or the one given. The functions that project a whole input take it
    (prepare_linear_input, row_lora_products, LoraColumns): they make its low-rank product for these rows and add it to these rows of
    the outputs, the other rows running as without it. on() turns the LoRA on for layer calls made on these rows alone. model: the
    model, or one of its layers."""
    __slots__ = ("model", "name", "key", "start", "stop", "multiplier")

    def __init__(self, model, name, start, stop, multiplier=None):
        model = _lora_root(getattr(model, "_mm_lora_model", model))
        self.model, self.name, self.key, self.start, self.stop = model, name, name + "_GPU", start, stop
        self.multiplier = own_lora_multiplier(model, name) if multiplier is None else multiplier

    def data(self, module):
        """The LoRA's factors in VRAM for this layer (its block runs), None for a layer it does not change."""
        table = getattr(module, "_mm_lora_data", None)
        if not table:
            return None
        data = table.get(self.key)
        if data is None and self.name in table:
            raise RuntimeError(f"The LoRA '{self.name}' has no copy in VRAM for a layer that runs: refresh_loras after loading it into a model kept in VRAM")
        return data

    def on(self):
        return internal_lora(self.model, self.name, self.multiplier)


class _RangedProduct:
    """x @ A of a model's own LoRA for the rows [first, last) of an input, the only rows it applies to."""
    __slots__ = ("y", "first", "last", "rows")

    def __init__(self, y, first, last, rows):
        self.y, self.first, self.last, self.rows = y, first, last, rows

    def part(self, start, stop):
        """For rows [start, stop) of the input: None when the LoRA has none of them."""
        first, last = builtins.max(self.first, start), builtins.min(self.last, stop)
        return None if last <= first else _RangedProduct(self.y[first - self.first:last - self.first], first - start, last - start, self.rows)


def _ranged_products(lora, lora_rows, modules, rows_of, step=None):
    """Adds to lora (LinearInput.lora) the product x @ A of a model's own LoRA for its rows, once per input factor (q, k and v of one A
    share it): rows_of(first, last) gives rows of x, read `step` at a time (an input given by ranges of rows)."""
    first, stop, made = lora_rows.start, lora_rows.stop, {}
    if stop <= first:
        return
    for module in modules:
        data = lora_rows.data(module)
        if data is None:
            continue
        y = made.get(id(data[0]))
        if y is None:
            for at in range(first, stop, step or stop - first):
                rows = rows_of(at, builtins.min(at + (step or stop - first), stop))
                part = rows.reshape(-1, rows.shape[-1]) @ data[0].to(rows.dtype).T
                if at == first and part.shape[0] == stop - first:
                    y = part
                    break
                y = part.new_empty((stop - first, part.shape[1])) if y is None else y
                y[at - first:at - first + part.shape[0]].copy_(part)
            made[id(data[0])] = y
        lora[(module, _ROWS)] = _RangedProduct(y, first, stop, lora_rows)


def ranged_lora_products(source, modules, lora_rows, step):
    """{module: the product x @ A of a model's own LoRA (lora_rows: an InternalLoraRows) for its rows of a RowSource}, for the modules it
    changes: made once, from these rows alone read `step` at a time as row_lora_products reads them, for outputs assembled by ranges of
    rows without it (prepare_rows) that add_ranged_lora_output then completes."""
    group = _block_group(source, modules, step) if source.fill_prepared is not None else None
    lora = {}
    _ranged_products(lora, lora_rows, modules, (lambda first, last: source.fill_prepared(first, last, group, True)[0]) if group is not None else source.fill, step)
    return {module: product for (module, _), product in lora.items()}


def add_ranged_lora_output(out, product, module, start, stop, first=0):
    """out, the output columns [start, stop) of module for the rows [first, first + rows of out) of its input, += the output of the
    model's own LoRA for those of its rows (product: ranged_lora_products', or a prepared input's)."""
    if first or product.last > out.shape[0]:
        product = product.part(first, first + out.shape[0])
    if product is not None:
        data = product.rows.data(module)
        _add_lora_output(out[product.first:product.last], product.y, data[1][start:stop].to(out.dtype), product.rows.multiplier * data[4])


def _select_joined_loras(model):
    # A resident layer can hold more factors than a streamed layer. Both must present the
    # same rank to the input GEMM, including during eager execution and graph warmup.
    adapters = getattr(model, "_loras_active_adapters", None)
    single = None
    if adapters and not getattr(model, "_loras_internal", None):
        step = getattr(model, "_lora_step_no", 0)
        for name in adapters:
            value = model._loras_scaling[name]
            value = value[step] if isinstance(value, builtins.list) else float(value)
            if value:
                if single is not None:
                    single = None
                    break
                single = name
    if getattr(model, "_loras_single", None) == single:
        return
    model._loras_single = single
    # Only revisit resident packs when the selected adapter changes. New placements
    # select the same view in _move_loras, including a prefetch for an earlier step.
    inputs = {}
    for data in (getattr(model, "_loras_model_data", None) or {}).values():
        packed = data.get("joined_full_GPU")
        if packed is not None:
            data["joined_GPU"] = _joined_view(packed, single, inputs)


def _joined_view(packed, single, inputs):
    spans = packed[5]["ranges"]
    if single not in spans:
        return packed
    start, stop = spans[single]
    # Preserve the shared A of split projections. The views own no new device storage.
    key = id(packed[0]), (start, stop)
    a = inputs.get(key)
    if a is None:
        a = inputs[key] = packed[0][start:stop]
    return [a, packed[1][start:stop], None, None, 1., {"type": "joined", "ranges": {single: (0, stop - start)}}]


def set_step_no_for_lora(model, step_no):
    model = _lora_root(model)
    model._lora_step_no = step_no
    _select_joined_loras(model)
    sub_loras = getattr(model, "_subloras", None)
    if sub_loras:
        submodules = sub_loras.values() if isinstance(sub_loras, dict) else sub_loras
        for submodule in submodules:
            if submodule is model:
                continue
            submodule._lora_step_no = step_no
            _select_joined_loras(submodule)

def activate_loras(model, lora_nos, lora_multi = None):
    model = _lora_root(model)

    if not isinstance(lora_nos, list):
        lora_nos = [lora_nos]
    lora_nos = [str(l) for l in lora_nos]

    if lora_multi is None:
        lora_multi = [1. for _ in lora_nos]

    lora_scaling_dict = {}
    for no, multi in zip(lora_nos, lora_multi):
        lora_scaling_dict[no] = multi
    internal = getattr(model, "_loras_internal", None)
    if internal:  # LoRAs the model applies itself to rows of its choice: their multipliers are kept for those rows, and they are off elsewhere
        for no in internal:
            if no in lora_scaling_dict:
                if not isinstance(lora_scaling_dict[no], _OwnLoraOff):  # a caller giving back the multipliers it read keeps the one recorded
                    internal[no] = lora_scaling_dict[no]
                lora_scaling_dict[no] = _OWN_LORA_OFF

    model._lora_step_no = 0
    model._loras_active_adapters = lora_nos
    model._loras_scaling = lora_scaling_dict
    _select_joined_loras(model)
    sub_loras = getattr(model, "_subloras", None)
    if sub_loras:
        submodules = sub_loras.values() if isinstance(sub_loras, dict) else sub_loras
        for submodule in submodules:
            if submodule is model:
                continue
            submodule._lora_step_no = 0
            submodule._loras_active_adapters = lora_nos
            submodule._loras_scaling = lora_scaling_dict
            _select_joined_loras(submodule)


def move_loras_to_device(model, device="cpu" ):
    if hasattr( model, "_lora_loadable_modules"):
        for k in model._lora_loadable_modules:
            move_loras_to_device(getattr(model,k), device)
        return
    
    for k, m in model.named_modules():
        if ".lora_" in k:
            m.to(device)

def fast_load_transformers_model(model_path: str,  do_quantize = False, quantizationType =  qint8, pinToMemory = False, partialPinning = False, forcedConfigPath = None, defaultConfigPath = None, modelClass=None, modelPrefix = None, writable_tensors = False, verboseLevel = -1, preprocess_sd  = None, fused_split_map = None, modules = None,  return_shared_modules = None, default_dtype = torch.bfloat16, ignore_unused_weights = False, configKwargs ={}, quantize_exclude = None, pre_load_callback = None, fp32_dtype = None):
    """
    quick version of .LoadfromPretrained of  the transformers library
    used to build a model and load the corresponding weights (quantized or not)
    """       

    
    _report_loading("Reading Configuration", 0, 2, model_path)
    import os.path
    if not isinstance(model_path, list):
        model_path = [model_path]


    if not builtins.all(file_name.endswith(".sft") or file_name.endswith(".safetensors") or file_name.endswith(".pt") or file_name.endswith(".bin") or file_name.endswith(".ckpt") or get_extension_handler(file_name) is not None for file_name in model_path):
        raise Exception(f"File Extension of file {model_path} is not supported")

    model_path = [ _get_model(file) for file in model_path] 
    if any( file == None for file in model_path):
        raise Exception(f"Unable to find file {model_path}")
    
    verboseLevel = _compute_verbose_level(verboseLevel)
    if model_path[-1].endswith(".sft") or model_path[-1].endswith(".safetensors"):
        with safetensors2.safe_open(model_path[-1], writable_tensors =writable_tensors) as f:
            metadata = f.metadata() 
    else:
        metadata = None

    if metadata is None:
        transformer_config = None
    else:
        transformer_config = metadata.get("config", None)

    if transformer_config == None or forcedConfigPath != None:
        if forcedConfigPath != None:
            config_fullpath = forcedConfigPath
        else:
            config_fullpath =  os.path.join(os.path.dirname(model_path[-1]), "config.json") if defaultConfigPath == None else defaultConfigPath

        if not os.path.isfile(config_fullpath):
            raise Exception("a 'config.json' that describes the model is required in the directory of the model or inside the safetensor file")

        with open(config_fullpath, "r", encoding="utf-8") as reader:
            text = reader.read()
        transformer_config= json.loads(text)

    transformer_config.update( configKwargs )

    if "architectures" in transformer_config: 
        architectures = transformer_config["architectures"]
        class_name = architectures[0] 
        if modelClass !=None:
            transfomer_class = modelClass
        else:
            module = __import__("transformers")
            map = {  "T5WithLMHeadModel" : "T5EncoderModel"}
            class_name = map.get(class_name, class_name)
            transfomer_class = getattr(module, class_name)
        from transformers import AutoConfig

        import tempfile
        with tempfile.NamedTemporaryFile("w", delete = False,  encoding ="utf-8") as fp: 
            fp.write(json.dumps(transformer_config))
            fp.close()
            config_obj = AutoConfig.from_pretrained(fp.name)     
        os.remove(fp.name)
        #needed to keep inits of non persistent buffers
        _report_loading("Building", 1, 2, model_path)
        with init_empty_weights():
            model = transfomer_class(config_obj)

    else:
        if modelClass !=None:
            transfomer_class = modelClass
        elif "_class_name" in transformer_config:
            class_name  = 'Transformer3DModel'
            module = __import__("diffusers")
            transfomer_class = getattr(module, class_name)
        else:
            raise Exception("class not defined")                

        _report_loading("Building", 1, 2, model_path)
        with init_empty_weights():
            model = transfomer_class.from_config(transformer_config )


    model.eval().requires_grad_(False)

    model._config = transformer_config

    load_model_data(model,model_path, do_quantize = do_quantize, quantizationType = quantizationType, quantize_exclude = quantize_exclude, pinToMemory= pinToMemory, partialPinning= partialPinning, modelPrefix = modelPrefix, writable_tensors =writable_tensors, preprocess_sd = preprocess_sd, fused_split_map = fused_split_map, modules = modules, return_shared_modules =  return_shared_modules, default_dtype = default_dtype, ignore_unused_weights = ignore_unused_weights, verboseLevel=verboseLevel, pre_load_callback=pre_load_callback, fp32_dtype = fp32_dtype )
    model.eval().requires_grad_(False)

    return model

def flush_torch_caches():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except torch.cuda.CudaError:
            pass
        pinned.collect()
        # for idx in range(torch.cuda.device_count()):
        #     with torch.cuda.device(idx):
        torch.cuda.empty_cache()
        # torch.cuda.ipc_collect()
        # torch.cuda.reset_peak_memory_stats()
    try:
        torch._C._host_emptyCache()
    except AttributeError:
        pass
    if os.name == "nt" and False: # suspicion of crash
        try:
            import ctypes, ctypes.wintypes as wintypes, os as _os
            PROCESS_SET_QUOTA = 0x0100
            PROCESS_QUERY_INFORMATION = 0x0400
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            handle = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_QUERY_INFORMATION, False, _os.getpid())
            if handle:
                psapi.EmptyWorkingSet(handle)
                kernel32.CloseHandle(handle)
        except Exception:
            pass
    from .allocator import ram
    if not ram.active:  # with PyTorch's CPU allocator: large dummy allocations push it to give freed memory back
        from accelerate import init_empty_weights
        with init_empty_weights():
            try:
                for _ in range(3):
                    dummy_tensor = torch.nn.Embedding(256384, 1024)
                    dummy_tensor = None
            except Exception:
                pass
            dummy_tensor = None

    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
    ram.release()  # the MMGP RAM allocator's freed blocks go back to the system


def map_state_dict(state_dict, rules):

    def map_one_sd(sd):
        if sd is None: return None
        for rule, repl in rules.items():
            new_sd= {}
            new_start = len(rule)
            prefix = rule + "."
            for k,v in sd.items():
                if k.startswith(prefix):
                    if repl is not None:
                        if len(repl) == 0:
                            k= k[new_start+1:]
                        else:            
                            k = repl + k[new_start:]
                        if isinstance(v, list):
                            new_v = []
                            for sub in v:
                                if sub.startswith(prefix):
                                    if len(repl) == 0:
                                        sub= sub[new_start+1:]
                                    else:            
                                        sub = repl + sub[new_start:]
                                new_v.append(sub)
                            v = new_v

                        new_sd[k] = v
                else:
                    new_sd[k] = v
            sd = new_sd
        return sd
    
    if isinstance(state_dict, list):
        return [map_one_sd(sd) for sd in state_dict]
    else:
        return map_one_sd(state_dict)

def filter_state_dict_basic(state_dict, base_model_prefix, keep_prefix = False):
    new_state_dict= {}
    start = -1
    if keep_prefix:
        for k,v in state_dict.items():
            if k.startswith(base_model_prefix):
                new_state_dict[k] = v
    else:
        for k,v in state_dict.items():
            if k.startswith(base_model_prefix):

                new_start = len(base_model_prefix)
            else:
                pos = k.find("." + base_model_prefix)
                if pos < 0:
                    continue
                new_start = pos + len(base_model_prefix)  +1
            if start != -1 and start != new_start:
                new_state_dict  = state_dict
                break
            start = new_start  
            new_state_dict[k[ start:]] = v
    return new_state_dict

def load_sd(file_path, filters = None, keep_prefixes = False, writable_tensors = False, *, expert_rows=None):
    kwargs = {"expert_rows": expert_rows} if expert_rows else {}
    state_dict, metadata = _safetensors_load_file(file_path, writable_tensors=writable_tensors, **kwargs)
    quantization_map = None
    tied_weights_map = None
    if metadata !=  None:
        quantization_map = metadata.get("quantization_map", None)
        tied_weights_map = metadata.get("tied_weights_map", None)

    if filters is not None:
        if not isinstance(filters, list): filters = [filters]
        new_sd = {}
        new_quantization_map = {}
        new_tied_weights_map = {}
        for one_filter in filters:
            new_sd.update(filter_state_dict_basic(state_dict, one_filter, keep_prefixes))
            if quantization_map is not None:
                new_quantization_map.update(filter_state_dict_basic(quantization_map, one_filter, keep_prefixes))
            if tied_weights_map is not None:
                new_tied_weights_map.update(filter_state_dict_basic(tied_weights_map, one_filter, keep_prefixes))
        state_dict = new_sd
        quantization_map = new_quantization_map if len(new_quantization_map) else None
        tied_weights_map = new_tied_weights_map if len(new_tied_weights_map) else None
    return state_dict, quantization_map, tied_weights_map


@cudacontext("cpu")
def load_model_data(model, file_path, do_quantize = False, quantizationType = qint8, pinToMemory = False, partialPinning = False, modelPrefix = None, writable_tensors = False,  preprocess_sd = None, postprocess_sd = None, fused_split_map = None, modules = None, return_shared_modules = None, default_dtype = torch.bfloat16, ignore_unused_weights = False, verboseLevel = -1, ignore_missing_keys = False, quantize_exclude = None, pre_load_callback = None, fp32_dtype = None):
    """
    Load a model, detect if it has been previously quantized using quanto and do the extra setup if necessary
    fp32_dtype: only with default_dtype=None (checkpoint-native dtypes). FP32 parameters are converted to this dtype,
    which is also the compute dtype of quantized layers. None (default) keeps the previous behavior.
    """
    quant_dtype = fp32_dtype if default_dtype is None and fp32_dtype is not None else default_dtype
    _report_loading("Reading Weights", 0, 3, file_path)
    if isinstance(preprocess_sd, dict):
        preprocess_fn = lambda sd, qm, twm: map_state_dict([sd, qm, twm], rules=preprocess_sd)
    else:
        preprocess_fn = preprocess_sd 
    if not isinstance(file_path, list):
        file_path = [file_path]

    file_count =  len(file_path)
    if isinstance(modules, (list,str)):
        if isinstance(modules, str): modules = [modules]
        file_path += modules
        modules = None

    normalized_paths = []
    for file in file_path:
        if isinstance(file, (dict, tuple)):
            normalized_paths.append(file)
        else:
            resolved = _get_model(file)
            if isinstance(resolved, str):
                resolved = normalize_extension_path(resolved)
            normalized_paths.append(resolved)
    file_path = normalized_paths
    if any(file is None for file in file_path):
        raise Exception(f"Unable to find file {file_path}")
    verboseLevel = _compute_verbose_level(verboseLevel)

    model = _remove_model_wrapper(model)

    if return_shared_modules is not None:
        return_state_dict ={}
        return_quantization_map ={}
        return_shared_modules["state_dict"] = return_state_dict 
        return_shared_modules["quantization_map"] = return_quantization_map 

    full_quantization_map = {}
    full_tied_weights_map = {}
    full_state_dict = {}
    for no, file in enumerate(file_path):
        if no:
            _report_loading("Reading Weights", 0, 3, file)
        quantization_map = None
        hybrid_quantization_map = False
        tied_weights_map = None
        metadata = None
        detected_kind = None
        if isinstance(file, tuple):
            if len(file)==2:
                state_dict, quantization_map = file
            elif len(file)==3:
                state_dict, quantization_map, tied_weights_map = file
            else:
                raise Exception("Expected a tuple of (state_dict, quantization_map, tied_weights_map)")
        elif isinstance(file, dict):
            state_dict = file
        elif isinstance(file, str) and get_extension_handler(file) is not None:
            ext_handler = get_extension_handler(file)
            load_fn = getattr(ext_handler, "load_state_dict", None)
            if not callable(load_fn):
                ext = os.path.splitext(file)[1].lower().lstrip(".")
                raise Exception(f"Missing load_state_dict for *.{ext} handler")
            result = load_fn( file, writable_tensors=writable_tensors, verboseLevel=verboseLevel, default_dtype=quant_dtype, pin_to_memory=pinToMemory, )
            if isinstance(result, tuple):
                if len(result) == 2:
                    state_dict, quantization_map = result
                elif len(result) == 3:
                    state_dict, quantization_map, tied_weights_map = result
                else:
                    raise Exception("Expected a tuple of (state_dict, quantization_map, tied_weights_map)")
            else:
                state_dict = result
        elif not (".safetensors" in file or ".sft" in file):
            if pinToMemory:
                raise Exception("Pinning to memory while loading only supported for safe tensors files")
            state_dict = torch.load(file, weights_only=False, map_location="cpu")
            if "module" in state_dict:
                state_dict = state_dict["module"]
        else:
            basename = os.path.basename(file)

            if "-of-" in basename:
                file_parts= basename.split("-")
                parts_max = int(file_parts[-1][:5])
                state_dict = {}
                for i in range(1, parts_max + 1):
                    file_parts[1] = ("0000" + str(i))[:5]
                    sd, _ = _safetensors_load_file( os.path.join( os.path.dirname(file), "-".join(file_parts) ) , writable_tensors =writable_tensors)
                    state_dict.update(sd)
            else:
                state_dict, metadata = _safetensors_load_file(file, writable_tensors =writable_tensors)

        if metadata !=  None:
            if quantization_map is None:
                quantization_map = metadata.get("quantization_map", None)
            config = metadata.get("config", None)
            if config is not None:
                model._config = config
            if tied_weights_map is None:
                tied_weights_map = metadata.get("tied_weights_map", None)

        if quantization_map is None and isinstance(file, str):
            pos = str.rfind(file, ".")
            if pos > 0:
                quantization_map_path = file[:pos]
            quantization_map_path += "_map.json"

            if os.path.isfile(quantization_map_path):
                with open(quantization_map_path, 'r') as f:
                    quantization_map = json.load(f)

        _report_loading("Preparing Weights", 1, 3, file)
        if preprocess_fn != None:
            num_params = len(inspect.signature(preprocess_fn).parameters)
            state_dict = preprocess_fn(*[state_dict, quantization_map, tied_weights_map][:num_params])
            if isinstance(state_dict, (tuple,list)):
                if len(state_dict)==2: 
                    state_dict, quantization_map = state_dict
                else:
                    state_dict, quantization_map, tied_weights_map = state_dict
            hybrid_quantization_map = quantization_map is not None

        if tied_weights_map != None:
            for name, tied_weights_list in tied_weights_map.items():
                mapped_weight = state_dict[name]
                for tied_weights in tied_weights_list:
                    state_dict[tied_weights] = mapped_weight


        if quantization_map is None or hybrid_quantization_map :
            conv_result = detect_and_convert(state_dict, default_dtype=quant_dtype, verboseLevel=verboseLevel, metadata=metadata)
            detected_kind = conv_result.get("kind")
            if conv_result.get("kind") not in ("none", "quanto"):
                state_dict = conv_result["state_dict"]
                quantization_map = quantization_map or {}
                quantization_map.update(conv_result["quant_map"])
                conv_result = None

            if detected_kind in (None, "none") and isinstance(file, str) and (".safetensors" in file or ".sft" in file):
                try:
                    info = detect_safetensors_format(state_dict, verboseLevel=verboseLevel, metadata=metadata)
                    detected_kind = info.get("kind")
                except Exception:
                    detected_kind = detected_kind or None
            if detected_kind not in (None, "none") and isinstance(file, str):
                cache_quantization_for_file(file, detected_kind or "none")
        
        full_state_dict.update(state_dict)
        if quantization_map != None:
            full_quantization_map.update(quantization_map)
        if tied_weights_map != None:
            full_tied_weights_map.update(tied_weights_map)
        if return_shared_modules is not None and no >= file_count:
            return_state_dict.update(state_dict)
            if quantization_map is not None: return_quantization_map.update(quantization_map)

    if isinstance(modules, dict) :
        full_state_dict.update(modules["state_dict"])
        full_quantization_map.update(modules["quantization_map"])

    state_dict, quantization_map, tied_weights_map  = full_state_dict, full_quantization_map, full_tied_weights_map
    full_state_dict, full_quantization_map, full_tied_weights_map = None, None, None

    # deal if we are trying to load just a sub part of a larger model
    if postprocess_sd != None:
        num_params = len(inspect.signature(postprocess_sd).parameters)
        state_dict = postprocess_sd(*[state_dict, quantization_map, tied_weights_map][:num_params])
        if isinstance(state_dict, (tuple,list)):
            if len(state_dict)==2: 
                state_dict, quantization_map = state_dict
            else:
                state_dict, quantization_map, tied_weights_map = state_dict
        
    if modelPrefix != None:
        base_model_prefix = modelPrefix + "."
        state_dict = filter_state_dict_basic(state_dict,base_model_prefix)
        if quantization_map != None:
            quantization_map = filter_state_dict_basic(quantization_map,base_model_prefix)
        if tied_weights_map != None:
            tied_weights_map = filter_state_dict_basic(tied_weights_map,base_model_prefix)

    if fused_split_map:
        row_view_bases = []  # fused weights whose projections interleave head by head, kept fused: row views compute them in place
        state_dict, quantization_map = split_fused_weights(
            state_dict,
            quantization_map,
            fused_split_map,
            default_dtype=quant_dtype,
            verboseLevel=verboseLevel,
            row_view_bases=row_view_bases,
        )
        for base, info in row_view_bases:
            row_views.install(model, base, info, state_dict)

    _report_loading("Applying Weights", 2, 3, file_path)
    post_load_hooks = []
    if quantization_map:
        quantization_map, post_load_hooks = apply_pre_quantization(
            model,
            state_dict,
            quantization_map,
            default_dtype=quant_dtype,
            verboseLevel=verboseLevel,
        )
    if pre_load_callback is not None:
        pre_load_callback(model)
    parameter_dtypes = {}
    for module_name, module in model.named_modules(remove_duplicate=False):
        module_dtype = getattr(module, "_lock_dtype", default_dtype)
        for name, parameter in module.named_parameters(recurse=False, remove_duplicate=False):
            parameter_dtypes[f"{module_name}.{name}" if module_name else name] = getattr(parameter, "_lock_dtype", module_dtype)
    quantized_weights = {f"{name}.weight" for name, qconfig in quantization_map.items() if qconfig["weights"] != "none"}
    converted = {}
    for key in parameter_dtypes.keys() & state_dict.keys():
        tensor = state_dict[key]
        target_dtype = parameter_dtypes[key]
        if target_dtype is None and tensor.dtype == torch.float32:
            target_dtype = fp32_dtype
        if target_dtype is None or key in quantized_weights or isinstance(tensor, QTensor) or tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32) or tensor.dtype == target_dtype:
            continue
        ref = id(tensor)
        if ref not in converted:
            converted[ref] = tensor.to(target_dtype)
        state_dict[key] = converted[ref]
    converted = None

    if len(quantization_map) == 0:
        if any(isinstance(file, str) and "quanto" in file for file in file_path) and not do_quantize:
            print("Model seems to be quantized by quanto but no quantization map was found whether inside the model or in a separate '{file_path[:json]}_map.json' file")
    else:
        _requantize(model, state_dict, quantization_map, default_dtype=quant_dtype)    

    missing_keys , unexpected_keys = model.load_state_dict(state_dict, False,  assign = True )
    if len(missing_keys) > 0  :
        # if there is a key mismatch maybe we forgot to remove some prefix
        base_model_prefix = None
        for k,v in state_dict.items():
            if k.endswith(missing_keys[0]):
                base_model_prefix = k[:-len(missing_keys[0])]
                break
        if base_model_prefix == None:
            if not ignore_missing_keys:
                raise Exception(f"Missing keys: {missing_keys}")
        else:
            state_dict = filter_state_dict_basic(state_dict, base_model_prefix)
            missing_keys , unexpected_keys = model.load_state_dict(state_dict, False,  assign = True )
            if len(missing_keys) > 0 and not ignore_missing_keys:
                raise Exception(f"Missing keys: {missing_keys}")
        
    del state_dict

    if post_load_hooks:
        for hook in post_load_hooks:
            try:
                hook(model)
            except Exception as e:
                if verboseLevel >= 2:
                    print(f"Post-load hook skipped: {e}")

    if len(unexpected_keys) > 0 and verboseLevel >=2 and not ignore_unused_weights:
        print(f"Unexpected keys while loading '{file_path}': {unexpected_keys}")

    for k,p in model.named_parameters():
        if p.is_meta :
            txt  = f"Incompatible State Dictionary or 'Init_Empty_Weights' not set since parameter '{k}' has no data"
            raise Exception(txt)
    for k,b in model.named_buffers():
        if b.is_meta :
            txt  = f"Incompatible State Dictionary or 'Init_Empty_Weights' not set since buffer '{k}' has no data"
            raise Exception(txt)
        
    if return_shared_modules is not None:
        mods = { k : v for k,v in model.named_modules()}
        return_parameters = {}
        return_shared_modules["parameters"] = return_parameters
        for k in return_state_dict:
            if k.endswith("._data"):
                k = k[:-6]
            pos = k.rfind(".")
            mod_name = k[:pos]
            param_name =  k[pos +1:]
            mod = mods.get(mod_name, None)
            if mod is not None:
                p =  mod._parameters.get(param_name, None)
                if p is None: p =  mod._buffers.get(param_name, None)
                if p is not None:
                    return_parameters[k] = p
        del mods
        
    if isinstance(modules, dict) :
        mods = { k : v for k,v in model.named_modules()}
        # replace Parameter outer shell so that both models parameters are tied
        for k, rep_p in modules["parameters"].items():
            pos = k.rfind(".")
            mod_name = k[:pos]
            param_name =  k[pos +1:]
            mod = mods.get(mod_name, None)
            if mod is not None:
                setattr(mod, param_name, rep_p)
        del mods 
        modules["parameters"].clear()
        modules["state_dict"].clear()
        rep_p = p = None

    if do_quantize:
        if quantization_map != None and len(quantization_map) > 0 :
            if verboseLevel >=1:
                print("Model already quantized")
        else:
            if _quantize(model, quantizationType, verboseLevel=verboseLevel, model_id=file_path, quantize_exclude=quantize_exclude):
                quantization_map = model._quanto_map  

    if pinToMemory:
        context = _loading_context.get()
        pinning_callback = None if context is None else LoadingCallback(context[0].abort_requested, lambda phase, completed, total, _: _report_loading(phase, completed, total, file_path))
        _pin_to_memory(model, file_path, partialPinning = partialPinning, verboseLevel = verboseLevel, loading_callback=pinning_callback)

    _report_loading("Weights Loaded", 3, 3, file_path)
    return

def save_model(model, file_path, do_quantize = False, quantizationType = qint8, verboseLevel = -1, config_file_path = None, filter_sd =None, quantize_exclude = None):
    """save the weights of a model and quantize them if requested
    These weights can be loaded again using 'load_model_data'
    """       
    
    config = None
    extra_meta = None
    verboseLevel = _compute_verbose_level(verboseLevel)
    if config_file_path !=None:
        with open(config_file_path, "r", encoding="utf-8") as reader:
            text = reader.read()
            config= json.loads(text)
    elif hasattr(model, "_config"):
        config = model._config
    elif hasattr(model, "config"):
        config_fullpath = None
        config_obj = getattr(model,"config")
        config_path = getattr(config_obj,"_name_or_path", None)
        if config_path != None:
            config_fullpath = os.path.join(config_path, "config.json")      
            config_fullpath = _get_model(config_fullpath)

            # if not os.path.isfile(config_fullpath):
            #     config_fullpath = None
        if config_fullpath is None:                            
            config_fullpath =  os.path.join(os.path.dirname(file_path), "config.json")
        if os.path.isfile(config_fullpath):
            with open(config_fullpath, "r", encoding="utf-8") as reader:
                text = reader.read()
                config= json.loads(text)

    if do_quantize:
        _quantize(model, weights=quantizationType, model_id=file_path, verboseLevel=verboseLevel, quantize_exclude=quantize_exclude)
    
    quantization_map = getattr(model, "_quanto_map", None)

    from collections import OrderedDict

    cache_ref = {}
    tied_weights_map = {}
    sd = model.state_dict()
    if filter_sd  != None:
        new_sd = {}
        new_quantization_map = {}
        for k_k in filter_sd:
            for s in [".weight", ".bias", ".weight._data", ".weight._scale"]:                
                if k_k.endswith(s): 
                    k_k= k_k[:-len(s)]
                    break
            for k,v in sd.items():
                if k.startswith(k_k):
                    new_sd[k] = v
            if quantization_map != None:
                for k,v in quantization_map.items():
                    if k.startswith(k_k):
                        new_quantization_map[k] = v
        sd = new_sd
        if quantization_map != None: quantization_map = new_quantization_map

    out_sd = OrderedDict()


    for name, weight  in sd.items():
        ref = _get_tensor_ref(weight)
        match = cache_ref.get(ref, None)
        if match != None:
            tied_list = tied_weights_map.get(match, [])
            tied_list.append(name)
            tied_weights_map[match] = tied_list 
        else:
            out_sd[name] = weight 
            cache_ref[ref] = name

    if len(tied_weights_map) > 0:
        extra_meta = { "tied_weights_map" : tied_weights_map }

    if verboseLevel >=1:
        print(f"Saving file '{file_path}")

    safetensors2.torch_write_file(out_sd,  file_path , quantization_map = quantization_map, config = config, extra_meta= extra_meta)
    if verboseLevel >=1:
        print(f"File '{file_path}' saved")


def extract_models(obj = None, prefix = None):
    if isinstance(obj, str): # for compatibility as the two args were switched
        bkp = prefix
        prefix = obj
        obj = bkp

    pipe = {}
    if obj == None:
        raise Exception("an object to analyze must be provided")
    if prefix==None or len(prefix)==0:
        prefix = ""
    elif prefix[ -1:] != "/":
        prefix  + "/"        
    
    for name in dir(obj):
        if name in ["_execution_device"]:
            continue            
        element = getattr(obj,name)
        if name  in ("pipeline", "pipe"):
            pipeline = element
            if  hasattr(pipeline , "components") and isinstance(pipeline.components, dict):
                for k, model in pipeline.components.items():
                    if model != None:
                        pipe[prefix  + k ] = model
        elif isinstance(element, torch.nn.Module) and name!="base_model": 
            if prefix + name in pipe:
                pipe[prefix + "_" + name ] = element
            else:
                pipe[prefix + name ] = element
        elif isinstance(element, dict):
            for k, element in element.items():
                if  hasattr(element , "pipeline"):
                    pipe.update( extract_models(prefix + k,element ))


    return pipe

def get_model_name(model):
    return model.name

class HfHook:
    def __init__(self):
        self.execution_device = "cuda"

    def init_hook(self, module):
        return module

    def detach_hook(self, module):
        return module
    
def _mm_lora_linear_forward(module, *args, **kwargs):
    loras_data = getattr(module, "_mm_lora_data", None)
    if args:
        inp = args[0]
    else:
        inp = kwargs.get("input", None)
    weight = getattr(module, "weight", None)
    if torch.is_tensor(inp) and torch.is_tensor(weight):
        weight_dtype = module.__dict__.get("_mm_weight_dtype", None)
        if weight_dtype is None: # constant once hooked, and reading it from a quantized weight costs a Python dispatch
            weight_dtype = module._mm_weight_dtype = weight.dtype
        if inp.dtype != weight_dtype and inp.dtype.is_floating_point and weight_dtype.is_floating_point:
            inp = inp.to(weight.dtype)
            if args:
                args = (inp,) + args[1:]
            else:
                kwargs = dict(kwargs)
                kwargs["input"] = inp
    loras_data = getattr(module, "_mm_lora_data", None)
    if not lora_active(module):
        return module._mm_lora_old_forward(*args, **kwargs)
    if not hasattr(module, "_mm_manager"):
        pass
    return module._mm_manager._lora_linear_forward(
        module._mm_lora_model,
        module,
        loras_data,
        *args,
        **kwargs,
    )


def _mm_lora_generic_forward(module, *args, **kwargs):
    loras_data = getattr(module, "_mm_lora_data", None)
    if not loras_data:
        return module._mm_lora_old_forward(*args, **kwargs)
    return module._mm_manager._lora_generic_forward(
        module._mm_lora_model,
        module,
        loras_data,
        module._mm_lora_old_forward,
        *args,
        **kwargs,
    )


# Linear modules computed by ranges of output rows from an input prepared once (for instance attention one group of heads at a
# time): a row projection provider prepares the activation for its weight format once (e.g. quantized rows) and multiplies it by a
# range of weight rows; LoRAs reuse one x @ A per adapter. The result equals the same rows of module(x).
_ROW_PROJECTIONS = []


def register_row_projection(provider):
    """provider: supports(module, x) -> bool for x of shape (tokens, in_features); key(module) -> the hashable format of the prepared
    activation, shared by the modules that use it, or None to use x itself; prepare(module, x) -> prepared activation;
    rows(module, prepared, start, stop) -> output rows [start, stop) with their bias, shape (tokens, stop - start)."""
    if provider not in _ROW_PROJECTIONS:
        _ROW_PROJECTIONS.insert(0, provider)


def unregister_row_projection(provider):
    if provider in _ROW_PROJECTIONS:
        _ROW_PROJECTIONS.remove(provider)


class _PlainRowProjection:
    """Floating point torch.nn.Linear weights."""
    @staticmethod
    def supports(module, x):
        return type(module) is torch.nn.Linear and module.weight.dtype == x.dtype

    @staticmethod
    def key(module):
        return None

    @staticmethod
    def prepare(module, x):
        return None

    @staticmethod
    def rows(module, x, start, stop):
        bias = module.bias
        return torch.nn.functional.linear(x, module.weight[start:stop], None if bias is None else bias[start:stop])

    @staticmethod
    def head_loop_unit(module):
        # Mixed checkpoints can keep their first and last blocks in the activation dtype.
        weight, bias = module.weight, module.bias
        if (_row_copy_at is None or not weight.is_cuda or weight.dtype not in (torch.float16, torch.bfloat16)
                or not weight.is_contiguous() or bias is not None and (not bias.is_contiguous() or bias.dtype != weight.dtype)):
            return 0
        return 128

    @staticmethod
    def loop_projection(module):
        unit = _PlainRowProjection.head_loop_unit(module)
        if not unit:
            return None

        def stage(counter, width):
            weight = _row_copy_at(module.weight, counter, 0, width, width)
            bias = None if module.bias is None else _row_copy_at(module.bias.view(-1, 1), counter, 0, width, width).view(-1)

            def project(prepared, start, stop):
                return torch.nn.functional.linear(prepared.x, weight[start:stop], None if bias is None else bias[start:stop])

            return project

        stage.unit = unit
        return stage


_PLAIN_ROW_PROJECTION = _PlainRowProjection()


def _row_projection(module, x):
    return next((provider for provider in _ROW_PROJECTIONS + [_PLAIN_ROW_PROJECTION] if provider.supports(module, x)), None)


def _row_lora_adapters(module):
    """(adapter, data, scaling) of the module's active LoRAs as _lora_linear_forward applies them, or None when one of them has no
    row equivalent (DoRA merges weights, LoKr)."""
    loras_data = getattr(module, "_mm_lora_data", None)
    if not loras_data:
        return []
    model = module._mm_lora_model
    adapters = []
    for adapter in model._loras_active_adapters:
        data = loras_data.get(adapter + '_GPU', None)
        if data is None:
            continue
        if data[3] is not None or data[5].get("type", "lora") == "lokr":
            return None
        scaling = module._mm_manager._get_lora_scaling(model._loras_scaling, model, adapter) * data[4]
        if scaling != 0:
            if not data[5].get("joined"):
                scaling = lora_schedule.output(adapter, data[4], scaling)
            adapters.append((adapter, data, scaling))
    return adapters


def lora_active(module):
    """Whether a LoRA changes this module at the current step: with its multipliers at 0 it is a plain layer, for its fused kernels as well."""
    return bool(getattr(module, "_mm_lora_data", None)) and _row_lora_adapters(module) != []


def lora_rank(modules):
    """Columns of the LoRA products x @ A the active LoRAs of these modules make (the ranks of their distinct input factors: q, k and v
    of one A count once; a joined LoRA's factors are theirs side by side), 0 without any. Read from their RAM copies: whether or not the
    modules' blocks are in VRAM now."""
    factors = {}
    for module in modules:
        loras_data = getattr(module, "_mm_lora_data", None)
        if not loras_data:
            continue
        model = module._mm_lora_model
        for adapter in model._loras_active_adapters:
            data = loras_data.get(adapter, None)
            if data is None or data[0] is None or data[3] is not None or data[5].get("type", "lora") != "lora":
                continue
            if module._mm_manager._get_lora_scaling(model._loras_scaling, model, adapter) * data[4] != 0:
                factor = data[0]
                while isinstance(factor, str):  # a factor shared with another module ("name#slot", the loader's alias)
                    target, slot = factor.rsplit("#", 1)
                    factor = model._loras_model_shortcuts[target][adapter][int(slot)]
                factors[id(factor)] = factor.shape[0]
    return builtins.sum(factors.values())


_lora_output_kernel = None


def register_lora_output(kernel):
    """kernel(out, y, factor, scale, rank_first) -> whether it added scale * y @ factor to out in place.
    Set kernel.device_scale when it can also consume a scalar FP32 CUDA tensor during graph recording."""
    global _lora_output_kernel
    _lora_output_kernel = kernel


def _add_lora_output(out, y, factor, scale, rank_first=False):
    """out += scale * y @ factor: factor (rank, outputs) when rank_first, else (outputs, rank), as stored by a LoRA."""
    if _lora_output_kernel is None or not _lora_output_kernel(out, y, factor, scale, rank_first):
        out.addmm_(y, factor if rank_first else factor.T, beta=1, alpha=lora_schedule.scalar(scale))


def linear_output_and_lora(module, x):
    """For an operation fused with a linear's output: (output of x (rows, in_features) without the LoRAs, (y, factor, scale, rank_first)) when all
    that its active LoRAs add is one low-rank product, the output being out + scale * y @ factor (see _add_lora_output). Otherwise None: module(x)."""
    data = getattr(module, "_mm_lora_data", None)
    adapters = _row_lora_adapters(module) if data else None
    if not adapters or builtins.any(entry[1][2] is not None or entry[1][5].get("type", "lora") != "lora" for entry in adapters):
        return None
    joined = data.get("joined_GPU", None)
    plain = [entry for entry in adapters if not entry[1][5].get("joined")]
    weight = module.__dict__.get("_mm_weight_dtype", None) or module.weight.dtype
    if len(plain) + (joined is not None) != 1 or (plain and plain[0][1][0] is None) or weight != x.dtype:
        return None
    if getattr(module, "_mm_requires_native_linear_forward", False):
        out = module._mm_lora_old_forward(x)
    else:
        out = torch.nn.functional.linear(x, module.weight, bias=None if module.bias is None else module.bias.to(x.dtype))
    if out.dtype != x.dtype:
        raise RuntimeError(f"A linear of dtype {weight} returned {out.dtype}")
    if joined is not None:
        y, alpha = _joined_lora_product(joined, x, _joined_lora_scales(module, joined))
        return out, (y, joined[1].to(out.dtype), alpha, True)
    _, entry, scale = plain[0]
    return out, (x @ entry[0].to(out.dtype).T, entry[1].to(out.dtype), scale, False)


class LinearInput:
    """Input prepared once for linear modules computed by ranges of output rows (prepare_linear_input, linear_rows)."""
    def __init__(self, shape, x, prepared, providers, lora):
        self.shape, self.x, self.prepared, self.providers, self.lora, self.spare = shape, x, prepared, providers, lora, None


ROW_SOURCE_BYTES = 64 << 20  # 16-bit rows of a RowSource made at a time by prepare_linear_input
PREPARE_IN_PLACE = True  # comparison switch: False prepares every input apart from it (prepare_linear_input)


def prepares_in_place(modules, dtype, device, head_units=None):
    """Whether prepare_linear_input(..., in_place=True) of an input for these modules may prepare it in its own memory: one activation
    format for all of them, which has prepare_in_place. An optional head_units list collects the providers'
    alignment for moving output channels with an ordinary attention destination, using the same metadata lookup.
    Zero means unsupported. Each projection can use a different activation key in this case."""
    probe = torch.empty((128, modules[0].in_features), dtype=dtype, device=device)
    providers = [_row_projection(module, probe) for module in modules]
    if head_units is not None:
        for module, provider in zip(modules, providers):
            unit = getattr(provider, "head_loop_unit", None)
            head_units.append(unit(module) if unit is not None else 0)
    keys = {None if provider is None else provider.key(module) for module, provider in zip(modules, providers)}
    return PREPARE_IN_PLACE and None not in providers and len(keys) == 1 and None not in keys and hasattr(providers[0], "prepare_in_place")


def _row_probe(source, rows):
    return torch.empty((builtins.min(source.rows(), rows), source.shape[-1]), dtype=source.dtype, device=source.device)


class RowSource:
    """An input of linear modules given by ranges of rows instead of a tensor, so that it is never whole in VRAM (a normalized and
    modulated activation that only its projections read): shape (*, in_features), dtype and device as the tensor's would be, and
    fill(start, stop) returning the rows [start, stop) of its (rows, in_features) view, a new contiguous tensor. prepare_linear_input
    asks for each range once, in increasing order (side products of fill, such as gates read from the input, are then made once),
    and prepares it range by range where every weight format of the modules can (its row projection's prepare_into), whole otherwise.
    Its rows must not depend on the ranges asked (row-wise operations). fill_at(first, step, count), when given, is the same inside a
    CUDA graph loop (cuda_graphs.loop): None, or a function(counter) making the rows [first + counter * step, + count) for the turn the
    loop's counter gives, recorded in the loop's body. fill_prepared(start, stop, form, want_rows), when given, makes those rows already
    quantized in a 'block' form of the INT8 kernels, in one pass: form = (ConvRot group, columns per scale) as the formats' block_form
    gives it, returning (the rows or None, INT8 rows, their FP32 scales per block of columns); prepare_rows takes it where every module's
    format prepares these rows in the same form. fill_prepared_at(counter, first, rows, form, want_rows) is the same for the rows
    first + counter * rows (a CUDA graph loop's turn: prepare_rows_at). fused_kinds: the kinds (form[0]) of the row projections' fused forms
    (fused_form) that fill_prepared also makes, bit for bit the prepared input of the rows fill gives: (the rows or None, the format's prepared
    object, None); prepare_linear_input and prepare_rows then take the prepared inputs of every format from it (one pass per distinct form, or one
    for all of them with fill_prepared_many(start, stop, forms, want_rows): the list of fill_prepared's answers, in the order of forms)."""
    def __init__(self, shape, dtype, device, fill, fill_at=None, fill_prepared=None, fill_prepared_at=None, fused_kinds=()):
        self.shape, self.dtype, self.device, self.fill, self.fill_at = torch.Size(shape), dtype, device, fill, fill_at
        self.fill_prepared, self.fill_prepared_at, self.fused_kinds = fill_prepared, fill_prepared_at, frozenset(fused_kinds)

    def dim(self):
        return len(self.shape)

    def unsqueeze(self, dim):
        """The same source with a dimension of size 1 inserted in its shape (its rows unchanged), as a tensor's unsqueeze: the batch dimension of an
        attention's input made of rows (tokens, features)."""
        view = object.__new__(RowSource)
        view.__dict__.update(self.__dict__)
        view.shape = torch.Size((*self.shape[:dim], 1, *self.shape[dim:]))
        return view

    def rows(self):
        return math.prod(self.shape[:-1])

    def chunk_rows(self):
        return builtins.max(128, ROW_SOURCE_BYTES // (self.shape[-1] * self.dtype.itemsize) // 128 * 128)

    def materialize(self):
        """The whole input, as a tensor of its shape."""
        rows, step = self.rows(), self.chunk_rows()
        out = torch.empty((rows, self.shape[-1]), dtype=self.dtype, device=self.device)
        for start in range(0, rows, step):
            out[start:start + step] = self.fill(start, builtins.min(rows, start + step))
        return out.view(self.shape)


def linear_rows_supported(modules, x):
    """True when every module can be computed by ranges of output rows from x (*, in_features) or a RowSource, LoRAs included. A
    RowSource is probed with an empty tensor of its chunk of rows: what a format claims follows the count of rows (a format may only take
    inputs above its single call), not their values."""
    x = _row_probe(x, x.chunk_rows()) if isinstance(x, RowSource) else x.reshape(-1, x.shape[-1])
    return builtins.all(_row_projection(module, x) is not None and _row_lora_adapters(module) is not None for module in modules)


_row_store_at = None
_row_copy_at = None
row_loop_refusals = collections.Counter()  # why RowSource preparations recorded in graphs ran without a loop (and the loops made)
ROW_RANGE_LOOP_COST = 0.001  # share of a turn's ranges' time its pause may cost (cuda_graphs.loop_turn_size)
ROW_RANGE_LOOP_PER_TURN = None  # a fixed number of ranges per turn instead (comparisons, tests)


def register_row_store_at(kernel):
    """kernel(target, rows, counter, first, step): target's rows from first + counter * step = rows, the counter on the device (a CUDA
    graph loop's): what loops of row ranges (RowSource preparation) store their turn's results with."""
    global _row_store_at
    _row_store_at = kernel


def register_row_copy_at(kernel):
    """kernel(rows, counter, first, step, count): rows' `count` rows from first + counter * step as a new tensor, the counter on the device
    (a CUDA graph loop's): what loops of row ranges read their turn's rows of kept products with (prepare_rows_at)."""
    global _row_copy_at
    _row_copy_at = kernel


def _prepare_row_ranges_loop(source, providers, modules, prepared, products, rows, step):
    """While a block is captured, the full ranges of rows after the first of _prepare_row_source as one CUDA graph loop (cuda_graphs.loop):
    a turn fills its ranges (source.fill_at), prepares them into the prepared forms (the formats' prepare_into_at) and stores their LoRA
    products, at the rows the loop's counter gives. Returns the first row it did not prepare (0: no loop: a short source, no fill_at,
    a format or LoRA without a loop form, no graph pool for the body's allocations, the loops switched off)."""
    from . import cuda_graphs
    full = rows // step
    if not torch.cuda.is_current_stream_capturing():
        return 0
    adapters = {module: _row_lora_adapters(module) for module in modules}
    refusal = ("few ranges" if full < 3 else "no row store" if _row_store_at is None else "no fill_at" if source.fill_at is None
               else "no loops" if not cuda_graphs.loop_available(source.device) else "no graph pool" if not cuda_graphs.loop_allocations()
               else "format" if not builtins.all(hasattr(provider, "prepare_into_at") for provider in providers.values())
               else "joined LoRA" if builtins.any((getattr(module, "_mm_lora_data", None) or {}).get("joined_GPU") is not None
                                                  or builtins.any(data[5].get("joined") for _, data, _ in entries) for module, entries in adapters.items()) else None)
    if refusal:
        row_loop_refusals[refusal] += 1
        return 0
    owner = next(iter(modules))
    per_turn = ROW_RANGE_LOOP_PER_TURN or cuda_graphs.loop_turn_size(source.device, cuda_graphs.loop_turn_ms(owner, ("row range", step)), full - 1, ROW_RANGE_LOOP_COST)
    turns = (full - 1) // per_turn
    if turns < 2:
        row_loop_refusals["short ranges"] += 1
        return 0
    if not ROW_RANGE_LOOP_PER_TURN:
        # Keep the measured number of WHILE turns. Move as many complete ranges
        # as fit into each turn, leaving fewer individual launches after the loop.
        per_turn = (full - 1) // turns
    fills = [source.fill_at(step * (1 + index), per_turn * step, step) for index in range(per_turn)]
    if None in fills:
        row_loop_refusals["no fill_at form"] += 1
        return 0
    row_loop_refusals[f"looped, {per_turn} per turn"] += 1
    counter = torch.empty(1, dtype=torch.int64, device=source.device)
    with cuda_graphs.loop(turns, counter):
        for index, fill in enumerate(fills):
            first = step * (1 + index)
            x = fill(counter)
            done, made = set(), set()
            for module, provider in providers.items():
                key = provider.key(module)
                if key not in done:
                    provider.prepare_into_at(module, prepared[key], x, counter, first, per_turn * step)
                    done.add(key)
                for adapter, data, scaling in adapters[module]:
                    if data[0] is None or id(data[0]) in made:
                        continue
                    made.add(id(data[0]))
                    _row_store_at(products[id(data[0])], x @ data[0].to(x.dtype).T, counter, first, per_turn * step)
            x = None
    return step * (1 + turns * per_turn)


def _prepare_row_source(source, modules):
    """prepare_linear_input of a RowSource by ranges of rows: the first range chooses each module's row projection, which then fills
    its prepared form range by range (prepare_into); the LoRA products are filled the same way. None, before any range is asked, when
    a module keeps x (plain weights, diff adapters) or a format cannot prepare by ranges, or the source is one range: it is then made whole."""
    rows, step = source.rows(), source.chunk_rows()
    if rows <= step:
        return None
    x = source.fill(0, step)
    providers = {module: _row_projection(module, x) for module in modules}
    if builtins.any(provider.key(module) is None or not hasattr(provider, "prepare_into")
                    or builtins.any(data[5].get("type", "lora") == "diff" for _, data, _ in _row_lora_adapters(module)) for module, provider in providers.items()):
        return None
    prepared, lora, products = {}, {}, {}
    looped = 0  # ranges after the first done by a CUDA graph loop (_prepare_row_ranges_loop): the first chooses and allocates
    for start in range(0, rows, step):
        stop = builtins.min(rows, start + step)
        if start and start < looped:
            continue
        timing = None
        if start == step:
            looped = _prepare_row_ranges_loop(source, providers, modules, prepared, products, rows, step)
            if looped:
                continue
            from . import cuda_graphs
            timing = cuda_graphs.loop_turn_begin(next(iter(modules)), ("row range", step))  # a block's warmup: the loop's turn timed
        if start:
            x = source.fill(start, stop)
        done, made = set(), set()  # this range's prepared forms and LoRA products, shared by the modules
        for module, provider in providers.items():
            key = provider.key(module)
            if key not in done:
                prepared[key] = provider.prepare_into(module, prepared.get(key), x, start, rows)
                done.add(key)
            joined = (getattr(module, "_mm_lora_data", None) or {}).get("joined_GPU", None)
            if joined is not None:
                scales = _joined_lora_scales(module, joined)
                key = (id(joined[0]), scales)
                if key not in made:
                    made.add(key)
                    y, alpha = _joined_lora_product(joined, x, scales)
                    if key not in products:
                        products[key] = (None if y is None else y.new_empty((rows, y.shape[1])), alpha)
                    if y is not None:
                        products[key][0][start:stop] = y
                lora[(module, "joined")] = products[key]
            for adapter, data, scaling in _row_lora_adapters(module):
                if data[5].get("joined") or data[0] is None:
                    continue
                key = id(data[0])
                if key not in made:
                    made.add(key)
                    y = x @ data[0].to(x.dtype).T
                    if key not in products:
                        products[key] = y.new_empty((rows, y.shape[1]))
                    products[key][start:stop] = y
                lora[(module, adapter)] = products[key]
        x = y = None
        if timing is not None:
            timing()
    return LinearInput(source.shape[:-1], None, prepared, providers, lora)


def _block_group(source, modules, rows):
    """The 'block' form (ConvRot group, columns per scale) every module's format prepares `rows` rows of this source in, None if they differ."""
    providers = source.__dict__.get("_providers")
    if providers is None:  # probed as linear_rows_supported does, at these rows
        probe = _row_probe(source, rows)
        providers = source._providers = {module: _row_projection(module, probe) for module in modules}
        probe = None
    groups = {getattr(provider, "block_form", lambda module, rows: None)(module, rows) for module, provider in providers.items()}
    return next(iter(groups)) if len(groups) == 1 and None not in groups else None


def loop_row_projections(source, modules, rows, *, providers=None):
    """Factories for reading a moving range of each projection's output channels in a CUDA graph loop.
    A factory(counter, width) stages width rows of weights once per turn, starting at counter * width.
    Its result projects (prepared, start, stop) for each token range, with start and stop relative to those rows.
    A resulting callable declaring rows_into=True also accepts out=, a contiguous (tokens, stop - start)
    slice in the source dtype and device that it fills directly, with the same rounding as the ordinary call.
    Unhandled providers and adapters retain ordinary linear_rows, including the adapter contributions."""
    probe = _row_probe(source, rows) if providers is None else None
    factories = []
    for module in modules:
        provider = _row_projection(module, probe) if providers is None else providers[module]
        factory = getattr(provider, "loop_projection", None)
        if factory is None or _row_lora_adapters(module) != [] or (getattr(module, "_mm_lora_data", None) or {}).get("joined_GPU") is not None:
            return None
        stage = factory(module)
        if stage is None:
            return None
        factories.append(stage)
    return factories


def rows_loop_group(source, modules, rows):
    """While a block is captured: the 'block' form with which prepare_rows_at can make ranges of `rows` rows of this source inside a
    CUDA graph loop (cuda_graphs.loop: its fill_prepared_at, the formats' block form, the loop's body allocations), else None."""
    from . import cuda_graphs
    if (not torch.cuda.is_current_stream_capturing() or source.fill_prepared_at is None or _row_store_at is None
            or not cuda_graphs.loop_available(source.device) or not cuda_graphs.loop_allocations()):
        return None
    return _block_group(source, modules, rows)


def fused_rows_input(source, modules, start, stop):
    """The prepared input of rows [start, stop) of a RowSource made in its fused forms (fill_prepared, fused_kinds) for every module, None where a module's
    format has none (see _fused_input): a caller then takes the rows themselves (fill)."""
    return _fused_input(source, modules, start, stop)


def _fused_input(source, modules, start, stop):
    """The prepared input of rows [start, stop) of a RowSource whose fill_prepared makes every module's prepared form itself (its fused_kinds, the row
    projections' fused_form(module, rows) and block_prepared), one fill_prepared per distinct form, no 16-bit rows made; None where a module keeps x,
    has a LoRA or a format offers no such form."""
    if not source.fused_kinds or source.fill_prepared is None:
        return None
    probe = _row_probe(source, 128)
    providers = {module: _row_projection(module, probe) for module in modules}
    probe, forms = None, {}
    for module, provider in providers.items():
        key = provider.key(module)
        form = None if key is None or _row_lora_adapters(module) != [] or (getattr(module, "_mm_lora_data", None) or {}).get("joined_GPU") is not None else             getattr(provider, "fused_form", lambda module, rows: None)(module, stop - start)
        if form is None or form[0] not in source.fused_kinds:
            return None
        forms.setdefault(key, (form, module))
    distinct = list(dict.fromkeys(form for form, _ in forms.values()))
    many = source.__dict__.get("fill_prepared_many") if len(distinct) > 1 else None
    made, prepared = {} if many is None else dict(zip(distinct, many(start, stop, distinct, False))), {}
    for key, (form, module) in forms.items():
        if form not in made:
            made[form] = source.fill_prepared(start, stop, form, False)
        _, q, scales = made[form]
        prepared[key] = providers[module].block_prepared(module, q, scales, source.dtype)
    return LinearInput(torch.Size((stop - start,)) if start or stop != source.rows() else source.shape[:-1], None, prepared, providers, {})


def _rows_input(source, modules, made, rows_count, lora=None):
    rows, q, scales = made
    providers = source._providers
    forms = {provider.key(module): provider.block_prepared(module, q, scales, source.dtype) for module, provider in providers.items()}
    if rows is not None:
        return prepare_linear_input([rows], modules, forms=forms)
    return LinearInput(torch.Size((rows_count,)), None, forms, dict(providers), lora or {})


def _lora_slices(products, part):
    """products (row_lora_products) as LinearInput.lora entries of some of their rows: part(whole tensor), once per tensor several modules share."""
    done = {}
    take = lambda value: None if value is None else done[id(value)] if id(value) in done else done.setdefault(id(value), part(value))
    return {name: (take(value[0]), value[1]) if isinstance(value, tuple) else take(value) for name, value in products.items()}


def row_lora_products(source, modules, step):
    """The LoRA products x @ A of every row of a RowSource for these modules (keyed as LinearInput.lora: q, k and v of one A share one),
    made once by ranges of `step` rows, so that passes over the same rows for several groups of heads (prepare_rows / prepare_rows_at
    with products) read their rows instead of making x @ A again: rows x rank of each A in VRAM (a few hundred MB at rank 128). Where every
    module's format prepares the rows in one 'block' form, from the rows its fill_prepared makes (inside a CUDA graph loop while a block is
    captured), and the passes then make no 16-bit rows either; for any other weight format, from its fill (the passes still make their
    16-bit rows for their own preparation). None where a LoRA is not low-rank (diff) or there is none."""
    from . import cuda_graphs
    group = _block_group(source, modules, step) if source.fill_prepared is not None else None
    adapters = {module: _row_lora_adapters(module) for module in modules}
    if (not builtins.any(adapters.values()) or builtins.any(data[5].get("type", "lora") != "lora" or data[2] is not None
                                                            for entries in adapters.values() for _, data, _ in entries)):
        return None
    total = source.rows()
    products, whole = {}, {}

    def made(rows, put):
        alphas = {}  # this range's products made, by factor (a joined LoRA's alpha)
        for module in modules:
            joined = (getattr(module, "_mm_lora_data", None) or {}).get("joined_GPU", None)
            if joined is not None:
                scales = _joined_lora_scales(module, joined)
                key = (id(joined[0]), scales)
                if key not in alphas:
                    y, alphas[key] = _joined_lora_product(joined, rows, scales)
                    if y is not None:
                        put(whole[key] if key in whole else whole.setdefault(key, y.new_empty((total, y.shape[1]))), y)
                products[(module, "joined")] = (whole.get(key), alphas[key])
            for adapter, data, scaling in adapters[module]:
                if not data[5].get("joined") and data[0] is not None:
                    key = id(data[0])
                    if key not in alphas:
                        alphas[key] = None
                        y = rows @ data[0].to(rows.dtype).T
                        put(whole[key] if key in whole else whole.setdefault(key, y.new_empty((total, y.shape[1]))), y)
                    products[(module, adapter)] = whole[key]

    full = total // step
    looped = (group is not None and full >= 3 and torch.cuda.is_current_stream_capturing() and source.fill_prepared_at is not None
              and _row_store_at is not None and cuda_graphs.loop_available(source.device) and cuda_graphs.loop_allocations())
    firsts = [0, *range(full * step, total, step)] if looped else range(0, total, step)
    for first in firsts:
        last = builtins.min(total, first + step)
        rows = source.fill_prepared(first, last, group, True)[0] if group is not None else source.fill(first, last)
        made(rows, lambda target, value: target[first:last].copy_(value))
        rows = None
        if looped and first == 0:
            counter = torch.empty(1, dtype=torch.int64, device=source.device)
            with cuda_graphs.loop(full - 1, counter):
                made(source.fill_prepared_at(counter, step, step, group, True)[0], lambda target, value: _row_store_at(target, value, counter, step, step))
    return products


def _wants_rows(modules):
    return builtins.any((getattr(module, "_mm_lora_data", None) or {}).get("joined_GPU") is not None or _row_lora_adapters(module) for module in modules)


def prepare_rows_at(source, counter, first, rows, modules, group, products=None):
    """prepare_rows of the rows first + counter * rows of a RowSource, in a CUDA graph loop's turn (rows_loop_group gave group)."""
    if products is not None:
        return _rows_input(source, modules, source.fill_prepared_at(counter, first, rows, group, False), rows,
                           _lora_slices(products, lambda whole: _row_copy_at(whole, counter, first, rows, rows)))
    return _rows_input(source, modules, source.fill_prepared_at(counter, first, rows, group, _wants_rows(modules)), rows)


def store_rows_at(target, value, counter, first, step):
    """target's rows from first + counter * step = value's rows (a CUDA graph loop's turn, the counter on the device)."""
    _row_store_at(target, value, counter, first, step)


def prepare_rows(source, start, stop, modules, products=None):
    """prepare_linear_input of rows [start, stop) of a RowSource: by its fill_prepared, in one pass, where every module's format
    prepares these rows in the same 'block' form (block_form), else from its fill. The rows themselves are made only for the LoRAs, and
    not with products (row_lora_products of these modules), whose rows are read instead."""
    fused = _fused_input(source, modules, start, stop) if products is None else None
    if fused is not None:
        return fused
    if source.fill_prepared is not None:
        group = _block_group(source, modules, stop - start)
        if group is not None:
            if products is not None:
                return _rows_input(source, modules, source.fill_prepared(start, stop, group, False), stop - start,
                                   _lora_slices(products, lambda whole: whole[start:stop]))
            return _rows_input(source, modules, source.fill_prepared(start, stop, group, _wants_rows(modules)), stop - start)
    return prepare_linear_input([source.fill(start, stop)], modules, lora=None if products is None else _lora_slices(products, lambda whole: whole[start:stop]))


def prepare_linear_input(x_list, modules, in_place=False, forms=None, lora=None, lora_rows=None):
    """Prepares x, handed off in x_list, for modules computed by ranges of rows (check linear_rows_supported first): the activation of
    each weight format once, x @ A once per LoRA factor (q, k and v of a LoRA on a fused projection share one A). x itself is kept only for
    plain weights and diff adapters. x may be a RowSource: prepared by ranges of rows where its formats can, so that it is never whole.
    in_place, for a caller that will use the bytes it frees: when x is the only activation format's input and nothing else holds it
    (no other reference to it or to the tensor it views, and it covers its whole storage), a format that can prepares it into x's own
    memory (prepare_in_place): its 16-bit values are then lost, and the bytes it leaves free are the result's `spare` (a 1-D uint8
    tensor, else None). x's whole memory then stays held as long as the prepared input or anything in `spare` is: unused, `spare` costs
    the memory a separate preparation frees. forms: prepared forms already made by weight format key (prepare_rows). lora: the LoRA
    products of these rows already made (LinearInput.lora entries: row_lora_products' rows, prepare_rows), read instead of x @ A.
    lora_rows: an InternalLoraRows, the rows of x that one of the model's own LoRAs applies to."""
    x = x_list[0]
    x_list.clear()
    if isinstance(x, RowSource):
        linear_input = _fused_input(x, modules, 0, x.rows()) if lora_rows is None else None
        if linear_input is not None:
            return linear_input
        linear_input = _prepare_row_source(x, modules)
        if linear_input is not None:
            if lora_rows is not None:
                _ranged_products(linear_input.lora, lora_rows, modules, x.fill, builtins.max(1, ROW_SOURCE_BYTES // (x.shape[-1] * x.dtype.itemsize)))
            return linear_input
        x = x.materialize()
    # the counts of x and of what it views: this frame's names, the calls' arguments, x's own reference to its base; its storage's
    # users: x, its base, the storage object asked for (any other view of the memory, a slice kept for later, adds one)
    base = x._base
    owned = (sys.getrefcount(x) == 2 and (base is None or sys.getrefcount(base) == 3) and x.untyped_storage().nbytes() == x.numel() * x.element_size()
             and hasattr(torch._C, "_storage_Use_Count") and torch._C._storage_Use_Count(x.untyped_storage()._cdata) == 2 + (base is not None))
    base = None
    shape, x = x.shape[:-1], x.reshape(-1, x.shape[-1])
    made, lora = lora, {} if lora is None else dict(lora)
    prepared, providers, keep_x, products, first = {}, {}, False, {}, {}
    for module in modules:
        provider = providers[module] = _row_projection(module, x)
        key = provider.key(module)
        if key is None:
            keep_x = True
        elif key not in first:
            first[key] = module
        joined = (getattr(module, "_mm_lora_data", None) or {}).get("joined_GPU", None)
        if joined is not None and made is None:
            scales = _joined_lora_scales(module, joined)
            key = (id(joined[0]), scales)
            product = products.get(key)
            if product is None:
                product = products[key] = _joined_lora_product(joined, x, scales)
            lora[(module, "joined")] = product
        for adapter, data, scaling in _row_lora_adapters(module):
            if data[5].get("joined"):
                continue
            if data[5].get("type", "lora") == "diff":
                keep_x = True
            elif data[0] is not None and made is None:
                product = products.get(id(data[0]))
                if product is None:
                    product = products[id(data[0])] = x @ data[0].to(x.dtype).T
                lora[(module, adapter)] = product
    if lora_rows is not None and made is None:
        _ranged_products(lora, lora_rows, modules, lambda start, stop: x[start:stop])
    in_place, spare = in_place and PREPARE_IN_PLACE and owned and not keep_x and len(first) == 1 and hasattr(providers[next(iter(first.values()))], "prepare_in_place"), None
    for key, module in first.items():  # after the LoRA products, which read x
        if forms is not None and key in forms:
            prepared[key] = forms[key]
            continue
        found = providers[module].prepare_in_place(module, x) if in_place else None
        prepared[key], spare = found if found is not None else (providers[module].prepare(module, x), None)
    linear_input = LinearInput(shape, x if keep_x else None, prepared, providers, lora)
    linear_input.spare = spare
    return linear_input


def _prepare_joined_loras(loras_model_data, apart=()):
    """Several low-rank LoRAs on one linear run as one product over their joined factors, instead of two products and a read-modify-write pass
    over the whole output per adapter: faster, and one rounding of the output instead of one per adapter (see _joined_lora_product).
    Their output factors are stored rank x outputs so that the GPU copies are filled range by range, without a second copy in VRAM (_move_loras).
    Returns those factors, id -> tensor: to transpose while they are pinned, or _transpose_in_ram. apart: names of adapters never joined
    (those the model applies itself to rows of its choice: own_lora)."""
    factors = {}
    for lora_module in loras_model_data.values():
        adapters = [data for name, data in lora_module.items() if not name.endswith("_GPU") and name not in apart]
        if len(adapters) > 1 and builtins.all(data[3] is None and data[5].get("type", "lora") == "lora" and data[0] is not None and torch.is_tensor(data[1]) for data in adapters):
            for data in adapters:
                if not data[5].get("joined"):  # LoRAs kept from a previous load may be joined already
                    factors[id(data[1])] = data[1]
                    data[5]["joined"] = True
    return factors


def _transpose_in_ram(factors):
    def transposed(factor):
        out = torch.empty((factor.shape[1], factor.shape[0]), dtype=factor.dtype)
        _transpose_to(out.data_ptr(), factor.data)
        return out

    if factors:
        with ThreadPoolExecutor(max_workers=_staging_copy_threads()) as executor:
            for factor, out in zip(factors.values(), executor.map(transposed, factors.values())):
                if factor.is_pinned():  # a LoRA kept from a previous load, now joined: transposed in its locked RAM
                    from .transfer import ram_copy_
                    ram_copy_(factor.data.view(-1), out.view(-1))
                    factor.data = factor.data.view(out.shape)
                else:
                    factor.data = out
    factors.clear()


def _joined_lora_scales(module, joined):
    model, manager = module._mm_lora_model, module._mm_manager
    names = joined[5]["ranges"]
    scales = builtins.tuple(manager._get_lora_scaling(model._loras_scaling, model, adapter) * module._mm_lora_data[adapter + "_GPU"][4] if adapter in model._loras_active_adapters else 0 for adapter in names)
    alpha = builtins.max(scales, key=builtins.abs)
    if not alpha:
        return None
    plan = lora_schedule.recording.plan
    if plan is not None:
        active = builtins.tuple((n, module._mm_lora_data[n + "_GPU"][4]) for n, s in zip(names, scales) if s)
        value, ratios = plan.active[active]
        value._mm_host_scale = alpha
        # With one active adapter its ratio is always one. Several can exchange the largest magnitude.
        return value, builtins.tuple(ratios.get(n) if s else 0. for n, s in zip(names, scales))
    return alpha, builtins.tuple(None if s == alpha else s / alpha for s in scales)


def _joined_lora_product(joined, x, scales):
    """(y, alpha) for the output pass y @ joined output factors, alpha times: y = x @ joined input factors. The largest multiplier stays alpha,
    applied with the output's single rounding; only the ranges of adapters with another multiplier are scaled in y, which adds a rounding to them."""
    if scales is None:
        return None, 0
    alpha, ratios = scales
    y = x @ joined[0].to(x.dtype).T
    for (start, stop), ratio in zip(joined[5]["ranges"].values(), ratios):
        if ratio is not None:
            y[:, start:stop].mul_(ratio)
    return y, alpha


class _AliasedLoraSlots:
    """The LoRA slots (data, index) of one tensor, as one holder of a graph's extra inputs: one static copy, and the graph sees one tensor."""
    __slots__ = ("slots",)

    def __init__(self, slots):
        self.slots = slots

    def __getitem__(self, _):
        data, index = self.slots[0]
        return data[index]

    def __setitem__(self, _, value):
        for data, index in self.slots:
            data[index] = value


def linear_input_rows(linear_input, start, stop):
    """The prepared input of rows [start, stop) of x (flattened to (rows, in_features)), for linear_rows: each weight format's prepared
    form sliced by its row projection (slice_input(prepared, start, stop)), the kept x and the LoRA products sliced the same way. None
    when a format of the input cannot slice its prepared form."""
    prepared = {}
    for module, provider in linear_input.providers.items():
        key = provider.key(module)
        if key is None or key in prepared:
            continue
        slicer = getattr(provider, "slice_input", None)
        if slicer is None:
            return None
        prepared[key] = slicer(linear_input.prepared[key], start, stop)
    part = lambda value: None if value is None else value[start:stop]
    lora = {name: (part(value[0]), value[1]) if isinstance(value, tuple) else value.part(start, stop) if isinstance(value, _RangedProduct) else part(value)
            for name, value in linear_input.lora.items()}
    return LinearInput((stop - start,), part(linear_input.x), prepared, linear_input.providers, lora)


def linear_rows(module, linear_input, start, stop, out=None):
    """Output rows [start, stop) of module(x) for a prepared input, LoRAs included, shape (*x.shape[:-1], stop - start). out: a (rows, stop - start)
    tensor with contiguous rows the output is written to (by the format where its row projection takes it, rows(..., out=), else copied), returned."""
    provider = linear_input.providers[module]
    key = provider.key(module)
    prepared = linear_input.x if key is None else linear_input.prepared[key]
    if out is None:
        out = provider.rows(module, prepared, start, stop)
    else:
        made = provider.rows(module, prepared, start, stop, out=out) if getattr(provider, "rows_into", False) else provider.rows(module, prepared, start, stop)
        if made.data_ptr() != out.data_ptr():
            out.copy_(made)
        made = None
    y, alpha = linear_input.lora.get((module, "joined"), (None, 0))
    if y is not None:
        _add_lora_output(out, y, module._mm_lora_data["joined_GPU"][1][:, start:stop].to(out.dtype), alpha, True)
    for adapter, data, scaling in _row_lora_adapters(module):
        lora_A, lora_B, diff_b = data[:3]
        if data[5].get("joined"):
            pass
        elif data[5].get("type", "lora") == "diff":
            out.addmm_(linear_input.x, lora_B[start:stop].to(out.dtype).T, beta=1, alpha=scaling)
        elif lora_A is not None:
            _add_lora_output(out, linear_input.lora[(module, adapter)], lora_B[start:stop].to(out.dtype), scaling)
        if diff_b is not None:
            out.add_(diff_b[start:stop].to(out.dtype), alpha=scaling)
    ranged = linear_input.lora.get((module, _ROWS))
    if ranged is not None:  # the model's own LoRA: its rows of the output
        add_ranged_lora_output(out, ranged, module, start, stop)
    return out.view(*linear_input.shape, stop - start)


def linear_columns_supported(module):
    """True when module's active LoRAs can be applied to an input that comes by ranges of columns (LoraColumns): low-rank adapters only."""
    adapters = _row_lora_adapters(module)
    return adapters is not None and builtins.all(data[5].get("type", "lora") == "lora" for _, data, _ in adapters)


class LoraColumns:
    """The LoRAs of a linear module whose input comes by ranges of columns (an attention output by groups of heads) and is never whole
    in 16 bits (check linear_columns_supported first): append() adds each range's x @ A, over the columns of A it covers, to an FP32
    sum per adapter (the joined factors of several adapters as one), and add_to() adds the LoRA outputs to the module's base output as
    its forward does. The sums are rank wide: a few MB."""
    def __init__(self, module, lora_rows=None):
        joined = module._mm_lora_data.get("joined_GPU", None)
        scales = None if joined is None else _joined_lora_scales(module, joined)
        self.joined = None if scales is None else (joined, scales)
        self.adapters = _row_lora_adapters(module)
        self.factors = {} if self.joined is None else {"joined": joined[0]}
        self.factors.update((adapter, data[0]) for adapter, data, _ in self.adapters if not data[5].get("joined") and data[0] is not None)
        self.products, self.start = {}, 0
        # lora_rows (an InternalLoraRows): the model's own LoRA, summed and added for its rows only
        data = None if lora_rows is None or lora_rows.stop <= lora_rows.start else lora_rows.data(module)
        self.ranged = None if data is None else (lora_rows, data)

    def append(self, x):
        """x (rows, columns): the next columns of the module's input."""
        stop = self.start + x.shape[1]
        for name, factor in self.factors.items():
            part = x @ factor[:, self.start:stop].to(x.dtype).T
            if name in self.products:
                self.products[name].add_(part)
            else:
                self.products[name] = part.float()
        if self.ranged is not None:
            rows, data = self.ranged
            part = x[rows.start:rows.stop] @ data[0][:, self.start:stop].to(x.dtype).T
            if _ROWS in self.products:
                self.products[_ROWS].add_(part)
            else:
                self.products[_ROWS] = part.float()
        self.start = stop

    def add_to(self, out, start=0, stop=None):
        """out, rows [start, stop) of the module's base output (rows, out_features), += the LoRA outputs and bias differences."""
        if self.joined is not None:
            joined, (alpha, ratios) = self.joined
            y = self.products["joined"][start:stop]
            if builtins.any(r is not None for r in ratios):  # as _joined_lora_product, scaled before the rounding
                y = y.clone()
                for (first, last), ratio in zip(joined[5]["ranges"].values(), ratios):
                    if ratio is not None:
                        y[:, first:last].mul_(ratio)
            _add_lora_output(out, y.to(out.dtype), joined[1].to(out.dtype), alpha, True)
        for adapter, data, scaling in self.adapters:
            if adapter in self.products:
                _add_lora_output(out, self.products[adapter][start:stop].to(out.dtype), data[1].to(out.dtype), scaling)
            if data[2] is not None:
                out.add_(data[2].to(out.dtype), alpha=scaling)
        if self.ranged is not None:
            rows, data = self.ranged
            first, last = builtins.max(rows.start, start), builtins.min(rows.stop, start + out.shape[0])
            if last > first:
                _add_lora_output(out[first - start:last - start], self.products[_ROWS][first - rows.start:last - rows.start].to(out.dtype), data[1].to(out.dtype), rows.multiplier * data[4])
        return out


last_offload_obj = None
_NO_HOOK_ATTR = object()


class offload:
    supports_cotenant_wildcards = True
    promised = 0 # read by pinned.promised from any thread, as soon as the object is among _managers
    def __init__(self):
        _managers.add(self)
        self.pages_dropped = set() # its models whose checkpoint pages left the working set for another offload object's models, since they last ran
        self.active_models = []
        self.active_models_ids = []
        self.models = {}
        self.cotenants_map = { 
                            "text_encoder": ["vae", "text_encoder_2"],
                            "text_encoder_2": ["vae", "text_encoder"],                             
                        }
        self.verboseLevel = 0
        self.blocks_of_modules = {}
        self.lora_parents = {}  # weighted child -> projection whose LoRA travels with it
        self.blocks_of_modules_sizes = {}
        self.anyCompiledModule = False
        self.device_mem_capacity = torch.cuda.get_device_properties(0).total_memory
        self.last_reserved_mem_check =0
        self.loaded_blocks = {}
        self.prev_blocks_names = {}
        self.next_blocks_names = {}
        self.preloaded_blocks_per_model = {}
        self.restoring = {}  # planned resident entries awaiting first use -> (contiguous run in execution order, position)
        self.restore_events = {}  # their submitted copies, outside the chain of streamed blocks and its reusable slots
        self.restore_loading = None  # an allocation of the copy itself can trigger a preload cut
        self.fresh_slots = set()  # progressive reloads that have not used a streamed slot yet
        self.default_stream = torch.cuda.default_stream(torch.device("cuda")) # torch.cuda.current_stream()
        self.transfer_stream = torch.cuda.Stream()
        self.async_transfers = False
        self.parameters_ref  = {}
        self.max_reservable_memory = 0
        self.stager = _PinnedStager()
        self.staged_entries = {}
        self.state_records = {} # block entry -> [(state ring, block index)]: pageable state records staged in the ring with the block (mmgp.state_ring)
        self.state_rings = weakref.WeakSet() # the state rings that may keep state in VRAM (made with resident=True)
        self.state_rooms = {} # model id -> VRAM its budget leaves beyond the blocks it preloads (tune_preloading): room for state kept in VRAM
        self.prefetch_executor = None
        self.prefetch_futures = {}
        self.model_prefetch = None # (its thread, done event) while prefetch_models loads models ahead of their next call
        self.overlap_base = None  # (model id, thread, deferred copies) while preparing a whole co-tenant
        self.main_waiting = False
        self.prefetch_window = 0
        self.prefetch_windows = {}
        self.planned_windows = {} # model id -> prefetch window planned with its budget
        self.inflight = {}
        self.ring = None
        self.ring_check = None # (state, whether the staging ring has nothing left to stage), see _ring_unused
        self.ring_bounds = {} # model id -> bytes of the largest block of its towers in the staging ring
        self.ring_on_demand = None # (reservable RAM, verbose level) while a ring may still be made for blocks streamed later (smartPinning)
        self.ring_refused = None # the pinned pool's epoch at which that ring was refused: tried again after the next quiet point
        self.ring_block = self.ring_floor = 0 # bytes per block of the ring last made; of the ring given back while idle (trim_idle): the next one is not made smaller
        self.block_items = {}
        self.block_slots = {} # model id -> [VRAM slot (None until used), entry name using it or None, slot size] for its swapped blocks
        self.pass_marks, self.copy_bound = {}, {} # model id -> (time, ring, seconds its copier waited) at the start of its pass, whether the copies held the last one back
        self.run_orders = {} # model id -> {entry of its towers: its rank in the order they run}
        self.slot_ranks = {} # model id -> (the blocks kept in VRAM, the slots, the slot of each streamed block) for a model with CUDA graphs (_slot_of)
        # model id -> the pool of the weights that its CUDA graphs kept between generations read (cuda_graphs.GRAPH_CACHE): its slots and the
        # buffers of its blocks kept in VRAM (kept_buffers)
        self.slot_pools = {}
        self.slots_suspended = set() # models whose pool gave its VRAM back with their kept graphs: mapped again at its next use
        self.suspendable = False # suspend() was used: the models keep their CUDA graphs when they unload, their slots in the pool kept with them
        # The blocks kept in VRAM (and the bases) of a model with that pool get the same tensors at the same addresses at each load of their
        # model, so that the graphs kept for them replay: entry name -> [VRAM buffer, layout items, parameters as views of the buffer] for a
        # block moved as one buffer, entry name -> (its parameters, {index: tensor}) for the tensors moved one by one
        self.kept_buffers, self.kept_tensors = {}, {}
        self.kept_loaded = set() # entries loaded into their kept tensors since their pool was last resumed: the others leave at its suspension
        self.slot_views = {} # (entry name, slot number) -> the parameters of the block as views of the slot
        self.towers_per_model = {} # model id -> names of its towers, the recurrent blocks for which the VRAM slots are sized
        self.shuttle_sizes = {} # model id -> size of the largest block of its towers
        self.learned_links = set() # blocks whose next block is the one that came next when they last ran: the ends of the towers
        self.link_history = {} # learned link -> the blocks that came after it last (_learned_successor)
        self.block_maps = {} # model id -> ({entry: weak reference to its module}, {id(module): entry}): the hints of runtime.next_block
        self.auto_preload = None # with autoPreload, the plans of the models whose preload follows the VRAM left by their workloads
        self.auto_preload_requested = self.preload_plans = False
        self.cuda_graphs = {} # model id -> the CUDA graphs of the blocks of its towers (cudaGraphs)
        self.expert_residency = {}
        self._hook_handles = []
        self._hook_attrs = []
        self.cpu_compute = {} # model id -> the weights its blocks compute on the CPU when they are not in VRAM (cpuCompute)
        self.cpu_compute_forced = False # cpuComputeForce: the CPU computes the short calls whatever the measured times
        self.cpu_blocks = {} # model id -> its block computing on the CPU now
        self.cpu_block_calls = {} # model id -> its blocks computed on the CPU so far (one in CPU_COMPUTE_TIMED is timed)
        self.cpu_short = {} # model id -> whether its blocks run a short call that the CPU computes (cpuCompute): only its streamed blocks are transferred ahead
        self.cpu_seconds = {} # (model id, rows) -> seconds per byte of its blocks computed on the CPU, measured
        self.cpu_samples = {} # (model id, rows) -> seconds per byte of the blocks measured so far; model id -> the blocks of warm-up left
        self.cpu_plans = {} # (model id, rows) -> (key, whether the CPU computes, the pinned blocks streamed meanwhile, first block out of VRAM) of short calls
        self.cpu_climbs = {} # (model id, rows) -> _PassClimb of the count of blocks out of VRAM streamed during its short calls
        self.cpu_measuring = {} # model id -> whether its current short call measures the CPU (one block out of VRAM in CPU_COMPUTE_TIMED)
        self.transfers = 0 # blocks moved as one buffer (_move_block): one in PCIE_TIMED_TRANSFERS is timed for _pcie_rate
        self.cpu_pass_start = {} # model id -> (rows, start time, streamed offset) of its short call running, from its first block out of VRAM
        self.cpu_streamed = {} # model id -> the pinned blocks streamed during its short call running
        self.cpu_compute_entries = {} # model id -> (block entry, its weights computed on the CPU) of its towers, in order
        self.in_place = False # integrated GPU: blocks that would be streamed are read in place from reserved RAM (_map_in_place)
        self.in_place_views = {} # block entry -> CUDA views of its tensors in mapped reserved RAM, installed when its model loads
        self.deferred = {} # shared-memory GPU: model id -> names of its blocks a fill keeps in VRAM that get there at their first run (_fill_vram)
        self.read_ahead_asked = {} # model id -> entries of its blocks whose checkpoint pages read_ahead's thread was asked to read, until they load (_read_ahead_after)
        self.in_place_watched = set() # entries read in place whose 16-bit matrices go to VRAM if a call has few rows (_check_in_place_rows)
        self.in_place_spare = {} # block entry in VRAM whose reserved RAM stays (made at load, or shared) -> its views, for a demotion that copies nothing
        self.in_place_records = {} # block entry -> its pinned buffers (_PinnedBuffer), pinned at load or made when it moved to reserved RAM
        self.in_place_moved = set() # ids of the buffers freed because their block moved to VRAM: not pinned again from the file at load
        self.pins_ahead = {} # block entry -> its pinned buffers not filled yet (_pin_ahead): pinned when the block first runs, read by the drive straight into them
        self.pin_jobs = {} # block entry -> the future of its buffers being filled
        self.pin_filling = set() # ids of the buffers being filled: out of pins_ahead, not locked yet
        self.pin_totals = {} # model id -> [bytes pinned, bytes refused, blocks refused, seconds] of its blocks pinned at their first run, until none is left (_pin_done)
        self.pin_refused = {} # model id -> the bytes refused when its blocks were last pinned (_pin_done: the same refusal is reported once)
        self.promised = 0 # bytes of the buffers of pins_ahead and of those being filled: reserved RAM promised to them, not locked yet (pinned.promised)
        self.pin_lock = threading.RLock()
        self.pin_executor = self.pin_helpers = None
        self.pin_futures = {} # block entry -> the future of _pin_ahead on pin_executor's thread (_queue_pins)
        self.vram_only = {} # block entry in VRAM -> its parameters whose private RAM was freed (_free_private_ram), copied back when it leaves
        self.in_place_called = None # the model of this object called last: a switch to another loaded one fills VRAM for it (_fill_vram)
        self.in_place_thread = None # the thread that runs its models: the only one that moves their blocks out of VRAM while they run
        self.in_place_client = None # its memory_pressure client while it runs (_InPlaceDemotion)
        self.residency_class = 0 # memory_pressure: the objects of a lower class give their VRAM first (offload.all(residencyClass))
        self.pool_models = () # models whose streamed blocks enter the pinned pool (pinPool)
        self.pool_limits = {} # model id -> its blocks out of VRAM that cpuCompute's short calls stream: the most the pool takes for it
        self.pool_ranked = {} # model id -> (count of its blocks kept in VRAM, its blocks out of VRAM in the order the pool takes them)
        self.pool_others = {} # model id -> (count of its blocks kept in VRAM, its blocks out of VRAM outside its towers)
        self.pool_wanted = {} # model id -> (key, the blocks the pool may take for it)
        self.pool_plans = {} # entry name -> how its block enters the pool (_PoolPlan), made at profile time for the blocks of pool models
        self.pool_direct = {} # entry name -> (its plan, the reads mode, whether its entry is read from its file by the pool itself): _pool_reads_drive
        self.cached_blocks = {} # model id -> {entry: [its copies from the mapping since the model's load, (start, end) of mapped pages that tell whether it is still in RAM]}: the base and blocks with no reserved RAM that the file cache keeps for their next read (_plan_cached, direct reads in auto mode); the drive reads the others at each use
        self.cache_reports = {} # model id -> (parts kept in the file cache, parts read by the drive) last printed
        self.plan_reports = {} # verbose summaries, scalars only (no model, tensor or stream references)
        self.mapped_pages = {} # entry name -> (layout, the pages of its tensors mapped from a checkpoint file), of the models that run once or twice per generation
        self.mapped_bytes = {} # model id -> bytes of these pages, of all its blocks
        self.used = {} # model id -> stamp of its last use (memory_pressure.stamp): the least recently used models give their VRAM first
        self.parked = False # park(): its models stay loaded while others use the GPU, their VRAM reclaimed from any thread as it is needed
        self.parked_stamps = {} # model id -> its use stamp (self.used) when park() synchronized the GPU: unchanged, nothing of it is in flight
        self.park_release = None # with park(): "models", "blocks" or the owner's release callable (see park)
        self.park_state_bytes = 0 # with a release callable: the VRAM the owner holds beside the models, freed by its release
        self.park_lock = threading.RLock() # reclaims of the parked models (any thread) against unpark and unload_all
        self.parked_size = None # parked_bytes() while it is unchanged

        global last_offload_obj
        last_offload_obj = self

        self._type_wrappers = {}
        
    def add_module_to_blocks(self, model_id, blocks_name, submodule, prev_block_name, submodule_name):

        if blocks_name!=None and ".lora_" in blocks_name:
            blocks_name = None
        entry_name = model_id if blocks_name is None else model_id + "/" + blocks_name
        if entry_name in self.blocks_of_modules:
            blocks_params = self.blocks_of_modules[entry_name]
            blocks_params_size = self.blocks_of_modules_sizes[entry_name]
        else:
            blocks_params = []
            self.blocks_of_modules[entry_name] = blocks_params
            blocks_params_size = 0
            if blocks_name !=None:
                prev_entry_name = None if prev_block_name == None else  model_id + "/" + prev_block_name
                self.prev_blocks_names[entry_name] =  prev_entry_name
                if not prev_block_name == None:
                    self.next_blocks_names[prev_entry_name] = entry_name        
        bef = blocks_params_size

        for k,p in submodule.named_parameters(recurse=False):
            if _is_mapped(p): # never moved: the GPU reads it in mapped RAM
                continue
            param_size = 0
            ref = _get_tensor_ref(p)
            tied_param =  self.parameters_ref.get(ref, None)
            blocks_params.append((submodule, k, p, False, tied_param))
            sub_tensors = _get_quantized_subtensors(p)
            if sub_tensors:
                param_size += _subtensors_nbytes(sub_tensors)
                del sub_tensors
            else:
                param_size += torch.numel(p.data) * p.data.element_size()


            if tied_param is None:
                blocks_params_size +=  param_size
                self.parameters_ref[ref] = (submodule, k)

        for k, p in submodule.named_buffers(recurse=False):
            ref = _get_tensor_ref(p)
            tied_param =  self.parameters_ref.get(ref, None)
            blocks_params.append( (submodule, k, p, True, tied_param) )
            if tied_param is None:
                blocks_params_size += p.data.nbytes
                self.parameters_ref[ref] = (submodule, k)

        aft = blocks_params_size

        # if blocks_name is None:
        #     print(f"Default: {model_id}/{submodule_name} : {(aft-bef)/ONE_MB:0.2f} MB")
        #     pass


        self.blocks_of_modules_sizes[entry_name] = blocks_params_size


        return blocks_params_size


    def needs_staging(self, entry_name):
        if self._promised(entry_name):
            with self.pin_lock:
                return self._needs_staging(entry_name)
        return self._needs_staging(entry_name)

    def _needs_staging(self, entry_name):
        if _pool.involved(self, entry_name): # in the pinned pool or entering it (its tensors locked in place may already report pinned)
            return _pool.entry(self, entry_name) is None or self._block_items(entry_name)[2] is None
        needs = self.staged_entries.get(entry_name, None)
        if needs is None:
            needs = self.staged_entries[entry_name] = builtins.any(tied_param is None and _pageable_nbytes(p) >= STAGING_MIN_SIZE for _, _, p, _, tied_param in self.blocks_of_modules[entry_name])
        return needs

    def _pinning_changed(self, model_id):
        # some of the model's buffers pinned for good were reclaimed or came back: its blocks' cached layouts and staging needs are made
        # again, and a staging ring for the blocks no longer pinned when they first stream
        prefix = model_id + "/"
        self.block_items = {key: found for key, found in self.block_items.items() if not key[0].startswith(prefix)}
        self.staged_entries = {entry: needs for entry, needs in self.staged_entries.items() if not entry.startswith(prefix)}
        if self.ring is None and self.ring_on_demand is None:
            self.ring_on_demand = (self.max_reservable_memory, self.verboseLevel)

    def _entry_pinning_changed(self, entry):
        # shared-memory GPU: one block's tensors moved between reserved RAM and their sources: only its cached layout and staging need are made
        # again; the other blocks keep theirs, and with them their held VRAM buffers (their graphs replay)
        self.block_items = {key: found for key, found in self.block_items.items() if key[0] != entry}
        self.staged_entries.pop(entry, None)
        if self.ring is None and self.ring_on_demand is None:
            self.ring_on_demand = (self.max_reservable_memory, self.verboseLevel)

    def _reclaimed_bytes(self, model_id):
        return builtins.sum(record.nbytes for record in getattr(self.models[model_id], "_mm_pinned_buffers", ()) if record.state != "locked" and id(record) not in self.in_place_moved)

    def _pins_ahead(self):
        # the models pinned for good get the buffers copied from a checkpoint filled when their block first runs, one block ahead of the
        # computation, instead of when the offload object is made (_pin_to_memory(defer)): nothing is copied before the first run, reserved
        # RAM is locked for what runs only, and the copies overlap the first pass. Whatever the way the checkpoint is read (its drive
        # straight into them where direct reads are on, else its file cache or its mapping); with asynchronous transfers; a GPU sharing
        # the system's memory places its blocks otherwise
        return self.async_transfers and not self.in_place and not PIN_AT_LOAD

    def _index_pins_ahead(self, model_id):
        # the model's deferred buffers, by the block whose parameters they hold (a buffer of no block is pinned again at load, as a reclaimed one)
        entries = {id(p): entry for entry, params in self.blocks_of_modules.items() if entry == model_id or entry.startswith(model_id + "/") for _, _, p, _, _ in params}
        with self.pin_lock: # (those being filled since an earlier run of the model, e.g. one stopped in its first pass, are not indexed again: they would be filled twice)
            known = {id(record) for records in self.pins_ahead.values() for record in records} | self.pin_filling
        for record in getattr(self.models[model_id], "_mm_pinned_buffers", ()):
            if record.state == "deferred" and id(record) not in known:
                entry = entries.get(id(record.items[0][0])) if record.items else None
                if entry is None:
                    record.state = "freed"
                else:
                    with self.pin_lock:
                        self.pins_ahead.setdefault(entry, []).append(record)
                        self.promised += record.nbytes

    def _promised(self, entry_name):
        # whether the buffers of a block are still to pin at its first run: it has reserved RAM to come, and needs no staging ring
        return entry_name in self.pins_ahead or entry_name in self.pin_jobs

    def pins_pending(self):
        """The share (0 to 1) of the reserved RAM planned for its models that is still to pin, which their blocks do as they first run:
        while it is large, the next pass of a model also pins it (an application says so beside its first step). Only what the
        reserved RAM left can hold: blocks that it refuses at every run are not pinning to come."""
        pending = builtins.max(0, builtins.min(self.promised, pinned.room(self.max_reservable_memory) + self.promised)) if self.max_reservable_memory > 0 else self.promised
        locked = builtins.sum(record.nbytes for model in self.models.values() for record in getattr(model, "_mm_pinned_buffers", ()) if record.state == "locked")
        return pending / (pending + locked) if pending else 0.0

    def _pin_room(self, rank, nbytes, own=0, new_ram=True):
        """Whether nbytes of buffers pinned for good, of this rank, may be locked now. The reserved RAM and the available RAM must still
        hold, after them, the buffers to pin at their block's first run that the plan ranks before them (_pin_models: the blocks
        streamed at each step, spread evenly, before those kept in VRAM and the bases, in the order of the pipe), whichever runs
        first: when RAM is shorter than at the plan, the last ranked are refused, not the last to run. own: their bytes among the
        promises (the buffers of a block of pins_ahead); new_ram: they take RAM (copies of checkpoint weights, not weights made at
        load locked where they are)."""
        with self.pin_lock:
            after = builtins.sum(other.nbytes for records in self.pins_ahead.values() for other in records if other.rank > rank)
            ours = self.promised
        if not pinned.fits(nbytes, self.max_reservable_memory, pinned.promised() - after - own):
            return False
        return not new_ram or psutil.virtual_memory().available - nbytes - (ours - after - own) >= POOL_RAM_FLOOR

    def _unpromise(self, model_id, need):
        # an idle model's blocks still to pin at their first run give back up to need bytes of promised reserved RAM, the last ranked first
        # (_PinnedPool._reclaim_pinned): nothing to free, and they are promised again when their model loads (_refill_pinned)
        prefix, given = model_id + "/", 0
        with self.pin_lock:
            entries = sorted((entry for entry in self.pins_ahead if entry == model_id or entry.startswith(prefix)), key=lambda entry: self.pins_ahead[entry][0].rank, reverse=True)
            for entry in entries:
                if given >= need:
                    break
                for record in self.pins_ahead.pop(entry):
                    record.state, given = "freed", given + record.nbytes
            self.promised -= given
        return given

    def _pin_done(self, entry, records, seconds):
        # a block was pinned or refused at its first run: one line once nothing of its model is left to pin, since nothing else tells
        # where its first pass spent that time
        model_id = entry.split("/", 1)[0]
        prefix = model_id + "/"
        with self.pin_lock:
            totals = self.pin_totals.setdefault(model_id, [0, 0, 0, 0.0]) # bytes pinned, bytes refused, blocks refused, seconds
            refused = builtins.sum(record.nbytes for record in records if record.state != "locked")
            totals[0], totals[1], totals[2], totals[3] = totals[0] + builtins.sum(record.nbytes for record in records) - refused, totals[1] + refused, totals[2] + (refused > 0), totals[3] + seconds
            if builtins.any(other != entry and (other == model_id or other.startswith(prefix)) for other in [*self.pins_ahead, *self.pin_jobs]):
                return
            del self.pin_totals[model_id]
            repeated = not totals[0] and self.pin_refused.get(model_id) == totals[1] # the same blocks refused again at this run: said once
            self.pin_refused[model_id] = totals[1]
        if self.verboseLevel >= 1 and not repeated:
            short = f"{totals[2]} of its blocks ({totals[1] / ONE_MB:0.0f} MB) stay unpinned, the last ranked: reserved RAM is short"
            tqdm.write(f"'{model_id}' pinned to reserved RAM as it first ran: {totals[0] / ONE_MB:0.0f} MB in {totals[3]:0.1f} s" + ("; " + short if totals[1] else "") if totals[0] else
                       f"'{model_id}' is not pinned to reserved RAM ({totals[1] / ONE_MB:0.0f} MB): it is short, and what is ranked before it comes first")

    def _pin_ahead(self, entry):
        """Pins a block whose buffers are deferred (pins_ahead): filled on the calling thread (the prefetch thread, one block ahead of the
        computation, or pin_executor's for a block the staging ring waits for), the drive reading the parts not in RAM straight into them;
        waited for when another thread fills them. True when its buffers are all pinned; a block refused (reserved or available RAM short
        for it and for those ranked before it: _pin_room) leaves its tensors on their views, streamed from there (promised again at its
        model's next load)."""
        with self.pin_lock:
            job = self.pin_jobs.get(entry)
            records = None if job is not None else self.pins_ahead.get(entry)
            if records is not None:
                job = self.pin_jobs[entry] = Future()
                del self.pins_ahead[entry] # _promised must stay true until publication
                self.pin_filling.update(id(record) for record in records)
        if records is None:
            return True if job is None else job.result()
        left, started = builtins.sum(record.nbytes for record in records), time.perf_counter() # left: still promised, given up as each buffer is locked or refused
        pending, published = [], False

        def discard_unpublished():
            for record in records:
                if record.state == "locked":
                    pinned.retire(record.tensor)
                    record.tensor = record.owner = None
                record.state = "freed"

        try:
            if self.pin_helpers is None:
                self.pin_helpers = ThreadPoolExecutor(max_workers=_staging_copy_threads(), thread_name_prefix="mmgp_pin_copy") # (_FillCopier)
            pinned_all = self._pin_room(records[0].rank, left, left) # a block is pinned whole or not at all: in part pinned, it would cross the ring whole
            with torch.inference_mode(False):
                for record in records:
                    try:
                        filled = pinned_all and record.refill(self.pin_helpers, pending=pending)
                    except (MemoryError, RuntimeError):
                        filled = False
                    if not filled:
                        record.state, pinned_all = "freed", False
                    with self.pin_lock:
                        self.promised, left = self.promised - record.nbytes, left - record.nbytes
                # The ring may already have the original layout, indexed by the addresses of live
                # buffers and quantized leaves. Publish all the new addresses together or none:
                # on refusal the ring will still use that layout. Never hold the lock over I/O.
                if pinned_all:
                    with self.pin_lock:
                        try:
                            for item, tensors in pending:
                                _PinnedBuffer._repoint(item, tensors)
                        except BaseException:
                            for item, _ in pending:
                                _PinnedBuffer._repoint(item, item[3])
                            raise
                        published = True
                        for key in tuple(self.block_items):
                            if key[0] == entry:
                                self.block_items.pop(key, None)
                        self.staged_entries.pop(entry, None)
                else:
                    discard_unpublished()
            self._pin_done(entry, records, time.perf_counter() - started)
            if not pinned_all and diagnostics.enabled:
                diagnostics.note(entry.split("/", 1)[0], "pin refused", f"{entry} keeps no reserved RAM: {builtins.sum(record.nbytes for record in records) / ONE_MB:0.0f} MB short for it and the blocks ranked before it")
            job.set_result(pinned_all)
            return pinned_all
        except BaseException as error:
            if not published:
                discard_unpublished()
            job.set_exception(error)
            raise
        finally:
            with self.pin_lock:
                self.promised -= left # (an error: its buffers left on their views are indexed again at their model's next load)
                self.pin_filling.difference_update(id(record) for record in records)
                del self.pin_jobs[entry]
                self.pin_futures.pop(entry, None)

    def _next_block(self, entry):
        # the block loaded ahead after entry, and whether it is a guess (the end of a tower): the model's hint (runtime.next_block), else its
        # link (the next floor of its tower, or the block that came next when it last ran). A hint towards a block that is not loaded so (a
        # preloaded block, a module that is no block) loads nothing ahead, as the links never point to preloaded blocks
        model_id = entry.split("/", 1)[0]
        maps = self.block_maps.get(model_id)
        if maps is None:
            model, prefix, by_entry = self.models[model_id], model_id + "/", {}
            for name in self.blocks_of_modules:
                if name.startswith(prefix):
                    try:
                        by_entry[name] = weakref.ref(model.get_submodule(name[len(prefix):]))
                    except AttributeError:
                        pass
            maps = self.block_maps[model_id] = (by_entry, {id(ref()): name for name, ref in by_entry.items()})
        ref = maps[0].get(entry)
        hint = None if ref is None else ref().__dict__.get("_mm_next_block", False)
        if hint is False:
            learned = entry in self.learned_links
            # Two prompts can follow each other without unloading. Their observed transition must not
            # restart a single-pass tower. Keep the history for models switching back to token decoding.
            if learned and single_pass_encoder(self, model_id):
                towers = self.towers_per_model[model_id]
                if towers and len(towers) == 1 and entry.startswith(model_id + "/" + towers[0]):
                    return None, False
            return self.next_blocks_names.get(entry, None), learned
        target = None if hint is None or hint() is None else maps[1].get(id(hint()))
        if target is not None and target[len(model_id) + 1:] in self.preloaded_blocks_per_model.get(model_id, ()):
            target = None
        return target, True

    def _queue_pins(self, entry_name, following=None):
        # the deferred blocks from entry_name on, in the order its model runs them (its links), pinned one after the other on pin_executor's
        # thread: the drive keeps reading while the blocks before them run (the RAM they take is their pinned RAM, nothing read twice).
        # The blocks kept in VRAM are pinned too: read into the staging slots, the drive would read them again at each load of their model;
        # following: those a model's load brings to VRAM after entry_name, in its order (no link names them)
        entry, seen, following = entry_name, set(), following if following is None else iter(following)
        while entry is not None and entry not in seen:
            seen.add(entry)
            if entry in self.pins_ahead:
                with self.pin_lock:
                    if entry in self.pins_ahead and entry not in self.pin_futures:
                        if self.pin_executor is None:
                            self.pin_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mmgp_pin_ahead", initializer=torch.cuda.set_device, initargs=(torch.cuda.current_device(),))
                        self.pin_futures[entry] = self.pin_executor.submit(self._pin_ahead, entry)
            entry = self._next_block(entry)[0] if following is None else next(following, None)

    def _pin_kept(self, model_id, entry_name):
        # a base or block that stays in VRAM, its buffers deferred: pinned before its first transfer, on the thread that runs the models, the
        # drive reading straight into reserved RAM. It then moves from there, as at each later load of its model (read into the staging slots
        # instead, it would come from the drive every time: nothing of it stays in reserved RAM or in the file cache)
        if (entry_name in self.pins_ahead or entry_name in self.pin_jobs) and self._kept_in_vram(model_id, None if entry_name == model_id else entry_name[len(model_id) + 1:]):
            self._pin_ahead(entry_name)

    def _refill_pinned(self, model_id):
        # at its load, after the quiet point that made room for them: the model's reclaimed buffers come back, first ranked first, as far as
        # the reserved RAM and the pinned pool's RAM floor allow (the others cross the staging ring)
        # (not those freed because their block moved to VRAM on a shared-memory GPU: in_place_moved). Those copied from a checkpoint come
        # back when their block first runs instead (_pin_ahead)
        if self._pins_ahead():
            for record in getattr(self.models[model_id], "_mm_pinned_buffers", ()):
                if record.state == "freed" and record.mapped and id(record) not in self.in_place_moved:
                    record.state = "deferred"
            self._index_pins_ahead(model_id)
        records = sorted((record for record in getattr(self.models[model_id], "_mm_pinned_buffers", ()) if record.state not in ("locked", "deferred") and id(record) not in self.in_place_moved), key=lambda record: record.rank)
        refilled = 0
        with torch.inference_mode(False):
            for record in records:
                if not self._pin_room(record.rank, record.nbytes, new_ram=record.state == "freed"): # (they give way to the buffers still to pin that are ranked before them)
                    break
                if not (record.refill() if record.state == "freed" else record.lock()):
                    break
                refilled += record.nbytes
        if refilled:
            self._pinning_changed(model_id)
            if self.verboseLevel >= 1:
                tqdm.write(f"Pinned again {refilled/ONE_MB:0.0f} MB of '{model_id}' given back while it did not run" + ("" if refilled == builtins.sum(record.nbytes for record in records) else " (the rest crosses the staging ring)"))
        if self.ring is None and self.ring_on_demand is not None and self.max_reservable_memory > 0 and pinned.room(self.max_reservable_memory) < 0:
            # more reserved RAM promised than is left: the last ranked blocks will stream. Their staging ring comes first, as when a plan
            # leaves blocks unpinned (_pin_models), before the blocks ranked ahead lock the room it needs
            self._ring_for_streaming(model_id)

    def state_room(self, model_id):
        # the VRAM the model's preload leaves to the state its rings keep in VRAM (mmgp.state_ring), weights first: with a dynamic preload,
        # what its plan leaves once every block is kept (nothing until measured, or while blocks stream); with a budget, what it leaves beyond
        # the blocks it preloads; nothing without a preload
        plan = self.auto_preload.plans.get(model_id) if self.auto_preload is not None else None
        return plan.state_room if plan is not None else self.state_rooms.get(model_id, 0)

    def state_bytes(self, model_id):
        # the VRAM of the state the model's rings keep in VRAM (and the slots of its dynamic rings): counted with its weights by the dynamic
        # preload
        return builtins.sum(ring.vram_bytes for ring in self.state_rings if ring.model_id == model_id)

    def state_commitment(self, model_id):
        # Admission between planning passes must also account for promotions that have yet to run.
        total = 0
        for ring in self.state_rings:
            if ring.model_id != model_id:
                continue
            used = ring.vram_bytes
            if ring.dynamic and ring.wanted is not None and ring.stored:
                slots = ring.slots is not None or len(ring.wanted) * ring.count < ring.blocks
                used = max(used, len(ring.wanted) * ring.group_bytes + (ring.slot_bytes if slots else 0))
            total += used
        return total

    def state_changed(self, model_id):
        # the state the model's rings keep in VRAM changed: the dynamic preload's cycle running does not measure the activations
        if self.auto_preload is not None:
            self.auto_preload.on_state_change(model_id)

    def state_pressure(self, model_id, released):
        # A cache spill reduces the cache allowance only, until clean cycles earn it back.
        plan = self.auto_preload.plans.get(model_id) if self.auto_preload is not None else None
        if plan is not None:
            self.auto_preload.on_state_pressure(plan, released)
        else:
            self.state_rooms[model_id] = max(0, self.state_rooms.get(model_id, 0) - released)

    def model_prefetch_window(self, model_id):
        # pipelining applies to the models with pinned blocks or a staging ring for the others (without a ring, the blocks of a partially
        # pinned model that are not pinned are staged by the prefetch thread); one block ahead takes no more VRAM than the shuttle
        window = self.prefetch_windows.get(model_id, None)
        if window is None:
            entries = [entry for entry in self.blocks_of_modules if entry.startswith(model_id + "/")]
            largest = max((self.blocks_of_modules_sizes[entry] for entry in entries), default=0)
            # (a block still to pin at its first run counts as pinned: decided before that run, the window would stay 0 for the model's life)
            pipelined = len(entries) > 0 and (self.ring is not None or not builtins.all(self.needs_staging(entry) and not self._promised(entry) for entry in entries))
            window = 0 if not pipelined else self.pipelined_window(model_id, largest)
            self.prefetch_windows[model_id] = window
        return window

    def pipelined_window(self, model_id, largest=None):
        # the blocks transferred ahead once the model's transfers are pipelined
        if largest is None:
            largest = max((size for entry, size in self.blocks_of_modules_sizes.items() if entry.startswith(model_id + "/")), default=0)
        planned = self.planned_windows.get(model_id, 1 if self.prefetch_window is None else self.prefetch_window)
        return planned if (planned - 1) * largest <= PREFETCH_VRAM_SHARE * self.device_mem_capacity else 1

    def submit_prefetch(self, entry_name, fn, *args):
        if self.prefetch_executor is None:
            self.prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mmgp_prefetch", initializer=_prefetch_thread, initargs=(torch.cuda.current_device(),))
        self.prefetch_futures[entry_name] = self.prefetch_executor.submit(_run_in_grad_modes, torch.is_inference_mode_enabled(), torch.is_grad_enabled(), fn, *args)

    def wait_prefetch(self, entry_name=None):
        entries = list(self.prefetch_futures) if entry_name is None else [entry_name] if entry_name in self.prefetch_futures else []
        if entries:
            self.main_waiting = True # the prefetch thread may now copy with several threads
            try:
                for entry in entries:
                    memory_pressure.wait(self.prefetch_futures.pop(entry))
            finally:
                self.main_waiting = False

    def _load_pipelined(self, model_id, entry_name, cpu_to_gpu, verbose=True, preload=False):
        # The host queues the copies of the next blocks without waiting for the GPU: they reuse the memory of the unloaded blocks once the
        # transfer stream has waited for the compute queued before (gpu_load_blocks), so VRAM holds window + 1 blocks like the one block shuttle.
        # The blocks that are not pinned are copied further ahead into the staging ring, if any.
        fresh = model_id in self.fresh_slots
        if fresh:
            self.fresh_slots.remove(model_id)
        short = self.cpu_short.get(model_id, False) # the CPU computes the blocks out of VRAM that are not streamed: neither staged nor transferred
        streamed = self.cpu_streamed.get(model_id, ()) if short else ()
        if self.ring is not None: # short calls stage their streamed blocks only (outside the pool, they would be copied by this thread)
            self._schedule_ring(entry_name, streamed if short else None)
        consumer = torch.cuda.current_stream()
        next_entry, window, seen, wanted = entry_name, self.prefetch_windows[model_id], {entry_name}, []
        if preload and self.auto_preload is None and getattr(self.models[model_id], "_preload_towers", ()):
            # Loading resident blocks in the budget's order. Their execution hints lead to other towers, whose
            # first streamed blocks would be discarded again by the very next resident load.
            window = 0
        while window > 0:
            prev_entry, (next_entry, guessed) = next_entry, self._next_block(next_entry)
            if next_entry is None or next_entry in seen or guessed and self.blocks_of_modules_sizes[next_entry] > self.shuttle_sizes[model_id]:
                break # a learned link or a hint is followed towards a block that is not larger than those of the towers, as the VRAM plan assumes
            seen.add(next_entry)
            if (short and next_entry not in streamed or next_entry[len(model_id) + 1:] in self.preloaded_blocks_per_model[model_id] or next_entry in self.in_place_views
                    or not self.blocks_of_modules_sizes[next_entry]):
                continue # a resident block (in VRAM, or read in place) is never transferred: its copy would replace it, then go back as stale; a block
                         # without weights (a pruned model's dropped block, a parameter-free layer) has nothing to transfer, and may never run
            window -= 1
            wanted.append(next_entry)
        # a block transferred ahead that the calls did not take (another block came next) would keep its slot from the next blocks, whose
        # copies would then get buffers of their own (new tensors at each transfer: their CUDA graphs captured again): it goes back
        prefix = model_id + "/"
        stale = [entry for entry in self.inflight if entry.startswith(prefix) and entry != entry_name and entry not in wanted]
        if entry_name in self.inflight:
            transfer = self.inflight.pop(entry_name)
            consumer.wait_event(transfer if isinstance(transfer, torch.cuda.Event) else self._wait_staged(transfer))
            self._ensure_loras(model_id, entry_name)
        else:
            # before this block's transfer, which then takes its own slot rather than the one left to it (a model with CUDA graphs: the
            # block's graphs read the slot of their capture; a stale block of the other tower ahead of it, e.g. a head run at the last step
            # only, made every later block of the pass take the other slot and capture its graphs once more). The copy into a freed slot
            # follows the stale one on the transfer stream, or waits for it
            if diagnostics.enabled and stale:
                diagnostics.note(model_id, "wasted load", f"{', '.join(entry[len(prefix):] for entry in stale)} loaded ahead, {entry_name[len(prefix):]} came")
            for entry in stale:
                if not self.shared_weight_stream:
                    transfer = self.inflight[entry]
                    consumer.wait_event(transfer if isinstance(transfer, torch.cuda.Event) else self._wait_staged(transfer))
                self.gpu_unload_blocks(model_id, entry[len(prefix):])
            stale = []
            if self.shared_weight_stream:
                # Demand copies share the prefetch buffers' allocator heap. Order reuse after earlier compute and wait only for the
                # copy needed by this consumer; neither dependency synchronizes the host or the whole device.
                # The first streamed slot after suspension has no reader: _unload finished the old
                # pass and the resident copies since have their own buffers on this transfer stream.
                if not fresh:
                    self.transfer_stream.wait_stream(consumer)
                transfer = self._transfer(self.transfer_stream, entry_name, cpu_to_gpu)
                consumer.wait_event(transfer if isinstance(transfer, torch.cuda.Event) else self._wait_staged(transfer))
            else:
                self._transfer(consumer, entry_name, cpu_to_gpu)
        for entry in stale:
            self.gpu_unload_blocks(model_id, entry[len(prefix):])
        for next_entry in wanted:
            if next_entry not in self.inflight:
                if self._own_slot_busy(model_id, next_entry):
                    break # nor those after it: the staging ring gives its blocks in their order, one taken ahead of the others drops their copies
                if verbose and self.verboseLevel >= 2:
                    tqdm.write(f"Prefetching model {next_entry} ({self.models[model_id]._get_name()}) in GPU")
                self.inflight[next_entry] = self._transfer(self.transfer_stream, next_entry, cpu_to_gpu, prefetch=True)
        if preload and self.ring is None: # blocks loaded to stay in VRAM; a staging ring reads its blocks ahead itself, and the blocks streamed
            self._read_ahead_after(model_id, entry_name, wanted) # at each pass are read from the drive only where RAM is short (no read-ahead)

    def _read_ahead_after(self, model_id, entry_name, staged, following=None):
        # the blocks that follow entry_name (its links: the order its model runs them; following: those a model's load brings to VRAM after
        # it, which no link names), are read from their checkpoint and are not staged with
        # this load (staged: the prefetch thread's): their pages read on read_ahead's thread in large requests, up to what the drive reads in
        # READ_AHEAD_SECONDS and one block at least. The drive keeps reading while blocks are copied by 16 MB chunks, each read then copied (2 GB/s
        # from a 5 GB/s drive; 2.6 -> 3.5 GB/s for copies split across threads, 2.1 -> 3.1 GB/s on one thread). Any model with towers (a language
        # model, a text encoder, a transformer), any GPU: its load, the moves of VRAM first, the first runs of deferred blocks, blocks loaded
        # again after leaving VRAM. Each block is asked once until it loads; the pages read wait on
        # the standby list, available RAM: neither reserved RAM nor VRAM (the GPU's free memory does not change)
        asked = self.read_ahead_asked.setdefault(model_id, set())
        asked.discard(entry_name)
        entry, seen, budget, prefix, following = entry_name, {entry_name}, None, model_id + "/", following if following is None else iter(following)
        while True:
            entry = self._next_block(entry)[0] if following is None else next(following, None)
            if entry is None or entry in seen:
                return
            seen.add(entry)
            if entry in staged or entry in self.in_place_views or not self.needs_staging(entry) or self.block_in_vram(model_id, entry[len(prefix):]):
                continue # staged now, in reserved RAM, pinned, or in VRAM: no drive to read
            ranges = _mapped_pages([span for _, _, p, _, tied in self.blocks_of_modules[entry] if tied is None for span in _tensor_spans(p.data if type(p) is torch.nn.Parameter else p)])
            if not ranges or self._direct(model_id, entry) and read_ahead.direct_source(ranges[0][0], read_ahead.DIRECT_MIN, True) is not None:
                continue # in private RAM, or read by the drive straight into the staging slots (the pages read ahead would be copied, slower)
            if budget is None:
                budget = read_ahead.ahead_bytes(ranges[0][0]) # its drive measured once per PC, at the first block that needs it
                if budget <= 0:
                    return
            if entry not in asked:
                asked.add(entry)
                read_ahead.read_later(ranges, id(self))
            budget -= self.blocks_of_modules_sizes[entry]
            if budget <= 0:
                return

    def _transfer(self, stream, entry_name, cpu_to_gpu, *, prefetch=False):
        # Queues the transfer of a block on stream and returns the event of its completion, or the future of this event for a block that is
        # neither pinned nor in a staging ring: the prefetch thread stages it while the GPU computes, as for the one block shuttle
        model_id = entry_name.split("/", 1)[0]
        self._pin_kept(model_id, entry_name)
        policy = self.auto_preload.policy(model_id) if self.auto_preload is not None and self.ring is not None else None
        mark = None
        if policy is not None and policy.sample_wait() and not torch.cuda.is_current_stream_capturing():
            job = self.ring.jobs.get(entry_name)
            if job is not None and not job.done():
                mark = policy.wait_start()
        staged = None if self.ring is None else self.ring.take(entry_name)
        if policy is not None and staged is not None:
            policy.staged(staged[2][2] if staged[1] else 0, getattr(staged[0], "ram_seconds", 0), mark)
        if staged is not None and staged[0] is None: # it entered the pinned pool: moved from there
            staged = None
        if staged is not None:
            staging, region, event = self.ring, staged[0], torch.cuda.Event(blocking=True) # the copier thread sleeps while it waits for the region to be free
            try:
                cpu_to_gpu(stream, entry_name, moved=self._move_block(stream, entry_name, staged if staged[1] else None)) # no items: its state alone was staged
                for ring, block, generation, offset, size in region[3] if len(region) > 3 else (): # the block's staged state into its slots
                    ring.transfer_staged(block, generation, staging.buffer[region[0] + offset:region[0] + offset + size], stream)
            finally: # (out of VRAM too: never given back, the region would stop the copier, and the next pass with it, for good)
                event.record(stream)
                staging.release(region, event)
            return event
        moved = self._move_block(stream, entry_name, None)
        if moved is None and self.ring is None and stream is self.transfer_stream and self.needs_staging(entry_name):
            # Read the gate on the generation thread, after loading the current block.
            # An eager stage should not pay for a tower-sized slot. Only one outstanding
            # transfer may claim a slot from the prefetch worker.
            from . import cuda_graphs
            model_id = entry_name.split("/", 1)[0]
            retry_slot = (prefetch and self.prefetch_windows.get(model_id) == 1 and self._held_blocks(model_id)
                          and (entry_name in self.pins_ahead or entry_name in self.pin_jobs)
                          and cuda_graphs.is_enabled(self.models[model_id]))

            def staged_transfer():
                placed = None
                if retry_slot:
                    # Pinning can finish after the first placement attempt. Use the
                    # same relocatable slot as on later passes, including small biases.
                    self._queue_pins(entry_name)
                    self._pin_ahead(entry_name)
                    placed = self._move_block(stream, entry_name, None)
                cpu_to_gpu(stream, entry_name, self.is_main_waiting, moved=placed)
                return stream.record_event()
            self.submit_prefetch(entry_name, staged_transfer)
            return self.prefetch_futures[entry_name]
        cpu_to_gpu(stream, entry_name, moved=moved)
        return stream.record_event()

    def _move_block(self, stream, entry_name, staged):
        # One VRAM buffer for the parameters of a block, filled by a single copy from the region of the block in the staging ring or by one
        # copy per run of pinned memory, the parameters being rebuilt as views of it: an allocation and a copy per tensor would cost the
        # host more than the GPU spends on a short block. Returns the moved parameters by index, None if the block is not moved so.
        if staged is None:
            items, (_, offsets, nbytes), sources = self._block_items(entry_name)
            if not items or sources is None:
                return None
        else:
            region, items, (_, offsets, nbytes) = staged
        slot = self._take_slot(entry_name, nbytes) if CACHED_BLOCK_VIEWS else None
        model_id, block_name = entry_name.split("/", 1)
        kept = self._kept_buffer(entry_name, items, nbytes) if slot is None else None
        adopted = self.adopt_slot(model_id, nbytes) if slot is None and kept is None and self.auto_preload is not None and self.auto_preload.keeps_all(model_id, block_name) else None
        # a block kept in VRAM of a model with CUDA graphs: a held buffer, suspended when the block leaves VRAM (memory pressure, the model
        # unloaded) and refilled at the same addresses when it comes back, so that its graphs replay; otherwise, when its graphs may be kept
        # for its next generations, its buffer in the pool kept with them
        held = slot is None and kept is None and adopted is None and self._held_blocks(model_id) and self._kept_in_vram(model_id, block_name)
        pool = self._graph_pool(model_id) if slot is None and kept is None and not held and self._kept_in_vram(model_id, block_name) else None
        self.transfers = self.transfers + 1
        timed = self.transfers % PCIE_TIMED_TRANSFERS == 0 and model_id in self.cpu_compute and not torch.cuda.is_current_stream_capturing()
        policy = self.auto_preload.policy(model_id) if self.auto_preload is not None else None
        sample = policy is not None and not timed and nbytes >= ONE_MB and policy.wants_copy() and not torch.cuda.is_current_stream_capturing()
        from . import allocator
        with torch.cuda.stream(stream), allocator.weight_allocations():
            if slot is not None or kept is not None or adopted is not None:
                buffer = self.block_slots[model_id][slot][0] if slot is not None else kept[0] if kept is not None else adopted
            elif held:
                with torch.inference_mode(False):  # as the slots: blocks are also loaded outside inference mode
                    buffer = allocator.held_empty(nbytes, weight=True)
            else:
                # a kept buffer is not an inference tensor, as blocks are also loaded outside inference mode (as the slots)
                with torch.inference_mode(pool is None and torch.is_inference_mode_enabled()), allocator.pool_allocations(pool, weights=True):
                    buffer = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
            if timed or sample:
                # CPU compute retains its pairs separately. The placement planner
                # recycles a pair only after both events have completed.
                start, end = (policy.event(), policy.event()) if sample else (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                start.record(stream)
            if staged is None:
                for offset, source in sources:
                    buffer[offset:offset + source.numel()].copy_(source, non_blocking=True)
            else:
                buffer[:nbytes].copy_(self.ring.buffer[region[0]:region[0] + nbytes], non_blocking=True)
            if timed or sample:
                end.record(stream)
                if timed:
                    _pcie_timed.append((nbytes, start, end))
                if sample:
                    policy.copied(nbytes, start, end)
        if kept is not None:
            return kept[2]
        if slot is None:
            views = {index: _ring_view(t, buffer, offsets, 0) for index, t in items}
            if held or pool is not None and allocator.in_pool(buffer, pool):  # also an adopted slot of the pool
                self.kept_buffers[entry_name] = [buffer, items, views]
                self.kept_loaded.add(entry_name)
            return views
        views = self.slot_views.get((entry_name, slot), None)
        if views is None or views[0] is not items: # built once per slot, unless the block was laid out again
            views = self.slot_views[(entry_name, slot)] = (items, {index: _ring_view(t, buffer, offsets, 0) for index, t in items})
        return views[1]

    def _own_slot_busy(self, model_id, entry_name):
        # a block of a model with CUDA graphs whose own slot (its rank among the streamed blocks, modulo the slots) another block still holds:
        # loaded when it runs, once that block left, not ahead into another slot. A pass of an odd number of streamed blocks over two slots
        # meets it once, at the wrap; taking the other slot instead flipped every block's slot at each pass (two graphs per block)
        slots = self.block_slots.get(model_id)
        if not slots or model_id not in self.slot_ranks or model_id not in self.cuda_graphs:
            return False
        slot_no = self._slot_of(model_id, entry_name, len(slots))
        holder = None if slot_no is None else slots[slot_no][1]
        return holder is not None and holder != entry_name

    def _slot_of(self, model_id, entry_name, count):
        # the slot (of count) of a block of the towers of a model with CUDA graphs, None for a block not streamed: its rank among the streamed
        # blocks, modulo the slots. Graphs read the slots of their capture: while the blocks streamed change, those that stay keep their slots, a new
        # one takes a slot that its neighbours do not have, and so does the second of two blocks in a row that come to have the same one. Numbered
        # again when more than half of them have the slot of the one after the next: a block waits for the one in its slot to leave instead
        # of being loaded ahead (48 blocks, 32 of them kept in VRAM: the 16 streamed all had the same slot)
        auto = None if self.auto_preload is None else self.auto_preload.plans.get(model_id)
        kept = builtins.frozenset(self.preloaded_blocks_per_model[model_id]).union(() if auto is None else auto.pending)
        cached = self.slot_ranks.get(model_id)
        if cached is None or cached[:2] != (kept, count):
            towers, found = builtins.tuple(model_id + "/" + name for name in self.towers_per_model[model_id]), {} if cached is None or cached[1] != count else cached[2]
            streamed = [entry for entry in self.prev_blocks_names if entry.startswith(towers) and entry.split("/", 1)[1] not in kept
                        and self.blocks_of_modules_sizes[entry]]  # blocks without weights (a pruned model's) take no slot: not ranked
            if SLOT_RANKS_FOLLOW:
                taken = []
                for index, entry in enumerate(streamed):
                    before, after = taken[-1] if taken else None, found.get(streamed[index + 1]) if index + 1 < builtins.len(streamed) else None
                    taken.append(found[entry] if entry in found and found[entry] != before else next((slot_no for slot_no in range(count) if slot_no not in (before, after)), 0))
                shared = [builtins.sum(a == b for a, b in builtins.zip(taken, taken[ahead:])) for ahead in (1, 2)]
                numbered = not found or shared[0] or count > 2 and 2 * shared[1] > builtins.len(streamed) + 2
                found = {entry: rank % count if numbered else slot_no for rank, (entry, slot_no) in enumerate(builtins.zip(streamed, taken))}
            elif builtins.any(entry not in found for entry in streamed):
                found = {entry: rank % count for rank, entry in enumerate(streamed)}
            cached = self.slot_ranks[model_id] = (kept, count, found)
        return cached[2].get(entry_name)

    def _take_slot(self, entry_name, nbytes):
        # a free VRAM slot of the model of a swapped block, None if it is a resident block or does not fit: freed slots are reused in the
        # order of the transfer stream, which waits for the computation queued before (gpu_load_blocks), like the caching allocator
        model_id, block_name = entry_name.split("/", 1)
        if block_name in self.preloaded_blocks_per_model[model_id] or self.auto_preload is not None and self.auto_preload.own_buffer(model_id, block_name):
            return None # a resident block, or one the automatic preload keeps once transferred or streams without slots
        slots = self.block_slots.get(model_id, None)
        towers = tuple(model_id + "/" + name for name in self.towers_per_model[model_id])
        if slots is None: # [buffer, entry name using it, size], sized for the swapped blocks of the towers, the buffer allocated when used
            kept = self._kept_blocks(model_id) # (a block streamed before the model's first pass: those that pass is expected to keep)
            swapped = [entry for entry in self.prev_blocks_names if entry.startswith(towers) and entry.split("/", 1)[1] not in kept]
            size = max((self._block_items(entry)[1][2] for entry in swapped), default=0)
            slots = self.block_slots[model_id] = [[None, None, size] for _ in range(self.model_prefetch_window(model_id) + 1)]
        if nbytes > slots[0][2]: # a larger block outside the towers keeps a buffer of its own, which the idle slots make room for
            from . import allocator
            freed = False
            for slot_no, slot in enumerate(slots):
                if slot[1] is None and slot[0] is not None:
                    held = allocator.held_mapped(slot[0])
                    if held is not None:  # a held slot: its VRAM goes back, its addresses and views stay for the graphs that read them
                        if held:
                            allocator.suspend_held(slot[0])
                        continue
                    slot[0], freed = None, True
                    self.slot_views = {key: views for key, views in self.slot_views.items() if key[1] != slot_no or not key[0].startswith(model_id + "/")}
            if freed:  # in the pool of the weights kept for CUDA graphs, their VRAM goes back
                self.trim_graph_pool(model_id)
            return None
        # A model with CUDA graphs: a graph reads its block's weights at the addresses of its capture, so a block takes the same slot at each
        # pass (its rank among the swapped blocks, modulo the slots), and the entries outside the towers, which the passes do not all load
        # (a KV prefix pass skips some), keep the slots to the blocks: their own buffers. Otherwise a block would land in the other slot after
        # such a pass, and capture its graphs once more for each slot.
        graphed = model_id in self.cuda_graphs
        if graphed and not entry_name.startswith(towers):
            return None
        self._resume_slots(model_id)
        slots = self.block_slots.get(model_id, None)
        if slots is None: # its kept slots could not get their VRAM back
            return self._take_slot(entry_name, nbytes)
        from . import allocator
        order = range(len(slots))
        if graphed:
            first = self._slot_of(model_id, entry_name, len(slots))
            if first is not None:
                order = [first] + [slot_no for slot_no in range(len(slots)) if slot_no != first]
        for slot_no in order:
            slot = slots[slot_no]
            if slot[1] is None:
                if slot[0] is not None and allocator.held_mapped(slot[0]) is False and not allocator.resume_held(slot[0]):
                    # a held slot suspended to make room, which VRAM cannot map again: a new one, its views and graphs with it
                    slot[0] = None
                    self.slot_views = {key: views for key, views in self.slot_views.items() if key[1] != slot_no or not key[0].startswith(model_id + "/")}
                if slot[0] is None:
                    # a model with CUDA graphs: a held buffer, suspended when it makes room or the model unloads, at the same addresses when it
                    # comes back (its views and their graphs stay valid). Otherwise in the pool of the block buffers, whose memory it can then
                    # reuse, or with CUDA graphs kept between generations in the pool of the model's weights kept with them. Not an inference
                    # tensor, as blocks are also loaded outside inference mode
                    with torch.inference_mode(False):
                        if self._held_blocks(model_id):
                            slot[0] = allocator.held_empty(slot[2], weight=True)
                        else:
                            with torch.cuda.stream(self.transfer_stream), allocator.weight_allocations(), allocator.pool_allocations(self._graph_pool(model_id), weights=True):
                                slot[0] = torch.empty(slot[2], dtype=torch.uint8, device="cuda")
                slot[1] = entry_name
                if diagnostics.enabled and type(order) is list and slot_no != order[0]:  # a block of a model with CUDA graphs, its own slot taken
                    diagnostics.note(model_id, "slot flip", f"{entry_name[len(model_id) + 1:]} took slot {slot_no}: its own held by {slots[order[0]][1]}")
                return slot_no
        return None

    def adopt_slot(self, model_id, nbytes, entry_name=None):
        """A slot of the streamed blocks of a model that leaves the rotation to become the buffer of a block kept in VRAM, while every block
        of the model is to be kept: the slots would serve no streamed block any more, the kept blocks take their memory instead of new
        buffers beside them. entry_name: the slot holding that block, otherwise (None) an idle one, for a block of nbytes at least 3/4 of the
        slot's size (the slots are sized for the largest block: a much smaller block would leave most of it unused). Returns its buffer,
        None if there is none."""
        self._resume_slots(model_id)
        slots = self.block_slots.get(model_id)
        if not slots:
            return None
        fits = lambda slot: slot[0] is not None and 3 * slot[2] <= 4 * nbytes <= 4 * slot[2]
        slot_no = next((i for i, slot in enumerate(slots) if slot[1] == entry_name and fits(slot)), None)
        if slot_no is None:
            return None
        from . import allocator
        if allocator.held_mapped(slots[slot_no][0]) is False and not allocator.resume_held(slots[slot_no][0]):  # suspended, no room to map it again
            return None
        buffer = slots.pop(slot_no)[0]
        views = self.slot_views.get((entry_name, slot_no)) if entry_name is not None else None
        pool = self.slot_pools.get(model_id)
        if views is not None and pool is not None and self._graph_pool(model_id) is not None:  # the block keeps its tensors in the slot it takes
            self.kept_buffers[entry_name] = [buffer, views[0], views[1]]
            self.kept_loaded.add(entry_name)
        # the numbers of the slots that follow change: their views are rebuilt when used
        if diagnostics.enabled:
            diagnostics.note(model_id, "slot adopted", f"{entry_name or 'an idle slot'} kept in VRAM: the views of the model's other slots rebuilt (their graphs relocated, or captured again)")
        self.slot_views = {key: views for key, views in self.slot_views.items() if not key[0].startswith(model_id + "/")}
        if not slots:
            del self.block_slots[model_id]  # made again, sized for the streamed blocks, if a later plan streams some
        return buffer

    def _graph_pool(self, model_id):
        # the pool of the model's weights that its CUDA graphs kept between generations read (slots, buffers of the blocks kept in VRAM), made
        # when first used; None when no graph is kept (cuda_graphs.GRAPH_CACHE 0, no graphs for the model, another allocator)
        from . import allocator
        if _cuda_graphs().GRAPH_CACHE <= 0 and not self.suspendable or model_id not in self.cuda_graphs or allocator.active != "vmm":
            return None
        pool = self.slot_pools.get(model_id)
        if pool is None:
            pool = self.slot_pools[model_id] = torch.cuda.graph_pool_handle()
        return pool

    def _base_ring(self, nbytes):
        # Borrow the tower ring only between jobs. Models kept whole may never have a tower ring. Give those the same
        # ceiling as the two ordinary staging slots, charged to Reserved RAM including outstanding pin promises.
        ring = self.ring
        if ring is not None and ring.size >= 2 * STAGING_MIN_SIZE and not ring.jobs and not ring.cancelled and builtins.all(r[2] is not None for r in ring.regions):
            return ring
        if self.stager.base_ring is None:
            cap = self.max_reservable_memory
            size = 2 * min(nbytes, STAGING_CHUNK_SIZE)
            if cap > 0:
                # Percentage-based RAM caps can leave a fractional byte. Round down before page alignment.
                size = min(size, int(pinned.room(cap) - _pool.reserved()))
            size = size // (2 * PAGE_SIZE) * (2 * PAGE_SIZE)
            if size < 2 * STAGING_MIN_SIZE or not pinned.fits(size, cap) or psutil.virtual_memory().available < POOL_RAM_FLOOR + size:
                return None
            try:
                self.stager.base_ring = _StagingRing(size)
            except RuntimeError:
                return None
        return self.stager.base_ring

    def _held_views(self, stream, entry_name, parallel=lambda: True, direct=True, mapped=True):
        # A base or block kept in VRAM of a model with CUDA graphs. Copy into the same held buffer at every load, by runs
        # for a packed base or tensor by tensor otherwise. The graph keeps its views either way. None if it has none to place.
        items, layout, sources = self._block_items(entry_name)
        _, offsets, nbytes = layout
        if not items:
            return None
        kept = self._kept_buffer(entry_name, items, nbytes)
        if kept is None:
            from . import allocator
            with torch.inference_mode(False):  # as the slots: blocks are also loaded outside inference mode
                buffer = allocator.held_empty(nbytes, weight=True)
                views = {index: _ring_view(t, buffer, offsets, 0) for index, t in items}
            kept = self.kept_buffers[entry_name] = [buffer, items, views]
            self.kept_loaded.add(entry_name)
        if BASE_RING and "/" not in entry_name and self.async_transfers and not self.in_place and nbytes >= STAGING_MIN_SIZE and not torch.cuda.is_current_stream_capturing():
            ring = self._base_ring(nbytes) if sources is None and self.stager.enabled else None
            if sources is not None or ring is not None:
                def copy(target_stream):
                    if ring is not None:
                        ring.copy_base(target_stream, kept[0], layout, direct, mapped)
                    else:
                        with torch.cuda.stream(target_stream):
                            for offset, source in sources:
                                kept[0][offset:offset + source.numel()].copy_(source, non_blocking=True)

                # Only the transfer may run beside another model. Finish placement, pinning and view installation
                # on the caller. A subclass may need its driver-copy check here, so only defer ordinary tensors.
                pending = self.overlap_base
                if (pending is not None and pending[:2] == (entry_name, threading.get_ident())
                        and len(items) == len(self.blocks_of_modules[entry_name]) and builtins.all(type(t) is torch.Tensor for _, t in items)):
                    pending[2].append(copy)
                else:
                    copy(stream)
                return kept[2]
        with torch.cuda.stream(stream):
            for index, t in items:
                for target, source in zip(_staging_leaves(kept[2][index]), _staging_leaves(t)):
                    # through the staging slots: copied by several threads, read by the drive straight into them where not in RAM (a copy
                    # from the mapping itself is the driver's, on one thread faulting its pages: 1 GB/s, a 14 GB language model in 14 s)
                    self.stager.to_gpu(source, parallel, out=target, direct=direct, mapped=mapped)  # kept in VRAM
        return kept[2]

    def _kept_pool(self, model_id):
        # the pool of the model's weights moved one by one kept at the same addresses at each load (kept_tensors): with its graphs kept between
        # generations (_graph_pool), or for a model whose blocks are held (tensors that a block's buffer cannot hold: classes not rebuilt from
        # their inner tensors), so that its graphs replay after a partial unload. It is suspended or dropped with the model's slots at unload
        pool = self._graph_pool(model_id)
        if pool is None and self._held_blocks(model_id):
            pool = self.slot_pools.get(model_id)
            if pool is None:
                pool = self.slot_pools[model_id] = torch.cuda.graph_pool_handle()
        return pool

    def _purge_kept_if_ram_short(self, keep=()):
        # a quiet point (an unload, a load): under GRAPH_CACHE_RAM_SHARE of available RAM, the graphs kept for the models not loaded go
        if self.cuda_graphs and psutil.virtual_memory().available < GRAPH_CACHE_RAM_SHARE * physical_memory:
            from .cuda_graphs import purge_kept
            cleared = purge_kept([self.cuda_graphs[model_id] for model_id in keep if model_id in self.cuda_graphs])
            if cleared and self.verboseLevel >= 1:
                tqdm.write(f"[MMGP] RAM is short: the CUDA graphs kept for {cleared} unloaded model(s) were dropped.")

    def _held_entry(self, entry_name):
        # a base or block whose kept buffer is a held buffer
        from . import allocator
        kept = self.kept_buffers.get(entry_name)
        return kept is not None and allocator.held_mapped(kept[0]) is not None

    def _held_blocks(self, model_id):
        # the blocks the model keeps in VRAM are on held buffers (HELD_BLOCKS): a model with CUDA graphs, with the VMM allocator
        from . import allocator
        return HELD_BLOCKS and allocator.active == "vmm" and model_id in self.cuda_graphs

    def _kept_in_vram(self, model_id, block_name):
        # the base of the model (None), or a block that stays in VRAM once loaded
        return block_name is None or block_name in self.preloaded_blocks_per_model[model_id] or block_name in self.deferred.get(model_id, ()) \
            or self.auto_preload is not None and self.auto_preload.own_buffer(model_id, block_name)

    def _kept_buffer(self, entry_name, items, nbytes):
        # the buffer and tensors a block kept in VRAM had at the model's last load (kept_buffers), its pool given its VRAM back if suspended; None
        # if there are none, or the block was laid out again since (other tensors: new ones, and new graphs)
        kept = self.kept_buffers.get(entry_name)
        if kept is None:
            return None
        if kept[1] is not items and self.in_place and _same_leaves(kept[1], items):
            kept[1] = items # shared-memory GPU: the same tensors, back from reserved RAM or the file: copied into the same views (its graphs replay)
        elif kept[1] is not items or kept[0].numel() < nbytes:
            self._drop_kept(entry_name)
            return None
        from . import allocator
        if allocator.held_mapped(kept[0]) is False and not allocator.resume_held(kept[0]):  # suspended, and VRAM has no room for it here
            self._drop_kept(entry_name)
            return None
        self._resume_slots(entry_name.split("/", 1)[0])
        kept = self.kept_buffers.get(entry_name)  # gone if the pool could not get its VRAM back
        if kept is not None:
            self.kept_loaded.add(entry_name)
        return kept

    def _kept_tensors(self, model_id, entry_name, blocks_params):
        # the tensors moved one by one that a base or block kept in VRAM had at the model's last load, as _kept_buffer: {index: tensor}, {} for
        # an entry kept from now on, None for an entry not kept
        if self._kept_pool(model_id) is None or not self._kept_in_vram(model_id, None if entry_name == model_id else entry_name.split("/", 1)[1]):
            return None
        kept = self.kept_tensors.get(entry_name)
        if kept is not None and kept[0] is not blocks_params:
            self._drop_kept(entry_name)
            kept = None
        if kept is not None:
            self._resume_slots(model_id)
            kept = self.kept_tensors.get(entry_name)
        if kept is None:
            kept = self.kept_tensors[entry_name] = (blocks_params, {})
        self.kept_loaded.add(entry_name)
        return kept[1]

    def _drop_kept(self, entry_name, trim=True):
        # a base or block kept in VRAM leaves it while its model stays loaded (memory pressure, another preload plan), or its model's graphs
        # go: its buffer is freed and its pool gives the VRAM back (the graphs that read its tensors never replay again: their keys name them)
        self.kept_loaded.discard(entry_name)
        found = self.kept_buffers.pop(entry_name, None) is not None
        found = self.kept_tensors.pop(entry_name, None) is not None or found
        if found and trim:
            self.trim_graph_pool(entry_name.split("/", 1)[0])

    def trim_graph_pool(self, model_id):
        # the VRAM of the buffers freed in the pool of the model's kept weights goes back to the driver (a device synchronization)
        pool = self.slot_pools.get(model_id)
        if pool is not None:
            from . import allocator
            allocator.trim_pool(pool)

    def _kept_of(self, model_id):
        return [entry for entry in {*self.kept_buffers, *self.kept_tensors} if entry.split("/", 1)[0] == model_id]

    def _suspend_slots(self, model_id):
        # the model unloads and keeps CUDA graphs that read its weights in its slots and in the buffers of its blocks kept in VRAM: they stay,
        # with their views, their VRAM given back to the driver at the same addresses (mapped again at their next use, _resume_slots). The
        # buffers of the blocks not loaded since the pool was last resumed (another plan) go (the pool's suspension trims their memory)
        from . import allocator
        if model_id in self.slots_suspended:  # since an earlier unload
            return True
        for entry in self._kept_of(model_id):  # a held buffer stays (suspended, no VRAM): its block may be kept in VRAM again by a later plan
            if entry not in self.kept_loaded and not self._held_entry(entry):
                self._drop_kept(entry, trim=False)
        pool = self.slot_pools.get(model_id)
        slots = self.block_slots.get(model_id, ())
        if pool is None:  # only held buffers (suspended with their blocks, held slots) keep what its graphs read: nothing else to suspend
            if any(slot[0] is not None and allocator.held_mapped(slot[0]) is None for slot in slots) or any(not self._held_entry(entry) for entry in self._kept_of(model_id)):  # all() is this module's profile function
                return False
        elif allocator.pool_live(pool) and not allocator.suspend_pool(pool):  # an empty pool (its buffers replaced by held ones) has nothing to keep
            return False
        for slot in slots:  # the model's blocks are all unloaded: held slots give their VRAM back, their addresses and views stay
            slot[1] = None
            if slot[0] is not None and allocator.held_mapped(slot[0]):
                allocator.suspend_held(slot[0])
        self.kept_loaded.difference_update(self._kept_of(model_id))
        self.slots_suspended.add(model_id)
        return True

    def _resume_slots(self, model_id):
        if model_id not in self.slots_suspended:
            return
        from . import allocator
        self.slots_suspended.discard(model_id)
        # the blocks the preload plan does not keep in VRAM this time leave first: only the memory their model uses comes back
        for entry in self._kept_of(model_id):
            if entry != model_id and not self._kept_in_vram(model_id, entry.split("/", 1)[1]) and not self._held_entry(entry):
                self._drop_kept(entry)
        pool = self.slot_pools.get(model_id)
        with torch.cuda.stream(self.transfer_stream):  # the stream that fills them waits for the work on the memory it gets
            resumed = pool is None or allocator.resume_pool(pool)
        if not resumed:  # VRAM has no room for them: new slots and buffers, and new graphs for their blocks
            if self.verboseLevel >= 1:
                tqdm.write(f"[MMGP] The weights of '{model_id}' kept for its CUDA graphs could not get their VRAM back: loaded elsewhere, graphs captured again.")
            self._drop_slots(model_id)
            self.cuda_graphs[model_id].clear()

    def _drop_slots(self, model_id):
        self.block_slots.pop(model_id, None)
        for entry in self._kept_of(model_id):
            self._drop_kept(entry, trim=False)
        self.slots_suspended.discard(model_id)
        self.slot_pools.pop(model_id, None)
        self.slot_views = {key: views for key, views in self.slot_views.items() if key[0].split("/", 1)[0] != model_id}

    def _free_slot(self, entry_name):
        slots = self.block_slots.get(entry_name.split("/", 1)[0], None)
        if slots is not None:
            for slot in slots:
                if slot[1] == entry_name:
                    slot[1] = None

    def _block_items(self, entry_name):
        if self._promised(entry_name):
            with self.pin_lock:
                return self._block_layout(entry_name)
        return self._block_layout(entry_name)

    def _block_layout(self, entry_name):
        # The parameters of a block moved as one buffer, their layout and, if they are all pinned, views of their runs of pinned memory;
        # otherwise they cross the staging ring, all of them, as a copy from pageable memory, even a small one, makes the host wait until the
        # transfer stream reaches it, i.e. for the computation of the previous block. Classes that differ from their driver copy are left out.
        disabled = builtins.sum(1 for same in self.stager.checked_classes.values() if same is False)
        found = self.block_items.get((entry_name, disabled), None)
        if found is None:
            items, all_pinned = [], not _pool.involved(self, entry_name) # a block of the pinned pool keeps the layout of its pageable tensors
            for i, (_, _, p, _, tied_param) in enumerate(self.blocks_of_modules[entry_name]):
                t = p.data if type(p) is torch.nn.Parameter else p
                # a tensor without elements stays out of the block's buffer: no bytes, no address (data_ptr() is 0, even on a view), never pinned on its own
                leaves = _staging_leaves(t) if tied_param is None and t.numel() and self.stager.checked_classes.get(type(t), None) is not False else None
                if leaves:
                    items.append((i, t))
                    all_pinned = all_pinned and builtins.all(leaf.is_pinned() for leaf in leaves)
            layout, sources = _ring_layout(items, by_storage=all_pinned), None
            if all_pinned:
                with torch.inference_mode(False):
                    sources = [(offset, torch.empty(0, dtype=torch.uint8, device="cpu").set_(leaf.untyped_storage(), src - leaf.untyped_storage().data_ptr(), (size,))) for src, size, offset, leaf in layout[0]]
            found = self.block_items[(entry_name, disabled)] = (items, layout, sources)
        if found[2] is None:
            pooled = _pool.entry(self, entry_name)
            if pooled is not None and pooled.layout is found[1]: # its pinned sources, made for this layout
                return found[0], found[1], pooled.sources
        return found

    def _schedule_ring(self, entry_name, only=None, following=None):
        # the copier stages the blocks that are not pinned (of only, if not None), from this one on in their order of use, as far ahead as the
        # ring holds them (a block used once, before the blocks of each step, leads into their cycle without being part of it: stop at any block seen). A
        # block that the pinned pool takes enters it from the copier, in this order, instead of being copied into the ring, while no other
        # block is being prepared for the pool: its transfer never waits for a queue of preparations (the others enter at a later pass).
        # A block whose entry is read from its file (_pool_reads_drive) is queued whatever the pool prepares, as the blocks pinned ahead are:
        # the entries are read in the order of the pass, and no ring copy reads and copies the same block beside them.
        budget, entry, seen = self.ring.size, entry_name, set()
        following = None if following is None else iter(following)
        model_id = entry_name.split("/", 1)[0]
        wanted = self._pool_wanted(model_id)
        # a block in RAM enters the pool beside its ring copy, which this pass reads (new pinned pages take twice as long): while the copier is ahead of the
        # GPU, or at once if the copies hold the passes back
        beside = self.auto_preload is not None and self.auto_preload.planning(model_id)
        prefer_pool = beside and self.auto_preload._stream_to_pool(model_id)
        while entry is not None and entry not in seen:
            seen.add(entry)
            if entry not in self.inflight and (only is None or entry in only):
                # Snapshot before reading the layout: the worker can finish between these two
                # operations. A completed pin must never enqueue the old layout as a ring copy.
                pending = self._promised(entry)
                items, layout, sources = self._block_items(entry)
                # the pageable state attached to the block (mmgp.state_ring) is staged with it, or alone for a block whose parameters are pinned
                state = [(ring, block, ring.records[block][0], ring.stamp(block)) for ring, block in self.state_records.get(entry, ()) if ring.stages(block)]
                state_bytes = builtins.sum(-(-source.numel() // BLOCK_ALIGN) * BLOCK_ALIGN for _, _, source, _ in state)
                if items and sources is None and pending:
                    # pinned for good at its first run, as the pinned pool's blocks enter it: the ring waits for its buffers (_queue_pins)
                    self._queue_pins(entry)
                    future = self.pin_futures.get(entry) or self.pin_jobs.get(entry)
                    if future is not None:  # (refused for lack of reserved RAM, its copy into the ring is read as the plan says: by the drive, or through the file cache)
                        self.ring.schedule(entry, items, layout, future, direct=not self.in_place and self._direct(model_id, entry), mapped=self.in_place or self._mapped(model_id, entry))
                elif items and sources is None and entry in wanted and (not _pool.pending or self._pool_reads_drive(entry)) and (not beside or layout[2] > self.ring.size or entry not in self.ring.jobs and self._on_drive(entry)):
                    # a block already copied into the ring in this pass enters the pool beside that copy, from the mapping as it is
                    self.ring.schedule(entry, items, layout, _pool.prepare(self, model_id, entry, self._pool_plan(entry), direct=entry not in self.ring.jobs),
                                       direct=not self.in_place and self._direct(model_id, entry), mapped=self.in_place or self._mapped(model_id, entry))  # (as above, if the pool refuses it)
                elif items and sources is None and layout[2] <= self.ring.size:
                    state = state if layout[2] + state_bytes <= self.ring.size else ()
                    budget -= layout[2] + (state_bytes if state else 0)
                    if budget < 0:
                        break
                    if entry not in self.ring.jobs: # a copy issued now: read by the drive into the ring, or from the mapping for what the file cache keeps
                        self.ring.schedule(entry, items, layout, state=state, direct=self._kept_in_vram(model_id, entry[len(model_id) + 1:]) if self.in_place else self._reads_drive(model_id, entry),
                                           mapped=self._mapped(model_id, entry))
                    if beside and entry in wanted and not _pool.pending and (prefer_pool or self.ring.waiting or self.copy_bound.get(model_id)):
                        _pool.prepare(self, model_id, entry, self._pool_plan(entry), direct=False)
                elif state and state_bytes <= self.ring.size:
                    budget -= state_bytes
                    if budget < 0:
                        break
                    self.ring.schedule(entry, [], None, state=state)
            entry = self._next_block(entry)[0] if following is None else next(following, None)

    def _kept_blocks(self, model_id):
        # the blocks of a model in VRAM, or planned to be by its dynamic preload
        return builtins.frozenset(self.preloaded_blocks_per_model[model_id]) if self.auto_preload is None else self.auto_preload.planned(model_id)

    def _rare_blocks(self, model_id):
        # the blocks of a model that run in few of its passes (its dynamic preload counts them): no pinned RAM for them
        return builtins.frozenset() if self.auto_preload is None else self.auto_preload.rare(model_id)

    def pass_started(self, model_id, settled):
        """A pass of a model with a dynamic preload starts, the blocks it keeps in VRAM known (settled: in the pass that ends too): whether the copies of
        its blocks to the staging ring held that pass back (the copier hardly waited for the GPU)."""
        now, waited = time.perf_counter(), (self.ring, 0.0 if self.ring is None else self.ring.waited)
        before, self.pass_marks[model_id] = self.pass_marks.get(model_id), (now, waited)
        self.copy_bound[model_id] = settled and before is not None and self.ring is not None and before[1][0] is self.ring and waited[1] - before[1][1] < COPY_BOUND * (now - before[0])

    def plan_places(self, model_id):
        """The dynamic preload of a model planned its blocks in VRAM: the places of the others follow, in pinned RAM (_pool_wanted, at their
        transfers) and in the file cache, and the slots of the streamed blocks, if none is in VRAM yet, the size of those."""
        slots = self.block_slots.get(model_id)
        if slots is not None and builtins.all(slot[0] is None and slot[1] is None for slot in slots):
            del self.block_slots[model_id]
        if read_ahead.direct_mode() == "auto" and not self.in_place:
            self._plan_cached(model_id)
        elif self.verboseLevel >= 2:
            from . import plan_report
            plan_report.blocks(self, model_id, _stream_floor(self, model_id))

    def _run_order(self, model_id, entries):
        # entries (blocks of the towers) in the order the model runs them
        order = self.run_orders.get(model_id)
        if order is None:
            order = self.run_orders[model_id] = {entry: index for index, entry in enumerate(self.prev_blocks_names)}
        return sorted(entries, key=lambda entry: order.get(entry, builtins.len(order)))

    def _pool_ranked(self, model_id):
        # The blocks of the towers of a model out of VRAM, in the order the pinned pool takes them: spread evenly, across the towers too. It is
        # the ranking of the dynamic preload reversed (that preload keeps a prefix of its ranking, which changes with the workloads, e.g. the
        # prompts and the decoding of an LLM): the first blocks of the pool stay the same whatever the blocks kept in VRAM.
        from .auto_preload import ranked_blocks
        preloaded = self._kept_blocks(model_id).union(self._rare_blocks(model_id))
        cached = self.pool_ranked.get(model_id)
        if cached is None or cached[0] != preloaded: # the blocks kept in VRAM: those of a fixed budget, or of the dynamic preload
            plan = None if self.auto_preload is None else self.auto_preload.plans.get(model_id)
            if plan is None:
                towers = []
                for tower_name in self.towers_per_model.get(model_id) or ():
                    prefix = model_id + "/" + tower_name
                    floors = sorted((int(entry[len(prefix):]), entry[len(model_id) + 1:]) for entry in self.blocks_of_modules_sizes if entry.startswith(prefix) and entry[len(prefix):].isdigit())
                    towers.append([(name, self.blocks_of_modules_sizes[model_id + "/" + name]) for _, name in floors])
                ranking = ranked_blocks(towers)
            else:
                ranking = plan.ranking[len(plan.others):]  # the blocks outside the towers come first in _pool_others
            cached = self.pool_ranked[model_id] = (preloaded, [model_id + "/" + name for name in reversed(ranking) if name not in preloaded])
        return cached[1]

    def _pool_others(self, model_id):
        # the blocks of a model out of VRAM outside its towers (e.g. a final layer), transferred at each pass like those of the towers: the
        # pinned pool takes them first, outside the limit of cpuCompute (which computes blocks of the towers only)
        preloaded = self._kept_blocks(model_id).union(self._rare_blocks(model_id))
        cached = self.pool_others.get(model_id)
        if cached is None or cached[0] != preloaded:
            towers = builtins.tuple(model_id + "/" + name for name in self.towers_per_model.get(model_id) or ())
            cached = self.pool_others[model_id] = (preloaded, [entry for entry in self.blocks_of_modules if entry.startswith(model_id + "/") and not entry.startswith(towers)
                                                                     and entry.split("/", 1)[1] not in preloaded])
        return cached[1]

    def _pool_limit(self, model_id):
        # how many of its blocks out of VRAM the pinned pool may take for a model: all (None), or those cpuCompute's short calls stream
        return self.pool_limits.get(model_id, 0) if model_id in self.cpu_compute else None

    def _pool_wanted(self, model_id):
        """The blocks of a running model that the pinned pool may take: those it has, and those of its towers out of VRAM (or planned to be),
        spread evenly over its pass with those it has, as many as the reserved RAM left holds (at most _pool_limit of them)."""
        if model_id not in self.pool_models:
            return ()
        auto = None if self.auto_preload is None else self.auto_preload.plans.get(model_id)
        planned = auto is not None and self.auto_preload.planning(model_id)
        if auto is not None and (auto.measuring or auto.pending) and not planned:
            return ()
        limit, admits = self._pool_limit(model_id), self._pool_admits(model_id)
        target = self.auto_preload.pin_target(model_id) if planned and limit is None else None
        key = (self._kept_blocks(model_id), limit, _pool.epoch, _pool.full, admits, target)
        cached = self.pool_wanted.get(model_id)
        if cached is None or cached[0] != key:
            ranked, others = self._pool_ranked(model_id), self._pool_others(model_id)
            wanted = {entry for entry in others + ranked if _pool.involved(self, entry)}
            room, short = pinned.room(self.max_reservable_memory) - _pool.reserved(), 0
            candidates = [entry for entry in others + ranked[:limit] if admits and not _pool.full and entry not in wanted and self.needs_staging(entry)] # a block pinned for good needs no entry
            if planned and limit is None:
                sizes = {entry: self._pool_plan(entry).nbytes for entry in candidates}
                left = room - builtins.sum(sizes[entry] for entry in others if entry in sizes)
                tower = [entry for entry in ranked if entry in sizes]
                if target is not None:
                    held = builtins.sum(self.blocks_of_modules_sizes[entry] for entry in ranked if entry in wanted)
                    left = builtins.min(left, builtins.max(0, target - held))
                    # The reverse preload ranking is already interleaved. Take
                    # its prefix so later VRAM growth consumes pageable blocks first.
                    candidates = [entry for entry in others if entry in sizes]
                    for entry in tower:
                        if sizes[entry] <= left:
                            candidates.append(entry)
                            left -= sizes[entry]
                elif builtins.sum(sizes[entry] for entry in tower) > left: # the others, then an even share of the towers' blocks
                    candidates = [entry for entry in others if entry in sizes] + _spread_share(self._run_order(model_id, [entry for entry in ranked if entry in sizes or entry in wanted]), sizes, left, wanted)
                    short += builtins.sum(sizes[entry] for entry in tower if entry not in candidates)
            for entry in candidates:
                size = self._pool_plan(entry).nbytes
                if size <= room:
                    wanted.add(entry)
                    room -= size
                else:
                    short += size
            if short: # left out for room: reclaimed at the next block transfer if idle models of other objects hold some (_pool.reclaim_for)
                with _pool.guard:
                    _pool.shortfalls[self] = _pool.shortfalls.get(self, 0) + short
            cached = self.pool_wanted[model_id] = (key, wanted)
        return cached[1]

    def _pool_admits(self, model_id):
        # whether new blocks of a model may enter the pinned pool: its _mm_pinned_pool, read at each load and block so that it may change at
        # run time (profile() sets the defaults of its models)
        return getattr(self.models[model_id], "_mm_pinned_pool", True)

    def _pool_need(self, model_id):
        # bytes the pinned pool may lock for the blocks of a model out of VRAM: those it does not hold yet, and all of them with those that its plan
        # keeps in VRAM, whatever the workload (only those it holds when it may not take more)
        need = whole = 0
        if model_id in self.pool_models:
            admits = self._pool_admits(model_id)
            target = self.auto_preload.pin_target(model_id) if self.auto_preload is not None and self.auto_preload.planning(model_id) else None
            tower = self._pool_ranked(model_id)[:self._pool_limit(model_id)]
            tower_held = tower_need = 0
            others = self._pool_others(model_id)
            for index, entry in enumerate(others + tower):
                held = _pool.entry(self, entry)
                if held is not None:
                    whole += held.nbytes
                    if index >= builtins.len(others):
                        tower_held += held.nbytes
                elif admits and self.needs_staging(entry): # not pinned for good
                    size = self._pool_plan(entry).nbytes
                    whole += size
                    if index >= builtins.len(others):
                        if _pool.involved(self, entry):
                            tower_held += size
                        else:
                            tower_need += size
                    elif not _pool.involved(self, entry):
                        need += size
            need += tower_need if target is None else builtins.min(tower_need, builtins.max(0, target - tower_held))
            if admits and self._pool_limit(model_id) is None:
                whole += builtins.sum(self.blocks_of_modules_sizes.get(model_id + "/" + name, 0) for name in self._kept_blocks(model_id).difference(self.preloaded_blocks_per_model[model_id]))
            if admits and model_id in self.expert_residency: # the experts it streams, once it streamed some
                held, short = self.expert_residency[model_id].pool_bytes()
                whole, need = whole + held + short, need + short
        return need, whole

    def _pool_plan(self, entry_name):
        # how a block enters the pinned pool, for its current layout
        items, layout, _ = self._block_items(entry_name)
        plan = self.pool_plans.get(entry_name)
        if plan is None or plan.layout is not layout:
            plan = self.pool_plans[entry_name] = _PinnedPool.plan(items, layout)
        return plan

    def _on_drive(self, entry_name):
        # whether a block must be read from its drive: read once, into its pinned entry
        pages = self._view_pages(entry_name)
        if not pages:
            return False
        start, end = builtins.max(pages, key=lambda span: span[1] - span[0])
        return builtins.bool(read_ahead.disk_runs(start, builtins.min(end - start, 4 * read_ahead.COLD_SEGMENT)))

    def _pool_reads_drive(self, entry_name):
        # whether the pinned pool fills a block's entry by reading its checkpoint file itself (read_ahead: a registered view, read by its
        # drive directly or through the file cache by buffered reads), for its current plan and reads mode
        plan, mode = self._pool_plan(entry_name), (read_ahead.direct_mode(), read_ahead.cached_reads())
        found = self.pool_direct.get(entry_name)
        if found is None or found[0] is not plan or found[1] != mode:
            found = self.pool_direct[entry_name] = (plan, mode, builtins.any(read_ahead.direct_source(src, size, True) is not None or mode[1] and read_ahead.file_source(src, size) is not None
                                                                              for src, size, _, _ in plan.runs))
        return found[2]

    def _plan_cached(self, model_id, ring=0):
        """Direct reads in an automatic mode on a GPU with its own memory, when model_id loads: which of its weights with no reserved RAM behind
        them the file cache keeps until their next read (the next pass of a streamed block, the next load of what stays in VRAM). Those are
        read through the mapping, which leaves them in the cache; the others are read by the drive itself at each use and never enter it,
        so that a pass larger than the RAM left no longer pushes every block out before its next read. As many as fit in the RAM available
        above POOL_RAM_FLOOR (the model's mapped pages in the working set count as available: they are that cache) once the pinned pool, the
        buffers pinned ahead and a staging ring to make (ring) have taken theirs: the blocks out of VRAM first, in the order the pinned pool
        takes them (spread evenly), then those kept in VRAM and the base, read once per load. The latter can give room
        to streamed experts once their placement is known at the first long pass (Residency._file_banks)."""
        if self.auto_preload is not None and self.auto_preload.planning(model_id):
            self.auto_preload.plans[model_id].placed_pins = self.auto_preload.pin_target(model_id)
        self.cached_blocks.pop(model_id, None)
        read_ahead.set_cache_kept((id(self), model_id), ())
        if model_id in self.expert_residency:
            self.expert_residency[model_id].cache_plan = None  # its experts are planned again at their first long pass (Residency._file_banks)
        if self.in_place or read_ahead.direct_mode() != "auto":
            return
        prefix, takes = model_id + "/", self._pool_wanted(model_id)
        reserved = ring + builtins.sum(self._pool_plan(entry).nbytes for entry in takes if _pool.entry(self, entry) is None)
        reserved += builtins.sum(record.nbytes for entry, records in self.pins_ahead.items() if entry == model_id or entry.startswith(prefix) for record in records)
        streamed, kept_names = self._pool_others(model_id) + self._pool_ranked(model_id), self._kept_blocks(model_id)
        order = [entry for entry in streamed + self._run_order(model_id, [prefix + name for name in kept_names.union(self._rare_blocks(model_id))]) + [model_id]
                 if entry in self.blocks_of_modules and entry not in takes and entry not in self.pins_ahead and entry not in self.pin_jobs and self.needs_staging(entry)]
        pages = {entry: self._view_pages(entry) for entry in order}
        sizes = {entry: builtins.sum(end - start for start, end in spans) for entry, spans in pages.items()}
        floor = _stream_floor(self, model_id)
        room = lambda: psutil.virtual_memory().available + read_ahead.resident_bytes([span for spans in pages.values() for span in spans]) - floor - reserved
        if room() < builtins.sum(sizes.values()):
            # short: the checkpoint pages its other models that do not run keep in the working set (a text encoder, read once per
            # generation) go to the standby list first, where they count as available and give way to this model's
            for other in self.models:
                if other != model_id and self.idle(other) and other not in self.pages_dropped:
                    _drop_mapped_pages([span for entry in self.blocks_of_modules if entry == other or entry.startswith(other + "/") for span in self._mapped_pages(entry)])
                    self.pages_dropped.add(other)
        room = room()
        streamed = self._run_order(model_id, [entry for entry in streamed if sizes.get(entry)])
        if builtins.sum(sizes[entry] for entry in streamed) > room and self.auto_preload is not None and self.auto_preload.planning(model_id): # those that the file cache keeps spread evenly among those that the drive reads
            kept_streamed = _spread_share(streamed, sizes, room)
            order = kept_streamed + [entry for entry in order if entry not in kept_streamed]
        cached = self.cached_blocks[model_id] = {}
        for entry in order:
            if 0 < sizes[entry] <= room:
                start, end = builtins.max(pages[entry], key=lambda span: span[1] - span[0])
                cached[entry] = [0, (start, builtins.min(end, start + 4 * read_ahead.COLD_SEGMENT))]
                room -= sizes[entry]
        if read_ahead.cache_first():
            # what reserved RAM keeps (the pinned pool's entries to fill, the buffers pinned ahead) is read through the file cache too, as far
            # as the RAM left can keep it there beside its locked copy: its next load after a release (another model took the reserved RAM,
            # the program started again) then finds it in RAM, as with direct reads off; the drive itself reads the rest
            kept = []
            for entry in [*takes, *(entry for entry in self.pins_ahead if entry == model_id or entry.startswith(prefix))]:
                spans = self._view_pages(entry) if entry in self.blocks_of_modules else []
                size = builtins.sum(end - start for start, end in spans)
                if 0 < size <= room:
                    kept += spans
                    room -= size
            read_ahead.set_cache_kept((id(self), model_id), kept)
        left = [entry for entry in order if sizes[entry] and entry not in cached]
        report = (builtins.len(cached), builtins.len(left))
        if left and self.verboseLevel >= 1 and self.cache_reports.get(model_id) != report:
            start, end = builtins.max(pages[left[0]], key=lambda span: span[1] - span[0])
            if read_ahead.direct_source(start, end - start, True) is not None:
                tqdm.write(f"RAM is short to keep '{model_id}' in the file cache: {report[0]} of its {builtins.sum(report)} parts read from its checkpoint stay there "
                           f"({builtins.sum(sizes[entry] for entry in cached) / ONE_MB:0.0f} MB), the drive reads the {report[1]} others straight to the GPU at each use")
        self.cache_reports[model_id] = report
        if self.verboseLevel >= 2:
            from . import plan_report
            plan_report.blocks(self, model_id, floor, takes, left)

    def _preload_cache(self, model_id, pages):
        """Cache entries useful only at the next load, in the order to give them up. Keep the reservation for
        ordinary blocks that still stream, including those outside the towers and infrequently used blocks."""
        # The expert stream can start before the first block opens its cycle.
        # At that point the load plan already knows which blocks will stay.
        planned = self._kept_blocks(model_id)
        return {entry: builtins.sum(end - start for start, end in pages[entry])
                for entry in reversed(pages)
                if entry == model_id or entry[len(model_id) + 1:] in planned or self._kept_in_vram(model_id, entry[len(model_id) + 1:])}

    def _direct(self, model_id, entry_name):
        # whether the parts of a base or block that are not in RAM are read by the drive itself (read_ahead) on their way to VRAM, rather
        # than through the mapping: always on a GPU sharing the system's memory; otherwise by the direct reads mode: always, or (auto) what
        # the file cache does not keep until its next read (_plan_cached)
        if self.in_place:
            return True
        mode = read_ahead.direct_mode()
        cached = self.cached_blocks.get(model_id) if mode == "auto" else None
        return mode == "always" if cached is None else entry_name not in cached

    def _mapped(self, model_id, entry_name):
        # whether a copy of a base or block towards VRAM takes from its mapping what is in RAM, which keeps those pages in the working set,
        # the fastest source of a block read again at every pass, rather than read it through the file cache (buffered reads, which leave
        # the working set alone): the streamed blocks of the cached subset (_plan_cached) of a model that runs many passes. Everything
        # where buffered reads are not in use (read_ahead.cached_reads) and on Linux, where the pages of a mapping are the file cache's
        # (read_ahead.warm_mapped); nothing with the test switch that forbids mapped copies
        if not read_ahead.mapped_copies():
            return False
        if read_ahead.warm_mapped() or not read_ahead.cached_reads():
            return True
        cached = self.cached_blocks.get(model_id)
        return (cached is not None and entry_name in cached and entry_name != model_id and not self._kept_in_vram(model_id, entry_name[len(model_id) + 1:])
                and getattr(self.models[model_id], "_mm_pinned_pool", model_id not in ONCE_PER_GENERATION_MODELS))

    def _reads_drive(self, model_id, entry_name):
        """_direct for a copy being issued: a base or block of the cached subset is counted, and leaves the subset when, copied before since
        its model's load, it is no longer in RAM: the file cache does not keep it, the drive reads it from now on until that model's next
        load."""
        if self._direct(model_id, entry_name):
            return True
        cached = self.cached_blocks.get(model_id)
        if cached is None:
            return False
        record = cached[entry_name]
        if record[0] and read_ahead.disk_runs(record[1][0], record[1][1] - record[1][0]):
            del cached[entry_name]
            return True
        record[0] += 1
        return False

    def _drops_pages(self, model_id):
        # whether the checkpoint pages read for a model's transfers leave the working set at once, available to the other models rather than
        # counted as used until Windows trims them: a model that runs once or twice per generation (a text encoder, a VAE; kept out of the
        # pinned pool; pinned memory has none), when keeping all its pages could bring the available RAM under POOL_RAM_FLOOR. Dropping costs
        # about 75 ms per GiB, as much as Windows' own trimming under pressure: with RAM to spare the pages stay, for nothing
        if not (DROP_ONCE_PER_GENERATION_PAGES and not getattr(self.models[model_id], "_mm_pinned_pool", model_id not in ONCE_PER_GENERATION_MODELS)):
            return False
        mapped = self._mapped_bytes(model_id)
        return mapped > 0 and psutil.virtual_memory().available < POOL_RAM_FLOOR + mapped

    def _read_later(self):
        # the CPU tensors it may still read: its models' weights, the CPU copies its transfers read (those of a model in VRAM included) and
        # the views of the file that its freed pinned buffers are filled again from
        for model in self.models.values():
            yield from model.parameters()
            yield from model.buffers()
            yield from (source for record in getattr(model, "_mm_pinned_buffers", ()) for item in record.items for source in item[3])
        yield from (p for params in self.blocks_of_modules.values() for _, _, p, _, _ in params)

    def _mapped_bytes(self, model_id):
        # the bytes of the checkpoint pages of all the blocks of a model
        mapped = self.mapped_bytes.get(model_id)
        if mapped is None:
            mapped = self.mapped_bytes[model_id] = builtins.sum(end - start for entry in self.blocks_of_modules if entry.split("/", 1)[0] == model_id for start, end in self._mapped_pages(entry))
        return mapped

    def _mapped_pages(self, entry_name):
        # the pages of a block's tensors mapped from a checkpoint file, for its current layout
        items, layout, _ = self._block_items(entry_name)
        found = self.mapped_pages.get(entry_name)
        if found is None or found[0] is not layout:
            found = self.mapped_pages[entry_name] = (layout, _mapped_pages([(leaf.data_ptr(), leaf.numel() * leaf.element_size()) for _, t in items for leaf in _staging_leaves(t)]))
        return found[1]

    def _view_pages(self, entry_name):
        # the page ranges of a block's tensors that lie in a checkpoint view whose weights may be read from their file (read_ahead.in_view):
        # what the file cache holds of the block when it keeps it. Windows: among its mapped pages (those _drop_mapped_pages drops);
        # elsewhere no page is ever dropped, and they are found here
        if os.name == "nt":
            return [span for span in self._mapped_pages(entry_name) if read_ahead.in_view(span[0])]
        ranges = []
        for pointer, nbytes in sorted((leaf.data_ptr(), leaf.numel() * leaf.element_size()) for _, t in self._block_items(entry_name)[0] for leaf in _staging_leaves(t)):
            if nbytes and read_ahead.in_view(pointer):
                start, end = pointer // PAGE_SIZE * PAGE_SIZE, (pointer + nbytes + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE
                if ranges and start <= ranges[-1][1]:
                    ranges[-1][1] = builtins.max(ranges[-1][1], end)
                else:
                    ranges.append([start, end])
        return [(start, end) for start, end in ranges]

    def _pool_leaves(self, entry_name):
        # the plain tensors of a block as they are now, as (address, bytes)
        return {(leaf.data_ptr(), leaf.numel() * leaf.element_size()) for _, _, p, _, tied in self.blocks_of_modules.get(entry_name, ()) if tied is None
                for leaf in _staging_leaves(p.data if type(p) is torch.nn.Parameter else p) or ()}

    def pool_experts(self, model_id, entry_name, nbytes, fill, leave=None, added=None, block=None, flags=0):
        # a batch of experts that streams enters the pinned pool like a block (Residency): the future of its entry, None if the pool takes no more until the next quiet point.
        # leave, added, block, flags: see _PoolPlan
        if not self._pool_admits(model_id) or _pool.full:
            return None
        size = (nbytes + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE
        return _pool.prepare(self, model_id, entry_name, _PoolPlan(None, [], [], None, size, [(0, 0, nbytes)], size, (), (), fill, leave, added, block, flags))

    def pool_source(self, entry_name):
        # the locked copy of a batch of experts, None once it left the pool
        entry = _pool.entry(self, entry_name)
        return None if entry is None else entry.sources[0][1]

    def _pin_models(self, listed, smart_pinning, partial_pinning, pinned_peft_lora, perc_reserved_mem_max, max_reservable_memory, verboseLevel, loading_callback, cpu_pinning=None):
        # Reserved RAM is shared by the models: the staging ring first if swapped blocks will not be pinned, then the models to pin in the order
        # of the pipe: first the blocks they swap at each step (spread evenly if they do not all fit), then the blocks they preload in VRAM,
        # then their parameters out of blocks, which cross once per load; last, with smart_pinning n > 0, 1/n of the swapped blocks of the
        # other models, a minimum for models that are not to be pinned. A model loaded whole is pinned up to the reserved RAM left.
        todo = [model_id for model_id in self.models if not hasattr(self.models[model_id], "_already_pinned")]
        tensors = {entry: [p for _, _, p, _, tied in params if tied is None] for entry, params in self.blocks_of_modules.items() if entry.split("/", 1)[0] in todo}
        sizes = {entry: builtins.sum(builtins.sum(_leaf_sizes(p)) for p in ts) for entry, ts in tensors.items()}
        _pool.make_room(self, None, builtins.sum(size for entry, size in sizes.items() if listed[entry.split("/", 1)[0]])) # pinning for good comes first
        def entries(model_id, kind):
            blocks = [entry for entry in tensors if entry.startswith(model_id + "/")]
            if kind == "base":
                return [model_id] if model_id in tensors and not (partial_pinning and blocks) else []
            if kind == "towers": # cpuCompute: the blocks of its towers, kept in VRAM or not (the automatic preload keeps the others first)
                return [entry for entry, _ in self.cpu_compute_entries.get(model_id, ()) if entry in tensors]
            return [entry for entry in blocks if (entry.split("/", 1)[1] in self.preloaded_blocks_per_model[model_id]) == (kind == "preloaded")]
        steps = [(model_id, kind, 1) for kind in ("swapped", "preloaded", "base") for model_id in todo if listed[model_id]]
        if smart_pinning:
            steps += [(model_id, "swapped", 1 / smart_pinning) for model_id in todo if not listed[model_id]]
        steps += [(model_id, "towers", share) for model_id, share in (cpu_pinning or {}).items() if model_id in todo and not listed[model_id] and share > 0]
        def plan(budget):
            ranks, taken = {model_id: {} for model_id in todo}, set()
            for rank, (model_id, kind, share) in enumerate(steps):
                kind_entries = entries(model_id, kind)
                need = builtins.sum(sizes[entry] for entry in kind_entries) * share
                whole = kind == "base" and not any(entry.startswith(model_id + "/") for entry in tensors) # pinned as far as it fits, in order
                ratio = share if need == 0 or whole or need <= budget else max(0, share * budget / need)
                chosen = []
                for entry in _spread(kind_entries, ratio):
                    if not whole and sizes[entry] > budget:
                        continue
                    budget = max(0, budget - sizes[entry])
                    taken.add(entry)
                    chosen.append(entry)
                for position, entry in enumerate(_evenly(chosen)): # a rank per block: (step, position)
                    ranks[model_id].update((id(p), (rank, position)) for p in tensors[entry])
            return ranks, taken
        ranks, taken = plan(pinned.room(max_reservable_memory))
        # the blocks of the models of the pinned pool cross a staging ring only until they enter it: made when they need one (ring_on_demand)
        # An empty block (including one with only tied weights) has nothing to stage. It cannot size a ring.
        left = [entry for model_id in todo if (listed[model_id] or smart_pinning is not None) and model_id not in self.pool_models
                for entry in entries(model_id, "swapped") if entry not in taken and sizes[entry]]
        # sized for the blocks of the towers, the ring takes RAM first so that pinning cannot leave it none; on a shared-memory GPU the blocks
        # go to VRAM first: a ring is made only when one streams (ring_on_demand)
        if left and self.async_transfers and not self.in_place:
            towers = tuple(model_id + "/" + name for model_id in todo for name in self.towers_per_model[model_id])
            bounds = [builtins.sum(size + RING_RUN_GAP + 1 for p in tensors[entry] for size in _leaf_sizes(p)) for entry in ([entry for entry in left if entry.startswith(towers)] or left)]
            self._create_ring(max(bounds), max_reservable_memory, verboseLevel)
            ranks, taken = plan(pinned.room(max_reservable_memory))
        for model_id in self.models:
            if model_id not in todo and listed[model_id] and verboseLevel >= 1:
                print(f"Model '{model_id}' already pinned to reserved memory")
        first_rank = {model_id: min(model_ranks.values()) for model_id, model_ranks in ranks.items() if model_ranks}
        for model_id in sorted(first_rank, key=first_rank.get):
            swapped = entries(model_id, "swapped")
            pinned_swapped = [entry for entry in swapped if entry in taken]
            if listed[model_id] and len(pinned_swapped) < len(swapped) and verboseLevel >= 1:
                print(f"Reserved RAM is short for '{model_id}': {len(pinned_swapped)} of its {len(swapped)} blocks processed at each step are pinned, spread evenly, the staging ring takes the others. You may increase 'perc_reserved_mem_max' above {perc_reserved_mem_max:0.2f} to pin more.")
            partial = any(entry not in taken for entry in swapped + entries(model_id, "preloaded") + entries(model_id, "base"))
            defer = self._pins_ahead()
            if defer and loading_callback is not None: # nothing is copied now: a phase without a count, instead of a pinning phase
                loading_callback.report("Planning Reserved RAM", 0, 0, model_id)
            _pin_to_memory(self.models[model_id], model_id, partialPinning = partial, pinnedPEFTLora = pinned_peft_lora, perc_reserved_mem_max = perc_reserved_mem_max, verboseLevel = verboseLevel, loading_callback = loading_callback, ranks = ranks[model_id], defer = defer)
            if defer:
                self._index_pins_ahead(model_id)

    def _create_ring(self, largest, max_reservable_memory, verboseLevel):
        # the staging ring of the swapped blocks that are not pinned: RING_DEFAULT_BLOCKS of the largest of them, two in a shortage of reserved RAM
        _pool.make_room(self, None, ring=RING_DEFAULT_BLOCKS * largest) # the pinned pool's entries and buffers of models that do not run make room for it
        # the pinned pool cannot hold all the blocks streamed: a block beyond those loaded ahead with the one running costs it one, for nothing
        # (fewer would leave a block loaded ahead out of the ring, its tensors moved one by one)
        running = [model_id for model_id in self.active_models_ids if model_id in self.pool_models and not self.idle(model_id) and self.auto_preload is not None and self.auto_preload.planning(model_id)]             if RING_TWO_WHEN_SHORT and max_reservable_memory > 0 else ()
        short = builtins.any(self._pool_need(model_id)[0] + RING_DEFAULT_BLOCKS * largest > pinned.room(self.max_reservable_memory) - _pool.reserved() for model_id in running)
        for blocks in (builtins.max(2, *(self.pipelined_window(model_id) + 1 for model_id in running)),) if short else (RING_DEFAULT_BLOCKS, 2):
            size = blocks * largest
            if max_reservable_memory > 0 and pinned.total_bytes + size > max_reservable_memory: # (locked bytes only: the ring comes before the blocks still to pin, whose last ranked then give way)
                continue
            try:
                self.ring = _StagingRing(size)
            except RuntimeError:
                continue
            self.ring_check, self.ring_block = None, largest
            if verboseLevel >= 1:
                tqdm.write(f"Staging ring of {size/ONE_MB:0.1f} MB for the blocks that are not pinned (largest {largest/ONE_MB:0.1f} MB)")
            return
        tqdm.write(f"Unable to lock {2 * largest/ONE_MB:0.1f} MB of RAM for a staging ring: the blocks that are not pinned will use the slower staged transfers")

    def _ring_for_streaming(self, model_id):
        # The blocks of a model were all kept in VRAM when its profile was made, and some of them stream now (released by a dynamic
        # preload), or a block of a model of the pinned pool is not in it: the staging ring that smartPinning gives the blocks left unpinned,
        # made at their first transfer. Refused (the reserved RAM held by models that run), it is tried again after the next quiet point,
        # where the idle models give their reserved RAM (_create_ring)
        if self.ring_refused == _pool.epoch:
            return
        reservable, verbose = self.ring_on_demand
        largest = builtins.max(self._ring_bound(model_id), self.ring_floor)
        if largest:
            self._create_ring(largest, reservable, verbose)
            if self.ring is None:
                self.ring_refused = _pool.epoch
                return
            self.prefetch_windows.pop(model_id, None)
        self.ring_on_demand = None

    def _needs_ring(self, model_id, entry_name):
        # whether a block, or one transferred ahead with it, has to be staged: without a ring, its tensors would be moved one by one, at new
        # addresses at each transfer (their CUDA graphs captured again)
        stages = lambda entry: self.needs_staging(entry) and self._block_items(entry)[2] is None and not self._promised(entry) # (pinned at its first run: no ring for it)
        if stages(entry_name):
            return True
        kept, rare = self.preloaded_blocks_per_model[model_id], self._rare_blocks(model_id)
        short, streamed = self.cpu_short.get(model_id, False), self.cpu_streamed.get(model_id, ())
        entry, seen, window = entry_name, {entry_name}, self.model_prefetch_window(model_id)
        while window > 0: # those _load_pipelined transfers ahead: neither kept in VRAM nor computed by the CPU
            entry = self._next_block(entry)[0]
            if entry is None or entry in seen:
                break
            seen.add(entry)
            name = entry.split("/", 1)[1]
            if short and entry not in streamed or name in kept or not self.blocks_of_modules_sizes[entry]:
                continue
            if name not in rare and stages(entry):
                return True
            window -= 1
        return False

    def _ring_bound(self, model_id):
        # the room the largest block of a model's towers takes in the staging ring, 0 without towers
        bounds = self.ring_bounds.get(model_id)
        if bounds is None:
            towers = builtins.tuple(model_id + "/" + name for name in self.towers_per_model.get(model_id) or ())
            bounds = self.ring_bounds[model_id] = {entry: builtins.sum(size + RING_RUN_GAP + 1 for _, _, p, _, tied in self.blocks_of_modules[entry] if tied is None for size in _leaf_sizes(p))
                                                   for entry in self.blocks_of_modules if towers and entry.startswith(towers)}
        kept = self._kept_blocks(model_id) if model_id in self.pool_models else () # the blocks of a pool model in VRAM never cross it
        return builtins.max((bound for entry, bound in bounds.items() if entry[len(model_id) + 1:] not in kept), default=0) or builtins.max(bounds.values(), default=0)

    def _ring_unused(self):
        # every block out of VRAM of the running models is pinned for good or in the pinned pool, none being prepared: the staging ring has
        # nothing left to stage (checked again when an entry comes or leaves, or the blocks kept in VRAM change)
        if self.ring.jobs or _pool.pending:
            return False
        running = [model_id for model_id in self.active_models_ids if not self.idle(model_id)]
        key = (_pool.version, builtins.tuple((model_id, builtins.frozenset(self.preloaded_blocks_per_model[model_id]), self._rare_blocks(model_id)) for model_id in running))
        if self.ring_check is None or self.ring_check[0] != key:
            active = builtins.tuple(model_id + "/" for model_id in running)
            self.ring_check = (key, not builtins.any(self.needs_staging(entry) and self._block_items(entry)[2] is None for entry in self.blocks_of_modules
                                                     if entry.startswith(active) and entry.split("/", 1)[1] not in self.preloaded_blocks_per_model[entry.split("/", 1)[0]]
                                                     and entry.split("/", 1)[1] not in self._rare_blocks(entry.split("/", 1)[0])))
        return self.ring_check[1]

    def _release_ring(self, on_demand=False):
        # on_demand: a staging ring is made again when a block needs one (the blocks of the pinned pool, out of it)
        if self.ring is not None:
            self.ring.close()
            self.ring = None
            if on_demand:
                self.ring_on_demand = (self.max_reservable_memory, self.verboseLevel)

    def is_main_waiting(self):
        return self.main_waiting

    def _staging_counts(self):
        # verbose 2: what the stager did since the last call (a block's line, a model's load)
        counts, seen = self.stager.counts, getattr(self, "counts_seen", [0, 0, 0])
        self.counts_seen = builtins.list(counts)
        direct, copied, parallel = (now - before for now, before in builtins.zip(counts, seen))
        if not direct and not copied:
            return ""
        return f"; staged since the last line: {direct / ONE_MB:0.0f} MB read by the drive into the slots, {copied / ONE_MB:0.0f} MB copied from RAM or the file cache ({parallel / ONE_MB:0.0f} MB of it on several threads)"

    def _wait_staged(self, future):
        # the event of a block staged by the prefetch thread, waited for: meanwhile the thread copies with several threads, as in
        # wait_prefetch (one thread copying from the file cache: 2-3 GB/s, a 465 MB block in 220 ms)
        self.main_waiting = True
        try:
            return memory_pressure.wait(future)
        finally:
            self.main_waiting = False

    def can_model_be_cotenant(self, model_id):
        potential_cotenants = self.cotenants_map.get(model_id) or ()
        if potential_cotenants == "*":
            return True
        for existing in self.active_models_ids:
            if existing not in potential_cotenants and self.cotenants_map.get(existing) != "*":
                return False
        return True

    def _include_parent_loras(self, modules, data):
        """Include a factorized projection's adapter when its declared child belongs to this block."""
        for child in self.lora_parents.keys() & modules.keys():
            parent = self.lora_parents[child]
            if table := data.get(parent):
                modules[parent] = table

    def _move_loras(self, loras_active_adapters, loras_modules, to_GPU, model=None, skip_idle=False, mapped=None):
        # skip_idle: a swapped block leaves out the adapters scaled to 0 for the current step; _ensure_loras completes it before it runs.
        # mapped: whether the factors still on their file's mapping are copied from it (their block's choice: _mapped; None: only where
        # buffered reads are not in use), else read through the file cache as the weights of their block are (the stager)
        if self.lora_parents and model is not None:
            self._include_parent_loras(loras_modules, model._loras_model_data)
        if mapped is None:
            mapped = read_ahead.warm_mapped() or not read_ahead.cached_reads()
        if not to_GPU:
            for lora_module in loras_modules.values():
                for key in [key for key in lora_module if key.endswith("_GPU")]:
                    del lora_module[key]
            return
        idle = {adapter for adapter in loras_active_adapters if self._get_lora_scaling(model._loras_scaling, model, adapter) == 0} if skip_idle else ()
        if idle:  # a model's own adapter is off outside its rows, whatever the step: it goes with its blocks as an adapter at its multiplier
            idle -= (getattr(model, "_loras_internal", None) or {}).keys()
        shortcuts = getattr(model, "_loras_model_shortcuts", None) if model is not None else None
        tensor_cache = {}
        alias_cache = {}

        def _move_tensor(item):
            if item is None:
                return None
            if torch.is_tensor(item):
                ref = _get_tensor_ref(item)
                moved = tensor_cache.get(ref, None)
                if moved is None:
                    moved = item if item.is_cuda else self.stager.to_gpu(item, mapped=mapped)
                    tensor_cache[ref] = moved
                return moved
            return item

        def _resolve_alias(value, adapter):
            if not isinstance(value, str):
                return _move_tensor(value)
            cache_key = (adapter, value)
            cached = alias_cache.get(cache_key, None)
            if cached is not None:
                return cached
            while isinstance(value, str):
                target, slot = value.rsplit("#", 1)
                value = shortcuts[target][adapter][int(slot)]
            resolved = _move_tensor(value)
            alias_cache[cache_key] = resolved
            return resolved

        def _factor_source(value, adapter):
            while isinstance(value, str):
                target, slot = value.rsplit("#", 1)
                value = shortcuts[target][adapter][int(slot)]
            return value

        def _joined_copy(factors):
            # filled range by range from the factors in RAM: no second copy of them in VRAM
            joined = torch.empty((builtins.sum(factor.shape[0] for factor in factors), factors[0].shape[1]), dtype=factors[0].dtype, device="cuda")
            start = 0
            for factor in factors:
                if factor.is_cuda:
                    joined[start:start + factor.shape[0]].copy_(factor, non_blocking=True)
                else:
                    self.stager.to_gpu(factor, out=joined[start:start + factor.shape[0]], mapped=mapped)
                start += factor.shape[0]
            return joined

        joined_inputs = {}
        for _, lora_module in loras_modules.items():
            for adapter in loras_active_adapters:
                lora_data = lora_module.get(adapter, None)
                key = adapter + '_GPU'
                if lora_data is None or key in lora_module or adapter in idle and _plain_lora(lora_data):
                    continue
                moved_data = list(lora_data)
                for i in range(min(4, len(moved_data))):
                    moved_data[i] = None if i < 2 and lora_data[5].get("joined") else _resolve_alias(moved_data[i], adapter)
                lora_module[key] = moved_data
            names = [adapter for adapter in loras_active_adapters if adapter + '_GPU' in lora_module and lora_module[adapter][5].get("joined")]
            current = lora_module.get("joined_full_GPU") or lora_module.get("joined_GPU")
            if names and (current is None or builtins.list(current[5]["ranges"]) != names):
                inputs, outputs = [_factor_source(lora_module[adapter][0], adapter) for adapter in names], [lora_module[adapter][1] for adapter in names]
                input_key = builtins.tuple(id(factor) for factor in inputs)
                joined_input = joined_inputs.get(input_key, None)  # q, k and v of LoRAs on a fused projection share their input factors
                if joined_input is None:
                    joined_input = joined_inputs[input_key] = _joined_copy(inputs)
                ranges, start = {}, 0
                for adapter, factor in zip(names, outputs):
                    ranges[adapter] = (start, start + factor.shape[0])
                    start += factor.shape[0]
                packed = [joined_input, _joined_copy(outputs), None, None, 1., {"type": "joined", "ranges": ranges}]
                if len(names) > 1:
                    lora_module["joined_full_GPU"] = packed
                    packed = _joined_view(packed, getattr(model, "_loras_single", None), joined_inputs)
                else:
                    lora_module.pop("joined_full_GPU", None)
                lora_module["joined_GPU"] = packed

    def _graph_weight_tensors(self, model, module, named=False):
        """The CUDA tensors a block reads besides its arguments and LoRA copies: its parameters and buffers (their quantized parts and the
        tensors cached on them, e.g. converted scales), and the placement's expert pointer tables. named: (name, tensor) pairs, the name the
        same for the tensor of the same role wherever the block is loaded (graph relocation)."""
        from .experts import ExpertBank
        # Weight-only Quanto linears still register two dummy scalars. A packed pair of GEMM
        # dimensions can coincide with their address and prevent relocation of a joined LoRA.
        # Only omit them for blocks which never read these buffers outside the linear itself.
        unused = set() if type(module).__dict__.get("cuda_graph_skip_unused_scales", False) else None
        for path, submodule in module.named_modules():
            if isinstance(submodule, ExpertBank):
                for index, table in enumerate(submodule.graph_pointer_tables()):
                    yield ((path, "experts", index), table) if named else table
            if (unused is not None and type(submodule) in (QLinear, QLinearQuantoRouter)
                    and getattr(submodule, "activation_qtype", False) is None and getattr(submodule, "_quantize_hooks", None) == {}
                    and not submodule._forward_hooks and not submodule._forward_pre_hooks
                    and getattr(submodule, "_router_forward_impl", None) in (None, QLinear.forward)):
                unused.update((path + ".input_scale", path + ".output_scale"))
        for name, tensor in builtins.list(module.named_parameters()) + builtins.list(module.named_buffers()):
            if unused and name in unused:
                continue
            subtensors = _get_quantized_subtensors(tensor)
            for sub, t in subtensors or ((None, tensor),):
                yield ((name, sub), t) if named else t
            for attribute, value in tensor.__dict__.items():
                if torch.is_tensor(value):
                    yield ((name, "." + attribute), _unwrap_quantized_tensor(value)) if named else _unwrap_quantized_tensor(value)

    def _graph_state(self, model, module):
        # per block, for its active adapters: the holders of its tensors (parameter and buffer dictionaries), the LoRA dictionaries with the
        # key of their GPU copies, then the weak references and the key of _graph_weights_key
        adapters = builtins.tuple(getattr(model, "_loras_active_adapters", None) or ())
        state = module.__dict__.get("_mm_graph_state", None)
        scaling = model._loras_scaling if adapters else None
        if state is None or state[0] != adapters or state[5] is not scaling:
            submodules = builtins.list(module.modules())
            holders = [(sub._parameters, name) for sub in submodules for name in sub._parameters] + [(sub._buffers, name) for sub in submodules for name in sub._buffers]
            data = [sub._mm_lora_data for sub in submodules if getattr(sub, "_mm_lora_data", None)]
            loras = [(items, name) for items in data for name in (*(adapter + "_GPU" for adapter in adapters), "joined_GPU")]
            groups = None
            if scaling and getattr(_lora_output_kernel, "device_scale", False) and not getattr(model, "_loras_internal", None):
                groups = lora_schedule.layout(data, adapters, scaling)
            state = module._mm_graph_state = [adapters, holders, loras, None, None, scaling, groups, ()]
        return state

    def _graph_forget(self, model):
        # the graphs of the model are gone: so are the holders of the tensors of its blocks, kept for their keys. A block may have dropped
        # submodules since they were made (e.g. the KV caches of a generation), whose memory they would otherwise keep
        for module in model.modules():
            module.__dict__.pop("_mm_graph_state", None)
            module.__dict__.pop("_mm_graph_placement", None)

    def _graph_weights_key(self, model, module, *, model_id=None):
        """What a block's graph depends on besides its arguments and LoRA copies: its parameters and buffers, the active adapters and their
        scalings. A block loaded elsewhere gets new tensor objects (and the caches made on them, e.g. converted scales): the key is their serial
        numbers, never reused, recomputed only when a weak reference shows another object, which keeps the check of each call short."""
        state = self._graph_state(model, module)
        adapters, holders, _, refs, key, scaling, groups, packing = state
        # a module whose parameters only MMGP moves (_mm_graph_placement_key, e.g. a whole LLM replayed as one graph) skips the walk over
        # its tensors while MMGP installed none since the last call
        placement = module.__dict__.get("_mm_graph_placement") if module.__dict__.get("_mm_graph_placement_key", False) else None
        if placement is None or placement[0] != _placement_generation or placement[1] is not state:
            current = [holder[name] for holder, name in holders]
            if refs is None or len(refs) != len(current) or any((ref() if ref is not None else None) is not t for ref, t in zip(refs, current)):
                state[3] = [None if t is None else weakref.ref(t) for t in current]
                key = state[4] = builtins.tuple(None if t is None else _graph_serial(t) for t in current)
            if module.__dict__.get("_mm_graph_placement_key", False):
                module._mm_graph_placement = (_placement_generation, state)
        if not adapters:
            return key, adapters, ()
        if groups == ():
            return key, (), ()
        if groups and model_id is not None:
            graphs = self.cuda_graphs[model_id]
            plan = graphs.lora_plans.get(groups)
            if plan is None:
                plan = graphs.lora_plans[groups] = lora_schedule.Plan(groups, torch.device("cuda"), graphs._side())
            mask = plan.update(scaling, model._lora_step_no)
            graphs.lora_call = plan if mask else None
            if not mask:
                # No factor slots for template matching or relocation. Keep the off variant distinct.
                return key, (), (groups, mask, packing)
            if id(module) not in graphs.lora_host:
                return key, adapters, (groups, mask, packing)
            # A mix of device and host coefficients still needs the device row and its layout.
            return key, adapters, (groups, mask, packing, builtins.tuple(self._get_lora_scaling(scaling, model, n) for n in adapters))
        return key, adapters, builtins.tuple(self._get_lora_scaling(scaling, model, n) for n in adapters)

    def slot_bytes(self, model_id):
        """VRAM that the slots of the streamed blocks of a model hold now: those made, but for the slots kept with its CUDA graphs while it was
        unloaded and not mapped again yet."""
        from . import allocator
        return builtins.sum(slot[2] for slot in self.block_slots.get(model_id, ()) if slot[0] is not None and allocator.held_mapped(slot[0]) is not False)

    def graph_bytes_to_resume(self, model_id):
        """VRAM that the CUDA graphs kept for a model while it was unloaded take back at their first call: 0 without such graphs, once they
        have it, or while they are off."""
        graphs = self.cuda_graphs.get(model_id)
        return 0 if graphs is None else graphs.bytes_to_resume()

    def graphs_live(self, model_id):
        """Whether a model has CUDA graphs with their memory in VRAM: its passes replay there."""
        graphs = self.cuda_graphs.get(model_id)
        return graphs is not None and builtins.bool(graphs.entries) and not graphs.suspended

    def _graph_resumable(self, model_id, module):
        """From the load that brought a model back for a workload it measured until its first pass: whether the graphs kept for module may
        replay, none being recorded: a stage of its base, or a single loaded block continuing an interrupted forward.
        Stages spanning blocks still wait for the plan of that pass."""
        if self.auto_preload is None or not self.auto_preload.resumed(model_id):
            return False
        # A pause can resume halfway through a pass, before the next first block
        # starts a preload cycle. A single block already loaded by its hook can
        # replay with its current weights (including relocation). Spans still wait.
        if self.cuda_graphs[model_id].resuming_forward and self.cpu_blocks.get(model_id) is None:
            loaded = self.loaded_blocks[model_id]
            for name in (*self.preloaded_blocks_per_model[model_id], loaded):
                if name is not None and self.models[model_id].get_submodule(name) is module:
                    return True
        model, prefix, inside = self.models[model_id], model_id + "/", {id(submodule) for submodule in module.modules()}
        blocks = [model.get_submodule(entry[len(prefix):]) for entry in self.blocks_of_modules if entry.startswith(prefix)]
        if builtins.any(id(block) in inside or builtins.any(submodule is module for submodule in block.modules()) for block in blocks):
            return False
        loaded = self.loaded_blocks[model_id]
        if loaded is not None and loaded not in self.preloaded_blocks_per_model[model_id] and loaded in self.auto_preload.rare(model_id):
            # the block that ran before this stage (a token refiner, in few passes: streamed into a buffer of its own) would stay in VRAM
            # until a streamed block retires it: with the memory the graphs take back now and the slots of the streamed blocks, more than
            # any later pass holds
            torch.cuda.synchronize()  # its work has finished: its memory is free for the allocations that follow, on any stream
            self.gpu_unload_blocks(model_id, loaded)
            self.loaded_blocks[model_id] = None
        return True

    def _prepare_graph_input(self, model_id, owner):
        """A top-level input producer, before the first block of a previously measured pass.
        Its adopted input may return before the weight plan settles. Keep the plan and all its slots intact."""
        eligible, loaded = finished_input_block(self, model_id, owner)
        if loaded is not None:
            # The last streamed block before the tower (e.g. a token refiner) has finished.
            # Retire it as the next streamed block would, so the pool can reuse its pages
            # before the streaming slots remap. Order the transfer stream without a host sync.
            self.wait_prefetch()
            if self.async_transfers:
                self.transfer_stream.wait_stream(torch.cuda.current_stream())
            self.gpu_unload_blocks(model_id, loaded)
        return eligible

    def _graph_ready(self, model_id):
        # the weights are where they stay: the automatic preload does not measure a new workload (it may keep other blocks after it). Asked
        # at each graph call, which replays without the hooks: the model is in use (and no longer parked)
        self.used[model_id] = memory_pressure.stamp()
        if self.parked:
            self.unpark(model_id)
        ready = (self.auto_preload is None or self.auto_preload.settled(model_id)) and (self.cpu_blocks.get(model_id) is None or _cuda_graphs().cpu_jobs_supported())
        return ready

    def _graph_lora_inputs(self, model, module):
        """The LoRA copies that a block reads, as (list, index): its graphs read them from buffers filled before each replay, so that they come
        and go with their block as without CUDA graphs."""
        state = self._graph_state(model, module)
        adapters, _, entries, _, _, scaling, groups, _ = state
        if not entries:
            return []
        if groups and not builtins.any(self._get_lora_scaling(scaling, model, n) for n in adapters):
            # A resident block may still own the factors. An all-off call never reads them.
            state[7] = ()
            return []
        slots, packing = {}, []
        for holder, name in entries:
            data = holder.get(name, None)
            if data is not None:
                if groups and name == "joined_GPU":
                    # The same rank and shape can put a different adapter in each range after prefetch.
                    packing.append(builtins.tuple(data[5]["ranges"].items()))
                for index in range(min(4, len(data))):
                    if torch.is_tensor(data[index]):
                        slots.setdefault(id(data[index]), []).append((data, index))
        if groups:
            state[7] = builtins.tuple(packing)
        return [entries[0] if len(entries) == 1 else (_AliasedLoraSlots(entries), 0) for entries in slots.values()]

    def _ensure_loras(self, model_id, entry_name):
        # A prefetched block got the LoRA copies of the step and adapters current when it was transferred: the last block of a forward
        # prefetches the first block of the next forward, which may use other multipliers. Copy whatever the current step needs.
        model = self.models[model_id]
        loras_active_adapters = getattr(model, "_loras_active_adapters", None)
        loras_model_data = getattr(model, "_loras_model_data", None)
        if not loras_active_adapters or loras_model_data is None:
            return
        loras_modules = {parent_module: loras_model_data[parent_module] for parent_module, _, _, _, _ in self.blocks_of_modules[entry_name] if parent_module in loras_model_data}
        if loras_modules:
            self._move_loras(loras_active_adapters, loras_modules, True, model, skip_idle=True, mapped=self._mapped(model_id, entry_name))

    def refresh_loras(self, model):
        """LoRAs loaded into a model (or into a module of a managed model) whose blocks stay in VRAM, e.g. a model kept loaded between
        generations: the GPU copies a load of these blocks would have made, for every active adapter (one idle at this step may be scaled up
        at a later one, and a block kept in VRAM is not loaded again). Blocks loaded later get theirs as usual."""
        loras_active_adapters = getattr(model, "_loras_active_adapters", None)
        loras_model_data = getattr(model, "_loras_model_data", None)
        if not loras_active_adapters or loras_model_data is None:
            return
        for entry_name, modules in self.blocks_of_modules.items():
            if entry_name.split("/", 1)[0] not in self.active_models_ids or not modules or not builtins.all(getattr(parent_module, n).is_cuda for parent_module, n, *_ in modules[-1:]):
                continue
            loras_modules = {parent_module: loras_model_data[parent_module] for parent_module, *_ in modules if parent_module in loras_model_data}
            if loras_modules:
                self._move_loras(loras_active_adapters, loras_modules, True, model, mapped=self._mapped(entry_name.split("/", 1)[0], entry_name))
            
    @_compiler_disabled
    def _map_in_place(self, listed):
        """Integrated GPU: the blocks a pinned model would stream at each step stay in its reserved RAM (registered mapped), read by the GPU
        in place through CUDA views of that RAM: no transfer, no copy in VRAM. They count as preloaded with no VRAM, so that the hooks never
        stream them, and load with their model (gpu_load_blocks installs the views). A block not wholly pinned keeps streaming. Its model's
        load then moves as many blocks to VRAM as it holds, VRAM first (_fill_vram)."""
        for model_id, model in self.models.items():
            # a language model decoder (it declares _mm_cpu_compute_reserve) reads its weights for a few tokens at each step: kept in VRAM
            in_place = listed[model_id] and not hasattr(model, "_mm_cpu_compute_reserve")
            records = [record for record in getattr(model, "_mm_pinned_buffers", ()) if record.state == "locked"] if in_place else []
            bases, mapped_bytes = {}, 0
            for entry in [entry for entry in self.blocks_of_modules if records and entry.startswith(model_id + "/")]:
                found = self._views_of(entry, records, bases)
                if found is None:
                    continue # a tensor not pinned: the block keeps streaming
                views, self.in_place_records[entry] = found
                if entry.split("/", 1)[1] in self.preloaded_blocks_per_model[model_id]:
                    self.in_place_spare[entry] = views # in VRAM by the budget: its reserved RAM is freed once it is loaded (_fill_vram)
                    continue
                self.in_place_views[entry] = views
                self.preloaded_blocks_per_model[model_id][entry.split("/", 1)[1]] = 0 # resident, but in reserved RAM: no VRAM
                mapped_bytes += self.blocks_of_modules_sizes[entry]
                self._watch_in_place(model_id, entry, views)
            if bases:
                model._mm_in_place = True # its pinned RAM is never given to another object's pinned pool (_reclaim_pinned)
            if mapped_bytes:
                if self.verboseLevel >= 1:
                    print(f"Model '{model_id}': {mapped_bytes / ONE_MB:.0f} MB of its blocks read in place from reserved RAM (integrated GPU)")

    def _views_of(self, entry, records, bases):
        """(CUDA views of a block's tensors in the mapped RAM of records, the records they read), None if a tensor lies outside them. bases:
        record id -> the CUDA tensor of its mapping, shared by the blocks of one call."""
        from .mapped import _Mapping, _device_pointer
        views, used = [], []
        for _, _, p, is_buffer, _ in self.blocks_of_modules[entry]:
            t = p.data if type(p) is torch.nn.Parameter else p
            leaves = _plain_leaves(t)
            record = next((record for record in records if record.tensor.data_ptr() <= leaves[0].data_ptr() < record.tensor.data_ptr() + record.nbytes), None)
            if record is None or not builtins.all(record.tensor.data_ptr() <= leaf.data_ptr() < record.tensor.data_ptr() + record.nbytes for leaf in leaves):
                return None
            if id(record) not in bases:
                bases[id(record)] = torch.as_tensor(_Mapping(record.tensor, record.owner, record.nbytes, _device_pointer(record.tensor.data_ptr())), device=torch.device("cuda", torch.cuda.current_device()))
            view = _ring_view(t, bases[id(record)], {leaf.data_ptr(): leaf.data_ptr() - record.tensor.data_ptr() for leaf in leaves}, 0)
            if not is_buffer:
                view._is_param = True
            views.append(view)
            if builtins.all(record is not other for other in used):
                used.append(record)
        return views, used

    def _watch_in_place(self, model_id, entry, views):
        # 16-bit matrices read in place: moved to VRAM if called with few rows (_check_in_place_rows); not a language model decoder's, whose
        # every call has few rows (it reads in place only while another model holds the VRAM, and goes back to VRAM when it can)
        if not hasattr(self.models[model_id], "_mm_cpu_compute_reserve") and builtins.any(type(t) is torch.Tensor and t.dim() >= 2 and t.dtype in (torch.bfloat16, torch.float16) for t in views):
            self.in_place_watched.add(entry)

    def _exclusive(self, entry, records):
        # buffers that only this block reads, and that can be freed (their tensors back on their sources)
        return builtins.all(record.mapped and builtins.all(record is not other for name, others in self.in_place_records.items() if name != entry for other in others) for record in records)

    def _free_block_ram(self, entry):
        """Shared-memory GPU: a block now in VRAM gives its reserved RAM back (a block lives in one place): its buffers are freed, their
        parameters back on their sources (the views of the checkpoint), and pinned again from VRAM if it moves back (_park_block_in_reserved).
        Buffers made at load (their tensors cannot be read again) or shared with other blocks stay, with their views for a demotion that
        copies nothing (in_place_spare)."""
        records = self.in_place_records.get(entry)
        views = self.in_place_spare.pop(entry, None)
        self.in_place_watched.discard(entry)
        if records and builtins.any(record.vram_only is not None for record in records) and builtins.all(record.state in ("locked", "unlocked", "freed") for record in records):
            # a parked buffer holding weights made at load: back in VRAM, their VRAM copy is the only one again (_free_private_ram's placeholders).
            # The buffers of its checkpoint's weights (_records_apart) freed with it (already freed if it came from plain RAM: on their sources)
            del views
            with torch.inference_mode(False): # parameters repointed
                for record in records:
                    for item in record.items:
                        record._repoint(item, item[3])
                    if record.state == "locked":
                        record.release_buffer() # kept locked for the next block moving out of VRAM
                    if record.vram_only is not None:
                        self.vram_only[entry] = record.vram_only
                    record.tensor = record.owner = record.vram_only = None
                    record.state = "freed"
            del self.in_place_records[entry]
            self._entry_pinning_changed(entry)
            return
        if not records or builtins.any(record.state != "locked" for record in records):
            return
        if not self._exclusive(entry, records):
            if views is not None:
                self.in_place_spare[entry] = views
            return
        del views
        with torch.inference_mode(False): # parameters repointed
            for record in records:
                record.free() # at a quiet point: unlocking waits for the GPU, the transfer from this RAM included
                self.in_place_moved.add(id(record))
        self._entry_pinning_changed(entry)

    def _relink(self, model_id):
        """After blocks changed place: no streaming link towards a block in VRAM (it would be transferred again while it runs), as tune_preloading
        leaves them; the automatic preload chains its streamed blocks again at its next cycle."""
        preloaded, prefix = self.preloaded_blocks_per_model[model_id], model_id + "/"
        for entry, target in builtins.list(self.next_blocks_names.items()):
            if target is not None and target.startswith(prefix) and preloaded.get(target[len(prefix):], 0) > 0:
                self.next_blocks_names[entry] = None
        if self.auto_preload is not None:
            plan = self.auto_preload.plans.get(model_id) or self.auto_preload.fixed.get(model_id)
            if plan is not None:
                plan.relink = True

    @staticmethod
    def _caller():
        # the first frame outside MMGP: the code that asked for a load, park or unload
        frame, here = sys._getframe(1), os.path.dirname(os.path.abspath(__file__))
        while frame is not None and os.path.dirname(os.path.abspath(frame.f_code.co_filename)) == here:
            frame = frame.f_back
        return "?" if frame is None else f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno} {frame.f_code.co_name}"

    def _trace(self, text):
        # verbose 2: each load, park and unload of a model (with the code that asked for it) and each move of blocks between VRAM, reserved
        # RAM and plain RAM, so that what memory holds can be followed
        if self.verboseLevel >= 2:
            tqdm.write(f"[MMGP] {text}")

    def _placement(self, model_id):
        # where a model's blocks are: in VRAM, read in place from reserved RAM, streamed at each pass (from reserved or plain RAM)
        prefix, preloaded, places = model_id + "/", self.preloaded_blocks_per_model[model_id], {}
        for entry in [entry for entry in self.blocks_of_modules if entry.startswith(prefix) and self.blocks_of_modules_sizes[entry]]:
            name = entry[len(prefix):]
            place = ("read in place" if entry in self.in_place_views else "restoring" if entry in self.restoring else
                     "in VRAM" if name in preloaded and self.block_in_vram(model_id, name) else "streamed")
            count, size = places.get(place, (0, 0))
            places[place] = (count + 1, size + self.blocks_of_modules_sizes[entry])
        return ", ".join(f"{count} blocks {place} ({size / ONE_MB:0.0f} MB)" for place, (count, size) in places.items()) or "no blocks"

    def _free_private_ram(self):
        """Shared-memory GPU (Windows), at a quiet point: the blocks kept in VRAM whose weights were made at load in private RAM (converted,
        fused: no checkpoint pages to read them again from) keep only their VRAM copy, one copy in memory instead of two. Their parameters wait
        on one-element placeholders of their shape until the block leaves VRAM, when gpu_unload_blocks copies them back (_restore_private)."""
        if os.name != "nt":
            return
        self.wait_prefetch()
        torch.cuda.synchronize() # no copy still reads the RAM freed
        freed = {}
        for model_id in self.active_models_ids:
            # its blocks kept in VRAM, and its base (all of a model loaded whole)
            entries = [model_id + "/" + name for name, size in self.preloaded_blocks_per_model[model_id].items() if size] + ([model_id] if model_id in self.blocks_of_modules else [])
            for entry in entries:
                if entry in self.vram_only or entry in self.in_place_records or entry in self.inflight or not self.blocks_of_modules[entry] \
                        or not builtins.all(getattr(parent_module, n).is_cuda for parent_module, n, *_ in self.blocks_of_modules[entry]):
                    continue
                items = []
                for parent_module, n, p, _, tied in self.blocks_of_modules[entry]:
                    inner = None if tied is not None else _get_quantized_subtensors(p)
                    names, leaves = (None, [p.data if type(p) is torch.nn.Parameter else p]) if inner is None else ([key for key, _ in inner], [value for _, value in inner])
                    # buffers stay: models keep plain attributes on them (transformers' rotary original_inv_freq = inv_freq), which would read the placeholder
                    if tied is not None or inner is None and type(p) is not torch.nn.Parameter \
                            or not builtins.all(type(leaf) is torch.Tensor and leaf.device.type == "cpu" and leaf.numel() for leaf in leaves) \
                            or not builtins.all(_allocation(leaf.data_ptr())[2] & _PRIVATE for leaf in leaves):
                        continue
                    _PinnedBuffer._repoint((p, names, None, None, ()), [torch.empty((), dtype=leaf.dtype, device="cpu").expand(leaf.shape) for leaf in leaves])
                    items.append((parent_module, n, p, names))
                if items:
                    self.vram_only[entry] = items
                    self._entry_pinning_changed(entry)
                    freed[model_id] = freed.get(model_id, 0) + builtins.sum(builtins.sum(_leaf_sizes(getattr(parent_module, n))) for parent_module, n, _, _ in items)
        for model_id, nbytes in freed.items():
            self._trace(f"'{model_id}': {nbytes / ONE_MB:0.0f} MB of private RAM freed, its weights kept in VRAM only (copied back when they leave it)")

    def _restore_private(self, entry):
        # a block leaving VRAM whose private RAM was freed (_free_private_ram): its weights copied back from VRAM into plain RAM, pageable
        with torch.inference_mode(False): # parameters repointed
            for parent_module, n, p, names in self.vram_only.pop(entry):
                q = getattr(parent_module, n)
                leaves = [q] if names is None else [dict(_get_quantized_subtensors(q))[name] for name in names]
                _PinnedBuffer._repoint((p, names, None, None, ()), [leaf.as_subclass(torch.Tensor).to("cpu") for leaf in leaves])
        self._entry_pinning_changed(entry)

    def _work_key(self, model_id):
        return type(self.models[model_id]).__name__, model_id

    def _work_room(self, model_id):
        # the VRAM the model needs beside its weights: its working memory measured while it ran, with a reserve; unmeasured, a default
        measured = None if model_id is None else _work_measures.get(self._work_key(model_id))
        return IN_PLACE_PROMOTE_HEADROOM if measured is None else measured + builtins.max(IN_PLACE_WORK_RESERVE, measured // 10)

    def _work_switch(self, model_id=None):
        """Shared-memory GPU: the model of this object running from now on (None: none of them, e.g. parked). The working memory of the model
        that ran until now (its peak of VRAM beside the weights, its own state included) is kept as its measure, for the VRAM its next loads
        leave free (_work_room). One phase for the process, on a counter of the allocator of its own."""
        global _work_phase
        from . import allocator
        if _work_phase is not None and (model_id is None and _work_phase[0] is not self or _work_phase[:2] == (self, model_id)):
            return
        if _work_phase is not None:
            manager, ran, base = _work_phase
            if manager.models is not None and ran in manager.models:
                peak = allocator.work_peak() - base
                key = manager._work_key(ran)
                if peak > _work_measures.get(key, 0):
                    _work_measures[key] = peak
                    manager._trace(f"'{ran}': {peak / ONE_MB:0.0f} MB of working memory measured (VRAM kept free for it: {manager._work_room(ran) / ONE_MB:0.0f} MB)")
            _work_phase = None
        if model_id is not None:
            _work_phase = (self, model_id, allocator.probe_now())
            allocator.work_reset()

    def _defers(self, model_id):
        # whether the blocks a fill keeps in VRAM for the model may wait for their first run: not for a language model decoder (its short
        # calls of blocks out of VRAM run on the CPU, and its decoding graphs read all its blocks), nor a model an automatic preload plans
        return not hasattr(self.models[model_id], "_mm_cpu_compute_reserve") and model_id not in self.cpu_compute \
            and not (self.auto_preload is not None and model_id in self.auto_preload.plans)

    def _undefer(self, model_id=None):
        # at a quiet point (a park, an unload, a new fill): the blocks still deferred (their model did not run them) are again what they were,
        # read in place from reserved RAM or streamed, for the next fill to plan
        for deferred_id in [model_id] if model_id is not None else builtins.list(self.deferred):
            names = self.deferred.pop(deferred_id, None)
            if names:
                preloaded = self.preloaded_blocks_per_model[deferred_id]
                for name in names:
                    if deferred_id + "/" + name in self.in_place_views:
                        preloaded[name] = 0 # resident, in reserved RAM

    def _room_at_first_run(self, model_id, size):
        # room in VRAM for a deferred block of model_id and its working memory, made as _fill_vram makes it: the parked objects first, whatever
        # their class (the object running outranks them), then this object's idle models. Whether it fits
        from . import allocator
        device, need = torch.cuda.current_device(), size + self._work_room(model_id)
        if allocator.room(device) >= need:
            return True
        memory_pressure.make_room_parked(need, device)
        if allocator.room(device) < need:
            self._demote_to_reserved(need - allocator.room(device), running=True, exclude={model_id})
        return allocator.room(device) >= need

    def _load_deferred(self, model_id, name):
        # a deferred block at its first run (its hook): in VRAM from now on, as _fill_vram would have moved it, its reserved RAM freed if it was
        # read in place from there. Its load prefetches the next deferred block from the checkpoint (the streaming links stay until it is
        # resident), whose read and copy then overlap the computation of this one; the copy of a block from reserved RAM is queued behind the
        # blocks before it
        entry, started = model_id + "/" + name, time.perf_counter()
        self.deferred[model_id].discard(name)
        if not self._room_at_first_run(model_id, self.blocks_of_modules_sizes[entry]):
            # VRAM full: its overflow, read in place from reserved RAM (where it is already, or pinned from its checkpoint now), else streamed
            if entry in self.in_place_views:
                self.preloaded_blocks_per_model[model_id][name] = 0 # resident, in reserved RAM: its views stay installed
            elif not self._pin_block_from_sources(model_id, name):
                self.gpu_load_blocks(model_id, name)
            self._trace(f"'{entry}' ({self.blocks_of_modules_sizes[entry] / ONE_MB:0.0f} MB): stays out of VRAM at its first run (VRAM full, {self._work_room(model_id) / ONE_MB:0.0f} MB kept free)")
            return
        views = self.in_place_views.pop(entry, None)
        source = "reserved RAM -> VRAM (copied, its buffer freed)" if views is not None else "RAM -> VRAM (read from its checkpoint or plain RAM)"
        with torch.inference_mode(False): # parameters repointed (their buffers freed)
            if views is not None:
                self.in_place_watched.discard(entry)
                self.preloaded_blocks_per_model[model_id][name] = 0 # resident while its views leave: a move this function reports
                self.gpu_unload_blocks(model_id, name) # its views leave the modules (the pinned parameters back)
            self.preloaded_blocks_per_model[model_id][name] = self.blocks_of_modules_sizes[entry]
            self.gpu_load_blocks(model_id, name, preload=True)
            if views is not None:
                self.in_place_spare[entry] = views # kept if its buffers stay pinned (_free_block_ram)
                del views
                self._free_block_ram(entry)
        self._relink(model_id)
        self._trace(f"'{entry}' ({self.blocks_of_modules_sizes[entry] / ONE_MB:0.0f} MB): {source} at its first run ({(time.perf_counter() - started) * 1e3:.0f} ms of host time"
                    f"{self._staging_counts() if self.verboseLevel >= 2 else ''})")

    def _fill_vram(self, target=None):
        """Shared-memory GPU, at a quiet point (a model's load, unpark): VRAM first, for target, the model being called (by default the one
        called last): its blocks read in place from reserved RAM move to VRAM (a copy within the memory), then those it streams (read from
        their checkpoint), in their order, while the GPU's own memory keeps free its working memory (_work_room). For it, the parked
        objects give their VRAM, whatever their class (the object running outranks them; the lowest class gives first), then this object's
        idle models; what VRAM still cannot hold is its overflow, read in place from reserved RAM. The other models of this object (loaded, idle) come back to VRAM only
        into the VRAM left free: they take nobody's and never overflow. Each block's reserved RAM is freed as it moves."""
        from . import allocator
        if not self.in_place or allocator.active != "vmm" or torch.cuda.is_current_stream_capturing() or not self.active_models_ids:
            return
        if target is None:
            target = builtins.max(self.active_models_ids, key=lambda model_id: self.used.get(model_id, 0))
        elif target not in self.active_models_ids: # about to be loaded: its own load fills VRAM for it, the others take only free VRAM
            target = None
        self.in_place_thread = threading.get_ident()
        self._undefer() # planned again from what is in VRAM now
        device, moved, loaded, done, started = torch.cuda.current_device(), 0, 0, {}, time.perf_counter()
        headroom = self._work_room(target)
        needed = lambda size: size + headroom
        with torch.inference_mode(False): # parameters repointed (their buffers freed)
            candidates = {}
            for model_id in sorted(self.active_models_ids, key=lambda model_id: model_id != target): # the model being called first
                preloaded, prefix = self.preloaded_blocks_per_model[model_id], model_id + "/"
                for name in [name for name, size in preloaded.items() if size and prefix + name in self.in_place_spare and self.block_in_vram(model_id, name)]:
                    self._free_block_ram(prefix + name) # loaded by the budget: its reserved RAM goes
                entries = [entry for entry in self.blocks_of_modules if entry.startswith(prefix)]
                # then the blocks the model streams (a block being transferred or the one loaded stays as it is)
                streamed = [entry for entry in entries if entry[len(prefix):] not in preloaded and self.blocks_of_modules_sizes[entry]
                            and entry[len(prefix):] != self.loaded_blocks[model_id] and entry not in self.inflight and entry not in self.prefetch_futures]
                candidates[model_id] = [entry for entry in entries if entry in self.in_place_views] + streamed

            making_room = [0.0] # the time spent making room (other models' blocks moved out of VRAM)

            def room_for(size, take):
                if allocator.room(device) >= needed(size):
                    return True
                if take:
                    room_started = time.perf_counter() # the parked objects first, whatever their class (the object running outranks them; the lowest class and least
                    # recently used give first), then this object's idle models: the VRAM of an idle model costs nothing to give (its weights
                    # read again from their checkpoint), an overflow as much reserved RAM
                    memory_pressure.make_room_parked(needed(size), device)
                    if allocator.room(device) < needed(size):
                        self._demote_to_reserved(needed(size) - allocator.room(device), running=True, exclude={target})
                    making_room[0] += time.perf_counter() - room_started
                return allocator.room(device) >= needed(size)

            # deferred: the target's blocks get to VRAM at their first run (_load_deferred), their reads from the checkpoint and copies
            # overlapping the computation of the blocks before them; the room for each is made then, as here (the parked objects first, then
            # this object's idle models), and a block VRAM cannot hold is its overflow, read in place from reserved RAM. Not planned here: the
            # room the allocator sees moves with the system's RAM on this GPU (the checkpoint pages read), and is read again for each block
            left, deferring, deferred_counts = {}, target is not None and self._defers(target), {}
            for model_id, entries in candidates.items():
                if deferring and model_id != target:
                    continue # idle: it takes no VRAM the target's blocks may need, its blocks come back when it runs
                for index, entry in enumerate(entries):
                    size, name = self.blocks_of_modules_sizes[entry], entry[len(model_id) + 1:]
                    if deferring:
                        source = "reserved RAM" if entry in self.in_place_views else "RAM"
                        self.preloaded_blocks_per_model[model_id].pop(name, None) # read in place until then, through its hooks (not resident)
                        self.deferred.setdefault(model_id, set()).add(name)
                        count, total = deferred_counts.get(source, (0, 0))
                        deferred_counts[source] = (count + 1, total + size)
                        continue
                    if not room_for(size, model_id == target):
                        left[model_id] = entries[index:] # in order: the blocks after one that did not fit wait for it
                        break
                    move_started = time.perf_counter()
                    views = self.in_place_views.pop(entry, None)
                    self.in_place_watched.discard(entry)
                    if views is not None:
                        self.gpu_unload_blocks(model_id, name) # its views leave the modules (the pinned parameters back)
                    self.preloaded_blocks_per_model[model_id][name] = size
                    self.gpu_load_blocks(model_id, name, preload=True)
                    source = "reserved RAM" if views is not None else "RAM"
                    self._trace(f"'{entry}' ({self.blocks_of_modules_sizes[entry] / ONE_MB:0.0f} MB): {'reserved RAM -> VRAM (copied, its buffer freed)' if views is not None else 'RAM -> VRAM (read from its checkpoint or plain RAM)'}"
                                + f" in {(time.perf_counter() - move_started) * 1e3:.0f} ms" + ("" if model_id == target else ", idle model"))
                    if views is not None:
                        self.in_place_spare[entry] = views # kept if its buffers stay pinned (_free_block_ram), for a demotion that copies nothing
                        del views
                        moved += size
                    else:
                        loaded += size
                    count, total = done.get((model_id, source), (0, 0))
                    done[(model_id, source)] = (count + 1, total + size)
                    self._free_block_ram(entry)
            full = target in left
            for (model_id, source), (count, total) in done.items():
                self._trace(f"'{model_id}': {count} blocks ({total / ONE_MB:0.0f} MB) {source} -> VRAM (VRAM first{'' if model_id == target else ', idle: free VRAM only'})")
            for source, (count, total) in deferred_counts.items():
                self._trace(f"'{target}': {count} blocks ({total / ONE_MB:0.0f} MB) {source} -> VRAM at their first run (their reads and copies overlap the computation of the blocks before them)")
            for model_id, entries in left.items():
                self._trace(f"'{model_id}': {len(entries)} blocks stay out of VRAM (VRAM full, {headroom / ONE_MB:0.0f} MB kept free{'' if model_id == target else '; idle model: no VRAM taken, no overflow'})")
            for model_id in candidates:
                self._relink(model_id)
            if full: # what VRAM does not hold of the model being called is read in place from reserved RAM rather than streamed at each pass
                self._overflow_to_reserved(target)
            self._free_private_ram() # the blocks in VRAM keep no second copy in RAM
        if (moved or loaded) and self.verboseLevel >= 1:
            tqdm.write(f"VRAM first: {moved / ONE_MB:0.0f} MB moved from reserved RAM, {loaded / ONE_MB:0.0f} MB loaded from RAM in {time.perf_counter() - started:0.2f} s"
                       + (f", of which {making_room[0]:0.2f} s making room (other blocks moved out of VRAM)" if making_room[0] >= 0.01 else "") + (" (VRAM full)" if full else ""))
        if deferred_counts and self.verboseLevel >= 1:
            tqdm.write(f"VRAM first: {builtins.sum(total for _, total in deferred_counts.values()) / ONE_MB:0.0f} MB of '{target}' reach VRAM as its blocks first run")
        residency = None if target is None else self.expert_residency.get(target)
        if residency is not None: # its experts that a parked model took the VRAM of: back at once (experts.BULK_RESTORE), before its caches grow
            residency.restore()
        self._grow_caches()

    def _release_unused_spares(self):
        # the release rules of the spare buffers (_trim_spares), traced. Only where the GPU is idle (park, release): an unlock waits for all the
        # GPU work queued, of any thread, and blocks the other threads' CUDA calls meanwhile (measured: 0.5 s queued, 0.5 s blocked)
        started = time.perf_counter()
        released = _trim_spares()
        if released:
            kept = builtins.sum(spare[0] for spare in _spare_buffers)
            self._trace(f"{released / ONE_MB:0.0f} MB of spare locked buffers unlocked in {time.perf_counter() - started:0.2f} s ({kept / ONE_MB:0.0f} MB kept for the next moves out of VRAM"
                        + ("" if kept else ": no model parked") + ")")

    def _grow_caches(self):
        # shared-memory GPU, once this object's models are in memory (a quiet point on its thread, its overflow placed first): the caches of its
        # modules declared with runtime.reserved_cache grow into the reserved RAM left, shared evenly, within the Reserved RAM budget and
        # leaving the system POOL_RAM_FLOOR of RAM. The lowest priority of reserved RAM: shrunk first when it runs short (_shrink_caches)
        caches = [cache for _, cache in _caches_of(self) if cache.reserved_bytes < builtins.min(cache.wanted_bytes, CACHE_SIZE_MAX)]
        if not caches:
            return
        room = psutil.virtual_memory().available - POOL_RAM_FLOOR
        if self.max_reservable_memory > 0:
            room = builtins.min(room, int(self.max_reservable_memory) - pinned.total_bytes) # a share of the RAM: a float
        if pinned.limit_bytes > 0:
            room = builtins.min(room, pinned.limit_bytes - pinned.total_bytes)
        started, grown, total = time.perf_counter(), 0, 0
        for index, cache in enumerate(caches):
            target = builtins.min(cache.wanted_bytes, CACHE_SIZE_MAX, cache.reserved_bytes + room // (len(caches) - index))
            if target - cache.reserved_bytes < CACHE_GROWTH_MIN:
                continue
            before = cache.reserved_bytes
            cache.resize(target)
            room -= cache.reserved_bytes - before
            grown, total = grown + (cache.reserved_bytes > before), total + cache.reserved_bytes - before
        if grown:
            self._trace(f"{grown} caches grown into the reserved RAM left by {total / ONE_MB:0.0f} MB in {time.perf_counter() - started:0.2f} s (lowest priority: shrunk first when it runs short)")


    def _plan_block_buffer(self, entry):
        # a buffer for a block that has none (loaded from its checkpoint): its parameters' inner tensors laid out at 256-byte offsets
        items, offset = [], 0
        for _, _, p, _, tied in self.blocks_of_modules[entry]:
            if tied is not None:
                continue # it follows the tensor it is tied to
            inner = _get_quantized_subtensors(p)
            t = p.data if type(p) is torch.nn.Parameter else p
            if inner is None and type(t) is not torch.Tensor:
                return None # a tensor subclass whose inner tensors cannot be set
            names, sources = (None, [t]) if inner is None else ([name for name, _ in inner], [tensor for _, tensor in inner])
            offsets = []
            for source in sources:
                offset = -(-offset // 256) * 256
                offsets.append(offset)
                offset += source.numel() * source.element_size()
            items.append([p, names, offsets, sources, []])
        return _PinnedBuffer.planned(items, -(-offset // pinned.PAGE) * pinned.PAGE) if items else None

    def _vram_sources(self, item, cuda):
        # the CUDA tensors of an item of a pinned buffer (its parameter's inner tensors in the order of its names), None if one is missing
        q = cuda.get(id(item[0]))
        if q is None or not q.is_cuda:
            return None
        if item[1] is None:
            return [q] if q.is_contiguous() else None
        inner = dict(_get_quantized_subtensors(q) or ())
        sources = [inner.get(name) for name in item[1]]
        return sources if builtins.all(source is not None and source.is_cuda and source.is_contiguous() for source in sources) else None

    def _park_block_in_reserved(self, model_id, name):
        """Shared-memory GPU, VRAM short: a block in VRAM leaves it for reserved RAM, read in place from there, its model loaded: its own
        views when its overflow buffers are still pinned (in_place_spare), else a buffer pinned for it from its VRAM copies (a copy within
        the memory, at memory speed: its next load moves it back the same way instead of reading its checkpoint again). The room is that of
        the Reserved RAM budget, after the overflow of the model running and before the blocks of the objects of a lower priority
        (_make_reserved_room). False if it gets none: the block goes to plain RAM (_drop_to_plain)."""
        entry = model_id + "/" + name
        refused = lambda reason: self._trace(f"'{entry}' ({self.blocks_of_modules_sizes[entry] / ONE_MB:0.0f} MB): no reserved RAM for it, {reason}") or False
        views = self.in_place_spare.pop(entry, None)
        copied, started, timing = views is None, time.perf_counter(), ""
        if views is None:
            cuda = {id(p): getattr(parent_module, n) for parent_module, n, p, _, tied in self.blocks_of_modules[entry] if tied is None}
            records, whole = self.in_place_records.get(entry), None # freed when the block moved to VRAM (its overflow buffers before), or made now
            if records is None:
                planned = self._plan_block_buffer(entry)
                if planned is None:
                    return refused("a tensor whose inner tensors a buffer cannot hold")
                records = _records_apart(planned, self.vram_only.get(entry, ())) # in the spares on hand rather than new locked RAM
                whole = records[0] if entry in self.vram_only else None # its weights made at load, unlocked alone: a whole buffer
            if builtins.any(record.state != "freed" for record in records):
                return refused(f"its buffers are {', '.join(record.state for record in records)}")
            vram = [[self._vram_sources(item, cuda) for item in record.items] for record in records]
            if builtins.any(sources is None for record_sources in vram for sources in record_sources):
                return refused("a tensor missing or not contiguous in VRAM")
            new = _new_reserved_bytes(records, whole) # spare buffers hold the others: no room to make, nothing to unlock
            if new and not self._make_reserved_room(new):
                spare = builtins.sum(spare[0] for spare in _spare_buffers)
                return refused(f"{new / ONE_MB:0.0f} MB of new locked RAM refused ({len(records)} buffers, {'one of weights made at load' if whole is not None else 'none of weights made at load'}): "
                               f"reserved RAM {pinned.total_bytes / ONE_MB:0.0f} MB locked ({spare / ONE_MB:0.0f} MB of it spare buffers) of {self.max_reservable_memory / ONE_MB:0.0f} MB, "
                               f"{psutil.virtual_memory().available / ONE_MB:0.0f} MB of RAM available (floor {POOL_RAM_FLOOR / ONE_MB:0.0f} MB)")
            room = time.perf_counter()
            with torch.inference_mode(False): # parameters repointed
                filled, allocating, locking, in_spares = [], 0.0, 0.0, 0
                for record, sources in builtins.zip(records, vram):
                    _move_timing["lock"] = None
                    if not record.fill_from_vram(sources, record is not whole):
                        break
                    allocating += (_move_timing["lock"] or (0.0, 0.0))[0]
                    locking += (_move_timing["lock"] or (0.0, 0.0))[1]
                    in_spares += record.nbytes if _move_timing["lock"] is None else 0
                    filled.append(record)
                found = self._views_of(entry, records, {}) if len(filled) == len(records) else None
                if found is None: # back on their sources (the views of the file, or the VRAM-only placeholders) and their VRAM copies
                    for record in filled:
                        record.free()
                    return refused("the lock of new RAM failed" if len(filled) < len(records) else "its views could not be made")
            views = found[0]
            filled_at = time.perf_counter()
            spares = f"{len(records)} buffers, {in_spares / ONE_MB:0.0f} MB in spare buffers, " if len(records) > 1 else ""
            timing = (f"room {(room - started) * 1e3:.0f} ms, " + spares + (f"new RAM allocated {allocating * 1e3:.0f} ms, locked {locking * 1e3:.0f} ms, " if allocating + locking else "spare buffer, ")
                      + f"copy {(filled_at - room - allocating - locking) * 1e3:.0f} ms")
            records[0].vram_only = self.vram_only.pop(entry, None) # its weights made at load (_records_apart: the first buffer): their only copy is now there
            self.in_place_records[entry] = records
            for record in records:
                self.in_place_moved.discard(id(record))
            self._entry_pinning_changed(entry)
        unloading = time.perf_counter()
        self.gpu_unload_blocks(model_id, name) # its VRAM goes, its pinned parameters back in the modules
        done = time.perf_counter()
        timing = f" in {(done - started) * 1e3:.0f} ms ({timing + ', ' if timing else ''}VRAM freed {(done - unloading) * 1e3:.0f} ms)" if self.verboseLevel >= 2 else ""
        self._trace(f"'{entry}' ({self.blocks_of_modules_sizes[entry] / ONE_MB:0.0f} MB): VRAM -> reserved RAM ({'copied' if copied else 'its pinned buffer kept, no copy'}), read in place from there{timing}")
        self.in_place_views[entry] = views
        self.preloaded_blocks_per_model[model_id][name] = 0
        self._watch_in_place(model_id, entry, views)
        self._install_in_place(model_id, entry, views, True)
        self.models[model_id]._mm_in_place = True # its pinned RAM is never given to another object's pinned pool (_reclaim_pinned)
        return True

    def _demote_to_reserved(self, need, running=False, exclude=()):
        """Shared-memory GPU, VRAM short: the blocks of its models in VRAM leave it (their models stay loaded), the least recently used models
        first, their last blocks first; running: not the block running nor one being transferred. A block whose overflow buffers are still
        pinned is read in place from them, the others go to plain RAM (their private weights copied back from VRAM: _restore_private) and
        stream when they run. Back to VRAM at their next quiet point with room (_fill_vram). Returns the VRAM freed."""
        from . import allocator
        if not self.in_place or need <= 0 or torch.cuda.is_current_stream_capturing():
            return 0
        before, done, started = allocator.stats()["allocated"], False, time.perf_counter()
        for model_id in sorted([model_id for model_id in self.active_models_ids if model_id not in exclude], key=lambda model_id: self.used.get(model_id, 0)):
            preloaded, moves = self.preloaded_blocks_per_model[model_id], {}
            for name in builtins.list(reversed(preloaded)):
                entry = model_id + "/" + name
                if not preloaded.get(name) or entry in self.in_place_views or not self.block_in_vram(model_id, name):
                    continue
                if running and (name == self.loaded_blocks[model_id] or entry in self.prefetch_futures or entry in self.inflight):
                    continue
                # a block whose overflow buffers are still pinned is read in place from them, the others go to plain RAM (streamed when they run)
                target = "reserved RAM" if self._park_block_in_reserved(model_id, name) else "plain RAM" if self._drop_to_plain(model_id, name) else None
                if target is None:
                    done = True
                    break
                count, total = moves.get(target, (0, 0))
                moves[target] = (count + 1, total + self.blocks_of_modules_sizes[entry])
                if before - allocator.stats()["allocated"] >= need:
                    done = True
                    break
            if moves:
                self._relink(model_id)
                for target, (count, total) in moves.items():
                    self._trace(f"'{model_id}': {count} blocks ({total / ONE_MB:0.0f} MB) VRAM -> {target} (VRAM short{'' if running else ', parked'})")
            if done:
                break
        freed = builtins.max(0, before - allocator.stats()["allocated"])
        if freed and self.verboseLevel >= 1:
            tqdm.write(f"VRAM short, {freed / ONE_MB:0.0f} MB of {'' if running else 'parked '}models moved out of VRAM (to reserved RAM, read in place, or to plain RAM) in {time.perf_counter() - started:0.2f} s")
        return freed

    def _drop_to_plain(self, model_id, name):
        """Shared-memory GPU, VRAM short: a block in VRAM whose tensors are on their sources (the views of its checkpoint, or its private
        weights, copied back from VRAM by gpu_unload_blocks) leaves VRAM for plain RAM, streamed when it runs (its held VRAM addresses stay, for
        its graphs when it comes back). False if its overflow buffers are still pinned (_park_block_in_reserved reads those in place)."""
        entry = model_id + "/" + name
        records = self.in_place_records.get(entry)
        if records and builtins.any(record.state == "locked" for record in records):
            return False
        self.in_place_spare.pop(entry, None)
        private = entry in self.vram_only
        self.gpu_unload_blocks(model_id, name)
        self.preloaded_blocks_per_model[model_id].pop(name, None)
        self._trace(f"'{entry}' ({self.blocks_of_modules_sizes[entry] / ONE_MB:0.0f} MB): VRAM -> plain RAM ({'its weights copied back from VRAM' if private else 'its VRAM freed, read again from its checkpoint when it runs'})")
        return True

    def _pin_block_from_sources(self, model_id, name):
        """Shared-memory GPU, VRAM full: a block its model streams goes to reserved RAM instead, read in place (no transfer at each pass): its
        freed buffers filled again from their sources, or one made for it. False if the reserved RAM is short even after the lower-priority
        objects gave theirs."""
        entry = model_id + "/" + name
        records = self.in_place_records.get(entry)
        if records is None:
            planned = self._plan_block_buffer(entry)
            if planned is None:
                return False
            records = [planned]
        # a parked buffer unlocked (weights made at load, their only copy): its RAM locked again, no copy; the freed ones filled again from
        # their sources (the checkpoint's weights of the same block, in buffers apart: _records_apart)
        relocked = [record.state == "unlocked" for record in records]
        if builtins.any(record.state not in ("unlocked", "freed") for record in records):
            return False
        new = builtins.sum(record.nbytes for record, again in builtins.zip(records, relocked) if again) \
            + _new_reserved_bytes([record for record, again in builtins.zip(records, relocked) if not again]) # spare buffers hold the others
        if new and not self._make_reserved_room(new, overflow=True):
            return False
        undo = lambda done: [record.unlock() if again else record.free() for record, again in done] # an unlocked buffer may hold the only copy of its weights
        with torch.inference_mode(False): # parameters repointed
            for index, (record, again) in enumerate(builtins.zip(records, relocked)):
                if not (record.lock() if again else record.refill()):
                    undo(builtins.list(builtins.zip(records, relocked))[:index])
                    return False
            found = self._views_of(entry, records, {})
            if found is None:
                undo(builtins.zip(records, relocked))
                return False
        relock = builtins.all(relocked)
        views = found[0]
        self.in_place_records[entry] = records
        for record in records:
            self.in_place_moved.discard(id(record))
        self._entry_pinning_changed(entry)
        self.in_place_views[entry] = views
        self.preloaded_blocks_per_model[model_id][name] = 0
        self._watch_in_place(model_id, entry, views)
        if model_id in self.active_models_ids:
            self._install_in_place(model_id, entry, views, True)
        self.models[model_id]._mm_in_place = True
        self._trace(f"'{entry}' ({self.blocks_of_modules_sizes[entry] / ONE_MB:0.0f} MB): RAM -> reserved RAM ({'its buffer locked again in place' if relock else 'copied'}), overflow read in place")
        return True

    def _overflow_to_reserved(self, target):
        """VRAM full (_fill_vram): the blocks that target, the model being called, still streams move to reserved RAM, read in place there,
        in their order, as far as the reserved RAM holds them; the others keep streaming. Not the block loaded nor one being transferred."""
        pinned_bytes = 0
        for model_id in [target]:
            preloaded, prefix, changed = self.preloaded_blocks_per_model[model_id], model_id + "/", False
            for entry in [entry for entry in self.blocks_of_modules if entry.startswith(prefix) and self.blocks_of_modules_sizes[entry]]:
                name = entry[len(prefix):]
                if name in preloaded or entry in self.in_place_views or name == self.loaded_blocks[model_id] or entry in self.inflight or entry in self.prefetch_futures:
                    continue
                if not self._pin_block_from_sources(model_id, name):
                    break
                pinned_bytes += self.blocks_of_modules_sizes[entry]
                changed = True
            if changed:
                self._relink(model_id)
                self._trace(f"'{model_id}': {self._placement(model_id)} (VRAM full: streamed blocks moved to reserved RAM, read in place)")
        if pinned_bytes and self.verboseLevel >= 1:
            tqdm.write(f"VRAM full: {pinned_bytes / ONE_MB:0.0f} MB of streamed blocks now read in place from reserved RAM")

    def _unpin_block(self, entry):
        """A block read in place from reserved RAM goes back to plain RAM and is streamed when it runs: room in reserved RAM for a block of a
        higher priority (_make_reserved_room). Its buffers are freed, its parameters back on their views of the file; a parked buffer holding
        weights made at load (their only copy) is only unlocked, its RAM staying theirs, pageable. False if its buffers cannot be freed (made
        at load, or shared)."""
        records = self.in_place_records.get(entry)
        if not records or builtins.any(record.state != "locked" for record in records) or not self._exclusive(entry, records):
            return False
        model_id, name = entry.split("/", 1)
        views = self.in_place_views.pop(entry)
        self.in_place_watched.discard(entry)
        if model_id in self.active_models_ids:
            self.gpu_unload_blocks(model_id, name) # its views leave the modules
        self.preloaded_blocks_per_model[model_id].pop(name, None) # streamed from now on
        del views
        with torch.inference_mode(False): # parameters repointed
            for record in records: # at a quiet point: unlocking waits for the GPU
                record.free() if record.vram_only is None else record.unlock() # weights made at load: their buffer apart (_records_apart)
        place = "buffers freed, read again from its checkpoint" if records[0].vram_only is None else "its weights made at load unlocked in place" \
            + (", the others freed, read again from its checkpoint" if len(records) > 1 else "")
        self._entry_pinning_changed(entry)
        self._relink(model_id)
        self._trace(f"'{entry}' ({self.blocks_of_modules_sizes[entry] / ONE_MB:0.0f} MB): reserved RAM -> plain RAM ({place})")
        return True

    def _make_reserved_room(self, nbytes, overflow=False):
        """Reserved RAM for nbytes more within the Reserved RAM budget (shared-memory GPU): overflow, for the model running, whose blocks VRAM
        cannot hold; otherwise for a block of this object leaving VRAM (_park_block_in_reserved). The idle models of the other objects give
        theirs (the pinned pool's reclaim), then the blocks read in place from reserved RAM go back to plain RAM (_unpin_block): those of the
        parked or idle objects of a lower priority (the lowest class and least recently used first; a running object outranks them all),
        then, for an overflow, those of this object's models other than the one running. A parked object's block never takes the room of the
        overflow of a running one. The budget is the Reserved RAM's (perc_reserved_mem_max of the machine's RAM, within a RAM budget: --max-ram),
        and the system keeps POOL_RAM_FLOOR of RAM available (of the RAM budget's, with one), as the pinned pool does. Whether it fits now."""
        cap = self.max_reservable_memory
        fits = lambda: pinned.fits(nbytes, cap) and psutil.virtual_memory().available >= POOL_RAM_FLOOR + nbytes
        if fits():
            return True
        _release_spares(fits) # the locked buffers kept for reuse first: they hold nothing
        _shrink_caches(fits, self) # then the caches grown into reserved RAM (the n-gram rows of a language model): its lowest priority
        if fits():
            return True
        _pool._reclaim_pinned(self, nbytes)
        if fits():
            return True
        # then the other objects parked or idle of a lower priority, the lowest class and least recently used first, then (an overflow) this
        # object's models other than the one running (e.g. a pipeline's text encoder while its transformer runs)
        running = not self.parked
        lower = [other for other in builtins.list(_managers) if other is not self and other.models is not None and other.in_place and (other.parked or not other.active_models_ids)
                 and (running or memory_pressure._rank(other) < memory_pressure._rank(self))]
        unpinned = {}
        try:
            for other in [*sorted(lower, key=memory_pressure._rank), *([self] if overflow else [])]:
                for entry in builtins.list(other.in_place_views):
                    if (other is not self or entry.split("/", 1)[0] != self.in_place_called) and other._unpin_block(entry):
                        count, total = unpinned.get(entry.split("/", 1)[0], (0, 0))
                        unpinned[entry.split("/", 1)[0]] = (count + 1, total + other.blocks_of_modules_sizes[entry])
                        if fits():
                            return True
            return fits()
        finally:
            if unpinned and self.verboseLevel >= 1:
                tqdm.write(f"Reserved RAM short: {builtins.sum(count for count, _ in unpinned.values())} blocks ({builtins.sum(total for _, total in unpinned.values()) / ONE_MB:0.0f} MB) "
                           f"back to plain RAM, streamed when they run: " + ", ".join(f"'{model_id}' {count} ({total / ONE_MB:0.0f} MB)" for model_id, (count, total) in unpinned.items()))

    def _check_in_place_rows(self, model_id, blocks_name, entry_name, args, kwargs):
        """A block read in place with 16-bit matrices (in_place_watched), at a call: with few rows (IN_PLACE_MIN_ROWS), as a decoder's token
        by token, its matrix products read their weights from RAM much slower than from VRAM (cuBLAS), while thousands of rows run at about
        the same speed. Such a block goes to VRAM, through the usual transfer, for good."""
        # the rows of the hidden states: its input with the widest last dimension, not a conditioning vector or a RoPE table passed beside them
        # (a (tokens, pairs, 2) table has many "rows"); hidden states handed over in a list (x_list, freed by the callee) count too
        values = [item for value in (*args, *kwargs.values()) for item in (value if isinstance(value, (builtins.list, builtins.tuple)) else (value,))]
        x = builtins.max((value for value in values if isinstance(value, torch.Tensor) and value.is_floating_point() and value.dim() >= 2 and value.shape[-1]), key=lambda value: (value.shape[-1], value.numel()), default=None) # floating point: not a boolean mask
        rows = None if x is None else x.numel() // x.shape[-1]
        if rows is None or rows > IN_PLACE_MIN_ROWS or torch.cuda.is_current_stream_capturing():
            return
        self.in_place_watched.discard(entry_name)
        self.in_place_spare[entry_name] = self.in_place_views.pop(entry_name) # kept if its buffers stay pinned (_free_block_ram)
        self.gpu_unload_blocks(model_id, blocks_name)
        self.preloaded_blocks_per_model[model_id][blocks_name] = self.blocks_of_modules_sizes[entry_name]
        self.gpu_load_blocks(model_id, blocks_name, preload=True)
        self._free_block_ram(entry_name) # in VRAM now: its reserved RAM goes (pinned again from VRAM if it moves back)
        self._relink(model_id)
        if self.verboseLevel >= 1:
            tqdm.write(f"Model '{model_id}': block '{blocks_name}' called with {rows} rows (input {tuple(x.shape)}), moved from reserved RAM to VRAM ({self.blocks_of_modules_sizes[entry_name] / ONE_MB:.0f} MB)")

    def _install_in_place(self, model_id, entry_name, views, preload):
        # the views of a block read in place (_map_in_place), and the GPU copies of its LoRAs, as copy_block installs transferred tensors
        model = self.models[model_id]
        loras_active_adapters = getattr(model, "_loras_active_adapters", None)
        loras_model_data = getattr(model, "_loras_model_data", None) if loras_active_adapters else None
        loras_modules = {}
        for (parent_module, n, _, _, tied_param), view in builtins.zip(self.blocks_of_modules[entry_name], views):
            if tied_param is not None:
                tied_p = getattr(tied_param[0], tied_param[1])
                if tied_p.is_cuda:
                    view = tied_p
                else:
                    _install_tensor(tied_param[0], tied_param[1], view)
            _install_tensor(parent_module, n, view)
            if loras_model_data is not None and parent_module in loras_model_data:
                loras_modules[parent_module] = loras_model_data[parent_module]
        if loras_modules:
            self._move_loras(loras_active_adapters, loras_modules, True, model, skip_idle=not preload)

    def gpu_load_blocks(self, model_id, blocks_name, preload = False, resume=False):
        # cl = clock.start()


        if not preload and blocks_name is not None and blocks_name in self.deferred.get(model_id, ()):
            self._load_deferred(model_id, blocks_name) # its first run since a fill kept it for VRAM: there from now on
            return
        entry_name = model_id if blocks_name is None else model_id + "/" + blocks_name
        views = self.in_place_views.get(entry_name)
        if views is not None: # read in place from reserved RAM: nothing to transfer
            self._install_in_place(model_id, entry_name, views, preload)
            return
        self._pin_kept(model_id, entry_name)

        def copy_block(stream_to_use, copied, parallel_staging, moved): # copied: the entry of the block copied (this one or one transferred ahead); moved: parameters already on the GPU, by index
            blocks_params, copied_name = self.blocks_of_modules[copied], None if copied == model_id else copied[len(model_id) + 1:]
            model = self.models[model_id]
            loras_modules = {}
            loras_active_adapters =  getattr(model ,"_loras_active_adapters", None)
            if loras_active_adapters == None or len(loras_active_adapters) == 0:
                loras_model_data = None
            else:
                loras_model_data =  getattr(model, "_loras_model_data", None)

            from . import allocator
            if copied in self.pins_ahead or copied in self.pin_jobs: # a streamed block (those kept in VRAM are pinned before: _pin_kept)
                self._queue_pins(copied) # its first run: the next blocks are pinned in order on pin_executor's thread meanwhile
                self._pin_ahead(copied) # this one now (the prefetch thread, one block ahead), or waited for; its transfers then read reserved RAM
            # the parts not in RAM read by the drive straight into the staging slots (read_ahead), or through the mapping for what the file
            # cache keeps for its next read; a block already moved as one buffer has only small tensors left: its copy was counted then
            direct, mapped = (self._reads_drive if moved is None else self._direct)(model_id, copied), self._mapped(model_id, copied)
            if moved is None and self._held_blocks(model_id) and self._kept_in_vram(model_id, copied_name):
                moved = self._held_views(stream_to_use, copied, parallel_staging, direct, mapped)  # as a block moved as one buffer: the same tensors at each load
            # a base or block kept in VRAM whose model's CUDA graphs may be kept: its tensors moved one by one are the same at each load
            kept = self._kept_tensors(model_id, copied, blocks_params) if moved is None or len(moved) < len(blocks_params) else None
            pool = self.slot_pools.get(model_id) if kept is not None else None
            with torch.cuda.stream(stream_to_use), allocator.weight_allocations(): # weights: the attention kit's measures of VRAM leave them out
                for i, param in enumerate(blocks_params):
                    parent_module, n, p, is_buffer, tied_param = param

                    if tied_param != None:
                        tied_p = getattr( tied_param[0], tied_param[1]) 
                        if tied_p.is_cuda:
                            _install_tensor(parent_module, n , tied_p)
                            continue
                    # if hasattr(p,'_data'):
                    #     if not p._data.is_pinned() or not p._scale.is_pinned():
                    #         pass
                    # else:
                    #     if  not p.data.is_pinned():
                    #         pass

                    if moved is not None and i in moved:
                        q = self.stager.checked(p, moved[i])
                    elif kept is not None and i in kept:
                        q = self.stager.to_gpu(p, parallel_staging, model_id not in self.pool_models, direct=direct, mapped=mapped, out=kept[i])
                    elif kept is not None: # in the pool kept with the graphs; not an inference tensor, as blocks are also loaded outside inference mode
                        with torch.inference_mode(False), allocator.pool_allocations(pool, weights=True):
                            q = kept[i] = self.stager.to_gpu(p, parallel_staging, model_id not in self.pool_models, direct=direct, mapped=mapped)
                    else:
                        q = self.stager.to_gpu(p, parallel_staging, model_id not in self.pool_models, direct=direct, mapped=mapped) # the pool's blocks enter it locked in place
                    if not is_buffer:
                        q._is_param = True # parameter-ness without a wrapper, as nn.Parameter does for tensor subclasses: the cpu parameter is reinstalled on unload
                    _install_tensor(parent_module, n , q)

                    if tied_param != None:
                        _install_tensor(tied_param[0], tied_param[1], q)
                    del p, q
                    if loras_model_data != None:
                        lora_data =  loras_model_data.get(parent_module, None)
                        if lora_data != None:
                            loras_modules[parent_module]= lora_data
                if len(loras_modules) > 0:
                    self._move_loras(loras_active_adapters, loras_modules, True, model, skip_idle=not preload, mapped=mapped)

        def cpu_to_gpu(stream_to_use, copied, parallel_staging=lambda: True, moved=None):
            return copy_block(stream_to_use, copied, parallel_staging, moved)

        if self.ring is not None and self.pool_models and not preload and blocks_name is not None and self._ring_unused():
            self._release_ring(on_demand=True) # once, when the pinned pool holds every block streamed: unlocking the ring waits for the GPU
        if self.pool_models and not preload and blocks_name is not None and self in _pool.shortfalls and not torch.cuda.is_current_stream_capturing():
            _pool.reclaim_for(self) # blocks of its running models were refused for room: the idle models of other objects give it, once
        restoring = preload and entry_name in self.restoring
        if self.ring is None and self.ring_on_demand is not None and (not preload or restoring) and blocks_name is not None and self._needs_ring(model_id, entry_name):
            self._ring_for_streaming(model_id)
        pipelined = self.async_transfers and blocks_name != None and self.model_prefetch_window(model_id) > 0
        self.wait_prefetch() # the staging thread must not allocate memory freed below while it may still be read
        loaded_block = self.loaded_blocks[model_id]

        if not preload and loaded_block != None and self.auto_preload is not None and self.auto_preload.keep(model_id, loaded_block):
            loaded_block = self.loaded_blocks[model_id] = None # transferred into a buffer of its own, it stays in VRAM: preloaded from now on
        if not preload and loaded_block != None:
            if self.async_transfers:
                # The block may still be read by queued compute. Its memory, mostly allocated on the transfer stream, is then reused or
                # released in that stream's order: the stream waits for the compute queued so far, the GPU and not the host.
                self.transfer_stream.wait_stream(torch.cuda.current_stream())
            self.gpu_unload_blocks(model_id, loaded_block)
            if self.ready_to_check_mem():
                self.empty_cache_if_needed()


        # shared-memory GPU: the blocks that move to stay in VRAM (VRAM first, a parked model coming back) are reported by their moves' summaries
        # ([MMGP] lines), not one by one; the blocks streamed at each pass still are
        verbose = self.verboseLevel >= 2 and not (self.in_place and preload)
        if verbose:
            model = self.models[model_id]
            model_name = model._get_name()
                

        if resume and blocks_name is None:
            # The base of a returning model can arrive while the GPU is still running its predecessor.
            cpu_to_gpu(self.transfer_stream, entry_name)
            torch.cuda.current_stream().wait_stream(self.transfer_stream)
        elif restoring or resume:
            # Already in the residency plan. Use the same source selection, staging, held buffer and LoRA
            # installation as a normal preload. Only its own consumer waits, outside the block graph.
            if verbose:
                tqdm.write(f"Restoring model {entry_name} ({model_name}) in GPU")
            following = self._restore_following(entry_name) if restoring else ()
            if self.ring is not None:
                self._schedule_ring(entry_name, following=following)
            else:
                self._read_ahead_after(model_id, entry_name, (), following)
            self.restore_loading = entry_name
            try:
                transfer = self._transfer(self.transfer_stream, entry_name, cpu_to_gpu)
            finally:
                self.restore_loading = None
            if restoring:
                self.restore_events[entry_name] = transfer
            else:
                torch.cuda.current_stream().wait_event(transfer if isinstance(transfer, torch.cuda.Event) else self._wait_staged(transfer))
        elif pipelined:
            prev_entry = None if preload or loaded_block is None else model_id + "/" + loaded_block
            if prev_entry is not None and (self.next_blocks_names.get(prev_entry, None) is None or prev_entry in self.learned_links):
                self.next_blocks_names[prev_entry] = _learned_successor(self.link_history.setdefault(prev_entry, collections.deque(maxlen=8)), entry_name)
                self.learned_links.add(prev_entry)
            if verbose and entry_name not in self.inflight:
                tqdm.write(f"{'Preloading' if preload else 'Loading'} model {entry_name} ({model_name}) in GPU")
            self._load_pipelined(model_id, entry_name, cpu_to_gpu, verbose, preload)
        elif self.async_transfers and blocks_name != None:
            prev = self.prev_blocks_names[entry_name]
            # the block prefetched at its predecessor's load, unless that transfer was sent back since (_retire_inflight). A block loaded to stay
            # in VRAM (a deferred block's first run) is not the loaded block its successor tests: copied only if the prefetch did not install it
            # (wait_prefetch above), else each such block was copied twice
            first = not self.block_in_vram(model_id, blocks_name) if preload else \
                prev == None or loaded_block == None or prev != model_id + "/" + loaded_block or not self.block_in_vram(model_id, blocks_name)
            next_blocks_entry = self._next_block(entry_name)[0]
            if first:
                if verbose:
                    if preload:
                        tqdm.write(f"Preloading model {entry_name} ({model_name}) in GPU")
                    else:
                        tqdm.write(f"Loading model {entry_name} ({model_name}) in GPU")
                cpu_to_gpu(torch.cuda.current_stream(), entry_name)

            if preload: # a block loaded to stay in VRAM (a deferred block's first run): the transfer of the prefetch that installed it comes before its
                # computation on the GPU, while the host goes on (the staging slots wait for their own copies: Stager._acquire); a device
                # synchronization here left the GPU idle while the host recorded the block's capture and launched the next one
                torch.cuda.current_stream().wait_stream(self.transfer_stream)
            else:
                torch.cuda.synchronize()
            if not first:
                self._ensure_loras(model_id, entry_name)

            if next_blocks_entry != None:
                if verbose:
                    tqdm.write(f"Prefetching model {next_blocks_entry} ({model_name}) in GPU")
                self._pin_kept(model_id, next_blocks_entry)
                if self.needs_staging(next_blocks_entry):
                    self.submit_prefetch(next_blocks_entry, cpu_to_gpu, self.transfer_stream, next_blocks_entry, self.is_main_waiting)
                else:
                    cpu_to_gpu(self.transfer_stream, next_blocks_entry) #, self.default_stream

        else:
            if verbose:
                tqdm.write(f"Loading model {entry_name} ({model_name}) in GPU")
            cpu_to_gpu(self.default_stream, entry_name)
            torch.cuda.synchronize()
        if not preload:
            self.loaded_blocks[model_id] = blocks_name
        # shared-memory GPU: a block loaded to stay in VRAM no longer needs the checkpoint pages its copy read (its RAM is the VRAM's): they
        # leave the working set at once, on the standby list (moved back, it is parked from its VRAM copy, or read again from the file)
        if self._drops_pages(model_id) or self.in_place and preload:
            _drop_mapped_pages(self._mapped_pages(entry_name))

        # cl.stop()
        # print(f"load time: {cl.format_time_gap()}")

    def block_in_vram(self, model_id, blocks_name):
        # whether a block's tensors are all in VRAM: they are installed one by one, its last one last (a block being transferred is not; a
        # block whose small modules all joined the base has none)
        return builtins.all(getattr(parent_module, n).is_cuda for parent_module, n, *_ in self.blocks_of_modules[model_id + "/" + blocks_name][-1:])

    @_compiler_disabled
    def gpu_unload_blocks(self, model_id, blocks_name, keep_buffer=False):
        # keep_buffer: the model unloads, a block kept in VRAM keeps its buffer and tensors for its next load (kept_buffers)
        # cl = clock.start()
        entry_name = model_id if blocks_name is None else model_id + "/" + blocks_name
        self.wait_prefetch(entry_name) # a prefetch of this block may still be setting its parameters
        if self.restoring and entry_name in self.restoring:
            del self.restoring[entry_name]
            transfer = self.restore_events.pop(entry_name, None)
            if transfer is not None:  # an unused lookahead evicted under pressure: finish its writes before unmapping its buffer
                event = transfer if isinstance(transfer, torch.cuda.Event) else self._wait_staged(transfer)
                if not event.query():
                    event.synchronize()
        if entry_name in self.vram_only: # its VRAM held its only copy: back to plain RAM first
            self._restore_private(entry_name)
        self.inflight.pop(entry_name, None) # an unloaded block must be transferred again
        self._free_slot(entry_name)
        if blocks_name != None and blocks_name == self.loaded_blocks[model_id]:
            self.loaded_blocks[model_id] = None 


        # shared-memory GPU: the blocks kept in VRAM leave it in moves reported by their summaries ([MMGP] lines), not one by one
        quiet = self.in_place and (blocks_name is None or blocks_name in self.preloaded_blocks_per_model[model_id])
        blocks_name = model_id if blocks_name is None else model_id + "/" + blocks_name
        if self.verboseLevel >=2 and not quiet:
            model = self.models[model_id]
            model_name = model._get_name()
            tqdm.write(f"Unloading model {blocks_name} ({model_name}) from GPU")
 
        blocks_params = self.blocks_of_modules[blocks_name]
        model = self.models[model_id]
        loras_modules = {}
        loras_active_adapters =  getattr(model ,"_loras_active_adapters", None)
        loras_model_data =  getattr(model, "_loras_model_data", None) # every LoRA copy goes, including those of adapters deactivated meanwhile

        for param in blocks_params:
            parent_module, n, p, is_buffer, _  = param
            _install_tensor(parent_module, n , p) # the original cpu tensor
            del p

            if loras_model_data != None:
                lora_data =  loras_model_data.get(parent_module, None)
                if lora_data != None:
                    loras_modules[parent_module]= lora_data

        if len(loras_modules) > 0:
            self._move_loras(loras_active_adapters, loras_modules, False, model)
        from . import allocator
        kept = self.kept_buffers.get(entry_name)
        held = None if kept is None else allocator.held_mapped(kept[0])
        if held is not None:  # a held buffer: its VRAM goes back (if not already), its addresses and tensors stay for the block's next load
            if held:
                allocator.suspend_held(kept[0])
        elif not keep_buffer and (entry_name in self.kept_buffers or entry_name in self.kept_tensors):
            self._drop_kept(entry_name)

        # cl.stop()
        # print(f"unload time: {cl.format_time_gap()}")

    # @torch.compiler.disable()
    def gpu_load(self, model_id):
        with self.park_lock:  # as unload_all: trim_idle (another thread) only acts between them, while nothing of this object is in VRAM
            self._gpu_load(model_id)

    def _gpu_load(self, model_id):
        _active()
        if self.verboseLevel >= 2:
            from . import plan_report
            if "machine" not in self.plan_reports:
                plan_report.machine(self)
                self.plan_reports["machine"] = True
            self.plan_reports.pop(("experts", model_id), None)
            self.plan_reports.pop(("blocks", model_id), None)
        self._purge_kept_if_ram_short([model_id])
        from .auto_preload import end_open_cycles
        end_open_cycles(self, model_id)  # the VRAM this model takes is not the activations of the cycles other models left open
        self.pages_dropped.discard(model_id)
        self.pages_dropped.discard((model_id, "experts"))
        if self.auto_preload is not None:
            self.auto_preload.before_load(model_id)
        ring = self._quiet_point(model_id)
        model = self.models[model_id]
        self.active_models.append(model)
        self.active_models_ids.append(model_id)
        try:
            runtime._load_resources(self, model_id)
            if self.auto_preload is not None:
                self.auto_preload.on_load(model_id)
            self._plan_cached(model_id, ring) # once the blocks that come back to VRAM with it are known
            blocks, load_started = [None, *self.preloaded_blocks_per_model[model_id]], time.perf_counter()
            if self.verboseLevel >= 2:
                self._staging_counts()
            self._load_kept(model_id, blocks)
            if self.in_place: # shared-memory GPU: VRAM first for this model, its overflow read in place from reserved RAM
                self._fill_vram(model_id)
        except BaseException:
            # a load that failed (VRAM short: an out of memory error) leaves no model half loaded: what it moved goes back and the model is
            # no longer active, so that its next call loads it again (it stayed active, its weights partly in RAM: every later call failed)
            self._unload(keep=[other for other in self.active_models_ids if other != model_id])
            raise
        if self.verboseLevel >= 2:
            if self.in_place or read_ahead.direct_mode() != "auto":
                plan_report.blocks(self, model_id, _stream_floor(self, model_id))
            self._trace(f"'{model_id}' loaded: {self._placement(model_id)} in {time.perf_counter() - load_started:0.2f} s{self._staging_counts()} (for {self._caller()})")

    def _quiet_point(self, model_id):
        # the room in RAM for what model_id, about to run, sends to the GPU: the models that ran before have finished. The staging ring it may make
        need, whole = self._pool_need(model_id)
        alone = builtins.all(self.idle(other) for other in self.active_models_ids if other != model_id)
        if whole and self.ring is not None and alone and not self.ring.jobs and self.ring.size < 2 * self._ring_bound(model_id):
            self._release_ring(on_demand=True) # made for the smaller blocks of another model: made again for this one's if it needs one
        staging = need or (whole and self.auto_preload is not None and self.auto_preload.pin_target(model_id) is not None)
        ring = RING_DEFAULT_BLOCKS * self._ring_bound(model_id) if staging and self.ring is None and self.ring_on_demand is not None else 0
        reclaimed = self._reclaimed_bytes(model_id) # its buffers pinned for good that the pinned pool took while it did not run
        ram = 0 if model_id in self.pool_models else self._mapped_bytes(model_id) # the checkpoint pages its transfers read (a pool model's: in need)
        _pool.make_room(self, model_id, need + reclaimed, whole, ring, ram)
        if reclaimed:
            self._refill_pinned(model_id)
        return ring

    def _plan_restore(self, model_id, blocks):
        # Keep the exact set on_load chose, including any holes in a tower. A tower starts on first use
        # (a direction or reference can be absent). Do not queue through a hole ahead of a streamed block.
        towers = getattr(self.models[model_id], "_mm_restore_towers", ())
        if not (PROGRESSIVE_RESTORE and towers and self.async_transfers and self.shared_weight_stream and self.suspendable
                and not self.in_place and model_id not in self.cpu_compute and self.auto_preload is not None
                and self.auto_preload.resumed(model_id)):
            return blocks
        # A model that fits in VRAM never streamed a block: it has no staging ring yet, without which nothing is transferred ahead
        if self.ring is None and self.ring_on_demand is not None and not self.model_prefetch_window(model_id):
            self._ring_for_streaming(model_id)
        if not self.model_prefetch_window(model_id):
            return blocks
        plan = self.auto_preload.plans[model_id]
        kept, prefix = self.preloaded_blocks_per_model[model_id], model_id + "/"
        for tower, floors in plan.towers:
            if tower not in towers:
                continue
            run = []
            for name, size in floors:
                if name not in kept or not size:
                    run = []
                    continue
                entry = prefix + name
                self.restoring[entry] = (run, len(run))
                run.append(entry)
        return [name for name in blocks if name is None or prefix + name not in self.restoring]

    def _restore_following(self, entry):
        run, index = self.restoring[entry]
        for following in run[index + 1:]:
            if following not in self.restoring:
                break  # an adaptive cut split the original run
            yield following

    def _restore_block(self, model_id, entry):
        if self.restoring[entry][1] == 0:
            self._queue_pins(entry, self._restore_following(entry))
        if entry not in self.restore_events:
            self.gpu_load_blocks(model_id, entry[len(model_id) + 1:], preload=True)
        for i, following in enumerate(self._restore_following(entry)):
            if i >= self.model_prefetch_window(model_id):
                break
            if following in self.restore_events:
                continue
            # Let the copier work on the next pageable block while this one runs, without
            # waiting here for a disk read. take() waits at that block if it is still pending.
            if self.ring is not None:
                job = self.ring.jobs.get(following)
                if job is not None and not job.done():
                    break
            self.gpu_load_blocks(model_id, following[len(model_id) + 1:], preload=True)
        transfer = self.restore_events.pop(entry, None)
        self.restoring.pop(entry, None)
        if transfer is not None:
            torch.cuda.current_stream().wait_event(transfer if isinstance(transfer, torch.cuda.Event) else self._wait_staged(transfer))

    def _load_kept(self, model_id, blocks):
        # the base (None) and blocks of a model that stay in VRAM, loaded one after the other
        immediate = self._plan_restore(model_id, blocks)
        resume, blocks = len(immediate) < len(blocks), immediate
        if resume:
            self.fresh_slots.add(model_id)
        report_progress("Moving Weights to GPU", 0, len(blocks))
        # the drive reads the next ones while each is copied to VRAM: into their buffers pinned ahead, or their pages through the mapping
        entries = [model_id if block_name is None else model_id + "/" + block_name for block_name in blocks]
        self._queue_pins(entries[0], entries[1:])
        for index, block_name in enumerate(blocks):
            # Allocation pressure can shrink the automatic preload even while this loop is copying it.
            if block_name is not None and block_name not in self.preloaded_blocks_per_model[model_id]:
                continue
            self._read_ahead_after(model_id, entries[index], (), entries[index + 1:])
            self.gpu_load_blocks(model_id, block_name, True, resume=resume)
            if block_name is not None and block_name not in self.preloaded_blocks_per_model[model_id]:
                self.gpu_unload_blocks(model_id, block_name)  # left out of the preload by an allocation of its own transfer
            report_progress("Moving Weights to GPU", index + 1, len(blocks))

    def idle(self, model_id):
        """Whether a model does not run: not loaded, or parked with its object."""
        return model_id not in self.active_models_ids or self.parked

    def _free_idle_slots(self, model_id):
        # the VRAM slots of the blocks that a model which does not run streamed: freed, or (held, for its CUDA graphs) suspended at the same addresses
        from . import allocator
        for slot_no, slot in enumerate(self.block_slots.get(model_id, ())):
            if slot[0] is None or slot[1] is not None:
                continue
            held = allocator.held_mapped(slot[0])
            if held is None:
                slot[0] = None
                self.slot_views = {key: views for key, views in self.slot_views.items() if key[1] != slot_no or not key[0].startswith(model_id + "/")}
            elif held:
                allocator.suspend_held(slot[0])

    def unload_all(self, *, keep=(), collect=True, _next_model=None):
        with self.park_lock:
            # shared-memory GPU: the models stay, parked: what needs their VRAM takes it (reclaim_parked: their blocks to reserved RAM first,
            # whole models last); a model switch unloads them (release)
            if self.in_place and self.active_models_ids and self.park(release="models"):
                return
            self._unpark()
            self._unload(keep, collect=collect, next_model=_next_model)

    def make_suspendable(self):
        """Its models keep their CUDA graphs when they unload (suspend, unload_all), with what the graphs read at the same addresses, until
        release(). Call it before the models first run: their graphs then own their buffers (in their pools, kept with them) instead of
        borrowing the callers' tensors, and their slots join the pool of their weights; graphs captured before are dropped."""
        self.suspendable = True
        for graphs in self.cuda_graphs.values():
            if not graphs.keeping:
                graphs.keeping = True
                graphs.clear()

    def suspend(self, *, collect=True):
        """Its models leave VRAM as with unload_all() and give the same VRAM back, keeping what their CUDA graphs read so that they replay at
        their next load instead of being captured again: the graphs (their pools' VRAM given back, their addresses kept, their executables
        dropped once other graphs need room), the held buffers of the blocks kept in VRAM and the pool of their other weights (VRAM given
        back, addresses and tensors kept), the streaming slots (make_suspendable, which a first suspend calls if needed).
        For frequent handoffs where no GPU tensors are held in reference cycles, collect=False leaves cyclic garbage to Python's
        normal collection and the next release. Device synchronization, graph suspension and allocator cleanup still run."""
        with self.park_lock:
            self.make_suspendable()
            self._unpark()
            self._unload(collect=collect)

    def park(self, release="models", state_bytes=0):
        """Its models stay loaded while other models or code use the GPU (another offload object, a model outside MMGP): their VRAM is
        reclaimed, from the allocating thread, only as allocations need it (mmgp.memory_pressure), before the VRAM of the models running:
        expert copies and state kept in VRAM, the preloaded blocks (the least recently used models first), the disposable assets its models'
        code declared (runtime.disposable, e.g. a language model's KV cache), then, if that is not enough, release="models": whole models
        (they come back at their next forward); "blocks": nothing more (their bases stay in VRAM); a callable: release() is called once, to
        free the owner's state (state_bytes of VRAM) and unload the models. Call it on the thread running the models, between their calls; unpark() before they run again (their hooks unpark too).
        Needs the MMGP VRAM allocator, which asks for VRAM it misses: returns False without it, the models keep their VRAM."""
        from . import allocator
        if allocator.active != "vmm" or not self.active_models_ids:
            return False
        with self.park_lock:
            self.wait_prefetch()
            torch.cuda.synchronize() # nothing of these models runs any more: other threads may release them
            self.parked_stamps = {model_id: self.used.get(model_id) for model_id in self.active_models_ids}
            self._undefer() # the blocks their models did not run since the last fill: as they were
            if self.auto_preload is not None:
                self.auto_preload.on_park()
            if self.in_place:
                self._work_switch(None)
            if not self.parked and self.verboseLevel >= 2:
                self._trace(f"parked {self.active_models_ids} (release={release if isinstance(release, str) else 'callback'}, for {self._caller()}): " + "; ".join(f"'{model_id}' {self._placement(model_id)}" for model_id in self.active_models_ids))
            self.parked, self.park_release, self.park_state_bytes, self.parked_size = True, release, state_bytes, None
            if self.in_place:
                self._release_unused_spares() # the GPU is idle (synchronized above): unlocking costs only itself
            memory_pressure.park(self)
            from .cuda_graphs import owners_changed
            for graphs in self.cuda_graphs.values():
                graphs.parked = True
            owners_changed()  # the graphs of its models idle: their executables give their VRAM to the next graphs made
        return True

    def unpark(self, model_id=None):
        """The models run again (park), on the calling thread: what was released comes back as they run. model_id: the model about to be
        called, if known (by default the one called last)."""
        with self.park_lock:
            if self.parked and self.auto_preload is not None:
                self.auto_preload.thread = threading.get_ident()
            self._unpark()
            if self.in_place: # shared-memory GPU: what left VRAM while parked comes back to it, the model about to be called first
                self._fill_vram(model_id)

    def _unpark(self):
        if self.parked:
            if self.verboseLevel >= 2:
                self._trace(f"unparked {self.active_models_ids} (for {self._caller()})")
            self.parked, self.park_release, self.park_state_bytes, self.parked_size = False, None, 0, None
            self.pages_dropped.clear() # its models run again without a gpu_load: their pages may come back
            memory_pressure.unpark(self)
            for graphs in self.cuda_graphs.values():
                graphs.parked = False

    def last_used(self):
        return builtins.max((self.used.get(model_id, 0) for model_id in self.active_models_ids), default=0)

    def preloaded_bytes(self):
        """VRAM of the preloaded blocks (a manual VRAM Preload or the automatic preload) of the models loaded now: what park() would keep
        for their next call beyond their bases."""
        return builtins.sum(size for model_id in self.active_models_ids for name, size in self.preloaded_blocks_per_model[model_id].items() if self.block_in_vram(model_id, name))

    def parked_bytes(self):
        """VRAM the parked models would give back (park), for the plans of the other models: their preloaded blocks, with release "models" or
        a callable also their bases, expert copies and state kept in VRAM, and the owner's state with a callable (not their disposable
        assets, which go only when an allocation finds the VRAM short)."""
        if self.parked_size is None:
            total = 0
            for model_id in self.active_models_ids:
                total += builtins.sum(size for name, size in self.preloaded_blocks_per_model[model_id].items() if self.block_in_vram(model_id, name))
                residency = self.expert_residency.get(model_id)
                if self.park_release != "blocks":
                    total += self.blocks_of_modules_sizes.get(model_id, 0) + self.state_bytes(model_id) + (0 if residency is None else residency.nbytes)
            self.parked_size = total + (self.park_state_bytes if callable(self.park_release) else 0)
        return self.parked_size

    def reclaim_parked(self, need):
        """While parked, on the allocating thread (mmgp.memory_pressure): VRAM of these models for an allocation that misses need bytes."""
        from . import allocator
        if need <= 0 or not self.park_lock.acquire(blocking=False):
            return 0
        try:
            if not self.parked:
                return 0
            self.parked_size, freed = None, 0
            if self.in_place: # shared-memory GPU: its blocks in VRAM move to reserved RAM first, read in place there (back at unpark)
                freed += self._demote_to_reserved(need)
                if freed >= need:
                    return freed
            for client in memory_pressure.clients_of(self): # expert copies and state kept in VRAM, then the preloaded blocks
                freed += client.on_pressure(need - freed, parked=True)
                if freed >= need:
                    return freed
            if self.park_release == "blocks":
                return freed
            before = allocator.stats()["allocated"]
            if callable(self.park_release):
                release, self.park_release = self.park_release, "blocks" # once: what the owner keeps afterwards is its own
                try:
                    release()
                except Exception as exc: # the owner's code, inside an allocation: the allocation goes on with what was freed
                    tqdm.write(f"VRAM short: the release of parked models failed: {exc}")
            else:
                for model_id in sorted(self.active_models_ids, key=lambda model_id: self.used.get(model_id, 0)):
                    self._unload([name for name in self.active_models_ids if name != model_id], reclaim=True)
                    if freed + before - allocator.stats()["allocated"] >= need:
                        break
            released = before - allocator.stats()["allocated"]
            if released > 0:
                tqdm.write(f"VRAM short, {released / ONE_MB:0.0f} MB of parked models released")
            return freed + builtins.max(0, released)
        finally:
            self.parked_size = None
            self.park_lock.release()

    def _collect_after_unload(self, next_model):
        if next_model is None or self._switch_needs_gc(next_model):
            gc.collect()

    def _switch_needs_gc(self, model_id):
        # After dropping the old weights, ordinary reference counting has already released
        # unshared tensors. Defer a cycle scan only with room for the incoming model.
        need = self.blocks_of_modules_sizes.get(model_id, 0) + self.state_bytes(model_id)
        need += builtins.sum(self.preloaded_blocks_per_model[model_id].values())
        residency = self.expert_residency.get(model_id)
        if residency is not None:
            need += residency.nbytes
        return _needs_gc(need)

    def _unload(self, keep=(), reclaim=False, *, collect=True, next_model=None, release_label=None):
        # reclaim: models of a parked object, unloaded on another thread inside an allocation (reclaim_parked): their work is finished, and
        # the quiet-point work (pinned pool, caches) waits for their next load
        _active()
        self.wait_prefetch()
        if not reclaim:
            torch.cuda.synchronize() # blocks may still be read or written by queued work
        self._undefer() # the blocks deferred and not run: unloaded as they were (read in place, or streamed)
        unloaded = [model_id for model_id in self.active_models_ids if model_id not in keep]
        if diagnostics.enabled:
            diagnostics.finish_graph_buffers(self, unloaded)
        self.fresh_slots.difference_update(unloaded)
        if builtins.any(self.read_ahead_asked.pop(model_id, None) for model_id in unloaded):
            read_ahead.cancel_reads(id(self)) # their blocks no longer come next
        if unloaded and self.verboseLevel >= 2:
            self._trace(f"unloading {unloaded}{' (VRAM short, parked)' if reclaim else ''} (for {self._caller()})")
        for ring in list(self.state_rings): # the state kept in VRAM leaves with the weights of its model (streamed from RAM when it comes back)
            if ring.model_id in self.active_models_ids and ring.model_id not in keep:
                ring.drop_resident(park_slots=self.suspendable)
        for model_id, residency in self.expert_residency.items():
            if model_id not in keep:
                residency.unload()
        if self.ring is not None:
            self.ring.reset()
            if self.pool_models and not keep and self._ring_unused():
                self._release_ring(on_demand=True) # the pinned pool holds every block the models streamed: no ring until a block needs one
        for model_id in self.active_models_ids:
            if model_id in keep:
                continue
            self.gpu_unload_blocks(model_id, None, keep_buffer=True)
            for block_name in self.preloaded_blocks_per_model[model_id]:
                entry = model_id + "/" + block_name
                if self.in_place and self.verboseLevel >= 2 and self.blocks_of_modules_sizes[entry]:
                    place = "reserved RAM (read in place)" if entry in self.in_place_views else "VRAM" if self.block_in_vram(model_id, block_name) else None
                    if place is not None:
                        self._trace(f"'{entry}' ({self.blocks_of_modules_sizes[entry] / ONE_MB:0.0f} MB): {place} -> {'plain RAM, weights copied back from VRAM' if entry in self.vram_only else 'RAM'} (model unloaded)")
                self.gpu_unload_blocks(model_id, block_name, keep_buffer=True)

            loaded_block = self.loaded_blocks[model_id]
            if loaded_block != None:
                self.gpu_unload_blocks(model_id, loaded_block)
                entry_name = model_id + "/" + loaded_block
                next_blocks_entry = self._next_block(entry_name)[0]
                if next_blocks_entry != None:
                    pos = next_blocks_entry.rfind("/")
                    self.gpu_unload_blocks(model_id, next_blocks_entry[pos+1:])
                self.loaded_blocks[model_id] = None
            for entry in [entry for entry in self.inflight if entry.startswith(model_id + "/")]:
                self.gpu_unload_blocks(model_id, entry[len(model_id) + 1:])
            if self._drops_pages(model_id):
                # also the blocks that the staging ring copied ahead for a pass that did not come (the first ones, after the last one); the
                # pages already dropped cost almost nothing
                for entry in [entry for entry in self.blocks_of_modules if entry.split("/", 1)[0] == model_id]:
                    _drop_mapped_pages(self._mapped_pages(entry))

        if self.auto_preload is not None:
            self.auto_preload.on_unload([model_id for model_id in self.active_models_ids if model_id not in keep])
        # the graphs kept for the next generations (cuda_graphs.GRAPH_CACHE) give their VRAM back, the others go; so do the slots they read
        kept = {model_id for model_id, graphs in self.cuda_graphs.items() if model_id not in keep and graphs.suspend(keep=self.suspendable)}
        for model_id, residency in self.expert_residency.items():  # the job buffers and the table of addresses its graphs read: kept with them
            if model_id not in keep and model_id not in kept:
                residency.release_execution()
        for model_id in [model_id for model_id in {*self.block_slots, *self.slot_pools} if model_id not in keep]:
            if not (model_id in kept and self._suspend_slots(model_id)):
                self._drop_slots(model_id)
        runtime._unload_resources(self, [model_id for model_id in self.active_models_ids if model_id not in keep])
        self._purge_kept_if_ram_short(keep)
        self.slot_views = {key: views for key, views in self.slot_views.items() if key[0].split("/", 1)[0] in self.block_slots}
        self.active_models_ids = [model_id for model_id in self.active_models_ids if model_id in keep]
        self.active_models = [self.models[model_id] for model_id in self.active_models_ids]
        if reclaim:
            return
        _pool.make_room(self) # the entries of the pinned pool of the models that do not run leave if the RAM is short
        torch.cuda.empty_cache()
        if collect:
            if release_label is None:
                self._collect_after_unload(next_model)
            else:
                diagnostics.collect_release(release_label, "weights unloaded")
        self.last_reserved_mem_check = time.time()

    def move_args_to_gpu(self, dtype, *args, **kwargs):
        new_args= []
        new_kwargs={}

        for arg in args:
            if torch.is_tensor(arg):    
                if arg.dtype == torch.float32:
                    arg = arg.to(dtype).cuda(non_blocking=True)
                elif not arg.is_cuda:
                    arg = arg.cuda(non_blocking=True)
            new_args.append(arg)
        for k in kwargs:
            arg = kwargs[k]
            if torch.is_tensor(arg):
                if arg.dtype == torch.float32:
                    arg = arg.to(dtype).cuda(non_blocking=True)             
                elif not arg.is_cuda:
                    arg = arg.cuda(non_blocking=True)             
            new_kwargs[k]= arg
        
        return new_args, new_kwargs

    def ready_to_check_mem(self):
        if self.anyCompiledModule:
             return
        cur_clock = time.time()
        # can't check at each call if we can empty the cuda cache as quering the reserved memory value is a time consuming operation
        if (cur_clock - self.last_reserved_mem_check)<0.200:
            return False
        self.last_reserved_mem_check = cur_clock
        return True        


    def empty_cache_if_needed(self):
        mem_reserved = torch.cuda.memory_reserved()
        mem_threshold = 0.9*self.device_mem_capacity
        if mem_reserved >= mem_threshold:            
            mem_allocated = torch.cuda.memory_allocated()
            if mem_allocated <= 0.70 * mem_reserved: 
                # print(f"Cuda empty cache triggered as Allocated Memory ({mem_allocated/1024000:0f} MB) is lot less than Cached Memory ({mem_reserved/1024000:0f} MB)  ")
                torch.cuda.empty_cache()
                tm= time.time()
                if self.verboseLevel >=2:
                    tqdm.write(f"Empty Cuda cache at {tm}")
                # print(f"New cached memory after purge is {torch.cuda.memory_reserved()/1024000:0f} MB)  ")


    def any_param_or_buffer(self, target_module: torch.nn.Module):
        
        for _ in target_module.parameters(recurse= False):
            return True
        
        for _ in target_module.buffers(recurse= False):
            return True
        
        return False

    def _get_lora_scaling(self, loras_scaling, model, active_adapter):
        scaling_list = loras_scaling[active_adapter]
        if isinstance(scaling_list, list):
            step_no =getattr(model, "_lora_step_no", 0)
            return scaling_list[step_no]
        else:
            return float(scaling_list)



    def _lora_generic_forward(self, model, submodule, loras_data, func, *args, **kwargs) -> torch.Tensor:
        """A module other than a linear (a norm, a convolution) with full differences (.diff, stored where a LoRA's B goes, and .diff_b): its
        weight and bias get them for this call, then their values back in place. They keep their storage: a CUDA graph captured here reads it
        at each replay, and a copy made during the capture would live in the graph's pool (overwritten after it)."""
        changes = []
        for active_adapter in model._loras_active_adapters:
            data = loras_data.get(active_adapter + '_GPU', None)
            if data is None:
                continue
            scaling = self._get_lora_scaling(model._loras_scaling, model, active_adapter) * data[4]
            if scaling == 0:
                continue
            if data[5].get("type", "lora") == "diff" and data[1] is not None:
                changes.append((submodule.weight, data[1], scaling))
            if data[2] is not None:
                changes.append((submodule.bias, data[2], scaling))
        if not changes:
            return func(*args, **kwargs)
        saved = {id(tensor): (tensor, tensor.clone()) for tensor, _, _ in changes}
        for tensor, diff, scaling in changes:
            tensor.add_(diff, alpha=scaling)
        try:
            return func(*args, **kwargs)
        finally:
            for tensor, value in saved.values():
                tensor.copy_(value)


    def _dora_linear_forward(
        self,
        model,
        submodule,
        adapters_data,                # dict: name+"_GPU" -> [A, B, diff_b, g_abs, alpha, meta?]; g_abs=None means LoRA
        weight= None,
        bias = None,
        original_bias = True,
        dora_mode: str = "blend",     # "ref_exact" | "blend"
    ):
        active_adapters = getattr(model, "_loras_active_adapters", [])
        loras_scaling   = getattr(model, "_loras_scaling", {})
        # Snapshot base weight (safe for quantized modules)
        if weight is None:
            bias = submodule.bias
            original_bias = True
            if isinstance(submodule, QModuleMixin):
                weight = submodule.weight.dequantize()
            else:
                weight = submodule.weight.clone()

        base_dtype = weight.dtype
        eps = 1e-8
        W0 = weight.float()
        g0 = torch.linalg.vector_norm(W0, dim=1, keepdim=True, dtype=torch.float32).clamp_min(eps)  # [out,1]

        # Keep big mats in low precision
        # Wc = W0 if W0.dtype == compute_dtype else W0.to(compute_dtype)
        W0 /= g0
        weight[...]  = W0.to(base_dtype) 
        W0 = None

        dir_update = None          # Σ s * ((B@A)/g0)  in compute_dtype
        g = None                   # final magnitude: set absolute (ref_exact) or blended (blend)
        bias_delta = None          # Σ s * diff_b

        # Accumulate DoRA adapters only (g_abs != None)
        for name in active_adapters:
            data = adapters_data.get(name + "_GPU", None)
            if data is None: continue
            A, B, diff_b, g_abs, alpha = data[:5]
            if g_abs is None: continue  

            s = self._get_lora_scaling(loras_scaling, model, name) * float(alpha)
            if s == 0: continue

            # Direction update in V-space with row-wise 1/g0
            if (A is not None) and (B is not None):
                dV = torch.mm(B, A)      # [out,in], compute_dtype
                dV /= g0               # row-wise divide
                dV.mul_(s)
                dir_update = dV if dir_update is None else dir_update.add_(dV)


            if dora_mode == "ref_exact":
                # absolute magnitude (last one wins if multiple DoRAs present)
                g = g_abs
            elif dora_mode == "blend":
                # blend towards absolute magnitude proportional to s
                if g is None:
                    g = g0.clone()
                g.add_(g_abs.sub(g0), alpha=s)
            else:
                raise ValueError(f"Unknown dora_mode: {dora_mode}")

            # Optional bias deltas (not in reference, but harmless if present)
            if diff_b is not None:
                db = diff_b.mul(s)
                bias_delta = db if bias_delta is None else bias_delta.add_(db)
                db = None

        if g is None:
            g = g0  # no magnitude provided -> keep original

        # Re-normalize rows if we changed direction
        if dir_update is not None:
            weight.add_(dir_update)
            V = weight.float()
            Vn = torch.linalg.vector_norm(V, dim=1, keepdim=True, dtype=torch.float32).clamp_min(eps)
            V /= Vn
            V *= g
            weight[...] = V.to(base_dtype)
            V = None
        else:
            weight *= g
        # Recompose adapted weight; cast back to module dtype

        # Merge DoRA bias delta safely
        if bias_delta is not None:
            if bias is None:
                bias = bias_delta 
            else:
                bias = bias.clone() if original_bias else bias
                bias.add_(bias_delta)

        return weight, bias

    def _lokr_chunk_forward(self, x_2d, lokr_w1, lokr_w2, specs=None):
        n1 = int(lokr_w1.shape[1])
        n2 = int(lokr_w2.shape[1])
        if len(specs) == 0:
            return x_2d.new_zeros((x_2d.shape[0], 0))

        x_3d = x_2d.view(-1, n1, n2)
        pieces = []
        for r0, r1, c0, c1 in specs:
            y = torch.matmul(lokr_w1[r0:r1].unsqueeze(0), x_3d)
            pieces.append(torch.matmul(y, lokr_w2[c0:c1].T).reshape(-1, (r1 - r0) * (c1 - c0)))
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)



    def _lora_linear_forward(self, model, submodule, loras_data, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        weight = submodule.weight
        bias = submodule.bias
        active_adapters = model._loras_active_adapters
        loras_scaling = model._loras_scaling
        any_dora = False
        any_lokr = False
        for active_adapter in active_adapters:
            data = loras_data.get(active_adapter + '_GPU', None)
            if data is None:
                continue
            if data[3] is not None:
                any_dora = True
            meta = data[5]
            if meta.get("type", "lora") == "lokr":
                any_lokr = True
            if any_dora and any_lokr:
                break

        dtype = submodule.__dict__.get("_mm_weight_dtype", None) or weight.dtype # cached by _mm_lora_linear_forward: a quantized weight's dtype costs a Python dispatch
        if any_dora and not any_lokr: # sum base weight and lora matrices instead of applying input on each sub lora matrice if input is too large. This will save a lot VRAM and compute
            original_bias = True
            if isinstance(submodule, QModuleMixin):
                weight = weight.dequantize() # materialize weights without quantized view dispatch under inference mode
            else:
                weight = weight.clone()
            for active_adapter in active_adapters:
                data = loras_data.get(active_adapter + '_GPU', None)
                if data is None:
                    continue
                lora_A_weight, lora_B_weight, diff_b, g_abs, alpha = data[:5]
                scaling = self._get_lora_scaling(loras_scaling, model, active_adapter) * alpha
                if scaling == 0 or g_abs is not None:
                    continue
                target_dtype = weight.dtype
                if lora_A_weight is not None and lora_A_weight.dtype != target_dtype:
                    lora_A_weight = lora_A_weight.to(target_dtype)
                if lora_B_weight is not None and lora_B_weight.dtype != target_dtype:
                    lora_B_weight = lora_B_weight.to(target_dtype)
                if diff_b is not None and diff_b.dtype != target_dtype:
                    diff_b = diff_b.to(target_dtype)
                if lora_A_weight is not None:
                    weight.addmm_(lora_B_weight, lora_A_weight, alpha=scaling)
                if diff_b is not None:
                    if bias is None:
                        bias = diff_b.clone()
                        original_bias = False
                    elif original_bias:
                        bias = bias.clone()
                        original_bias = False
                    bias.add_(diff_b, alpha=scaling)
            weight, bias = self._dora_linear_forward(model, submodule, loras_data, weight, bias, original_bias)
            base_bias = bias
            if base_bias is not None and base_bias.dtype != x.dtype:
                base_bias = base_bias.to(x.dtype)
            result = torch.nn.functional.linear(x, weight, bias=base_bias)

        else:
            base_bias = bias
            if base_bias is not None and base_bias.dtype != x.dtype:
                base_bias = base_bias.to(x.dtype)
            if getattr(submodule, "_mm_requires_native_linear_forward", False):
                result = submodule._mm_lora_old_forward(x, *args, **kwargs)
            else:
                result = torch.nn.functional.linear(x, weight, bias=base_bias)

            if active_adapters:
                compute_dtype = result.dtype
                if x.dtype != compute_dtype:
                    x = x.to(compute_dtype)
                x_2d = x if x.dim() == 2 else x.reshape(-1, x.shape[-1])
                result_2d = result if result.dim() == 2 else result.reshape(-1, result.shape[-1])
                joined = loras_data.get("joined_GPU", None)
                if joined is not None:
                    y, joined_alpha = _joined_lora_product(joined, x_2d, _joined_lora_scales(submodule, joined))
                    if y is not None:
                        _add_lora_output(result_2d, y, joined[1].to(result.dtype), joined_alpha, True)
                    del y

                for active_adapter in active_adapters:
                    data = loras_data.get(active_adapter + '_GPU', None)
                    if data is None:
                        continue
                    lora_A, lora_B, diff_b, g_abs, alpha, adapter_meta = data
                    adapter_type = adapter_meta.get("type", "lora")
                    # dropout = self.lora_dropout[active_adapter]
                    scaling = self._get_lora_scaling(loras_scaling, model, active_adapter) * alpha
                    if scaling == 0 or g_abs is not None:
                        continue
                    target_dtype = result.dtype
                    if lora_A is not None and lora_A.dtype != target_dtype:
                        lora_A = lora_A.to(target_dtype)
                    if lora_B is not None and lora_B.dtype != target_dtype:
                        lora_B = lora_B.to(target_dtype)
                    if diff_b is not None and diff_b.dtype != target_dtype:
                        diff_b = diff_b.to(target_dtype)

                    if adapter_type == "lokr":
                        if lora_A is None or lora_B is None:
                            continue
                        n1 = int(lora_A.shape[1])
                        n2 = int(lora_B.shape[1])
                        out_dim = int(lora_A.shape[0]) * int(lora_B.shape[0])
                        chunk = adapter_meta.get("lokr_chunk", None)
                        if chunk is None:
                            x_3d = x_2d.view(-1, n1, n2)
                            y = torch.matmul(lora_A.unsqueeze(0), x_3d)
                            y = torch.matmul(y, lora_B.T)
                            result_2d.add_(y.reshape(-1, out_dim), alpha=scaling)
                        else:
                            specs = adapter_meta.get("lokr_specs", [])
                            y = self._lokr_chunk_forward(x_2d, lora_A, lora_B, specs=specs)
                            result_2d.add_(y, alpha=scaling)
                        if diff_b is not None:
                            result_2d.add_(diff_b, alpha=scaling)
                        del y
                        continue
                    if adapter_meta.get("joined"):
                        if diff_b is not None:
                            result_2d.add_(diff_b, alpha=scaling)
                        continue
                    if adapter_type == "diff":
                        result_2d.addmm_(x_2d, lora_B.T, beta=1, alpha=scaling)
                        if diff_b is not None:
                            result_2d.add_(diff_b, alpha=scaling)
                        continue

                    if lora_A is None:
                        result_2d.add_(diff_b, alpha=scaling)
                    else:
                        y = x_2d @ lora_A.T
                        _add_lora_output(result_2d, y, lora_B, lora_schedule.output(active_adapter, alpha, scaling))
                        if diff_b is not None:
                            result_2d.add_(diff_b, alpha=scaling)
                        del y
                target_dtype = dtype
                if result.dtype != target_dtype:
                    result = result.to(target_dtype)

        return result


    def _set_hook_attr(self, module, name, value):
        # Record instance attributes only. Saving an inherited bound method on the instance
        # would itself keep the module alive. Keep the undo log flat for large module trees.
        state = vars(module)
        self._hook_attrs.extend((state, name, state.get(name, _NO_HOOK_ATTR), value))
        state[name] = value  # in particular, never register _mm_lora_model as a submodule

    def _restore_hook_attrs(self):
        # A shared module can be hooked more than once. Leave later third-party overrides alone.
        changes = self._hook_attrs
        while changes:
            installed, previous, name, state = changes.pop(), changes.pop(), changes.pop(), changes.pop()
            if state.get(name, _NO_HOOK_ATTR) is installed:
                if previous is _NO_HOOK_ATTR:
                    del state[name]
                else:
                    state[name] = previous

    def hook_lora(self, submodule, current_model, model_id, loras_model_data, loras_model_shortcuts, submodule_name):
        old_forward = submodule.forward

        loras_data = {}
        assert submodule_name not in loras_model_shortcuts 
        loras_model_shortcuts[submodule_name] = loras_data
        loras_model_data[submodule] = loras_data
        residency_child = getattr(submodule, "_mm_lora_residency_child", None)
        if residency_child is not None:
            self.lora_parents[submodule.get_submodule(residency_child)] = submodule
        self._set_hook_attr(submodule, "_mm_lora_data", loras_data)
        self._set_hook_attr(submodule, "_mm_lora_model", current_model)
        self._set_hook_attr(submodule, "_mm_lora_old_forward", old_forward)

        if isinstance(submodule,  torch.nn.Linear) or getattr(submodule, "is_nvfp4", False):
            target_fn = _mm_lora_linear_forward
        else:
            target_fn = _mm_lora_generic_forward
        return functools.update_wrapper(functools.partial(target_fn, submodule), old_forward)

    @contextmanager
    def load_alongside(self, model_id, running):
        # A resident co-tenant may run while an already laid out base is refilled. Unlike prefetch_models, no worker
        # changes the placement plan, invokes model hooks or touches the executing model. Join before any graph capture.
        if (model_id in self.active_models_ids or running not in self.active_models_ids or self.in_place
                or not self.async_transfers or self.overlap_base is not None or self.model_prefetch is not None
                or not self.can_model_be_cotenant(model_id) or model_id not in self.kept_buffers
                or getattr(self.models[model_id], "_loras_active_adapters", None) or self._drops_pages(model_id)
                or torch.cuda.is_current_stream_capturing()):
            self.ensure_model_loaded(model_id)
            yield False
            return
        copies = []
        self.overlap_base = (model_id, threading.get_ident(), copies)
        try:
            self.ensure_model_loaded(model_id)
        finally:
            self.overlap_base = None
        if not copies:
            yield False
            return
        try:
            self.submit_prefetch(model_id, copies[0], self.transfer_stream)
            try:
                yield True
            finally:
                self.wait_prefetch(model_id)
                torch.cuda.current_stream().wait_stream(self.transfer_stream)
        except BaseException:
            # The next call must not see an incomplete base after a failed transfer or a cancelled producer.
            self._unload(keep=[name for name in self.active_models_ids if name != model_id], collect=False)
            raise

    def prefetch_models(self, model_ids):
        """Loads models on a helper thread as their next call would (their base and the blocks their preload keeps, their co-tenancy
        applied), for a caller that knows they run soon: their transfers hide behind other work (an avatar loaded back while a voice
        makes its first audio). Every call of this object's models, on another thread, waits for it (ensure_model_loaded). Does nothing
        while a prefetch runs."""
        if self.model_prefetch is not None:
            return
        device, done = torch.cuda.current_device(), threading.Event()

        def load():
            torch.cuda.set_device(device)
            try:
                for model_id in model_ids:
                    self.ensure_model_loaded(model_id)
                torch.cuda.current_stream().synchronize() # its copies done before another thread's call reads the weights
            except Exception as error: # the model's own call loads it again (a load that failed leaves it unloaded: _gpu_load)
                tqdm.write(f"[MMGP] Prefetch of {', '.join(model_ids)} failed: {error}")
            finally:
                self.model_prefetch = None
                done.set()

        thread = threading.Thread(target=load, name="mmgp_model_prefetch", daemon=True)
        self.model_prefetch = (thread, done)
        thread.start()

    def ensure_model_loaded(self, model_id):
        prefetch = self.model_prefetch
        if prefetch is not None and prefetch[0] is not threading.current_thread():
            prefetch[1].wait() # (prefetch_models: the models it loads are active before their weights are all in VRAM)
        self.used[model_id] = memory_pressure.stamp()
        if self.in_place and (_work_phase is None or _work_phase[0] is not self or _work_phase[1] != model_id) and _vmm_active():
            self._work_switch(model_id) # before the fill below, which reads the measure of the model that ran before it
        if self.parked:
            self.unpark(model_id)
            self.in_place_called = model_id
        if model_id in self.active_models_ids:
            if self.in_place and model_id != self.in_place_called: # shared-memory GPU: another loaded model of this object runs now, VRAM first for it
                self.in_place_called = model_id
                self._fill_vram(model_id)
            return
        self.in_place_called = model_id
        # new_model_id = getattr(module, "_mm_id")
        # do not always unload existing models if it is more efficient to keep in them in the GPU
        # (e.g: small modules whose calls are text encoders)
        # shared-memory GPU: every model stays loaded beside the others, VRAM pressure moves the blocks of the idle ones to reserved RAM
        if not self.in_place and not self.can_model_be_cotenant(model_id):
            self.unload_all(keep=[name for name in self.active_models_ids if self.cotenants_map.get(name) == "*"], _next_model=model_id)
        self.gpu_load(model_id)

    def _cpu_compute_call(self, model_id, blocks_name, args, kwargs):
        """cpuCompute: the rows of this call of a block left out of VRAM if the CPU computes its large weights (0 otherwise): a short call
        (decoding) whose plan gives this block to the CPU (_cpu_plan: the share that timed passes find faster, the others streamed); a block
        already transferred (or on its way) or about to be kept by the automatic preload runs in VRAM."""
        entry_name = model_id + "/" + blocks_name
        # a block whose weights all joined the base (tensors shared by several blocks) has none for the CPU: it runs in VRAM
        if model_id not in self.cpu_compute or blocks_name in self.preloaded_blocks_per_model[model_id] or not self.blocks_of_modules[entry_name]:
            return 0
        model = self.models[model_id]
        rows = (getattr(model, "_mm_cpu_compute_rows", None) or _call_rows)(args, kwargs)
        plan = self._cpu_plan(model_id, rows, entry_name) if rows <= getattr(model, "_mm_cpu_compute_max_rows", CPU_COMPUTE_MAX_ROWS) else (False, (), False)
        short = plan is None or plan[0]  # forced and not measured yet at this row count: the CPU computes, which measures it
        self.cpu_streamed[model_id] = () if plan is None else plan[1]
        self.cpu_measuring[model_id] = plan is not None and plan[2] # each of its blocks the CPU computes is timed
        if short != self.cpu_short.get(model_id, False):
            self.cpu_short[model_id] = short
            self.cpu_pass_start.pop(model_id, None)
            self._retire_inflight(model_id, short)
        if not short or blocks_name == self.loaded_blocks[model_id] or entry_name in self.inflight or entry_name in self.prefetch_futures:
            return 0
        if plan is not None and entry_name in plan[1]:
            return 0
        auto = None if self.auto_preload is None else self.auto_preload.plans.get(model_id)
        return 0 if auto is not None and blocks_name in auto.pending else rows

    def _cpu_plan(self, model_id, rows, entry_name=None):
        """(whether the CPU computes the short calls of this row count, the blocks out of VRAM streamed meanwhile, whether this call measures
        the CPU), None while the CPU is measured for a forced cpuCompute. The CPU takes a share of the blocks out of VRAM only as far as timed
        passes are faster with it (_PassClimb, from none to all of them):
        - a CPU timed alone at this row count at least as fast as the link starts where both would end together, and first tries all of
          them streamed; a slower one starts with all streamed and first tries that balance. The faster of the two is kept, then its
          neighbours are tried. Working beside the transfers, a CPU about as fast as the link shortens the pass (35 instead of 28 tok/s
          for a 27B LLM with 7 blocks out of VRAM on a DDR5 PC); a slow CPU, whose RAM the transfers also use, lengthens it (2.47 -> 1.95
          tok/s on a 4-core DDR4 PC);
        - the blocks streamed are the first of the pinned pool's order (pinned, or crossing the staging ring until the pool holds them), or
          the pinned ones spread evenly, then those that cross the ring;
        - an unmeasured row count is measured on one block out of VRAM in CPU_COMPUTE_TIMED (the others stream). It is not measured, all
          its blocks streamed, when a smaller one found the CPU slower than the link: the CPU's time grows with the rows, a transfer's not.
        A call starts at its first block out of VRAM (entry_name)."""
        preloaded, prefix = self.preloaded_blocks_per_model[model_id], model_id + "/"
        cpu = self.cpu_seconds.get((model_id, rows))
        if cpu is None:
            if self.cpu_compute_forced:
                return None
            if builtins.any(seconds > 1 / _pcie_rate() for (other, measured), seconds in self.cpu_seconds.items() if other == model_id and measured < rows):
                return False, (), False
            out = [entry for entry, _ in self.cpu_compute_entries[model_id] if entry[len(prefix):] not in preloaded]
            return True, {entry for i, entry in enumerate(out) if i % CPU_COMPUTE_TIMED}, True
        cached, climb = self.cpu_plans.get((model_id, rows)), self.cpu_climbs.get((model_id, rows))
        if cached is not None and entry_name == cached[3] and climb is not None:  # a short call starts
            now, previous = time.perf_counter(), self.cpu_pass_start.get(model_id)
            if previous is not None and previous[0] == rows and previous[2] == climb.current() and not _pool.pending: # nor while the pinned pool copies blocks
                climb.add(now - previous[1])
            self.cpu_pass_start[model_id] = (rows, now, climb.current())
        pooled = model_id in self.pool_models
        pcie = 1 / _pcie_rate()
        key = (int(math.log2(cpu) * 8), int(math.log2(pcie) * 8), len(preloaded), None if climb is None else climb.current(), _pool.version if pooled else None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2], False
        out = [entry for entry, _ in self.cpu_compute_entries[model_id] if entry[len(prefix):] not in preloaded]
        streamed, count = set(), 0
        if out:
            if pooled:
                candidates, pinned_count = self._pool_ranked(model_id), None
            else:
                pinned_blocks = [entry for entry in out if not self.needs_staging(entry)]
                candidates, pinned_count = pinned_blocks + [entry for entry in out if entry not in set(pinned_blocks)], len(pinned_blocks)
            climb = self.cpu_climbs.setdefault((model_id, rows), _PassClimb())
            if climb.anchor is None:  # the first plan of this row count: the CPU's share at the rates' balance
                shared = len(candidates) - round(len(candidates) * cpu / (cpu + pcie))
                climb.value = shared if cpu <= pcie or self.cpu_compute_forced else 0
                trial = 0 if climb.value else shared if shared >= CPU_COMPUTE_MIN_SHARE * len(candidates) else 0
                climb.jump = 0 if self.cpu_compute_forced else trial - climb.value
            if climb.anchor != (len(out), len(candidates)):
                climb.anchor = (len(out), len(candidates))
                climb.rebase()
            climb.bound(0, len(candidates))
            count = len(candidates) - climb.current()
            key = key[:3] + (climb.current(), key[4])
            if pooled:
                self.pool_limits[model_id] = count
                for entry in self._pool_wanted(model_id):
                    if not _pool.involved(self, entry):
                        _pool.prepare(self, model_id, entry, self._pool_plan(entry))
                streamed.update(candidates[:count])
            else:
                spread = lambda group, k: [entry for i, entry in enumerate(group) if (i + 1) * k // len(group) > i * k // len(group)] if group else []
                pinned_streamed = builtins.min(count, pinned_count)
                streamed.update(spread(candidates[:pinned_count], pinned_streamed) + spread(candidates[pinned_count:], count - pinned_streamed))
        self.cpu_plans[(model_id, rows)] = (key, bool(out), streamed, out[0] if out else None)
        if self.verboseLevel >= 1 and (cached is None or len(cached[2]) != len(streamed)) and (climb is None or climb.trial is None or self.verboseLevel >= 2):
            tqdm.write(f"CPU compute of '{model_id}' ({rows} rows, {1 / cpu / 1e9:0.1f} GB/s on the CPU, {1 / pcie / 1e9:0.1f} GB/s over PCIe): "
                       f"{len(out) - len(streamed)} of its {len(out)} blocks out of VRAM computed on the CPU, {len(streamed)} streamed")
        return bool(out), streamed, False

    def _cpu_measure(self, model_id, blocks_name, rows, seconds):
        # the first pass of a model pays one-time costs (threads, buffers, clocks of an idle GPU rising); then a row count follows the median of
        # its last blocks (at least CPU_COMPUTE_SAMPLES, twice as many kept), which a burst of slow blocks (another program running) barely moves
        if _pool.pending or self.pin_futures: # the pinned pool copies blocks, or the first pass fills the buffers pinned ahead: they compete with the CPU for the RAM
            return
        warmup = self.cpu_samples.get(model_id, len(self.cpu_compute_entries[model_id]) // CPU_COMPUTE_TIMED)
        if warmup:
            self.cpu_samples[model_id] = warmup - 1
            return
        key = (model_id, rows)
        samples = self.cpu_samples.setdefault(key, [])
        samples.append(seconds / self.blocks_of_modules_sizes[model_id + "/" + blocks_name])
        del samples[:-2 * CPU_COMPUTE_SAMPLES]
        if len(samples) >= CPU_COMPUTE_SAMPLES:
            self.cpu_seconds[key] = sorted(samples)[len(samples) // 2]

    def _retire_inflight(self, model_id, short):
        # at a switch between short and long calls, the blocks of a model transferred ahead for the other kind (short calls skip the blocks
        # computed on the CPU) go back to the CPU: VRAM never holds more than the window. Before short calls, the staging ring is emptied: its
        # blocks are taken in their order of use, which the next long call starts anew
        prefix = model_id + "/"
        entries = [entry for entry in (*self.inflight, *self.prefetch_futures) if entry.startswith(prefix)]
        if not entries and not (short and self.ring is not None and self.ring.jobs):
            return
        self.wait_prefetch()
        torch.cuda.synchronize() # no copy reads or writes their memory or the ring any more
        for entry in dict.fromkeys(entries):
            self.gpu_unload_blocks(model_id, entry[len(prefix):])
        if short and self.ring is not None:
            self.ring.reset()

    def _cpu_pinning_share(self, model_id):
        """cpuComputePinning "auto": half of the bytes of the towers expected out of VRAM (the model with its _mm_cpu_compute_reserve for its KV
        cache and activations beyond 90% of the VRAM, or the model beyond its _auto_preload_max), as a share of its towers, and never more than
        CPU_COMPUTE_PINNING_RAM_SHARE of the RAM (the reserved RAM left bounds it too). Nothing is pinned for a model that fits in VRAM."""
        model = self.models[model_id]
        towers = builtins.sum(self.blocks_of_modules_sizes[entry] for entry, _ in self.cpu_compute_entries[model_id])
        weights = towers + self.blocks_of_modules_sizes.get(model_id, 0)
        cap = getattr(model, "_auto_preload_max", None)
        out = weights - cap if cap else weights + getattr(model, "_mm_cpu_compute_reserve", 0) - 0.9 * torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        return min(0.5, 0.5 * max(0, out) / towers, CPU_COMPUTE_PINNING_RAM_SHARE * physical_memory / towers) if towers else 0

    def _small_modules_to_base(self, model_id, towers_names):
        """The modules of the blocks of the towers whose own parameters and buffers weigh less than BASE_SMALL_MODULE_SIZE (norms, short
        convolutions, small projections) join the base of the model, in VRAM whenever it is loaded, unless they weigh more than
        BASE_SMALL_MODULES_SHARE of the towers. Streamed with their block, those that cannot join the block's buffer (tensor classes not
        rebuilt from their inner tensors, tensors shared by several blocks) are copied one by one: new tensors at each transfer, which change
        the key of the block's CUDA graphs (captured again instead of replayed), and copies from pageable memory. Tied tensors count at
        their full size, so that a module sharing a large tensor stays in its block."""
        nbytes = lambda p: _subtensors_nbytes(sub_tensors) if (sub_tensors := _get_quantized_subtensors(p)) else p.data.nbytes
        plan, towers_size, moved_size = [], 0, 0
        for tower_name in towers_names:
            prefix = model_id + "/" + tower_name
            for entry in [entry for entry in self.blocks_of_modules if entry.startswith(prefix) and entry[len(prefix):].isdigit()]:
                modules = {}
                for item in self.blocks_of_modules[entry]:
                    modules.setdefault(item[0], []).append(item)
                small = {module for module, items in modules.items() if builtins.sum(nbytes(item[2]) for item in items) < BASE_SMALL_MODULE_SIZE}
                moved = [(item, 0 if item[4] is not None else nbytes(item[2])) for item in self.blocks_of_modules[entry] if item[0] in small]
                plan.append((entry, small, moved))
                towers_size += self.blocks_of_modules_sizes[entry]
                moved_size += builtins.sum(size for _, size in moved)
        if not builtins.any(moved for _, _, moved in plan) or moved_size > BASE_SMALL_MODULES_SHARE * towers_size:
            return
        base = self.blocks_of_modules[model_id]
        for entry, small, moved in plan:
            base += [item for item, _ in moved]
            self.blocks_of_modules[entry] = [item for item in self.blocks_of_modules[entry] if item[0] not in small]
            self.blocks_of_modules_sizes[entry] -= builtins.sum(size for _, size in moved)
        self.blocks_of_modules_sizes[model_id] += moved_size
        if self.verboseLevel >= 2:
            print(f"Model '{model_id}': {builtins.sum(len(small) for _, small, _ in plan)} small modules of its blocks ({moved_size/ONE_MB:0.1f} MB) kept in VRAM with the model")

    def _shared_tensors_to_base(self, model_id):
        """The tensors that modules of different blocks share (e.g. one rotary table for every layer) join the base of the model: streamed
        with the first block that holds them, the other blocks would keep reading that block's copy once its memory goes to the next
        streamed block."""
        nbytes = lambda p: _subtensors_nbytes(sub_tensors) if (sub_tensors := _get_quantized_subtensors(p)) else p.data.nbytes
        entries = [entry for entry in self.blocks_of_modules if entry.startswith(model_id + "/")]
        owners = {(item[0], item[1]): entry for entry in entries for item in self.blocks_of_modules[entry] if item[4] is None}
        shared = {item[4] for entry in entries for item in self.blocks_of_modules[entry] if item[4] is not None and owners.get(item[4], entry) != entry}
        if not shared:
            return
        base, moved_size = self.blocks_of_modules.setdefault(model_id, []), 0
        for entry in entries:  # the owner of a tensor comes first: its block precedes the blocks that share it
            moved = [item for item in self.blocks_of_modules[entry] if (item[0], item[1]) in shared or item[4] in shared]
            if moved:
                size = builtins.sum(nbytes(item[2]) for item in moved if item[4] is None)
                base += moved
                self.blocks_of_modules[entry] = [item for item in self.blocks_of_modules[entry] if (item[0], item[1]) not in shared and item[4] not in shared]
                self.blocks_of_modules_sizes[entry] -= size
                moved_size += size
        self.blocks_of_modules_sizes[model_id] = self.blocks_of_modules_sizes.get(model_id, 0) + moved_size
        if self.verboseLevel >= 2:
            print(f"Model '{model_id}': {len(shared)} tensors shared by several of its blocks ({moved_size/ONE_MB:0.1f} MB) kept in VRAM with the model")

    def _split_cpu_compute(self, model_id, towers_names):
        """cpuCompute: the blocks of the towers keep the large weights that a CPU kernel computes in their storage; their other parameters and
        buffers join the base of the model, in VRAM whenever it is loaded. A model with a large tensor in its blocks that no CPU kernel computes
        (e.g. unquantized weights) keeps its blocks as they are, without CPU compute."""
        from .quant_router import cpu_compute_supported
        nbytes = lambda p: _subtensors_nbytes(sub_tensors) if (sub_tensors := _get_quantized_subtensors(p)) else p.data.nbytes
        plan, unsupported = [], []
        for tower_name in towers_names:
            prefix = model_id + "/" + tower_name
            for entry in [entry for entry in self.blocks_of_modules if entry.startswith(prefix) and entry[len(prefix):].isdigit()]:
                kept, moved = [], []
                for item in self.blocks_of_modules[entry]:
                    parent, name, p, is_buffer, tied_param = item
                    size = 0 if tied_param is not None else nbytes(p)
                    if not is_buffer and tied_param is None and name == "weight" and size >= CPU_COMPUTE_MIN_SIZE and cpu_compute_supported(p):
                        kept.append(item)
                    elif size >= CPU_COMPUTE_MIN_SIZE:
                        unsupported.append(item)
                    else:
                        moved.append((item, size))
                plan.append((entry, kept, moved))
        if unsupported or not plan:
            if unsupported and self.verboseLevel >= 1:
                parent, name, p = unsupported[0][:3]
                print(f"No CPU compute for model '{model_id}': {len(unsupported)} large tensors of its blocks have no CPU kernel (e.g. {type(parent).__name__}.{name}, {type(p).__name__} {p.dtype})")
            return
        base = self.blocks_of_modules.setdefault(model_id, [])
        computed = self.cpu_compute[model_id] = []
        blocks = self.cpu_compute_entries[model_id] = []  # (entry, its computed weights), in tower order
        moved_size = 0
        for entry, kept, moved in plan:
            for item, size in moved:
                base.append(item)
                self.blocks_of_modules_sizes[entry] -= size
                moved_size += size
            self.blocks_of_modules[entry] = kept
            computed += kept
            if kept:
                blocks.append((entry, kept))
        self.blocks_of_modules_sizes[model_id] = self.blocks_of_modules_sizes.get(model_id, 0) + moved_size
        if self.verboseLevel >= 2:
            print(f"CPU compute of model '{model_id}': {len(computed)} weights ({builtins.sum(nbytes(p) for _, _, p, _, _ in computed)/ONE_MB:0.1f} MB) computed on the CPU "
                  f"for short calls of the blocks not in VRAM, {moved_size/ONE_MB:0.1f} MB of other block parameters kept in VRAM with the model")

    def hook_preload_blocks_for_compilation(self, target_module, model_id,blocks_name, context):

        # @torch.compiler.disable()
        def preload_blocks_for_compile(module,  *args, **kwargs):
            _pace_block(model_id, args, kwargs)
            if blocks_name != None and blocks_name != self.loaded_blocks[model_id] and blocks_name not in self.preloaded_blocks_per_model[model_id]:
                self.gpu_load_blocks(model_id, blocks_name)

        # need to be registered before the forward not to be break the efficiency of the compilation chain
        # it should be at the top of the compilation as this type of hook in the middle of a chain seems to break memory performance
        self._hook_handles.append(target_module.register_forward_pre_hook(preload_blocks_for_compile))




    @_compiler_disabled
    def _pre_check(self, module):
        model_id    = getattr(module, "_mm_model_id", None)
        blocks_name = getattr(module, "_mm_blocks_name", None)

        self.ensure_model_loaded(model_id)
        if self.restoring and blocks_name is not None and model_id + "/" + blocks_name in self.restoring:
            self._restore_block(model_id, model_id + "/" + blocks_name)
        if blocks_name is None:
            if self.ready_to_check_mem():
                self.empty_cache_if_needed()
        elif blocks_name != self.loaded_blocks[model_id] and \
             blocks_name not in self.preloaded_blocks_per_model[model_id]:
            self.gpu_load_blocks(model_id, blocks_name)

    def _get_wrapper_for_type(self, mod_cls):
        fn = self._type_wrappers.get(mod_cls)
        if fn is not None:
            return fn

        # Unique function name per class -> unique compiled code object
        fname = f"_mm_wrap_{mod_cls.__module__.replace('.', '_')}_{mod_cls.__name__}"

        # Keep body minimal; all heavy/offload logic runs out-of-graph in _pre_check
        # Include __TYPE_CONST in the code so the bytecode/consts differ per class.
        src = f"""
def {fname}(module, *args, **kwargs):
    _ = __TYPE_CONST  # anchor type as a constant to make code object unique per class
    nada = "{fname}"
    mgr = module._mm_manager
    mgr._pre_check(module)
    return module._mm_forward(*args, **kwargs) #{fname}
"""
        ns = {"__TYPE_CONST": mod_cls}
        exec(src, ns)                   # compile a new function object/code object for this class
        fn = ns[fname]
        self._type_wrappers[mod_cls] = fn
        return fn

    def hook_check_load_into_GPU_if_needed(
        self, target_module, model, model_id, blocks_name, previous_method, context
    ):
        # store instance data on the module (not captured by the wrapper)
        self._set_hook_attr(target_module, "_mm_manager", self)
        self._set_hook_attr(target_module, "_mm_model_id", model_id)
        self._set_hook_attr(target_module, "_mm_blocks_name", blocks_name)
        self._set_hook_attr(target_module, "_mm_forward", previous_method)

        # per-TYPE wrapper (unique bytecode per class, reused across instances of that class)
        wrapper_fn = self._get_wrapper_for_type(type(target_module))

        # bind as a bound method (no partial/closures)
        # target_module.forward = types.MethodType(wrapper_fn, target_module)
        self._set_hook_attr(target_module, "forward", functools.update_wrapper(functools.partial(wrapper_fn, target_module), previous_method))

    def hook_check_load_into_GPU_if_needed_default(self, target_module, model, model_id, blocks_name, previous_method,  context, cpu_root=False, tower=False):
        dtype = model._dtype
        if hasattr(target_module, "_mm_id"):
            # no hook for a shared module with no weights (otherwise this will cause models loading / unloading for nothing)
            orig_model_id = getattr(target_module, "_mm_id")
            if self.verboseLevel >=2:
                print(f"Model '{model_id}' shares module '{target_module._get_name()}' with module(s) '{orig_model_id}' ")
            assert not self.any_param_or_buffer(target_module)
            if not isinstance(orig_model_id, list):
                orig_model_id = [orig_model_id]
            orig_model_id.append(model_id)
            self._set_hook_attr(target_module, "_mm_id", orig_model_id)
            self._set_hook_attr(target_module, "forward", target_module._mm_forward)
            return

        def check_load_into_GPU_needed():
            self.ensure_model_loaded(model_id)
            if self.restoring and entry_name in self.restoring:
                self._restore_block(model_id, entry_name)
            if blocks_name == None:
                if self.ready_to_check_mem():
                    self.empty_cache_if_needed()
            elif blocks_name != self.loaded_blocks[model_id] and blocks_name not in self.preloaded_blocks_per_model[model_id] and blocks_name != self.cpu_blocks.get(model_id):
                self.gpu_load_blocks(model_id, blocks_name)
            if tower and self.auto_preload is not None:
                policy = self.auto_preload.policy(model_id)
                if policy is not None:
                    policy.started()
            # if qint4quantization and dtype !=None:
            #     args, kwargs = self.move_args_to_gpu(dtype, *args, **kwargs)

        entry_name = model_id if blocks_name is None else model_id + "/" + blocks_name
        # the rows of a block are those of its own call (the floor of its tower), not of a submodule's (a modulation linear's single row)
        try:
            block_root = blocks_name is not None and model.get_submodule(blocks_name) is target_module
        except AttributeError:
            block_root = False
        watched = self.in_place_watched if block_root else () # set when pinning, after the hooks: read at each call
        if isinstance(target_module, torch.nn.Linear):
            def check_load_into_GPU_needed_linear(module, *args, **kwargs):
                check_load_into_GPU_needed()
                if watched and entry_name in watched:
                    self._check_in_place_rows(model_id, blocks_name, entry_name, args, kwargs)
                return previous_method(*args, **kwargs) # linear
            check_load_into_GPU_needed_module = check_load_into_GPU_needed_linear
        else:
            def check_load_into_GPU_needed_other(module, *args, **kwargs):
                check_load_into_GPU_needed()
                if watched and entry_name in watched:
                    self._check_in_place_rows(model_id, blocks_name, entry_name, args, kwargs)
                return previous_method(*args, **kwargs) # other
            check_load_into_GPU_needed_module = check_load_into_GPU_needed_other
        if cpu_root:
            check_load_into_GPU_needed_gpu = check_load_into_GPU_needed_module
            def check_load_into_GPU_needed_cpu(module, *args, **kwargs):
                # a short call of a block left out of VRAM computes its large weights on the CPU (cpuCompute): it is not transferred
                rows = self._cpu_compute_call(model_id, blocks_name, args, kwargs)
                if not rows:
                    return check_load_into_GPU_needed_gpu(module, *args, **kwargs)
                self.cpu_blocks[model_id] = blocks_name
                calls = self.cpu_block_calls[model_id] = self.cpu_block_calls.get(model_id, 0) + 1
                timed = self.cpu_measuring.get(model_id) or calls % CPU_COMPUTE_TIMED == 0
                if timed:
                    torch.cuda.current_stream().synchronize() # the time measured is that of this block
                graphs = self.cuda_graphs.get(model_id)
                in_graphs = graphs is not None and _cuda_graphs().cpu_jobs_supported()
                captures = graphs.captures if in_graphs else 0
                start = time.perf_counter()
                try:
                    return check_load_into_GPU_needed_gpu(module, *args, **kwargs)
                finally:
                    self.cpu_blocks[model_id] = None
                    if timed:
                        if in_graphs:
                            torch.cuda.current_stream().synchronize() # its replay is only queued
                        if not in_graphs or graphs.captures == captures: # a capture would count as the CPU's time
                            self._cpu_measure(model_id, blocks_name, rows, time.perf_counter() - start)
            check_load_into_GPU_needed_module = check_load_into_GPU_needed_cpu
        if self.preload_plans and blocks_name is not None:
            check_load_into_GPU_needed_plain = check_load_into_GPU_needed_module
            def check_load_into_GPU_needed_auto(module, *args, **kwargs):
                if self.auto_preload is not None: # the plan of a cycle is set as it starts, before its first block is loaded
                    self.auto_preload.on_block(model_id, blocks_name, args, kwargs)
                try:
                    return check_load_into_GPU_needed_plain(module, *args, **kwargs)
                finally:
                    if self.auto_preload is not None: # after the last block of its towers, a model is between its passes
                        self.auto_preload.after_block(model_id, blocks_name)
            check_load_into_GPU_needed_module = check_load_into_GPU_needed_auto

        if tower:
            run_block = check_load_into_GPU_needed_module
            def check_load_into_GPU_needed_module(module, *args, **kwargs):
                _pace_block(model_id, args, kwargs)
                auto = self.auto_preload
                if auto is None:
                    return run_block(module, *args, **kwargs)
                plan = auto.plans.get(model_id)
                if (plan is not None and blocks_name == plan.first and model_id not in self.expert_residency
                        and getattr(self, "profile_no", None) == 0 and not _cuda_graphs().recording()):
                    from . import stream_plan
                    plan.block_policy = stream_plan.ordinary(self, plan, args, kwargs)
                policy = auto.policy(model_id)
                if policy is None or _cuda_graphs().recording() or torch.cuda.is_current_stream_capturing():
                    return run_block(module, *args, **kwargs)
                policy.begin(blocks_name, args, kwargs)
                try:
                    result = run_block(module, *args, **kwargs)
                finally:
                    policy.end()
                if plan is not None and policy is plan.block_policy and blocks_name == plan.final:
                    policy.finish()
                return result

        self._set_hook_attr(target_module, "_mm_id", model_id)
        self._set_hook_attr(target_module, "_mm_manager", self)
        self._set_hook_attr(target_module, "_mm_forward", previous_method)

        self._set_hook_attr(target_module, "forward", functools.update_wrapper(functools.partial(check_load_into_GPU_needed_module, target_module), previous_method))
        # target_module.register_forward_pre_hook(check_empty_cuda_cache)

        
    def hook_cpu_module(self, module):
        """A module marked by runtime.lookup_on_cpu: its forward runs on the CPU (tensor inputs copied there, blocking) and its tensor output goes
        to the execution device. One marked by runtime.unused raises if it runs."""
        if hasattr(module, "_mm_cpu_forward"):
            return
        previous = module.forward
        self._set_hook_attr(module, "_mm_cpu_forward", previous)
        to_cpu = lambda value: value.to("cpu") if torch.is_tensor(value) else value
        lookup = type(module).forward is torch.nn.Embedding.forward and module.max_norm is None and module.weight.element_size() in (1, 2, 4, 8) if isinstance(module, torch.nn.Embedding) else False

        def forward(*args, **kwargs):
            if getattr(module, "_mm_unused", False):
                raise RuntimeError(f"{type(module).__name__} was marked by runtime.unused as never running: its weights are not loaded to the GPU")
            if lookup and len(args) == 1 and not kwargs:  # a plain token table: its rows taken on this thread (PyTorch's CPU threads spin after a lookup)
                weight, ids = module.weight.detach(), to_cpu(args[0])
                bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[weight.element_size()]
                # (indexing, not numpy.take: a table mapped at an unaligned address is copied whole by take, 1.8 GB at each lookup)
                out = torch.from_numpy(weight.view(bits).numpy()[ids.numpy()]).view(weight.dtype)
            else:
                out = previous(*[to_cpu(arg) for arg in args], **{key: to_cpu(value) for key, value in kwargs.items()})
            return out.to(torch.device("cuda", torch.cuda.current_device()))

        self._set_hook_attr(module, "forward", functools.update_wrapper(forward, previous))

    def hook_change_module(self, target_module, model, model_id, module_id, previous_method, previous_method_name ):
        if hasattr(target_module, "_lock_dtype"):
            dtype = target_module._lock_dtype 
        else:
            dtype = model._dtype

        def check_change_module(module, *args, **kwargs):      
            self.ensure_model_loaded(model_id)
            # transfer leftovers inputs that were incorrectly created in the RAM (mostly due to some .device tests that returned incorrectly "cpu")
            if dtype != None:
                args, kwargs = self.move_args_to_gpu(dtype, *args, **kwargs)
            return previous_method(*args, **kwargs) 
  
        if hasattr(target_module, "_mm_" + previous_method_name):
            return
        self._set_hook_attr(target_module, "_mm_Id", model_id)
        self._set_hook_attr(target_module, "_mm_" + previous_method_name, previous_method)

        self._set_hook_attr(target_module, previous_method_name, functools.update_wrapper(functools.partial(check_change_module, target_module), previous_method))

        if not self.verboseLevel >=1:
            return

        if previous_method_name =="forward" and (module_id == None or module_id ==''):
            model_name = model._get_name()
            print(f"Hooked to model '{model_id}' ({model_name})")



    def tune_preloading(self, model_id, current_budget, towers_names, covers=False):
        # covers: the budget covers the model (by its size): every block is preloaded
        preloaded_blocks = {}
        preload_total = 0
        max_blocks_fetch = 0

        self.preloaded_blocks_per_model[model_id] = preloaded_blocks
        self.towers_per_model[model_id] = towers_names
        self.shuttle_sizes[model_id] = 0

        if current_budget == 0 or towers_names is None or len(towers_names) == 0 or not self.async_transfers:
            return
        base_size = self.blocks_of_modules_sizes[model_id] 
        current_budget -= base_size
        current_budget = max(0, current_budget)
        
        towers = []
        total_size = 0
        for tower_name in towers_names:
            max_floor_size = 0
            tower_size = 0
            floors = []
            prefix = model_id + "/" + tower_name
            for name, size in self.blocks_of_modules_sizes.items():
                if name.startswith(prefix):
                    tower_size += size
                    floor_no = int(  name[len(prefix): ] )
                    floors.append( (name, floor_no, size))
                    max_floor_size = max(max_floor_size, size)

            towers.append( (floors, max_floor_size, tower_size) )
            total_size += tower_size

        # the shuttle takes window + 1 of the largest blocks from the budget: by default a window of 2 when blocks are also preloaded, which
        # smooths the transfers between the preloaded blocks without VRAM beyond the budget, 1 otherwise
        largest = max(max_floor_size for _, max_floor_size, _ in towers)
        priority = getattr(self.models[model_id], "_preload_towers", ())
        def preload_counts(budget):
            if priority:
                counts = [0] * len(towers)
                order = {name: i for i, name in enumerate(priority)}
                for i in sorted(range(len(towers)), key=lambda i: order.get(towers_names[i], len(order))):
                    floors, largest_block, _ = towers[i]
                    if largest_block:
                        counts[i] = min(len(floors), int(max(0, budget) // largest_block))
                        budget -= counts[i] * largest_block
                return counts
            # a parameter-free tower (e.g. a ModuleList of Identity modules) has nothing to preload; a budget beyond the model preloads all the blocks
            return [min(len(floors), int(tower_size / total_size * max(0, budget) / max_floor_size)) if tower_size > 0 else 0 for floors, max_floor_size, tower_size in towers]
        window = self.prefetch_window
        if window is None:
            window = 2 if builtins.sum(preload_counts(current_budget - 3 * largest)) > 0 else 1
        window = min(window, getattr(self.models[model_id], "_mm_prefetch_limit", window))
        self.planned_windows[model_id] = window
        # the other blocks of the model (a Sequential, a list of fewer layers than a tower: refiners, embeddings, heads), but those it loads
        # only while they run: each runs at every pass as a block of the towers does, and keeping it frees no slot. Preloaded first, as the
        # dynamic preload ranks them: the longest run of them that the budget holds beside the shuttle, then the blocks of the towers. A budget
        # covering the model preloads every block (no shuttle until the VRAM pressure releases some)
        separate = tuple(model_id + "/" + name for name in getattr(self.models[model_id], "_offload_separate_blocks", ()))
        others = [(name, size) for name, size in self.blocks_of_modules_sizes.items() if size and name.startswith(model_id + "/")
                  and not name.startswith(tuple(model_id + "/" + tower_name for tower_name in towers_names)) and not name.startswith(separate)]
        if covers or current_budget >= total_size + builtins.sum(size for _, size in others):
            counts = [len(floors) for floors, _, _ in towers]
        else:
            room, kept = current_budget - (window + 1) * largest, 0
            while PRELOAD_BLOCKS_OUTSIDE_TOWERS and kept < len(others) and others[kept][1] <= room:
                room -= others[kept][1]
                kept += 1
            others, counts = others[:kept], preload_counts(room)
        for name, size in others:
            self.next_blocks_names[name] = None
            self.prev_blocks_names[name] = None
            preloaded_blocks[name[len(model_id) + 1:]] = size
            preload_total += size
        others_total = preload_total

        circular = len(towers) == 1 and counts[0] < len(towers[0][0]) and not single_pass_encoder(self, model_id)
        for (floors, max_floor_size, tower_size), preload_blocks_count in zip(towers, counts):
            max_blocks_fetch = max(max_floor_size, max_blocks_fetch)
            self.shuttle_sizes[model_id] = max_blocks_fetch
            
            nb_blocks= len(floors)
            if preload_blocks_count == 0:
                space_between = 0
                cursor = len(floors)
            else:
                space_between =  (nb_blocks - preload_blocks_count) / preload_blocks_count 
                # With a declared priority start at the first floor. In a partially kept tower the last floor
                # then still runs through the shuttle and its explicit next_block hint ends the traversal.
                cursor = 0 if priority else space_between
            first_non_preloaded = None
            prev_non_preloaded = None
            for block in floors:
                name, i, size = block
                if i < cursor:
                    if prev_non_preloaded == None:
                        first_non_preloaded = name
                        self.prev_blocks_names[name] = None
                    else:
                        self.next_blocks_names[prev_non_preloaded] = name
                        self.prev_blocks_names[name] = prev_non_preloaded
                    prev_non_preloaded = name
                else:
                    self.next_blocks_names[name] = None
                    self.prev_blocks_names[name] = None
                    preloaded_blocks[name[ len(model_id) + 1 : ] ] = size
                    preload_total += size
                    cursor += 1 + space_between

            if prev_non_preloaded is None:
                continue
            if circular:
                self.next_blocks_names[prev_non_preloaded] = first_non_preloaded
                self.prev_blocks_names[first_non_preloaded] = prev_non_preloaded
                self.learned_links.add(prev_non_preloaded) # a guess, until the block that comes next is known
            else:
                self.next_blocks_names[prev_non_preloaded] = None

        towers_total = preload_total - others_total
        for entry, target in self.next_blocks_names.items(): # no link towards a preloaded block: it would be transferred again while it runs
            if target is not None and target.startswith(model_id + "/") and target[len(model_id) + 1:] in preloaded_blocks:
                self.next_blocks_names[entry] = None
        self.preloaded_blocks_per_model[model_id] = preloaded_blocks
        # what the budget leaves beyond the base, the preloaded blocks and the shuttle of the streamed ones: room for state kept in VRAM
        self.state_rooms[model_id] = max(0, current_budget - preload_total - (0 if towers_total == total_size else (window + 1) * largest))

        if self.verboseLevel >=1:
            if preload_total == 0:
                tqdm.write(f"Async loading plan for model '{model_id}' : base size of {(preload_total+base_size)/ONE_MB:0.2f} MB will be preloaded with a {max_blocks_fetch/ONE_MB:0.2f} MB async" + (" circular" if circular else "") + f" shuttle, prefetch window {window}")
            else:
                tqdm.write(f"Async loading plan for model '{model_id}' : {(preload_total+base_size)/ONE_MB:0.2f} MB will be preloaded (base size of {base_size/ONE_MB:0.2f} MB + {towers_total/total_size*100 if total_size else 0:0.1f}% of recurrent layers data" + (f" + {others_total/ONE_MB:0.2f} MB of other blocks" if others_total else "") + f") with a {max_blocks_fetch/ONE_MB:0.2f} MB async" + (" circular" if circular else "") + f" shuttle, prefetch window {window}")

    def release(self):
        global last_offload_obj

        if self.models is None:
            return

        read_ahead.cancel_reads(id(self), wait=True) # a read in progress may read the views of its checkpoints, closed after this
        if self.verboseLevel >= 2:
            self._trace(f"releasing {builtins.list(self.models)} (for {self._caller()})")
        if self.in_place:
            self._work_switch(None) # the working memory of its model running, kept for its next load
        if gc.get_freeze_count():
            # objects set aside by gc.freeze() (a caller's, e.g. after a model load) are collected again: the models released here,
            # which their owners drop after this call and which reference cycles keep alive, go at the next collection
            gc.unfreeze()
        release_label = ", ".join(self.models) if diagnostics.enabled else None
        with self.park_lock: # unloaded, not parked (unload_all parks on a shared-memory GPU)
            self._unpark()
            self._unload(release_label=release_label)
        runtime._released(self)  # the owners of state kept beside its models (an engine suspended with them) free it
        for model_id in builtins.list({*self.block_slots, *self.slot_pools}): # slots and buffers kept with CUDA graphs for the next generations
            self._drop_slots(model_id)
        for entry in builtins.list({*self.kept_buffers, *self.kept_tensors}): # the held buffers of the models without a weights pool
            self._drop_kept(entry, trim=False)
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        for residency in self.expert_residency.values():
            residency.close()
        self.expert_residency.clear()
        if self.cuda_graphs:
            from .cuda_graphs import release
            release(self.cuda_graphs.values())
            self.cuda_graphs = {}
        if self.auto_preload is not None:
            self.auto_preload.close()
            self.auto_preload = None
        if self.prefetch_executor is not None:
            self.prefetch_executor.shutdown(wait=True)
            self.prefetch_executor = None
        self.inflight = {}
        self._release_ring()
        _pool.close(self)
        _managers.discard(self)
        if self.in_place:
            self._release_unused_spares() # its blocks' buffers, kept as spares by its unload, go unless another model is parked
        for executor in (self.pin_executor, self.pin_helpers):
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True) # the blocks not started stay on their views
        self.pin_executor = self.pin_helpers = None
        self.pins_ahead, self.pin_futures, self.promised = {}, {}, 0
        self.stager.release()
        self.stager = None
        self.block_items.clear() # cached tensors and bulk-copy views also own the registered RAM
        self.block_maps.clear()
        if self.in_place_client is not None:
            memory_pressure.unregister(self.in_place_client)
            self.in_place_client = None
        with torch.inference_mode(False): # the buffers made when blocks moved to reserved RAM: their parameters back on the file
            for entry, records in self.in_place_records.items():
                own = getattr(self.models[entry.split("/", 1)[0]], "_mm_pinned_buffers", ())
                for record in records:
                    if record.state == "locked" and builtins.all(record is not other for other in own):
                        record.free()
        self.in_place_views = {} # so do the views of the blocks read in place
        self.deferred = {}
        self.cached_blocks = {}
        self.read_ahead_asked = {}
        self.in_place_watched.clear() # the same set as the hooks'
        self.in_place_spare = {}
        self.in_place_records = {}
        self.in_place_moved = set()
        self.vram_only = {}
        self.active_models = None
        self.default_stream = None
        self.transfer_stream = None
        self.parameters_ref = None
        keys= [k for k in self.blocks_of_modules.keys()]
        for k in keys:
            del self.blocks_of_modules[k]

        self.blocks_of_modules = None
        self.lora_parents.clear()

        for model_id, model in self.models.items():
            move_loras_to_device(model, "cpu")
            if hasattr(model, "_pinned_bytes") and not getattr(model, "_pinned_bytes_by_owner", False):
                pinned.account(-model._pinned_bytes, "model")
                model._pinned_bytes = 0
            if hasattr(model, "_loras_model_data"):
                unload_loras_from_model(model)
            model = None

        self._restore_hook_attrs()
        self.models = None
        runtime._unregister(self)

        if last_offload_obj == self:
            last_offload_obj = None

        if release_label is None:
            gc.collect()
        else:
            diagnostics.collect_release(release_label, "hooks removed")
        pinned.collect()
        torch.cuda.empty_cache()




class LoadingCancelled(Exception):
    """Loading was cancelled; discard the interrupted pipeline."""


_loading_context = ContextVar("mmgp_loading_context", default=None)


@contextmanager
def loading_context(callback, model_ids=None):
    """Forward optional progress through model construction and checkpoint loading."""
    if callback is None:
        yield
        return
    model_ids = {} if model_ids is None else {os.path.normcase(os.path.abspath(path)): name for path, name in model_ids.items()}
    token = _loading_context.set((callback, model_ids))
    try:
        callback.report("Preparing Models", 0, 1, "")
        yield
    finally:
        _loading_context.reset(token)


def _report_loading(phase, completed, total, paths):
    context = _loading_context.get()
    if context is None:
        return
    callback, model_ids = context
    paths = paths if isinstance(paths, list) else [paths]
    model_id = next((model_ids[os.path.normcase(os.path.abspath(path))] for path in paths if isinstance(path, str) and os.path.normcase(os.path.abspath(path)) in model_ids), "")
    callback.report(phase, completed, total, model_id)


def report_progress(phase, completed, total=0):
    """A long step after the checkpoints are loaded (the first transfers to the GPU, graph captures, expert placement, a model's prompt pass),
    for the loading context of the calling thread (loading_context): nothing without one. total 0: a count without a known end."""
    _report_loading(phase, completed, total, "")


class LoadingCallback:
    def __init__(self, abort_requested=None, progress=None):
        self.abort_requested = abort_requested
        self.progress = progress

    def check_abort(self):
        if self.abort_requested is not None and self.abort_requested():
            raise LoadingCancelled("Model loading cancelled")

    def report(self, phase, completed, total, model_id):
        self.check_abort()
        if self.progress is not None:
            self.progress(phase, completed, total, model_id)
        self.check_abort()


def all(pipe_or_dict_of_modules, pinnedMemory = False, pinnedPEFTLora = False, partialPinning = False, loras = None, quantizeTransformer = True,  extraModelsToQuantize = None, quantizationType = qint8, budgets= 0, minimumBudget = 0, workingVRAM = None, asyncTransfers = True, compile = False, convertWeightsFloatTo = torch.bfloat16, perc_reserved_mem_max = 0, coTenantsMap = None, vram_safety_coefficient = 0.85, compile_mode ="default", verboseLevel = -1, loading_callback=None, prefetchWindow = None, smartPinning = None, autoPreload = False, cudaGraphs = False, preloadExperts = True, cpuCompute = False, cpuComputePinning = 0, pinPool = False, cpuComputeForce = False, preloadPriority = None, inPlaceWeights = None, residencyClass = 0):
    """Configure offloading, optionally reporting phases and accepting cancellation."""
    global last_offload_obj
    kwargs = locals().copy()
    previous_pinnable_limit = pinned.limit_bytes
    device_context = getattr(torch._GLOBAL_DEVICE_CONTEXT, "device_context", None)
    previous_device, previous_offload = None if device_context is None else device_context.device, last_offload_obj
    self = offload()
    try:
        return _configure(self, **kwargs)
    except LoadingCancelled as error:
        # Drop interrupted pinning frames before releasing their model references.
        traceback.clear_frames(error.__traceback__)
        error.__traceback__ = None
        self.release()
        pinned.limit_bytes = previous_pinnable_limit # live registrations keep their actual charge, even after cancellation
        last_offload_obj = previous_offload
        torch.set_default_device(previous_device)
        raise error from None


def _configure(self, pipe_or_dict_of_modules, pinnedMemory = False, pinnedPEFTLora = False, partialPinning = False, loras = None, quantizeTransformer = True,  extraModelsToQuantize = None, quantizationType = qint8, budgets= 0, minimumBudget = 0, workingVRAM = None, asyncTransfers = True, compile = False, convertWeightsFloatTo = torch.bfloat16, perc_reserved_mem_max = 0, coTenantsMap = None, vram_safety_coefficient = 0.85, compile_mode ="default", verboseLevel = -1, loading_callback=None, prefetchWindow = None, smartPinning = None, autoPreload = False, cudaGraphs = False, preloadExperts = True, cpuCompute = False, cpuComputePinning = 0, pinPool = False, cpuComputeForce = False, preloadPriority = None, inPlaceWeights = None, residencyClass = 0):
    """Hook to a pipeline or a group of modules in order to reduce their VRAM requirements:
    pipe_or_dict_of_modules : the pipeline object or a dictionary of modules of the model
    quantizeTransformer: set True by default will quantize on the fly the video / image model
    pinnedMemory: move models in reserved memor. This allows very fast performance but requires 50% extra RAM (usually >=64 GB)
        A model whose _mm_keep_in_ram is set is pinned as if listed, and the other offload objects' RAM needs never take its RAM back
        (pinned buffers, promises, checkpoint pages): True for its weights out of expert banks, "experts" also pins its banks whole, in
        place, "hot" copies of its most used experts (_mm_keep_experts_bytes, 0: those VRAM could hold) and keeps the other experts' pages.
    extraModelsToQuantize: a list of models to be also quantized on the fly (e.g the text_encoder), useful to reduce bith RAM and VRAM consumption
    convertWeightsFloatTo: default dtype for remaining FP32 parameters. A model-level _convertWeightsFloatTo overrides it; None preserves FP32.
    budgets: 0 by default (unlimited). If non 0, it corresponds to the maximum size in MB that every model will occupy at any moment.
        0 loads a model whole; a budget at least its size preloads every block of its towers, which leave the VRAM under pressure as any
        preload instead of spilling (a model without towers is loaded whole)
    minimumBudget: 0 by default (none). The least budget in MB of every model, also of those given one in budgets or by a _budget
        attribute (in bytes): a smaller budget is raised to it, 0 (the whole model) stays. Models kept in VRAM together (co-tenants of
        each other, coTenantsMap) share it as a total instead: each keeps its own budget, and what it leaves beyond those goes to them in
        the order of preloadPriority (default: transformer, transformer2, then the others), each up to its size; what remains then is room
        for state kept in VRAM (mmgp.state_ring). At most vram_safety_coefficient of the VRAM
    preloadExperts: with an explicit budget, use its remaining space for individual GPU experts after ordinary blocks; a model loaded
        whole (budget 0) gives them what its share of minimumBudget leaves beyond its other weights. Dynamic preload applies the same
        priority independently. False keeps experts on CPU for fixed-budget execution. For a model that pinnedMemory lists,
        the reserved RAM the models leave also holds pinned copies of the experts that can go to the GPU, most used first, so that
        placing them is a plain transfer. A model of pinPool keeps in the shared pool the experts that it streams during long passes
        (its entries give way like those of its blocks). The experts that stay on the CPU without crossing the bus are never pinned.
        (in fact the real usage is twice this number). It is very efficient to reduce VRAM consumption but this feature may be very slow
        if pinnedMemory is not enabled
    vram_safety_coefficient: float between 0 and 1 (exclusive), default 0.85. Sets the maximum portion of VRAM that can be used for models.
        Lower values provide more safety margin but may reduce performance.        
    prefetchWindow: with asyncTransfers, number of blocks transferred ahead of the block being computed. None (default): 2 for the models whose
        budget also preloads blocks, 1 for the others. The host queues the copies without waiting for the GPU, which orders them after the
        compute of the blocks whose memory they reuse: the shuttle holds window + 1 blocks, taken from the budget of the model. Windows
        beyond 1 fall back to 1 when their extra blocks exceed PREFETCH_VRAM_SHARE of the VRAM. 0 keeps the shuttle synchronized by the host
        at every block. Windows apply to models whose blocks are pinned or go through the staging ring.
        Hints never block copies; other platforms keep their existing path.
    autoPreload: False by default. With the MMGP VRAM allocator (mmgp.allocator), the models processed block by block (with a budget, async
        transfers, not compiled) keep in VRAM as many of their blocks as the VRAM left by the activations of each workload allows, measured
        during its first cycle; the preload of their budget applies to the workloads not measured yet. True keeps the measures for the
        process, a dictionary keeps them in it (e.g. tied to a model definition, measured again when it changes). See mmgp.auto_preload.
    cudaGraphs: False by default. True or model ids: the blocks of the towers of these models replay CUDA graphs in the scopes their code
        opens (mmgp.cuda_graphs.scope, e.g. around the denoising loop), which removes most of the host work of short steps. A block has a
        graph per location of its weights (kept in VRAM, or each slot of the swapped blocks); its LoRA copies come and go with it as without
        graphs, copied before each replay into buffers that its graphs read.
        See mmgp.cuda_graphs for the contract of a block call.
    cpuCompute: False by default. True, "auto" (the models that declare _mm_cpu_compute_reserve, e.g. language model decoders) or model ids:
        the blocks of the towers of these models that are not kept in VRAM compute their large
        linears on the CPU, in their storage, for short calls (decoding: at most the model's _mm_cpu_compute_max_rows rows, CPU_COMPUTE_MAX_ROWS
        by default) instead of being transferred; longer calls (prompts) stream them as before. A linear computes on the CPU when its quantization
        handler has a CPU kernel for its weight (quant_router.cpu_compute_supported); the rest of each block (norms, small weights) joins the
        model's base, always in VRAM with it. The model may count the rows of a block call itself (_mm_cpu_compute_rows(args, kwargs)). The CPU
        computes the short calls of a row count only when its measured time beats the transfers through the staging ring, which keeps the formats
        whose decoding costs more than their bytes (2-bit or ternary weights) streamed.
    cpuComputeForce: False by default. True: the CPU computes the short calls of the cpuCompute models whatever the measured times (to test
        it; the measured rates still balance the blocks streamed meanwhile). Weights without a CPU kernel keep streaming.
    inPlaceWeights: None by default: on, on an integrated GPU (CUDA, not HIP). The blocks of the pinned models that would be streamed at
        each step stay in their reserved RAM, registered mapped, and the GPU reads them in place (no transfer, no copy in VRAM); the budget
        still decides the blocks loaded in VRAM. Their pinned RAM is never given to another object's pinned pool, and these models use neither
        the pinned pool nor the automatic preload. True / False forces it on / off.
    residencyClass: 0 by default. When VRAM runs short, the offload objects of a lower class give theirs first (parked ones before running
        ones, then least recently used first), e.g. postprocessors 0, an assistant language model 1, the generation model 2.
    cpuComputePinning: 0 by default. A share (or model id -> share) of the blocks of the towers of the cpuCompute models pinned to reserved RAM,
        spread evenly: in short calls, as many pinned blocks out of VRAM as end their transfers with the CPU computing the others are streamed
        meanwhile (the CPU does not cross the PCIe link). About half of the blocks out of VRAM is enough on a PCIe 4.0 x16 desktop: "auto" pins
        that, from the VRAM, the size of the model and its _mm_cpu_compute_reserve (bytes its runtime needs beside its weights), nothing when it
        fits in VRAM, and at most CPU_COMPUTE_PINNING_RAM_SHARE of the RAM.
    smartPinning: None by default. Minimum pinning of the models processed block by block (with a budget) that pinnedMemory does not pin:
        with asyncTransfers, 0 copies their blocks ahead through a staging ring of reserved RAM (RING_DEFAULT_BLOCKS of the largest such
        blocks, copied by a background thread, then transferred like pinned blocks), n > 0 also pins 1 block in n of them, spread evenly.
        Reserved RAM is shared in this order: the staging ring if blocks are left unpinned, the models of pinnedMemory in the order of the
        pipe (first their blocks processed at each step, spread evenly if they do not all fit, the ring taking the others, then their blocks
        preloaded in VRAM, then their parameters outside the blocks), then this minimum.
    pinPool: False by default. True or model ids, with asyncTransfers: the blocks these models stream are pinned while they run, into one
        pool of reserved RAM shared by every model of the process, instead of RAM pinned for good for each model. A block enters at its first
        transfer (cpuCompute: when its short calls stream it): the pages its tensors in private RAM fill are locked in place, the rest (tensors
        mapped from a checkpoint file) copied into locked RAM; its transfers then read pinned memory. The pool takes the blocks out of VRAM spread evenly, up to the
        reserved RAM that pinnedMemory and the staging ring leave (perc_reserved_mem_max), while the system keeps POOL_RAM_FLOOR available;
        the running model comes first: the entries of models that do not run leave when it needs their room or the RAM runs short, at quiet
        points only (models loaded or unloaded). The blocks it cannot take cross the staging ring (made as with smartPinning 0). Blocks pinned
        for good (pinnedMemory, smartPinning n) keep their pinning. For cpuCompute models, the pool holds the blocks that the balance of the CPU
        and the PCIe link streams (cpuComputePinning does not apply).
    """
    self.verboseLevel = verboseLevel
    safetensors2.verboseLevel = verboseLevel
    self.modules_data = {}
    
    model_budgets = {}

    windows_os =  os.name == 'nt'

    def get_parsed_budget(b):
        if isinstance(b , str) and b.endswith("%"):
            return float(b[:-1]) / 100 * self.device_mem_capacity
        else:
            return b * ONE_MB

    # Validate vram_safety_coefficient
    if not isinstance(vram_safety_coefficient, float) or vram_safety_coefficient <= 0 or vram_safety_coefficient >= 1:
        raise ValueError("vram_safety_coefficient must be a float between 0 and 1 (exclusive)")

    budget = 0
    if not budgets is None:
        if isinstance(budgets , dict):
            model_budgets = { k : get_parsed_budget(b) for k , b in budgets.items() } 
            budget = model_budgets.get("*", 0)
        else:
            budget = get_parsed_budget(budgets)
    minimum_budget = min(get_parsed_budget(minimumBudget), vram_safety_coefficient * self.device_mem_capacity)
    model_sizes = {} # model id -> bytes of its weights (beyond its expert copies): the co-tenants' shares of the preload need them all

    self.async_transfers = asyncTransfers
    self.prefetch_window = prefetchWindow
    from . import allocator as vram_allocator
    self.shared_weight_stream = vram_allocator.active == "vmm"
    auto_measures = autoPreload if isinstance(autoPreload, dict) else None
    autoPreload = autoPreload is True or auto_measures is not None
    if autoPreload and vram_allocator.active != "vmm":
        print("Automatic VRAM preload needs the MMGP VRAM allocator (mmgp.allocator.install()): the budgets apply")
        autoPreload = False
    elif autoPreload and not asyncTransfers:
        print("Automatic VRAM preload needs asynchronous transfers (the blocks are kept as they are transferred ahead): the budgets apply")
    self.auto_preload_requested = bool(autoPreload) and asyncTransfers # the plans are made of blocks transferred ahead
    # without it, the blocks of a budget's preload leave the VRAM under pressure instead of the allocation spilling into RAM (MMGP allocator)
    self.preload_plans = self.auto_preload_requested or vram_allocator.active == "vmm" and asyncTransfers
    auto_models, fixed_models = [], []
    from . import mapped
    self.residency_class = residencyClass
    if inPlaceWeights is None and os.environ.get("MMGP_IN_PLACE_WEIGHTS", "") in ("0", "1"): # comparison switch
        inPlaceWeights = os.environ["MMGP_IN_PLACE_WEIGHTS"] == "1"
    self.in_place = mapped.supported() and (torch.cuda.get_device_properties(torch.cuda.current_device()).is_integrated if inPlaceWeights is None else builtins.bool(inPlaceWeights))
    if self.in_place:
        global MODEL_REGISTER_FLAGS
        MODEL_REGISTER_FLAGS = 2 # cudaHostRegisterMapped: the GPU reads the weights pinned from now on in place
        if vram_allocator.active == "vmm":
            self.in_place_client = _InPlaceDemotion(self)
            memory_pressure.register(self.in_place_client, 0.9) # before the automatic preload, which would drop its blocks to plain RAM



    torch.set_default_device(None) # cpu, without the DeviceContext mode that routes every torch call through Python

    ignored_models = getattr(pipe_or_dict_of_modules, "_mmgp_ignore_models", ())
    if hasattr(pipe_or_dict_of_modules, "components"):
        # create a fake Accelerate parameter so that lora loading doesn't change the device
        pipe_or_dict_of_modules.hf_device_map = torch.device("cuda")
        pipe_or_dict_of_modules= pipe_or_dict_of_modules.components 

    
    models = {k: _remove_model_wrapper(v) for k, v in pipe_or_dict_of_modules.items() if isinstance(v, torch.nn.Module) and k not in ignored_models}

    
    verboseLevel = _compute_verbose_level(verboseLevel)

    if coTenantsMap != None:
        self.cotenants_map = coTenantsMap 
    if loras != None and isinstance(loras, str):
        loras = [loras]
    self.models = models

    extraModelsToQuantize =  extraModelsToQuantize if extraModelsToQuantize is not None else []
    if not isinstance(extraModelsToQuantize, list):
        extraModelsToQuantize= [extraModelsToQuantize]
    if quantizeTransformer:
        extraModelsToQuantize.append("transformer")            
    models_to_quantize = extraModelsToQuantize

    modelsToPin = []
    pinAllModels = False
    if isinstance(pinnedMemory, bool):
        pinAllModels = pinnedMemory
    elif isinstance(pinnedMemory, list):            
        modelsToPin = pinnedMemory
    else:
        modelsToPin = [pinnedMemory]

    modelsToCompile = []
    compileAllModels = False
    if isinstance(compile, bool):
        compileAllModels = compile
    elif isinstance(compile, list):            
        modelsToCompile = compile
    else:
        modelsToCompile = [compile]

    self.anyCompiledModule = compileAllModels or len(modelsToCompile)>0
    graphed_models = [] if isinstance(cudaGraphs, bool) else cudaGraphs if isinstance(cudaGraphs, list) else [cudaGraphs]
    cpu_models = list(models) if cpuCompute is True else [] if not cpuCompute else [model_id for model_id, model in models.items() if hasattr(model, "_mm_cpu_compute_reserve")] if cpuCompute == "auto" \
                 else cpuCompute if isinstance(cpuCompute, list) else [cpuCompute]
    self.pool_models = [] if not pinPool or not asyncTransfers else list(models) if pinPool is True else pinPool if isinstance(pinPool, list) else [pinPool]
    self.cpu_compute_forced = cpuComputeForce
    if self.anyCompiledModule:
        torch.compiler.reset()
        torch._dynamo.config.cache_size_limit = 10000
    #dynamic=True

      #  torch._logging.set_logs(recompiles=True)
      #  torch._inductor.config.realize_opcount_threshold = 100 # workaround bug "AssertionError: increase TRITON_MAX_BLOCK['X'] to 4096."

    perc_reserved_mem_max = _get_perc_reserved_mem_max(perc_reserved_mem_max)
    max_reservable_memory = self.max_reservable_memory = _get_max_reservable_memory(perc_reserved_mem_max)

    phase_no = 0
    phase_total = 4 * len(models) + sum(model_id in models_to_quantize for model_id in models)

    def loading_phase(phase, model_id):
        nonlocal phase_no
        if loading_callback is not None: loading_callback.report(phase, phase_no, phase_total, model_id)
        phase_no += 1

    from . import experts
    expert_banks = {model_id: experts.banks(model) for model_id, model in models.items()}
    expert_exclusions = {model_id: experts.excluded_names(model) for model_id, model in models.items() if expert_banks[model_id]}
    expert_budgets = {}
    # the models to pin, as far as the reserved RAM allows (a model whose _mm_keep_in_ram is set is pinned as if listed, and keeps that RAM)
    listed = {model_id: pinAllModels or model_id in modelsToPin or bool(getattr(models[model_id], "_mm_keep_in_ram", False)) for model_id in models}
    profile_listed = listed
    if self.in_place:
        # shared-memory GPU: whatever the profile, nothing is pinned up front (a pinned copy would be copied again into VRAM, then freed):
        # VRAM first loads the blocks from their checkpoint, only the blocks VRAM cannot hold are pinned then, read in place
        # (_overflow_to_reserved), and parked blocks move to reserved RAM from VRAM. Language model decoders keep their pinned pool.
        listed = dict.fromkeys(models, False)
        self.pool_models = [model_id for model_id in self.pool_models if hasattr(models[model_id], "_mm_cpu_compute_reserve")]
        if smartPinning:
            smartPinning = 0
    self.pinned_models = {model_id for model_id, pin in listed.items() if pin} | set(self.pool_models) # their state rings may lock RAM too
    if not asyncTransfers:
        smartPinning = None # the staging ring needs asynchronous transfers
    elif self.pool_models and smartPinning is None:
        smartPinning = 0 # the blocks the pinned pool cannot take cross a staging ring
    self.ring_on_demand = None if smartPinning is None else (max_reservable_memory, verboseLevel)
    # the modules marked by runtime.map_in_ram (and their aliases in any of these models) go to mapped RAM first: in reserved RAM before the
    # pinning, and out of the models' blocks and base whatever their order
    from . import mapped
    mapped.map_parameters(models, max_reservable_memory, self.verboseLevel, reclaim=lambda need: _pool._reclaim_pinned(self, need))
    for model_id in models: 
        if loading_callback is not None: loading_callback.check_abort()
        current_model: torch.nn.Module = models[model_id] 
        loading_phase("Preparing", model_id)
        model_convertWeightsFloatTo = getattr(current_model, "_convertWeightsFloatTo", convertWeightsFloatTo)
        # make sure that no RAM or GPU memory is not allocated for gradiant / training
        _to_cpu(current_model).eval()
        
        # if the model has just been quantized so there is no need to quantize it again
        if model_id in models_to_quantize:
            loading_phase("Quantization", model_id)
            _quantize(current_model, weights=quantizationType, verboseLevel = self.verboseLevel, model_id=model_id)

        loading_phase("Scanning Sizes", model_id)

        current_model_size = 0
        model_dtype = getattr(current_model, "_model_dtype", None)
        # if model_dtype == None:
        #     model_dtype = getattr(current_model, "dtype", None)
        counted = set() # a tensor held by several parameters (e.g. an embedding shared by two heads) is counted once
        cpu_modules = _cpu_modules(current_model)
        for module_name, m in current_model.named_modules():
            ignore_dtype = hasattr(m, "_lock_dtype")
            on_cpu = any(module_name == name or module_name.startswith(name + ".") for name in cpu_modules) # never in VRAM
            for n, p in m.named_parameters(recurse = False):
                p.requires_grad = False
                if _is_mapped(p): # read in place from mapped RAM: no VRAM, no conversion
                    continue
                sub_tensors = _get_quantized_subtensors(p)
                if sub_tensors:
                    ref = _get_tensor_ref(p)
                    if ref not in counted and not on_cpu:
                        counted.add(ref)
                        current_model_size += _subtensors_nbytes(sub_tensors)
                    del sub_tensors
                else:
                    if not ignore_dtype:
                        dtype = p.data.dtype
                        if model_convertWeightsFloatTo != None and dtype == torch.float32 :
                            # convert any left overs float32 weight to bfloat16 / float16 to divide by 2 the model memory footprint
                            dtype = model_convertWeightsFloatTo if model_dtype == None else model_dtype
                            if dtype != torch.float32:
                                p.data = p.data.to(dtype)
                        if model_dtype is None:
                            model_dtype = dtype
                        else:
                            if model_dtype != dtype:
                                pass
                            assert model_dtype == dtype
                    if p.data_ptr() not in counted and not on_cpu: # after a conversion, which gives the parameter a copy of its own
                        counted.add(p.data_ptr())
                        current_model_size +=  torch.numel(p.data) * p.data.element_size()
        if model_dtype is None:
            model_dtype = model_convertWeightsFloatTo if model_convertWeightsFloatTo is not None else torch.bfloat16
        current_model._dtype = model_dtype
        cpu_buffers = {id(b) for name in cpu_modules for b in current_model.get_submodule(name).buffers()}
        for b in current_model.buffers():
            # do not convert 32 bits float to 16 bits since buffers are few (and potential gain low) and usually they are needed for precision calculation (for instance Rope)
            if id(b) not in cpu_buffers:
                current_model_size +=  torch.numel(b.data) * b.data.element_size()

        # Optional GPU expert copies have their own, lower-priority residency budget.
        current_model_size -= builtins.sum(bank.num_experts * bank.expert_nbytes for bank in expert_banks[model_id].values())
        model_sizes[model_id] = current_model_size

    # the VRAM preload: the least budget of each model (its own: budgets, or a _budget attribute in bytes), shared by the models kept in VRAM
    # together
    requested = {model_id: models[model_id]._budget if hasattr(models[model_id], "_budget") else model_budgets[model_id] if model_id in model_budgets else budget
                 for model_id in models}
    preload_floors, whole_shares = _preload_floors(list(models), model_sizes, requested, minimum_budget, self.cotenants_map, preloadPriority)
    for model_id in models:
        current_model_size = model_sizes[model_id]
        model_budget = preload_floors[model_id]
        if workingVRAM != None:
            model_minimumVRAM = -1
            if isinstance(workingVRAM, dict):
                if model_id in workingVRAM:
                    model_minimumVRAM = get_parsed_budget(workingVRAM[model_id])
                elif "*" in model_id in workingVRAM:
                    model_minimumVRAM = get_parsed_budget(workingVRAM["*"])
            else:
                model_minimumVRAM = get_parsed_budget(workingVRAM)

            if model_minimumVRAM > 0:
                new_budget = self.device_mem_capacity -  model_minimumVRAM
                new_budget = 1 if new_budget  < 0 else new_budget
                model_budget =  new_budget if model_budget == 0 or new_budget < model_budget else model_budget
        # a model loaded whole (budget 0) leaves its expert copies what its share of the preload holds beyond its other weights
        expert_budgets[model_id] = (model_budget or whole_shares.get(model_id, 0)) if preloadExperts else 0
        coef =vram_safety_coefficient
        self.state_rooms[model_id] = 0 # room for state kept in VRAM (mmgp.state_ring): what a budget leaves (here, or tune_preloading)
        if  model_budget > 0 and current_model_size <= model_budget:
            # the budget covers the model: every block preloaded, released under VRAM pressure as any preload (a model without towers is
            # loaded whole); the rest, within the VRAM the models may use, is room for state (a model larger than that streams the rest)
            model_budget = min(model_budget, coef * self.device_mem_capacity)
            self.state_rooms[model_id] = max(0, model_budget - current_model_size)
        if current_model_size > coef * self.device_mem_capacity and model_budget == 0 or model_budget > coef * self.device_mem_capacity:
            if verboseLevel >= 1:
                if model_budget == 0:
                    print(f"Model '{model_id}' is too large ({current_model_size/ONE_MB:0.1f} MB) to fit entirely in {coef * 100:.0f}% of the VRAM (max capacity is {coef * self.device_mem_capacity/ONE_MB:0.1f}) MB)")
                else:
                    print(f"Budget ({model_budget/ONE_MB:0.1f} MB) for Model '{model_id}' is too important so that this model can fit in the VRAM (max capacity is {self.device_mem_capacity/ONE_MB}) MB)")
                print(f"Budget allocation for this model has been consequently reduced to the {coef * 100:.0f}% of max GPU Memory ({coef * self.device_mem_capacity/ONE_MB:0.1f} MB). This may not leave enough working VRAM and you will probably need to define manually a lower budget for this model.")
                model_budget = coef * self.device_mem_capacity 
                
        
        model_budgets[model_id] = model_budget

    runtime._register(self, models)

    #  Hook forward methods of modules 
    for model_id in models: 
        if loading_callback is not None: loading_callback.check_abort()
        current_model: torch.nn.Module = models[model_id] 
        current_model._force_device= "cuda"
        # Short recurrent stacks can explicitly join the graph/offload plan so their larger blocks do not discard the fixed weight slots.
        graph_towers = getattr(current_model, "_cuda_graph_towers", ()) if cudaGraphs is True or model_id in graphed_models else ()
        towers_names, towers_modules = _detect_main_towers(current_model, extra_towers=graph_towers)
        # modules kept with the base of the model, never streamed as blocks: their weights are read outside their forward (e.g. the
        # codebooks of a vector quantizer looked up by index)
        base_modules = tuple(getattr(current_model, "_offload_base_modules", ()))
        in_base = lambda name: builtins.any(name == base or name.startswith(base + ".") for base in base_modules)
        # modules used by several modules (e.g. one rotary embedding for all the layers) join the base too: streamed with the first block
        # that holds them, their hooks would load that block again from the others. Not the lists and the modules holding lists: a list of
        # layers held twice, a layer in two lists, a model held by a wrapper too (an alias) keep their blocks.
        containers = (torch.nn.ModuleList, torch.nn.Sequential, torch.nn.ModuleDict)
        parents = collections.Counter(child for module in current_model.modules() if not isinstance(module, containers)
                                      for child in module._modules.values() if child is not None and not isinstance(child, containers))
        shared_modules = {sub for module, count in parents.items() if count > 1 and not builtins.any(isinstance(sub, containers) for sub in module.modules())
                          for sub in module.modules()}
        if base_modules:
            names_of = {module: name for name, module in current_model.named_modules()}
            towers_names, towers_modules = [name for name in towers_names if not in_base(name.rstrip("."))], [module for module in towers_modules if not in_base(names_of[module])]
        compilationInThisOne = compileAllModels or model_id in modelsToCompile
        graphs = None
        if (cudaGraphs is True or model_id in graphed_models) and towers_modules:
            from .cuda_graphs import BlockGraphs
            graphs = self.cuda_graphs[model_id] = BlockGraphs(model_id, functools.partial(self._graph_weights_key, current_model, model_id=model_id), functools.partial(self._graph_weight_tensors, current_model),
                                                              functools.partial(self._graph_lora_inputs, current_model), functools.partial(self._graph_ready, model_id),
                                                              functools.partial(self._graph_forget, current_model),
                                                              verbose=self.verboseLevel, alive=_graph_weights_alive, tower=towers_modules)
            graphs.resumable = functools.partial(self._graph_resumable, model_id)
            graphs.manager = weakref.ref(self)  # its own state in its keys (cuda_graphs.register_key(scoped=True))
        towers_set = set(towers_modules)

        loading_phase("Hooks and LoRA Slots", model_id)
        current_budget = model_budgets[model_id] # with the preload (its _budget attribute included)
        covers = current_budget >= model_sizes[model_id] > 0
        if covers and (not towers_names or not COVERING_BUDGET_BLOCKS):
            current_budget = 0 # a budget covering a model without towers (or COVERING_BUDGET_BLOCKS off): loaded whole
        cur_blocks_prefix, prev_blocks_name, cur_blocks_name,cur_blocks_seq, is_mod_seq = None, None, None, -1, False
        # BASE_BLOCKS_OUTSIDE_TOWERS: the blocks outside the main towers of a model that has some (a Sequential, a list of fewer layers than a
        # tower: embeddings, heads, refiners) join its base, loaded with the model rather than streamed at each pass
        floors, in_tower = towers_set if BASE_BLOCKS_OUTSIDE_TOWERS else (), False
        self.loaded_blocks[model_id] = None
        any_lora =  loras !=None and model_id in loras
        if any_lora: 
            loras_model_data, loras_model_shortcuts = {}, {}
            self._set_hook_attr(current_model, "_loras_model_data", loras_model_data)
            self._set_hook_attr(current_model, "_loras_model_shortcuts", loras_model_shortcuts)
        modules_to_be_compiled, modules_names_to_be_compiled = [], []
        # modules that the model loads only while they run (e.g. an LLM's token embedding and output head, used for a prompt but not to denoise)
        separate_blocks = tuple(getattr(current_model, "_offload_separate_blocks", ())) if current_budget > 0 else ()
        # modules computed on the CPU (runtime.lookup_on_cpu), whose weights never go to VRAM (e.g. a large token table looked up for a
        # prompt: a row gather, the same values): outside the blocks and the base, never pinned nor counted in budgets
        cpu_modules = _cpu_modules(current_model)
        for name in cpu_modules: # the modules that hold one report the execution device, as the model does, not their table's
            for depth in range(1, name.count(".") + 1):
                current_model.get_submodule(name.rsplit(".", depth)[0])._force_device = "cuda"
        cpu_roots = towers_set if model_id in cpu_models and current_budget > 0 else set()
        for submodule_name, submodule in current_model.named_modules():
            if submodule_name in expert_exclusions.get(model_id, ()):
                continue
            cpu_module = next((name for name in cpu_modules if submodule_name == name or submodule_name.startswith(name + ".")), None)
            if cpu_module is not None:
                if submodule_name == cpu_module:
                    self.hook_cpu_module(submodule)
                continue
            # create a fake 'accelerate' parameter so that the _execution_device property returns always "cuda" 
            # (it is queried in many pipelines even if offloading is not properly implemented)  
            if not hasattr(submodule, "_hf_hook"):
                self._set_hook_attr(submodule, "_hf_hook", HfHook())
            if current_budget > 0 and len(submodule_name) > 0:
                if cur_blocks_prefix != None:
                    if submodule_name.startswith(cur_blocks_prefix):
                        depth_prefix = cur_blocks_prefix.split(".")
                        depth_name = submodule_name.split(".")
                        level  =  depth_name[len(depth_prefix)-1]                        
                        pre , num = _extract_num_from_str(level)
                        if num != cur_blocks_seq and not (is_mod_seq and cur_blocks_seq>=0):
                            prev_blocks_name = cur_blocks_name
                            cur_blocks_name, in_tower =  cur_blocks_prefix + str(num), submodule in floors
                            # print(f"new block: {model_id}/{cur_blocks_name} - {submodule_name}")
                        cur_blocks_seq = num
                    else:
                        cur_blocks_prefix, prev_blocks_name, cur_blocks_name,cur_blocks_seq, is_mod_seq = None, None, None, -1, False

                if cur_blocks_prefix == None:
                    pre , num = _extract_num_from_str(submodule_name)
                    if isinstance(submodule, (torch.nn.ModuleList, torch.nn.Sequential)):  
                        cur_blocks_prefix, prev_blocks_name, cur_blocks_seq, is_mod_seq = pre + ".", None, -1, isinstance(submodule, torch.nn.Sequential)
                    elif num >=0:
                        cur_blocks_prefix, prev_blocks_name, cur_blocks_seq, is_mod_seq = pre, None, num, False
                        cur_blocks_name, in_tower = submodule_name, submodule in floors
                        # print(f"new block: {model_id}/{cur_blocks_name} - {submodule_name}")
            separate = next((name for name in separate_blocks if submodule_name == name or submodule_name.startswith(name + ".")), None)
            blocks_name, previous_name = (separate, None) if separate is not None else (None, None) if submodule in shared_modules or base_modules and in_base(submodule_name) \
                or floors and cur_blocks_name is not None and not in_tower else (cur_blocks_name, prev_blocks_name)
            top_submodule = len(submodule_name.split("."))==1
            offload_hooks = submodule._offload_hooks if hasattr(submodule, "_offload_hooks") else []
            assert top_submodule or len(offload_hooks) == 0, "custom offload hooks can only be set at the of the module"
            submodule_method_names = ["forward"] +  offload_hooks
            compile_me = getattr(submodule, "_compile_me", None)
            for submodule_method_name in submodule_method_names:
                if not hasattr(submodule, submodule_method_name ): continue
                if submodule_method_name == "forward" and any_lora and hasattr(submodule,"weight"):
                    submodule_method = self.hook_lora(submodule, current_model, model_id, loras_model_data, loras_model_shortcuts, submodule_name)                
                else:
                    submodule_method = getattr(submodule, submodule_method_name)
                if graphs is not None and submodule_method_name == "forward" and submodule in towers_set and not getattr(submodule, "_cuda_graph_segments", False):
                    submodule_method = graphs.wrap(submodule, submodule_method)
                if callable(submodule_method):
                    if top_submodule and blocks_name is None and any_lora and len(submodule._parameters):
                        pass
                    if top_submodule and blocks_name is None and not (any_lora and len(submodule._parameters)):
                        self.hook_change_module(submodule, current_model, model_id, submodule_name, submodule_method, submodule_method_name)
                    elif compilationInThisOne and submodule in towers_modules and not compile_me == False or compile_me == True:
                        self.hook_preload_blocks_for_compilation(submodule, model_id, blocks_name, context = submodule_name )
                        compile_item_name= ".".join(submodule_name.split(".")[:-1]) if submodule_name[-1].isdigit() else submodule_name
                        if compile_item_name not in modules_names_to_be_compiled: modules_names_to_be_compiled.append(compile_item_name)
                        modules_to_be_compiled.append(submodule)
                    else:
                        if compilationInThisOne: #and False
                            self.hook_check_load_into_GPU_if_needed(submodule, current_model, model_id, blocks_name, submodule_method, context = submodule_name )
                        else:
                            self.hook_check_load_into_GPU_if_needed_default(submodule, current_model, model_id, blocks_name, submodule_method, context = submodule_name, cpu_root = submodule in cpu_roots, tower = submodule in towers_set and submodule_method_name == "forward")

                    self.add_module_to_blocks(model_id, blocks_name, submodule, previous_name, submodule_name)


        loading_phase("Finalization", model_id)
        # compile main iterative modules stacks ("towers")
        if compilationInThisOne:
            if self.verboseLevel>=1:
                if len(modules_names_to_be_compiled)>0:
                    formated_compiled_names = [name + '.*' for name in modules_names_to_be_compiled]
                    print(f"Pytorch compilation of '{model_id}' is scheduled for these modules : {formated_compiled_names}.")
                else:
                    print(f"Pytorch compilation of model '{model_id}' is not yet supported.")

            for submodel in modules_to_be_compiled:
                self._set_hook_attr(submodel, "forward", torch.compile(submodel.forward,  backend= "inductor", mode= compile_mode))
                    #dynamic=True,

        if towers_names:
            self._shared_tensors_to_base(model_id)
        if towers_names and BASE_SMALL_MODULE_SIZE:
            self._small_modules_to_base(model_id, towers_names)
        if cpu_roots:
            self._split_cpu_compute(model_id, towers_names)
        self.tune_preloading(model_id, current_budget, towers_names, covers)
        if self.preload_plans and current_budget > 0 and towers_names and self.async_transfers and not compilationInThisOne and not (self.in_place and profile_listed[model_id] and not covers):
            (auto_models if self.auto_preload_requested else fixed_models).append(model_id)
        self.parameters_ref  = {} 


    if self.verboseLevel >=2:
        # consecutive blocks of a tower in one line while their sizes stay within 20% of the middle of their range
        groups = [] # [name prefix, first number, last number, sizes]
        for n, size in self.blocks_of_modules_sizes.items():
            pre, num = _extract_num_from_str(n) if "/" in n else (n, -1)
            group = groups[-1] if groups else None
            if group is not None and num >= 0 and group[0] == pre and num == group[2] + 1 and max(*group[3], size) <= 1.5 * min(*group[3], size):
                group[2] = num
                group[3].append(size)
            else:
                groups.append([pre, num, num, [size]])
        for pre, first, last, sizes in groups:
            low, high = f"{min(sizes)/ONE_MB:.1f}", f"{max(sizes)/ONE_MB:.1f}"
            count = f" ({low if low == high else low + '-' + high} MB x {len(sizes)})" if len(sizes) > 1 else ""
            print(f"Size of submodel '{pre if first < 0 else pre + str(first) + ('' if first == last else f'-{last}')}': {builtins.sum(sizes)/ONE_MB:.1f} MB{count}")


    if auto_models or fixed_models: # before pinning, which pins first the blocks that are not preloaded
        from .auto_preload import AutoPreload
        self.auto_preload = AutoPreload(self, auto_models, verboseLevel, auto_measures, fixed_models)
    for model_id, banks in expert_banks.items():
        if not banks:
            continue
        residency = experts.Residency(self, model_id, banks, expert_budgets[model_id], autoPreload)
        self.expert_residency[model_id] = residency
        def prepare_experts(module, args, model_id=model_id, residency=residency):
            self.ensure_model_loaded(model_id)
            residency.thread = threading.get_ident()  # the thread calling the model runs its blocks (another one may have run them before)
            # Dynamic block plans coordinate experts after their ordinary blocks.
            if self.auto_preload is None or model_id not in self.auto_preload.plans:
                residency.prepare()
        self._hook_handles.append(self.models[model_id].register_forward_pre_hook(prepare_experts))
    cpu_pinning = {model_id: cpuComputePinning.get(model_id, 0) if isinstance(cpuComputePinning, dict) else cpuComputePinning or 0 for model_id in self.cpu_compute if model_id not in self.pool_models}
    for model_id, share in cpu_pinning.items():
        if share == "auto":
            cpu_pinning[model_id] = self._cpu_pinning_share(model_id)
    self._pin_models(listed, smartPinning, partialPinning, pinnedPEFTLora, perc_reserved_mem_max, max_reservable_memory, verboseLevel, loading_callback, cpu_pinning)
    if self.in_place: # the blocks pinned that would be streamed are read in place: preloaded with no VRAM before the ring and plans below
        self._map_in_place(listed)
    for model_id, residency in self.expert_residency.items(): # _mm_keep_in_ram, after its own weights: "experts" pins its banks whole, in place; "hot"
        keep = getattr(self.models[model_id], "_mm_keep_in_ram", False) if listed[model_id] else False # pins copies of its most used experts (_mm_keep_experts_bytes, 0: those VRAM could hold)
        if keep == "experts":
            residency.pin_banks(lambda module, name: _pin_to_memory(module, name, perc_reserved_mem_max=perc_reserved_mem_max, verboseLevel=verboseLevel,
                                                                    loading_callback=loading_callback))
        elif keep == "hot":
            residency.pin_hot(getattr(self.models[model_id], "_mm_keep_experts_bytes", 0), _get_max_reservable_memory(_get_perc_reserved_mem_max(perc_reserved_mem_max)), loading_callback)
    for model_id, residency in self.expert_residency.items(): # after the models' own pinning, which has priority for the reserved RAM
        if listed[model_id] and model_id not in self.pool_models and not residency.hot:  # (pin_hot() made its copies)
            residency.pin(lambda module, name: _pin_to_memory(module, name, perc_reserved_mem_max=perc_reserved_mem_max, verboseLevel=verboseLevel,
                                                              loading_callback=loading_callback))
    for model_id, residency in self.expert_residency.items(): # the experts streamed, last: what the blocks and the experts placed leave of the reserved RAM
        if listed[model_id] and model_id not in self.pool_models:
            residency.pin_stream(_get_max_reservable_memory(_get_perc_reserved_mem_max(perc_reserved_mem_max)), loading_callback)
    if self.auto_preload is not None:
        self.auto_preload.after_pinning() # the blocks left unpinned are the first to keep in VRAM
    if asyncTransfers:
        # once pinned: the ring goes if every swapped block got pinned, and a pinned model that ran out of reserved RAM gets one
        swapped_entries = [entry for entry in self.prev_blocks_names if entry.split("/", 1)[1] not in self.preloaded_blocks_per_model[entry.split("/", 1)[0]]]
        unpinned = [entry for entry in swapped_entries if self._block_items(entry)[2] is None and not self._promised(entry)] # (not those pinned when they first run)
        if not unpinned:
            self._release_ring()
        elif self.ring is None and smartPinning is None and builtins.any(listed[entry.split("/", 1)[0]] for entry in unpinned):
            self._create_ring(max(self._block_items(entry)[1][2] for entry in unpinned), max_reservable_memory, verboseLevel)
    for model_id in self.pool_models: # the plans of the blocks of the pinned pool, made now: while a model runs, each call waits for the GIL
        for entry in [entry for entry in self.blocks_of_modules if entry.startswith(model_id + "/")]:
            self._pool_plan(entry)
    for computed in self.cpu_compute.values(): # after pinning, which may give them other storage
        for parent, name, p, _, _ in computed:
            p._mm_cpu_compute = getattr(parent, name)._mm_cpu_compute = True
    if DROP_UNREFERENCED_PAGES: # what every offload object may still read: a view may serve several
        _drop_mapped_pages(_unreferenced_pages([span for manager in list(_managers) if manager.models is not None for t in manager._read_later()
                                                for span in _tensor_spans(t.data if isinstance(t, torch.nn.Parameter) else t)]))
    if verboseLevel >= 2: # weights in private RAM go to the page file under memory pressure; those mapped from checkpoint files are reread instead
        from .allocator import ram_debug
        for model_id, info in ram_debug.weight_backing(self.models).items():
            tqdm.write(ram_debug.weight_backing_text(model_id, info))
    if loading_callback is not None: loading_callback.report("Finalization", phase_total, phase_total, "")
    torch.set_default_device('cuda')
    torch.cuda.empty_cache()
    gc.collect()         

    return self


all.__doc__ = _configure.__doc__


CAPTURE_TRIM_RETRY = 5.0  # seconds before trim_idle tries again when a CUDA graph was recording


def trim_idle(quiet=0):
    """The program has been idle for a while (any thread): the offload objects none of whose models is in VRAM give back what only serves a
    generation in progress: their staging ring (made again, as large, when a block needs one), their staging slots and the pages that copies of their models',
    experts' and LoRAs' checkpoints left in the working set, which go to the standby list: still in RAM for the next generation, no longer counted
    as used by the process. Reserved RAM that holds weights (pinned models, the pinned pool) stays: it is what makes their next load
    fast. An object whose models load or unload meanwhile is left alone (its park_lock), and nothing is given back while a CUDA graph records
    (a language model's step graph on another thread). quiet: seconds without a load or an unload of a model or of LoRAs before anything is
    given back; returns those still to wait (nothing done), 0 once done."""
    wait = quiet - (time.monotonic() - _activity)
    if wait > 0:
        return wait
    from . import allocator
    if allocator.capture_running() or _cuda_graphs().capturing():  # a CUDA graph records on some thread: unlocking RAM then fails and ends that capture, whatever its mode
        return CAPTURE_TRIM_RETRY
    for manager in builtins.list(_managers):
        if not manager.park_lock.acquire(blocking=False):
            continue
        try:
            if manager.models is None or manager.stager is None or manager.active_models_ids or manager.parked:
                continue
            if manager.ring is not None and not manager.ring.jobs:
                manager.ring_floor = manager.ring_block
                manager._release_ring(on_demand=True)
            manager.stager.release_base_ring()
            for slot in manager.stager.slots:  # its transfers ended with the unload of its models: unlocked now, locked again by the next transfer
                slot.tensor = None
            keep = {model_id: getattr(model, "_mm_keep_in_ram", False) for model_id, model in manager.models.items()}  # kept in RAM: their pages stay
            spans = [span for entry in manager.blocks_of_modules if not keep[entry.split("/", 1)[0]] for span in manager._mapped_pages(entry)]
            from .experts import banks
            experts = [span for model_id, model in manager.models.items() if keep[model_id] not in ("experts", "hot") for bank in banks(model).values() for name in bank.expert_tensor_names for span in _tensor_spans(getattr(bank, name).data)]
            _drop_mapped_pages(spans + _mapped_pages([span for model in manager.models.values() for span in _lora_spans(model)] + experts))
        finally:
            manager.park_lock.release()
    return 0


def profile(pipe_or_dict_of_modules, profile_no: profile_type =  profile_type.VerylowRAM_LowVRAM, verboseLevel = -1, **overrideKwargs):
    """Apply a configuration profile that depends on your hardware:
    pipe_or_dict_of_modules : the pipeline object or a dictionary of modules of the model
    profile_name : num of the profile:
        AutoRAM_AutoVRAM (=0): profile 4 without RAM pinned for good: the parts of the models streamed at each step are pinned while
            their model runs, into reserved RAM shared by all the models (pinPool), and language model decoders compute the layers left
            in RAM on the CPU when it is faster (cpuCompute "auto"). Add autoPreload=True for the automatic VRAM preload
        HighRAM_HighVRAM (=1): profile 2 with automatic VRAM preload. All models kept in reserved RAM; keep as many blocks as fit
            beside the measured workload in VRAM, streaming the rest
        HighRAM_LowVRAM (=2): all models kept in reserved RAM, sent to the GPU part by part. Runs models larger than the VRAM, leaves VRAM
            for long videos or large images and switches models fast, needs a lot of RAM
        LowRAM_HighVRAM (=3): profile 4 with automatic VRAM preload. Only the main model ('transformer') kept in reserved RAM;
            keep as many blocks as fit beside the measured workload in VRAM, streaming the rest
        LowRAM_LowVRAM (=4): only the main model ('transformer') kept in reserved RAM, sent to the GPU part by part. The most versatile:
            runs models larger than the VRAM and leaves VRAM for long videos or large images
        VerylowRAM_LowVRAM (=5): no reserved RAM (only a small staging ring with smartPinning), all models sent to the GPU part by
            part. For PCs short of RAM and VRAM, slower with short steps such as images
        Every profile quantizes the main model to 8 bits by default
    overrideKwargs: every parameter accepted by Offload.All can be added here to override the profile choice
        For instance set quantizeTransformer = False to disable transformer quantization which is by default in every profile
    """      

    message = f" Applying MMGP Memory Profile {int(profile_no)} - {profile_type.tostr(profile_no)} (v{__version__}) "
    tqdm.write(f"\033[1m\033[95m{message:*^100}\033[0m")
    if torch.cuda.is_available():  # before any capture: the default generator's capture state made outside inference mode
        from .cuda_graphs import anchor_generator_state
        anchor_generator_state()
        from .paging_file import check_paging_file
        check_paging_file()

    verboseLevel = _compute_verbose_level(verboseLevel)

    modules = pipe_or_dict_of_modules
    ignored_models = getattr(modules, "_mmgp_ignore_models", ())

    if hasattr(modules, "components"):
        modules= modules.components 

    modules = {k: _remove_model_wrapper(v) for k, v in modules.items() if isinstance(v, torch.nn.Module) and k not in ignored_models}
    module_names = {k: _get_module_name(v) for k, v in modules.items() }

    default_extraModelsToQuantize = []
    quantizeTransformer = True
    
    models_to_scan = ("text_encoder", "text_encoder_2")
    candidates_to_quantize = ("t5", "llama", "llm")
    loading_callback = overrideKwargs.get("loading_callback")
    for model_id  in models_to_scan:
        if loading_callback is not None: loading_callback.check_abort()
        if model_id in module_names: 
            name = module_names[model_id]
            for candidate in candidates_to_quantize:
                if candidate in name:
                    default_extraModelsToQuantize.append(model_id)
                    break


    # transformer (video or image generator) should be as small as possible not to occupy space that could be used by actual image data
    # on the other hand the text encoder should be quite large (as long as it fits in 10 GB of VRAM) to reduce sequence offloading

    budgets = {}
    if "transformer" in modules:
        budgets["transformer"] = 1200    

    extraModelsToQuantize = None
    asyncTransfers = True
    prefetchWindow = None

    if profile_no == profile_type.AutoRAM_AutoVRAM:
        pinnedMemory= False
        extraModelsToQuantize = default_extraModelsToQuantize
        budgets["*"] = 3000
    elif profile_no == profile_type.HighRAM_HighVRAM:
        pinnedMemory= True
        budgets["*"] = 3000
        # info = "You have chosen a profile that may require 48 GB of RAM and up to 24 GB of VRAM on some applications."
    elif profile_no == profile_type.HighRAM_LowVRAM:
        pinnedMemory= True
        budgets["*"] =  3000
        # info = "You have chosen a profile that may require 48 GB of RAM and up to 12 GB of VRAM on some applications."
    elif profile_no == profile_type.LowRAM_HighVRAM:
        pinnedMemory= "transformer"
        extraModelsToQuantize = default_extraModelsToQuantize
        budgets["*"] = 3000
        # info = "You have chosen a Medium speed profile that may require 32 GB of RAM and up to 24 GB of VRAM on some applications."
    elif profile_no == profile_type.LowRAM_LowVRAM:
        pinnedMemory= "transformer"
        extraModelsToQuantize = default_extraModelsToQuantize
        budgets["*"] =  3000
        # info = "You have chosen a profile that usually may require 32 GB of RAM and up to 12 GB of VRAM on some applications."
    elif profile_no == profile_type.VerylowRAM_LowVRAM:
        pinnedMemory= False
        extraModelsToQuantize = default_extraModelsToQuantize
        budgets["*"] =  3000
        if "transformer" in modules:
            budgets["transformer"] = 400    
        #asyncTransfers = False
        # info = "You have chosen the slowest profile that may require 24 GB of RAM and up to 10 GB of VRAM on some applications."
    else:
        raise Exception("Unknown profile")
    # info += " Actual requirements may varry depending on the application or on the tuning done to the profile."
    info =""    
    if budgets != None and len(budgets) == 0:
        budgets = None

    CrLf = '\r\n'
    kwargs = { "pinnedMemory": pinnedMemory,  "extraModelsToQuantize" : extraModelsToQuantize, "budgets": budgets, "asyncTransfers" : asyncTransfers, "quantizeTransformer": quantizeTransformer, "prefetchWindow": prefetchWindow }
    kwargs["preloadExperts"] = "budgets" in overrideKwargs
    if profile_no in (profile_type.HighRAM_HighVRAM, profile_type.LowRAM_HighVRAM):
        kwargs["autoPreload"] = True
    if profile_no == profile_type.AutoRAM_AutoVRAM:
        from .auto_preload import residency_preference
        for model_id, model in modules.items():
            residency_preference(model, model_id)  # validate explicit choices before installing any hooks
        kwargs.update(pinPool=True, cpuCompute="auto")
        # a text encoder or a VAE runs once or twice per generation: entering the pinned pool would cost as much as staging its blocks
        # through the ring, and push out the entries of the models that run many passes (a transformer, a language model), which then copy
        # them again. A model sets _mm_pinned_pool itself to choose (e.g. an autoregressive language model registered as a text encoder),
        # also at run time
        for model_id in ONCE_PER_GENERATION_MODELS:
            if model_id in modules and getattr(modules[model_id], "_mm_pinned_pool", None) is None:
                modules[model_id]._mm_pinned_pool = residency_preference(modules[model_id], model_id) == "ram"

    if verboseLevel>=2:
        info = info  + f"Profile '{profile_type.tostr(profile_no)}' sets the following options:" #CrLf 
        for k,v in kwargs.items():
            if k in overrideKwargs: 
                info = info + CrLf + f"- '{k}':  '{kwargs[k]}' overriden with value '{overrideKwargs[k]}'"
            else:
                info = info + CrLf + f"- '{k}':  '{kwargs[k]}'"

    for k,v in overrideKwargs.items():
        kwargs[k] = overrideKwargs[k]

    if info:
        print(info)

    manager = all(pipe_or_dict_of_modules, verboseLevel = verboseLevel, **kwargs)
    manager.profile_no = int(profile_no)
    if manager.profile_no == 0 and manager.auto_preload is not None:
        for mid, plan in manager.auto_preload.plans.items():
            # Honor a caller's preload (including a shared minimum and the model's
            # own byte budget). The built-in startup guesses are disposable.
            if "budgets" in overrideKwargs or overrideKwargs.get("minimumBudget") or hasattr(manager.models[mid], "_budget"):
                plan.protected = frozenset(plan.ranking[:plan.floor])
    return manager
