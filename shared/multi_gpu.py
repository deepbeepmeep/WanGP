# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Pipeline parallelism for Wan 2.1 / 2.2 and Kandinsky 6 transformers on several CUDA GPUs.

MMGP drives one CUDA device: it streams the blocks of a model to a single GPU and keeps its
bookkeeping per model. To split a transformer over several GPUs, it is taken out of MMGP and
pinned block by block: a contiguous range of the model's main decoder blocks lives on each GPU, and
the hidden state crosses the bus only where a range ends. Everything beside the blocks (patch
embeddings, time/text embeddings, output layers, VAE, text encoder) stays on the first GPU. The
text encoder and the VAE keep being managed by MMGP on that first GPU. Wan uses its ``blocks``;
Kandinsky 6 uses its fused video/audio ``visual_transformer_blocks`` (whose two hidden states, video
and audio, both cross the boundary); LTX Video/LTX-2 use ``transformer_blocks`` (LTX-2 wraps it in an
X0Model and passes frozen TransformerArgs dataclasses whose video/audio x fields are the hidden states).

This mode trades MMGP's memory profiles, CUDA graphs and torch.compile for a model spread over the
VRAM of several cards: the split transformer is unpinned, and optimum-quanto INT8/FP8 checkpoints
keep their quantization (other formats and on-the-fly quantization fall back to 16 bits). LoRAs keep
working: MMGP's loader still parses them, and this module copies the adapters to their modules' GPUs
and wraps the forwards with MMGP's adapter math (no placement hooks). MMGP's VMM VRAM allocator
cannot copy tensors between devices, so this mode uses PyTorch's allocator (the startup settings
detect the multi-GPU request and switch to it).

The split is memory-based: the blocks are assigned by weight bytes, in proportion to each card's
VRAM, after giving the first card the parameters outside the blocks.
"""
from __future__ import annotations

import contextvars
import dataclasses
import functools
import os

import torch

_ENV_FLAG = "WANGP_MULTI_GPU"
_cache_var: contextvars.ContextVar = contextvars.ContextVar("wgp_multi_gpu_cache", default=None)
_TRUE = ("1", "true", "yes", "on", "auto")
# the main decoder block list of each supported architecture, and how many leading positional arguments of its blocks are hidden states
# (new at every block, never cached): Wan 2.1/2.2 has x; Kandinsky 6 has the video and audio latents
_BLOCK_SPECS = {"blocks": 1, "visual_transformer_blocks": 2, "transformer_blocks": 1}

_enabled = False
_devices: list[torch.device] = []


def _env_requested() -> bool:
    return os.environ.get(_ENV_FLAG, "").strip().lower() in _TRUE


def configure(enabled=None, exclude=None):
    """Set the multi-GPU mode: True/False (None: the WANGP_MULTI_GPU environment variable, set by ``--gpu 0,1``). ``exclude`` is a
    CUDA index kept out of the media devices, e.g. the Deepy GPU. Returns the devices the transformers will be split over."""
    global _enabled, _devices
    if enabled is None:
        enabled = _env_requested()
    _enabled = bool(enabled)
    _devices = []
    if not _enabled:
        return _devices
    if not torch.cuda.is_available():
        print("[MultiGPU] CUDA is not available: multi-GPU disabled.")
        _enabled = False
        return _devices
    count = torch.cuda.device_count()
    if count < 2:
        print("[MultiGPU] Only one CUDA GPU is visible: multi-GPU disabled.")
        _enabled = False
        return _devices
    exclude_indices = {exclude} if isinstance(exclude, int) else set(exclude or ())
    if 0 in exclude_indices:
        # cuda:0 is the media base device (VAE, text encoder, streamed blocks): leaving it out would move them too
        print("[MultiGPU] cuda:0 stays the media GPU; Deepy will share it.")
        exclude_indices.discard(0)
    all_devices = [torch.device("cuda", index) for index in range(count)]
    _devices = [device for device in all_devices if device.index not in exclude_indices]
    if not _devices:
        _devices = all_devices
    if len(_devices) < 2:
        print(f"[MultiGPU] {len(_devices)} GPU(s) left for media after reserving the Deepy GPU: multi-GPU disabled.")
        _enabled = False
        return list(_devices)
    _enabled = True
    reserved = ", ".join(f"cuda:{index}" for index in sorted(exclude_indices)) or "none"
    print(f"[MultiGPU] Media transformers on " + ", ".join(str(device) for device in _devices) + f" (reserved for Deepy: {reserved}).")
    return list(_devices)


def enabled() -> bool:
    return _enabled and len(_devices) > 1


def devices() -> list[torch.device]:
    return list(_devices)


def _has_quantized_weights(model) -> bool:
    for module in model.modules():
        weight = getattr(module, "weight", None)
        if getattr(module, "weight_qtype", None) is not None or getattr(weight, "_qtype", None) is not None:
            return True
    return False


def _main_blocks(model):
    """The largest supported block list of the model: (total bytes, attribute name, blocks, leading hidden-state arguments, host module).
    LTX-2 wraps its LTXModel in an X0Model: the blocks belong to ``velocity_model``, the module whose forward runs them."""
    hosts = [model]
    velocity_model = getattr(model, "velocity_model", None)
    if isinstance(velocity_model, torch.nn.Module) and velocity_model is not model:
        hosts.append(velocity_model)
    candidates = []
    for host in hosts:
        for name, leading_states in _BLOCK_SPECS.items():
            blocks = getattr(host, name, None)
            if isinstance(blocks, torch.nn.ModuleList) and len(blocks) > 0 and all(isinstance(block, torch.nn.Module) for block in blocks):
                candidates.append((sum(_parameter_bytes(block) for block in blocks), name, blocks, leading_states, host))
    if not candidates:
        return 0, None, None, 0, model
    return max(candidates, key=lambda candidate: candidate[0])


def supports(model) -> bool:
    """Whether this model has a main decoder block list this mode can split (Wan's ``blocks`` or Kandinsky 6's
    ``visual_transformer_blocks``). Quantized checkpoints are supported: their modules run without MMGP's hooks, and the blocks are still
    moved whole from one GPU to another."""
    _total, _name, blocks, _leading, _host = _main_blocks(model)
    if blocks is None:
        return False
    first = next(model.parameters(), None)
    if first is not None and not first.is_floating_point() and not _has_quantized_weights(model):
        return False
    return any(parameter.numel() for block in blocks for parameter in block.parameters())


def quantized_checkpoint_supported(filename, formats=("quanto",)) -> bool:
    """A prequantized checkpoint this mode can run outside MMGP: their modules are plain PyTorch modules. The caller lists the formats
    tested for the architecture (optimum-quanto for Wan, optimum-quanto/INT8 ConvRot for Kandinsky 6); other formats are loaded in 16 bits."""
    name = os.path.basename(str(filename)).lower()
    return any(format_name in name for format_name in formats)


def is_distributed(model) -> bool:
    return bool(getattr(model, "_wgp_multi_gpu", False))


_lora_applier = None


def _get_lora_applier():
    """A manager shim with MMGP's LoRA math, without its placement bookkeeping: the distributed transformer's modules are already on their
    GPUs, so only the adapter forward and its scaling are needed."""
    global _lora_applier
    if _lora_applier is None:
        from mmgp import offload as mmgp_offload

        class _LoraApplier:
            _get_lora_scaling = mmgp_offload.offload._get_lora_scaling
            _lora_linear_forward = mmgp_offload.offload._lora_linear_forward
            _lora_generic_forward = mmgp_offload.offload._lora_generic_forward
            _dora_linear_forward = mmgp_offload.offload._dora_linear_forward
            _lokr_chunk_forward = mmgp_offload.offload._lokr_chunk_forward

        _lora_applier = _LoraApplier()
    return _lora_applier


def _module_device(module):
    for parameter in module.parameters(recurse=False):
        return parameter.device
    for buffer in module.buffers(recurse=False):
        return buffer.device
    return torch.device("cpu")


def prepare_loras(model) -> bool:
    """Give a distributed transformer the LoRA slots MMGP's loader expects, without wrapping any forward yet: the wrappers are installed
    by refresh_loras() only when an adapter is actually loaded."""
    if getattr(model, "_wgp_lora_prepared", False):
        return False
    data_map, shortcuts = {}, {}
    for name, submodule in model.named_modules():
        if submodule is model or not hasattr(submodule, "weight"):
            continue
        data = {}
        submodule._mm_lora_data = data
        data_map[submodule] = data
        shortcuts[name] = data
    model._loras_model_data = data_map
    model._loras_model_shortcuts = shortcuts
    model._loras_adapters = {}
    model._loras_active_adapters = []
    model._loras_scaling = {}
    model._loras_errors = []
    model._subloras = {}
    model._wgp_lora_prepared = True
    return True


def _attach_lora_wrapper(submodule, model):
    if getattr(submodule, "_mm_lora_attached", False):
        return
    from mmgp import offload as mmgp_offload
    old_forward = submodule.forward
    submodule._mm_lora_model = model
    submodule._mm_manager = _get_lora_applier()
    submodule._mm_lora_old_forward = old_forward
    if isinstance(submodule, torch.nn.Linear) or getattr(submodule, "is_nvfp4", False):
        target = mmgp_offload._mm_lora_linear_forward
    else:
        target = mmgp_offload._mm_lora_generic_forward
    submodule.forward = functools.update_wrapper(functools.partial(target, submodule), old_forward)
    submodule._mm_lora_attached = True


def refresh_loras(model):
    """Copy the loaded adapters to each module's GPU and install the adapter forward. MMGP's loader keeps the adapters in CPU tensors;
    normally its block transfers make these GPU copies, but a distributed transformer has no MMGP block load."""
    data_map = getattr(model, "_loras_model_data", None)
    adapters = list((getattr(model, "_loras_adapters", None) or {}).keys())
    if not data_map or not adapters:
        return
    shortcuts = getattr(model, "_loras_model_shortcuts", None) or {}

    def resolve(adapter, value):
        for _ in range(32):
            if not isinstance(value, str):
                return value
            target, slot = value.rsplit("#", 1)
            value = shortcuts[target][adapter][int(slot)]
        return value

    for submodule, data in data_map.items():
        device = _module_device(submodule)
        attached = False
        for adapter in adapters:
            entry = data.get(adapter, None)
            if entry is None:
                continue
            moved = list(entry)
            for index in range(min(4, len(moved))):
                value = resolve(adapter, moved[index])
                if isinstance(value, torch.Tensor) and value.device != device:
                    value = value.to(device)
                moved[index] = value
            data[adapter + "_GPU"] = moved
            attached = True
        if attached:
            _attach_lora_wrapper(submodule, model)


def _tensor_bytes(tensor) -> int:
    data = getattr(tensor, "_data", None)
    if isinstance(data, torch.Tensor) and getattr(tensor, "_qtype", None) is not None:
        # a quantized weight: its int8/fp8 storage plus the scales, not its logical floating-point element size
        total = data.numel() * data.element_size()
        scale = getattr(tensor, "_scale", None)
        if isinstance(scale, torch.Tensor):
            total += scale.numel() * scale.element_size()
        return total
    try:
        return tensor.numel() * tensor.element_size()
    except (RuntimeError, AttributeError):
        return tensor.untyped_storage().nbytes()


def _parameter_bytes(module) -> int:
    total = 0
    for parameter in module.parameters():
        total += _tensor_bytes(parameter)
    for buffer in module.buffers():
        total += _tensor_bytes(buffer)
    return total


def size_bytes(model) -> int:
    """The 16-bit weights of a model, for a fit check before splitting it."""
    return _parameter_bytes(model)


def vram_bytes(device_list=None) -> int:
    total = 0
    for device in device_list or _devices:
        try:
            total += torch.cuda.get_device_properties(device).total_memory
        except (AssertionError, RuntimeError):
            pass
    return total


def plan(block_bytes, capacities, base_bytes=0):
    """The contiguous device index of each block. ``capacities`` are the usable bytes of each GPU;
    the first device already holds ``base_bytes`` (the parameters outside the blocks), so the blocks
    are shared over the room each card has left. Every device gets at least one block when there
    are enough."""
    count = len(block_bytes)
    device_count = min(len(capacities), count)
    if device_count <= 0:
        return []
    capacities = [max(1, int(capacity)) for capacity in capacities[:device_count]]
    room = [max(0, capacity - (int(base_bytes) if index == 0 else 0)) for index, capacity in enumerate(capacities)]
    if not any(room):
        room = [1] * device_count
    total = sum(block_bytes)
    room_total = sum(room)
    targets = [total * space / room_total for space in room]
    loads = [0] * device_count
    assignment = [0] * count
    start = 0
    for device_index in range(device_count):
        if device_index == device_count - 1:
            end = count
        else:
            end = start
            remaining_devices = device_count - 1 - device_index
            while end < count and (end == start or loads[device_index] + block_bytes[end] <= targets[device_index]) and count - end > remaining_devices:
                loads[device_index] += block_bytes[end]
                end += 1
        for index in range(start, end):
            assignment[index] = device_index
        start = end
    return assignment


def _to_device(tensor, device, cache):
    if tensor.device == device:
        return tensor
    if not cache:
        return tensor.to(device)
    cached = _cache_var.get()
    if cached is None:
        return tensor.to(device)
    key = (id(tensor), device)
    entry = cached.get(key)
    if entry is not None and entry[0] is tensor:
        return entry[1]
    moved = tensor.to(device)
    cached[key] = (tensor, moved)
    return moved


def _move_tree(value, device, cache=True):
    """Move every tensor of a (possibly nested) argument tree to ``device``. Unchanged subtrees keep
    their identity, so lists the model mutates in place and named tuples are left alone. With
    ``cache``, a tensor shared by all the blocks of a GPU (the text context, VACE hints) is copied
    once per model pass instead of once per block."""
    if isinstance(value, torch.Tensor):
        return _to_device(value, device, cache)
    kind = type(value)
    if kind is list:
        moved = [_move_tree(item, device, cache) for item in value]
        return value if all(new is old for new, old in zip(moved, value)) else moved
    if kind is tuple:
        moved = tuple(_move_tree(item, device, cache) for item in value)
        return value if all(new is old for new, old in zip(moved, value)) else moved
    if kind is dict:
        moved = {key: _move_tree(item, device, cache) for key, item in value.items()}
        return value if all(moved[key] is value[key] for key in value) else moved
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        # LTX-2 passes frozen dataclasses (TransformerArgs, RopeCache...) between blocks. Their x field is the hidden state (new at every
        # block); the other fields are shared by the blocks of a GPU and stay in the cache.
        changes = {}
        for field in dataclasses.fields(value):
            old = getattr(value, field.name)
            new = _move_tree(old, device, cache=False if field.name == "x" else cache)
            if new is not old:
                changes[field.name] = new
        return dataclasses.replace(value, **changes) if changes else value
    return value


def _install_pipeline(module, device, next_device, leading_states=1):
    """Wrap a block: its arguments come to its GPU, its result goes to the next block's GPU. The
    wrapper also makes the block's device current for custom kernels that read the current stream.
    The first ``leading_states`` positional arguments are the hidden states the block produces anew
    (never cached); the others (text context, modulation, RoPE) are shared by the blocks of a GPU."""
    state = getattr(module, "_wgp_pipeline_state", None)
    if state is not None:
        state["device"] = device
        state["next"] = next_device
        state["leading_states"] = leading_states
        return
    previous = module.forward
    state = {"device": device, "next": next_device, "leading_states": leading_states}

    def pipeline_forward(*args, **kwargs):
        if "x" in kwargs:
            kwargs = dict(kwargs)
            kwargs["x"] = _move_tree(kwargs["x"], state["device"], cache=False)
        args = tuple(_move_tree(arg, state["device"], cache=index >= state["leading_states"]) for index, arg in enumerate(args))
        kwargs = _move_tree(kwargs, state["device"])
        with torch.cuda.device(state["device"]):
            output = previous(*args, **kwargs)
        return _move_tree(output, state["next"])

    module.forward = functools.update_wrapper(pipeline_forward, previous)
    module._wgp_pipeline_state = state


def _install_root(model):
    """A model pass owns the device-copy cache of its shared block arguments (one copy per GPU and
    per pass, released when the pass ends)."""
    if getattr(model, "_wgp_multi_gpu_root", False):
        return
    previous = model.forward

    def root_forward(*args, **kwargs):
        cache = {}
        token = _cache_var.set(cache)
        try:
            return previous(*args, **kwargs)
        finally:
            _cache_var.reset(token)
            cache.clear()

    model.forward = functools.update_wrapper(root_forward, previous)
    model._wgp_multi_gpu_root = True


def _move_outside_blocks(model, device, block_name):
    for name, child in model.named_children():
        if name == block_name:
            continue
        child.to(device)
    for parameter in model._parameters.values():
        if parameter is not None and parameter.device != device:
            parameter.data = parameter.data.to(device)
    for name, buffer in model._buffers.items():
        if buffer is not None and buffer.device != device:
            model._buffers[name] = buffer.to(device)


def distribute(model, device_list=None) -> bool:
    """Place a supported transformer on several GPUs, one contiguous range of its main blocks per GPU. Returns
    False (and leaves the model untouched) when it cannot be split."""
    if not supports(model):
        return False
    devices = list(device_list or _devices)
    if len(devices) < 2:
        return False
    _total, block_name, block_list, leading_states, host = _main_blocks(model)
    blocks = list(block_list)
    block_bytes = [_parameter_bytes(block) for block in blocks]
    if not any(block_bytes):
        return False
    base_device = devices[0]
    base_bytes = sum(
        bytes_count
        for name, child in host.named_children() if name != block_name
        for bytes_count in [_parameter_bytes(child)]
    )
    base_bytes += sum(_tensor_bytes(parameter) for parameter in host._parameters.values() if parameter is not None)
    base_bytes += sum(_tensor_bytes(buffer) for buffer in host._buffers.values() if buffer is not None)

    capacities = []
    for device in devices:
        try:
            capacities.append(torch.cuda.get_device_properties(device).total_memory)
        except (AssertionError, RuntimeError):
            capacities.append(1)
    assignment = plan(block_bytes, capacities, base_bytes)
    if not assignment:
        return False

    _install_root(host)
    _move_outside_blocks(host, base_device, block_name)
    for index, (block, device_index) in enumerate(zip(blocks, assignment)):
        device = devices[device_index]
        if any(parameter.device != device for parameter in block.parameters()):
            with torch.cuda.device(device):
                block.to(device)
        next_device = devices[assignment[index + 1]] if index + 1 < len(blocks) else base_device
        _install_pipeline(block, device, next_device, leading_states)

    model._wgp_multi_gpu = True
    host._wgp_multi_gpu = True
    model._wgp_multi_gpu_devices = tuple(str(device) for device in devices)
    counts = [assignment.count(index) for index in range(len(devices))]
    print(f"[MultiGPU] {block_name} split over " + ", ".join(f"{device}: {count} blocks" for device, count in zip(devices, counts) if count))
    return True
