# Copyright (c) 2026 DeepBeepMeep - WanGP Community License 2.0 (see LICENSE.txt)
"""Shared routed-expert execution (SwiGLU, SwiGLU with soft caps, or squared ReLU without a gate). Architecture code supplies routing, not
residency, and quantization handlers supply the storage formats and their kernels (ExpertFormat)."""
import ctypes
import glob
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from .experts import ExpertBank
from .expert_stream import batch_experts, pair_seconds
from .read_ahead import cold_ranges, prefetch_ranges
from . import allocator, pinned


_side_streams = {}
NEAR_COMPLETE = 4  # prompt passes over a bank with at most this many experts out of VRAM keep the device grouping (those experts stream whole); more: the host path, which streams the routed ones only
DEVICE_GROUPS = "device_groups" not in os.environ.get("WGP_INKLING2_DISABLE", "").split(",")  # prompt passes over a bank whose experts all have a GPU copy: groups built on the device (no host synchronization; the same bits); disabled, on the host
DOORBELL = "host" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # the doorbell jobs of queue_forward, proven: the switch goes with the others at the end
HIP = torch.version.hip is not None  # ROCm: host functions through the HIP runtime, no doorbell (shared.kernels.host_doorbell is NVIDIA-only)
EXACT_PAIRS = "exact_pairs" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # the CPU's pairs with the GPU's arithmetic, read in their slots (ExpertFormat.exact_pairs), until proven
COUNT_ON_GPU = "gpu_counts" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # doorbell-free passes count their routing on the device (else not at all)


def _side_stream(device):
    """The stream of the GPU expert branch of queue_forward, one per device."""
    if device not in _side_streams:
        _side_streams[device] = torch.cuda.Stream(device)
    return _side_streams[device]


def cpu_threads(format=None):
    """The workers of a CPU expert job: MMGP_CPU_EXPERT_THREADS, else 8 at most, which a format may change for the jobs of its decoding passes (ExpertFormat.cpu_threads); prompt
    passes keep the default (twice the workers read prompts of 37 / 86 tokens 20-25 % slower)."""
    if "MMGP_CPU_EXPERT_THREADS" in os.environ:
        return int(os.environ["MMGP_CPU_EXPERT_THREADS"])
    threads = min(8, torch.get_num_threads())
    return threads if format is None else format.cpu_threads(threads)


_host_launch = None
_dll_directory_handles = {}


def _hip_runtime():
    """The HIP runtime PyTorch for ROCm ships in torch/lib (amdhip64_<major>.dll on Windows, libamdhip64.so.<major> on Linux), or for TheRock's ROCm wheels in the
    _rocm_sdk_core package beside torch (_rocm_sdk_core/bin/amdhip64_<major>.dll on Windows), else the system's."""
    if os.name == "nt":
        torch_dir = os.path.dirname(torch.__file__)
        site_dir = os.path.dirname(torch_dir)
        patterns = [os.path.join(torch_dir, "lib", "amdhip64*.dll"), os.path.join(site_dir, "_rocm_sdk_core", "bin", "amdhip64*.dll"), os.path.join(site_dir, "rocm_sdk_core", "bin", "amdhip64*.dll")]
        found = sorted(path for pattern in patterns for path in glob.glob(pattern))
        if found:
            folder = os.path.dirname(found[0])
            try:
                if hasattr(os, "add_dll_directory") and folder not in _dll_directory_handles:
                    _dll_directory_handles[folder] = os.add_dll_directory(folder)
            except OSError:
                pass
            return found[0]
        return "amdhip64.dll"
    found = sorted(glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so*")))
    return found[0] if found else "libamdhip64.so"


def launch_host_job(function, job, stream):
    """Queue function(&job) on a CUDA stream (captured as a host node inside a graph capture): it runs when the work queued before it is
    done, and the work queued after it waits for it. The job (a ctypes structure) must stay alive while it may run or be replayed.
    cuLaunchHostFunc(CUstream, CUhostFn, void *), on ROCm hipLaunchHostFunc(hipStream_t, hipHostFn_t, void *): the same contract."""
    global _host_launch
    if _host_launch is None:
        if HIP:
            _host_launch = ctypes.CDLL(_hip_runtime()).hipLaunchHostFunc
        else:
            _host_launch = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1").cuLaunchHostFunc
        _host_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        _host_launch.restype = ctypes.c_int
    status = _host_launch(stream.cuda_stream, function, ctypes.addressof(job))
    if status:
        raise RuntimeError(f"{'hipLaunchHostFunc' if HIP else 'cuLaunchHostFunc'} failed ({status})")


class ExpertFormat:
    """Storage and kernels of routed expert banks in one checkpoint format. Quantization handlers supply formats through their
    EXPERT_FORMATS (mmgp.quant_router.expert_formats()); a bank takes the format of the checkpoint tensors it loads. Every tensor
    holds one entry per expert along its first dimension. bank.rotation is the ConvRot group of the activations (0: none), bank.gated
    whether the input projection holds gate then up rows (SwiGLU) or up rows only (squared ReLU), bank.blocks the scale blocks of the
    input and output projections, bank.caps the soft caps of the gate and up projections ("swiglu_softcap") or None."""
    name = ""
    reports_usage = False  # its CPU job counts the pairs routed to each expert, in bank.usage (whatever computes them): the placement then adapts to the routing

    def tensors(self, experts, hidden, intermediate, gated=True, blocks=None):
        """Checkpoint name -> (shape, dtype) of a bank's tensors, in the order of the rows of the GPU pointer table. blocks: the scale
        blocks of the two projections (None: the format's default). Return None for an unsupported layout."""
        raise NotImplementedError

    def matches(self, tensors):
        """Whether a bank's checkpoint tensors (name -> tensor, the names of tensors()) are stored in this format."""
        raise NotImplementedError

    def blocks(self, hidden, intermediate, tensors):
        """The scale blocks (input projection, output projection) of a bank's loaded tensors (name -> tensor)."""
        raise NotImplementedError

    def cpu_job(self, bank, payload, resident, out, tokens, topk, threads, share=None, share_rows=0):
        """(job, host function address) of a CPU computation from the addresses of a pinned routing payload (bank.pack()), of resident
        flags (or 0) and of a pinned float32 [tokens, hidden] result (zeros when every pair is computed elsewhere). The job is a ctypes
        structure passed by address; a nonzero status field reports a failure. share: a structure of cpu_share(), for a doorbell job only,
        with share_rows, the address of mapped RAM where the job writes the experts the GPU computes once it has answered (the count, then
        int64 (expert, its tensors' addresses) each)."""
        raise NotImplementedError

    def cpu_share(self, fields):
        """The structure through which its CPU jobs read experts in locked RAM and give the GPU a share of those missing VRAM (fields: see
        Residency._init_share), None when its kernels or the driver have none."""
        return None

    def share_ring(self, slot_bytes, slots, device):
        """The VRAM slots the share's experts are copied into, and what asks the copy engine for them: an object with handle (for cpu_share()), base (the
        device address of the first slot), remote (copies of shared sections), forget(section), stats() and close()."""
        raise NotImplementedError

    def share_sections(self):
        """Whether the experts' copies in locked RAM must be shared memory sections (the share's copies asked of another process)."""
        return False

    def cpu_forward(self, bank, x, ids, probabilities, resident, out, tokens, topk, threads):
        """The same computation from the addresses of float32 activations and probabilities and int32 ids: returns the number of pairs
        computed (out is left unwritten when there are none)."""
        raise NotImplementedError

    def gpu_forward(self, bank, x, ids, probabilities, pointers, out=None, mid=None):
        """float32 [tokens, hidden] sum of the selected experts having GPU copies (pointers: int64 [experts, tensors] table of their
        addresses, zero rows contributing nothing); out and the float32 [tokens * topk, intermediate] scratch mid may be preallocated."""
        raise NotImplementedError

    def doorbell(self, device):
        """(shared.kernels.host_doorbell, address of a job function returning whether it wrote a result) when its CPU job can run beside the GPU's work on device, asked for by a kernel; None: a host function in
        the stream, which the GPU waits for."""
        return None

    pair_column = 0  # exact_pairs(): the column of the GPU pointer table whose zero address marks an expert the CPU computes

    def exact_pairs(self, bank, device):
        """Whether a doorbell job of bank can return, for the pairs whose expert has no GPU copy, their weighted output rows computed with the GPU kernels' own
        arithmetic (cpu_job(exact=True): a float32 [tokens * topk, hidden] result), which gpu_stage() reads in each pair's slot of its token's sum: a token's result
        is then the one of a pass with every expert in VRAM, bit for bit, wherever its experts are computed."""
        return False

    def gpu_stage(self, bank, stage, x, ids, probabilities, pointers, out, mid, pairs=None):
        """exact_pairs() formats: gpu_forward by stages, 1 the launch that fills mid, 2 the launch that writes out; pairs (stage 2): the CPU's rows of the pairs
        without a GPU copy."""
        raise NotImplementedError

    def exact_doorbell(self, device):
        """exact_pairs() formats whose exact jobs (cpu_job(exact=True)) are not run by doorbell()'s job function: (shared.kernels.host_doorbell, the address of
        theirs). None: doorbell()'s."""
        return None

    def count_pairs(self, ids, counts):
        """Graph-safe: counts[expert] += the (token, slot) pairs of ids (int32 [tokens, topk], -1: none) routed to it, on the device (int32 counts at a fixed address, which graphs
        read in place as the pointer table). Formats whose kernels cannot do it leave the counts unchanged."""

    def fused_pass(self, bank, device, tokens, topk):
        """Whether gpu_forward takes, for a pass of tokens rows of bank with every expert in VRAM, counts= (int32 [experts]: the pairs of the routing, counted by its
        kernels as count_pairs does) and fused= (work of the caller that its kernels do themselves, an object of the format: see its gpu_forward)."""
        return False

    def gpu_pass_supported(self, device):
        """Whether gpu_pass() runs on this device."""
        return False

    def pass_shares(self):
        """Whether a short pass may leave some of its experts to the CPU kernels, whose activations are not those of the GPU's."""
        return False

    def cpu_threads(self, threads):
        """The workers of the CPU jobs of its decoding passes, from MMGP's default count."""
        return threads

    def gpu_pass(self, bank, x, host_ids, probabilities, order, zero=False):
        """A pass of many tokens run by parts, the kernels reading each expert once for all its rows: an object with run(pointers, start, stop) computing the experts [start, stop) of order (an int array, every routed expert
        once) and finish() returning the float32 [tokens, hidden] sum, once all of them have run. host_ids: the routing on the CPU."""
        raise NotImplementedError

    def dequantize(self, bank, tensors):
        """float32 input projection (gate and up [2 * intermediate, hidden], or up [intermediate, hidden]) and down [hidden,
        intermediate] weights of one expert (name -> tensor), as applied to unrotated activations."""
        raise NotImplementedError

    def dequantize_experts(self, bank, pointers, experts):
        """For the passes of banks with dense_pass: BF16 gate and up [n, hidden, intermediate] and down [n, intermediate, hidden] weights
        of the experts (int64 [n] on the device) whose tensors' addresses the pointer table gives, as applied to unrotated activations."""
        raise NotImplementedError


def _formats():
    from . import quant_router
    return quant_router.expert_formats()


class _DoorbellJob:
    """A job of queue_forward asked for by a GPU kernel: its payload and result in one block of mapped RAM (host and CUDA views), at fixed addresses for graph replays. Not a shared.* object: its CUDA views are no state of
    the model. share: the GPU's share of its experts out of VRAM (Residency._init_share): its table in VRAM and the rows the job writes for it in mapped RAM, or None."""
    SHARE_ROWS = 64
    ROW_WORDS = 5  # an expert, the addresses of its tensors, and with an early share the address of its copy's done word
    ERRORS = 1 + ROW_WORDS * SHARE_ROWS  # the word of the rows region counting the rows the GPU left out (read_rows)
    DONE = ERRORS + 1  # the word the GPU sets once it has computed an early share: the job sizes the next one (experts_gguf.inc MOE_SHARE_DONE)

    def __init__(self, bank, tokens, topk, count, kernels, function, device):
        from . import mapped
        offset = -(-count * 4 // 64) * 64
        exact = bool(getattr(bank, "exact_pairs", False))  # the result holds a row per pair (ExpertFormat.exact_pairs)
        rows_offset = offset + -(-tokens * (topk if exact else 1) * bank.hidden * 4 // 64) * 64
        self.kernels = kernels
        self.host, view = mapped.empty(rows_offset + 8 * (self.DONE + 1), device, "experts")
        self.payload, self.result = view[:count * 4].view(torch.int32), view[offset:rows_offset].view(torch.float32)
        rows = self.host[rows_offset:].view(torch.int64)
        rows.zero_()
        rows[0] = -1  # an early share: no rows published yet
        self.share = None if bank.cpu_share is None else (bank.gpu_share, view[rows_offset:].view(torch.int64), bank.share_early)
        self.job, _ = bank.format.cpu_job(bank, self.host.data_ptr(), bank.resident_flags.data_ptr(), self.host.data_ptr() + offset, tokens, topk, cpu_threads(bank.format), bank.cpu_share,
                                          self.host.data_ptr() + rows_offset if bank.cpu_share is not None else 0, **({"exact": True} if exact else {}))
        self.ticket = kernels.register(device, function, None, self.job)

    def close(self):
        self.kernels.release(self.ticket)
        pinned.retire((self.host, self.payload, self.result))  # unlocked at the next quiet point


def _locked(numel, dtype):
    """numel elements of locked RAM of their own (mmgp.pinned: exact size, counted as "experts"), kept while a view lives."""
    tensor = pinned.empty(numel * dtype.itemsize, "experts")
    if tensor is None:
        raise RuntimeError(f"Locked RAM refused for {numel * dtype.itemsize} bytes of expert staging")
    return tensor.view(dtype)


class _HostStaging:
    """Pinned buffers shared by the banks of the process, which run one after the other: the routing payload comes back in one
    blocking copy, the CPU result goes up from pinned memory. `uploaded` orders the next write of the result buffer after its
    transfer."""
    inputs = outputs = uploaded = None

    @classmethod
    def buffer(cls, name, numel, dtype):
        current = getattr(cls, name)
        if current is None or current.numel() < numel:
            pinned.retire(current)  # an earlier transfer may still read the outgrown buffer: unlocked at the next quiet point
            current = _locked(max(numel, 2 * (0 if current is None else current.numel())), dtype)
            setattr(cls, name, current)
        return current

    @classmethod
    def release(cls):
        if cls.uploaded is not None:
            cls.uploaded.synchronize()
        pinned.retire(cls.inputs)
        pinned.retire(cls.outputs)
        cls.inputs = cls.outputs = cls.uploaded = None


_share_thread = None


def _share_pool():
    global _share_thread
    if _share_thread is None:
        _share_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mmgp_expert_share")
    return _share_thread


ACTIVATIONS = ("swiglu", "relu2", "swiglu_softcap", "swiglu7")
TRITON_PAIRS = 64  # eager calls of more (token, slot) pairs compute their resident experts with the PyTorch path
STREAMED_GROUP_BYTES = 512 << 20  # experts without a GPU copy uploaded together for a pass of many rows
RESIDENT_LAUNCH = 128  # experts of a pass of many rows computed together: their scratch stays in the GPU's L2 (5-10% at 8K tokens on a 5090)


class RoutedExperts(ExpertBank):
    """Routed experts: SwiGLU (activation "swiglu", input projection = gate and up rows), SwiGLU with soft caps ("swiglu_softcap":
    softcap(gate, caps[0]) * sigmoid(gate) * softcap(up, caps[1]), softcap(v, c) = c * tanh(v / c)), clamped SwiGLU ("swiglu7", GPT-OSS:
    gate clamped at 7, up at +-7, gate * sigmoid(1.702 gate) * (up + 1)) or squared ReLU without a gate ("relu2").
    Pageable CPU storage in their checkpoint format, plus optional GPU copies. The format is that of the loaded checkpoint tensors (its
    scale blocks read from their shapes), or the registered format named at construction (the bank's tensors are then allocated on
    device, with the given scale blocks or the format's default)."""
    tail_rank = 0  # above 0, in a decoding pass: an expert out of VRAM that no token routes above this rank is left out (formats that support it): faster, less precise
    TAIL_WINDOW = 16  # the most rows of a pass it concerns: prompts are read whole
    native_prefill_rows = None  # set by a model whose checkpoint quantizes the activations of its NVFP4 / MXFP8 experts: prompt passes beyond this many rows on LightX2V's block-scaled kernels (shared.kernels.expert_rows_native)
    def __init__(self, num_experts, hidden, intermediate, *, activation="swiglu", caps=None, format=None, blocks=None, device="cpu", use_triton=False):
        super().__init__(num_experts, ())
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported expert activation {activation}")
        if (activation == "swiglu_softcap") != (caps is not None):
            raise ValueError("caps=(gate cap, up cap) goes with the swiglu_softcap activation")
        self.hidden, self.intermediate, self.activation, self.gated = hidden, intermediate, activation, activation != "relu2"
        self.caps = None if caps is None else (float(caps[0]), float(caps[1]))
        self.use_triton = use_triton
        self.exact_pairs = None  # whether its doorbell jobs return rows per pair (ExpertFormat.exact_pairs), known at the first one
        self.format, self.rotation, self.blocks = None, 0, None
        # Eager CUDA calls of at least this many (token, slot) pairs (prompt processing) run every selected expert on the GPU, copied
        # over the bus when it has no GPU copy (_streamed_forward); None keeps them on the CPU kernels. Set by the model.
        self.streamed_pairs = None
        # Set by the model: those passes run on BF16 weights its format dequantizes (format.dequantize_experts) through the fused kernels of shared.kernels.expert_dense_triton,
        # each expert's weights read once per tile of rows instead of once per pair: passes of tens of thousands of rows per expert (a diffusion transformer's MoE layers),
        # and formats without kernels of their own for the activation.
        self.dense_pass = False
        self._pointer_table = None
        self._pointer_version = -1
        self._jobs = {}  # tokens -> (host job, host function, pinned payload, pinned result) of queue_forward, at fixed addresses for graph replays
        self._doorbell_jobs = {}  # tokens -> _DoorbellJob
        self.cpu_share = self.gpu_share = None  # the GPU's share of the experts out of VRAM, for the doorbell jobs (Residency._init_share): the format's structure, its table in VRAM
        self.share_early = False  # the share's copies land without the jobs' thread: the GPU waits for them beside the CPU's part
        if format is not None:
            format = next(candidate for candidate in _formats() if candidate.name == format)
            self._set_format(format, device, blocks)

    def _set_format(self, format, device, blocks):
        declared = format.tensors(self.num_experts, self.hidden, self.intermediate, self.gated, blocks)
        if declared is None:
            raise ValueError(f"{format.name} does not support {self.activation} experts")
        for name in self.expert_tensor_names:
            del self._buffers[name]
        for name, (shape, dtype) in declared.items():
            self.register_buffer(name, torch.empty(shape, dtype=dtype, device=device))
        self.expert_tensor_names, self.format = tuple(declared), format
        self.reports_usage = format.reports_usage
        self.blocks = tuple(blocks) if blocks is not None else format.blocks(self.hidden, self.intermediate, {name: getattr(self, name) for name in declared})  # given blocks: those of the checkpoint tensors

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if (group := state_dict.pop(prefix + "convrot_group_size", None)) is not None:
            self.rotation = int(group.item())
        for format in _formats():
            names = format.tensors(self.num_experts, self.hidden, self.intermediate, self.gated)
            if names is not None and all(prefix + name in state_dict for name in names) and format.matches({name: state_dict[prefix + name] for name in names}):
                blocks = format.blocks(self.hidden, self.intermediate, {name: state_dict[prefix + name] for name in names})
                if format is not self.format or blocks != self.blocks:
                    self._set_format(format, "meta", blocks)
                break
        else:
            raise RuntimeError(f"No registered expert format stores the tensors of {prefix[:-1]}")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def activate(self, hidden):
        """The activation of the PyTorch path: float32 input projection outputs (gate then up columns when gated)."""
        if not self.gated:
            return F.relu(hidden).square()
        gate, up = hidden.chunk(2, dim=-1)
        if self.activation == "swiglu7":
            gate, up = gate.clamp(max=7.0), up.clamp(min=-7.0, max=7.0)
            return gate * torch.sigmoid(1.702 * gate) * (up + 1)
        if self.caps is None:
            return F.silu(gate) * up
        return torch.tanh(gate / self.caps[0]) * self.caps[0] * torch.sigmoid(gate) * (torch.tanh(up / self.caps[1]) * self.caps[1])

    def release_execution_cache(self):
        self._pointer_table = None
        self._pointer_version = -1
        _HostStaging.release()
        if self._jobs:
            torch.cuda.synchronize()  # a queued host job may still read or write its buffers
            for _, _, payload, result in self._jobs.values():
                pinned.retire(payload)
                pinned.retire(result)
            self._jobs.clear()
        if self._doorbell_jobs:
            torch.cuda.synchronize()
            for job in self._doorbell_jobs.values():
                job.close()
            self._doorbell_jobs.clear()

    def fused_pass(self, device, tokens, topk):
        """Whether queue_forward takes fused= for a pass of tokens rows on device: every expert in VRAM and computed there (nothing asked of the CPU), by kernels of the
        format that take it (ExpertFormat.fused_pass)."""
        return bool(self._resident_pass(device) and self.format.fused_pass(self, device, tokens, topk))

    def _resident_pass(self, device):
        return ((DOORBELL and self.use_triton and self.format.doorbell(device) is not None or HIP and self.use_triton) and self.doorbell_free and self._residency is not None
                and self._residency().complete())

    def queue_forward(self, x, topk_ids, topk_weights, packed=None, meanwhile=None, fused=None):
        """Graph-safe forward on the current CUDA stream, so a captured graph replays the whole call without returning to Python: the CPU computes the selected experts in a job asked for by a kernel (the format's
        doorbell()), or else in a host function queued between the copy of the routing payload to pinned memory and the copy of its result back. With the Triton backend, the experts having GPU copies are computed
        on the GPU instead, beside the CPU job; a placement change releases the graphs that read these copies. Failures are reported by raise_job_errors() once the stream has been synchronized.
        meanwhile: called once the CPU has its request and the GPU its experts, before the wait for the answer: what the caller queues there runs while the CPU works.
        fused: for a pass fused_pass() accepts, what the caller leaves to the format's kernels (see its gpu_forward); x is then given to them as it is and the float32 result
        returned as they leave it."""
        shape = x.shape
        x = x.reshape(-1, self.hidden).contiguous()
        tokens, topk = topk_ids.shape
        doorbell = self.format.doorbell(x.device) if DOORBELL and self.use_triton else None
        if self._resident_pass(x.device):
            # every expert in VRAM (experts.complete_residencies keys the graphs on it): the job would compute nothing and answer without a result
            output = torch.empty(tokens, self.hidden, dtype=torch.float32, device=x.device)
            topk_ids = topk_ids.contiguous()
            # the routing the job would have counted, on the device: the placement still follows it (Residency.fold_counts)
            counts = self._residency().counter(self) if self.reports_usage and COUNT_ON_GPU else None
            if fused is not None:
                self.format.gpu_forward(self, x, topk_ids, topk_weights.contiguous(), self._pointers(x.device), out=output, counts=counts, fused=fused)
                if meanwhile is not None:
                    meanwhile()
                return output
            mid = torch.empty(tokens * topk, self.intermediate, dtype=torch.float32, device=x.device)
            self.format.gpu_forward(self, x, topk_ids, topk_weights.contiguous(), self._pointers(x.device), out=output, mid=mid)
            if counts is not None:
                self.format.count_pairs(topk_ids, counts)
            if meanwhile is not None:
                meanwhile()
            return output.to(dtype=x.dtype).reshape(shape)
        if fused is not None:
            raise RuntimeError("queue_forward: fused work asked of a pass that fused_pass() does not accept")
        if doorbell is not None:
            # the CPU works beside the GPU's experts of this layer: asked for first, its result joined after them
            kernels, function = doorbell
            pointers = self._pointers(x.device) if self._resident or self.gpu_branch else None  # before the job: the share comes with the table
            if self.exact_pairs is None:
                self.exact_pairs = EXACT_PAIRS and self.cpu_share is None and bool(self.format.exact_pairs(self, x.device))
            if self.exact_pairs:
                kernels, function = self.format.exact_doorbell(x.device) or doorbell
            job = self._doorbell_jobs.get(tokens)
            if job is None:
                job = self._doorbell_jobs[tokens] = _DoorbellJob(self, tokens, topk, tokens * (self.hidden + 2 * topk), kernels, function, x.device)
            topk_ids, topk_weights = topk_ids.contiguous(), topk_weights.contiguous()
            if packed is None and kernels.parts_supported(x):
                kernels.ask_parts(x, topk_weights, topk_ids, job.payload, job.ticket)  # as pack() lays them out
            else:
                kernels.ask(self.pack(x, topk_ids, topk_weights) if packed is None else packed, job.payload, job.ticket)
            if self.exact_pairs:
                # the CPU computes its pairs with the GPU's arithmetic and the GPU reads each one in its slot of its token's sum: the result of a pass with every
                # expert in VRAM, whatever the placement. The GPU's gate and up rows run beside the job; its down rows wait for the job's pairs.
                pointers = self._pointers(x.device)
                output = torch.empty(tokens, self.hidden, dtype=torch.float32, device=x.device)
                mid = torch.empty(tokens * topk, self.intermediate, dtype=torch.float32, device=x.device)
                pairs = torch.empty(tokens * topk, self.hidden, dtype=torch.float32, device=x.device)
                self.format.gpu_stage(self, 1, x, topk_ids, topk_weights, pointers, output, mid)
                if meanwhile is not None:
                    meanwhile()
                kernels.wait_pairs(job.ticket, job.result, pairs, topk_ids, pointers, self.format.pair_column)
                self.format.gpu_stage(self, 2, x, topk_ids, topk_weights, pointers, output, mid, pairs)
                return output.to(dtype=x.dtype).reshape(shape)
            if pointers is not None:
                output = torch.empty(tokens, self.hidden, dtype=torch.float32, device=x.device)
                mid = torch.empty(tokens * topk, self.intermediate, dtype=torch.float32, device=x.device)
                if job.share is not None and job.share[2]:
                    # early: one pass over the experts in VRAM and those of the share (copied by a helper process while the CPU computes the others, or read in place), once
                    # they are there: a second pass over a table of the share alone cost about as much as the share saved when the CPU had few misses
                    table, rows, _ = job.share
                    kernels.read_rows(rows, table, True, job.ERRORS, base=pointers)
                    self.format.gpu_forward(self, x, topk_ids, topk_weights, table, out=output, mid=mid)
                    kernels.mark(rows, job.DONE)
                else:
                    self.format.gpu_forward(self, x, topk_ids, topk_weights, pointers, out=output, mid=mid)
            else:
                output = torch.zeros(tokens, self.hidden, dtype=torch.float32, device=x.device)
            if meanwhile is not None:
                meanwhile()
            kernels.wait(job.ticket, job.result, output, True)
            if job.share is not None and not job.share[2]:  # the experts whose copies landed in VRAM while the CPU computed the others: the job wrote their rows before answering
                self._share_forward(job, kernels, x, topk_ids, topk_weights, output, mid)
            return output.to(dtype=x.dtype).reshape(shape)
        if meanwhile is not None:
            meanwhile()
        if packed is None:
            packed = self.pack(x, topk_ids, topk_weights)
        if tokens not in self._jobs:
            payload = _locked(packed.numel(), torch.int32)
            result = _locked(tokens * self.hidden, torch.float32).view(tokens, self.hidden)
            job, function = self.format.cpu_job(self, payload.data_ptr(), self.resident_flags.data_ptr() if self.use_triton else 0, result.data_ptr(), tokens, topk, cpu_threads(self.format))
            self._jobs[tokens] = job, function, payload, result
        job, function, payload, result = self._jobs[tokens]
        stream = torch.cuda.current_stream()
        if gpu := self.use_triton and (bool(self._resident) or self.gpu_branch):
            pointers, side = self._pointers(x.device), _side_stream(x.device)
            topk_ids, topk_weights = topk_ids.contiguous(), topk_weights.contiguous()
            # Allocated on this stream, which joins the branch before anything can reuse them.
            gpu_output = torch.empty(tokens, self.hidden, dtype=torch.float32, device=x.device)
            mid = torch.empty(tokens * topk, self.intermediate, dtype=torch.float32, device=x.device)
            side.wait_stream(stream)
            with torch.cuda.stream(side):
                self.format.gpu_forward(self, x, topk_ids, topk_weights, pointers, out=gpu_output, mid=mid)
        payload.copy_(packed, non_blocking=True)  # read only by the host function queued after it on this stream
        launch_host_job(function, job, stream)
        output = torch.empty(result.shape, dtype=torch.float32, device=x.device).copy_(result, non_blocking=True)
        if gpu:
            stream.wait_stream(side)
            output.add_(gpu_output)
        return output.to(dtype=x.dtype).reshape(shape)

    def _share_forward(self, job, kernels, x, topk_ids, topk_weights, output, mid):
        table, rows, _ = job.share
        kernels.read_rows(rows, table)
        shared = torch.empty(output.shape, dtype=torch.float32, device=x.device)
        self.format.gpu_forward(self, x, topk_ids, topk_weights, table, out=shared, mid=mid)
        output.add_(shared)

    def _swap(self, old, new):
        # the addresses of the GPU copy do not change hands: in place, the graphs read this table
        current = self._pointer_table is not None and self._pointer_version == self.residency_version
        super()._swap(old, new)
        if current:
            self._pointer_table[new] = self._pointer_table[old]
            self._pointer_table[old] = 0
            self._pointer_version = self.residency_version

    def _stream_batches(self, stream, batches, wanted=None, run=None):
        """Batches of the stream waited for and released one after the other, in their order: a lane issues a batch only once the one a ring's length before it is released
        (waiting for all of them first never ends once they outnumber its regions). run(table) reads the wanted experts of each batch holding some."""
        for batch in batches:
            stream.wait(batch)  # also before a release that reads nothing: the region's next transfer must follow this one
            if run is not None and wanted[batch.experts].any():
                run(stream.addresses(self, [batch], wanted))
            stream.release(batch)

    def _ring_forward(self, stream, x, ids, weights):
        """A pass of many rows whose experts out of VRAM arrive through the stream of the model's Residency: the experts having a GPU copy run first, then the others by batches as they land. None if the format's kernels cannot take it."""
        if self.dense_pass and stream.ahead:
            return self._dense_ring_forward(stream, x, ids, weights)
        if self._flags.all() and not self.dense_pass:
            from shared.kernels import expert_rows_native
            if expert_rows_native.eligible(self, x):  # prompt passes on Blackwell's block-scaled tensor cores (the model's banks or opt-in: shared.kernels.expert_rows_native)
                with self.lease():
                    out = expert_rows_native.forward(self.format.kind, x, ids, weights, self._pointers(x.device), self.caps, self.intermediate)
                    self._stream_batches(stream, stream.take(self, np.zeros(self.num_experts, dtype=bool)))  # those planned for this bank (sent ahead): read by nothing now, they still pass through the ring
                if self.reports_usage:
                    # counted without reading anything back (torch.bincount reads the largest id: the host then waits for the GPU at every layer of the pass)
                    flat = ids.reshape(-1).long()
                    self.add_device_usage(torch.zeros(self.num_experts, dtype=torch.int64, device=flat.device).scatter_add_(0, flat, torch.ones_like(flat)))
                return out
        if DEVICE_GROUPS and not self.dense_pass and getattr(self.format, "kind", None) is not None and np.count_nonzero(self._flags == 0) <= NEAR_COMPLETE:
            # the routing stays on the device: the experts with a GPU copy are read in place, the few others stream whole (whatever the routing: no host round trip) and a second launch computes their pairs
            from shared.kernels import prefill_fused_triton
            if self.format.gpu_pass_supported(x.device):  # the grouped kernels of DeviceGroupedPass
                with self.lease():
                    wanted = self._flags == 0
                    # even with none missing: the batches planned for this bank (sent ahead, whole once started) pass through the ring in their order (no routing given: no CPU share)
                    batches = stream.take(self, wanted)
                    covered = np.zeros(self.num_experts, dtype=bool)
                    for batch in batches:
                        covered[batch.experts] = True
                    if not covered[wanted].all():
                        raise RuntimeError(f"The expert stream left out experts {np.flatnonzero(wanted & ~covered).tolist()} of a bank")
                    job = prefill_fused_triton.DeviceGroupedPass(self.format.kind, x, ids, weights, self.intermediate, self.num_experts, self.caps)
                    counts = job.run(prefill_fused_triton.padded_pointers(self._pointers(x.device)))
                    self._stream_batches(stream, batches, wanted, lambda table: job.run(prefill_fused_triton.padded_pointers(table)))  # a run per batch holding missing experts, those only
                    if self.reports_usage:
                        self.add_device_usage(counts)
                    return job.finish()
        host_ids = ids.to("cpu")  # once the router has run: all that follows depends on it
        counts = np.bincount(host_ids.numpy().ravel(), minlength=self.num_experts)
        routed = counts > 0
        with self.lease():
            batches = stream.take(self, routed, counts)  # (a whole locked batch may hold experts out of its routing: run() reads only the rows of the lanes)
            share = None
            if stream.on_cpu is not None and len(stream.on_cpu):
                routed = routed.copy()
                routed[stream.on_cpu] = False
                share = self._share_start(x, ids, weights, stream.on_cpu)
            planned = np.zeros(self.num_experts, dtype=bool)
            for batch in batches:
                planned[batch.experts] = True
            placed = routed & (self._flags != 0) & ~planned
            lanes = [batch.experts[routed[batch.experts]] for batch in batches]
            late = np.nonzero(routed & ~placed & ~planned)[0]  # lost their GPU copy since the plan, under memory pressure
            resident = np.nonzero(placed)[0]
            job = self._pass(x, host_ids, weights, np.concatenate((resident, *lanes, late)), zero=share is not None, ids=ids)
            if self.reports_usage:
                self._usage += counts.astype(np.uint32)
                self._residency().adapt_due = True
            pointers = self._pointers(x.device)
            for start in range(0, len(resident), RESIDENT_LAUNCH):
                job.run(pointers, start, min(start + RESIDENT_LAUNCH, len(resident)))
            start = len(resident)
            table = stream.addresses(self, batches)
            for batch, lane in zip(batches, lanes):
                stream.wait(batch)
                job.run(table, start, start + len(lane))
                stream.release(batch)
                start += len(lane)
            if len(late):
                names = self.expert_tensor_names
                copies = [[getattr(self, name)[expert].to(x.device) for name in names] for expert in late.tolist()]
                table = torch.zeros(self.num_experts, len(names), dtype=torch.int64, device=x.device)
                table[torch.from_numpy(late).to(x.device)] = torch.tensor([[tensor.data_ptr() for tensor in tensors] for tensors in copies], dtype=torch.int64, device=x.device)
                job.run(table, start, start + len(late))
                copies = None
            output = job.finish()
            if share is not None:
                self._share_join(output, *share)
            return output

    def _share_start(self, x, ids, weights, on_cpu):
        """Experts of a short prompt computed on the CPU beside the others on the GPU, on a thread of its own: their rows are read where they are instead of crossing the bus, for the few tokens routed to them."""
        tokens, topk = ids.shape
        packed = self.pack(x, ids, weights)
        host = _HostStaging.buffer("inputs", packed.numel(), torch.int32)
        host[:packed.numel()].copy_(packed)  # blocking: the CPU reads it next
        result = _HostStaging.buffer("outputs", tokens * self.hidden, torch.float32)
        if _HostStaging.uploaded is not None:
            _HostStaging.uploaded.synchronize()
        others = np.ones(self.num_experts, dtype=np.uint8)
        others[on_cpu] = 0
        base = host.data_ptr()

        def run():
            started = time.perf_counter()
            pairs = self.format.cpu_forward(self, base, base + 4 * tokens * (self.hidden + topk), base + 4 * tokens * self.hidden, others.ctypes.data, result.data_ptr(), tokens, topk, cpu_threads())
            if pairs:
                pair_seconds[0] += 0.25 * ((time.perf_counter() - started) / pairs - pair_seconds[0])
            return pairs

        return _share_pool().submit(run), others, result

    def _share_join(self, output, future, others, result):
        if future.result():
            tokens, hidden = output.shape
            output.add_(result[:tokens * hidden].view(tokens, hidden).to(output.device, non_blocking=True))
            _HostStaging.uploaded = _HostStaging.uploaded or torch.cuda.Event()
            _HostStaging.uploaded.record()

    def _streamed_gpu_forward(self, x, ids, weights):
        """Passes of many rows (prompt processing) with GPU kernels that read rows in place: the experts having a GPU copy run first, then the others, uploaded by groups
        for this pass and released. The CPU would compute each row of an expert again; the bus reads it once."""
        device = x.device
        x, ids, weights = x.contiguous(), ids.contiguous(), weights.contiguous()
        residency = None if self._residency is None else self._residency()
        if residency is not None and residency.stream is not None:
            return self._ring_forward(residency.stream, x, ids, weights)
        if torch.cuda.is_current_stream_capturing() and self._flags.all() and not self.dense_pass:
            from shared.kernels import expert_rows_native
            if expert_rows_native.eligible(self, x):  # the kernels the same pass run eagerly takes (_ring_forward): a graph gives its bits; its routing is not counted
                with self.lease():
                    return expert_rows_native.forward(self.format.kind, x, ids, weights, self._pointers(device), self.caps, self.intermediate)
        if torch.cuda.is_current_stream_capturing() and DEVICE_GROUPS and self._flags.all() and getattr(self.format, "kind", None) is not None and self.format.gpu_pass_supported(device):
            # a prompt pass recorded in a graph (every expert in VRAM): the device grouping; its routing is not counted (a replay would count nothing)
            from shared.kernels import prefill_fused_triton
            with self.lease():
                job = prefill_fused_triton.DeviceGroupedPass(self.format.kind, x, ids, weights, self.intermediate, self.num_experts, self.caps)
                job.run(prefill_fused_triton.padded_pointers(self._pointers(device)))
                return job.finish()
        if self.reports_usage:
            self.add_usage(ids)
        if self.dense_pass:
            return self._dense_forward(x, ids, weights)
        out = self.format.gpu_forward(self, x, ids, weights, self._pointers(device))
        with self.lease() as resident:
            missing = [expert for expert in torch.unique(ids).tolist() if expert not in resident]
        names = self.expert_tensor_names
        table = torch.zeros(self.num_experts, len(names), dtype=torch.int64, device=device)
        group = max(1, STREAMED_GROUP_BYTES // self.expert_nbytes)
        for start in range(0, len(missing), group):
            batch = missing[start:start + group]
            sources = [getattr(self, name)[expert] for expert in batch for name in names]
            prefetch_ranges(cold_ranges([(tensor.data_ptr(), tensor.numel() * tensor.element_size()) for tensor in sources]))
            copies = [tensor.to(device) for tensor in sources]
            table.zero_()
            table[torch.tensor(batch, device=device)] = torch.tensor([tensor.data_ptr() for tensor in copies], dtype=torch.int64, device=device).view(len(batch), len(names))
            out = out.add_(self.format.gpu_forward(self, x, ids, weights, table))
            sources = copies = None
        return out

    def _pass(self, x, host_ids, weights, order, zero=False, ids=None):
        """A pass of many rows of the format (format.gpu_pass), or with dense_pass the dense pass of shared.kernels.expert_dense_triton (on the device routing ids)."""
        if self.dense_pass:
            from shared.kernels import expert_dense_triton
            return expert_dense_triton.DequantizedPass(self, x, ids, weights, order)
        return self.format.gpu_pass(self, x, host_ids, weights, order, zero=zero)

    def _dense_ring_forward(self, stream, x, ids, weights):
        """The dense pass of a stream planned ahead (passes of many rows, which route every expert): the experts having a GPU copy, then the
        batches as they land, the routing kept on the device: no host round trip, the GPU never waits for the host between bank calls."""
        with self.lease():
            batches = stream.take(self, np.ones(self.num_experts, dtype=bool))
            planned = np.zeros(self.num_experts, dtype=bool)
            for batch in batches:
                planned[batch.experts] = True
            resident, late = np.nonzero((self._flags != 0) & ~planned)[0], np.nonzero((self._flags == 0) & ~planned)[0]  # late: lost its GPU copy since the plan
            lanes = [batch.experts for batch in batches]
            job = self._pass(x, None, weights, np.concatenate((resident, *lanes, late)), ids=ids)
            pointers = self._pointers(x.device)
            if stream.retain is not None and len(resident) > batch_experts(self):
                # Preserve the reduction boundaries used before the stream retained these batches.
                width = batch_experts(self)
                for first in range(0, len(resident), width):
                    job.run(pointers, first, min(first + width, len(resident)))
            else:
                job.run(pointers, 0, len(resident))
            start = len(resident)
            table = stream.addresses(self, batches)
            for batch, lane in zip(batches, lanes):
                stream.wait(batch)
                job.run(table, start, start + len(lane))
                stream.release(batch)
                start += len(lane)
            if len(late):
                names = self.expert_tensor_names
                copies = [[getattr(self, name)[expert].to(x.device) for name in names] for expert in late.tolist()]
                table = torch.zeros(self.num_experts, len(names), dtype=torch.int64, device=x.device)
                table[torch.from_numpy(late).to(x.device)] = torch.tensor([[tensor.data_ptr() for tensor in tensors] for tensors in copies], dtype=torch.int64, device=x.device)
                job.run(table, start, start + len(late))
                copies = None
            return job.finish()

    def _dense_forward(self, x, ids, weights):
        """The dense pass without a stream: the experts having a GPU copy, then the others, uploaded by groups for this pass and released."""
        device, names = x.device, self.expert_tensor_names
        host_ids = ids.to("cpu")
        flat = host_ids.numpy().ravel()
        routed = np.bincount(flat[flat >= 0], minlength=self.num_experts) > 0
        with self.lease():
            resident, missing = np.nonzero(routed & (self._flags != 0))[0], np.nonzero(routed & (self._flags == 0))[0]
            job = self._pass(x, host_ids, weights, np.concatenate((resident, missing)), ids=ids)
            job.run(self._pointers(device), 0, len(resident))
            group = max(1, STREAMED_GROUP_BYTES // self.expert_nbytes)
            for start in range(0, len(missing), group):
                batch = missing[start:start + group].tolist()
                sources = [getattr(self, name)[expert] for expert in batch for name in names]
                prefetch_ranges(cold_ranges([(tensor.data_ptr(), tensor.numel() * tensor.element_size()) for tensor in sources]))
                copies = [tensor.to(device) for tensor in sources]
                table = torch.zeros(self.num_experts, len(names), dtype=torch.int64, device=device)
                table[torch.tensor(batch, device=device)] = torch.tensor([tensor.data_ptr() for tensor in copies], dtype=torch.int64, device=device).view(len(batch), len(names))
                job.run(table, len(resident) + start, len(resident) + start + len(batch))
                sources = copies = table = None
            return job.finish()

    def _streamed_forward(self, x, ids, weights):
        """Passes of many rows (prompt processing) on CUDA: every selected expert runs on the GPU for all its rows, its resident copy or
        its storage copied over the bus once, decoded to float32 (the PyTorch path's arithmetic) and released after use. The CPU would
        compute each row of an expert again; the bus reads it once."""
        out = torch.zeros(x.shape[0], self.hidden, dtype=torch.float32, device=x.device)
        flat_ids, flat_weights = ids.reshape(-1), weights.reshape(-1).float()
        order = torch.argsort(flat_ids)
        counts = torch.bincount(flat_ids, minlength=self.num_experts).tolist()
        topk = ids.shape[-1]
        with self.lease() as resident:
            start = 0
            for expert, count in enumerate(counts):
                if not count:
                    continue
                pairs = order[start:start + count]
                start += count
                rows = pairs // topk
                tensors = resident.get(expert) or {name: getattr(self, name)[expert].to(x.device) for name in self.expert_tensor_names}
                w13, w2 = self.format.dequantize(self, tensors)
                tensors = None
                hidden = self.activate(F.linear(x[rows].float(), w13))
                out.index_add_(0, rows, F.linear(hidden, w2) * flat_weights[pairs, None])
                hidden = w13 = w2 = None
        return out

    def raise_job_errors(self):
        """After a stream synchronization: raise the failure of a host job queued by queue_forward, if any."""
        for job in self._doorbell_jobs.values():
            if job.job.status:
                status, job.job.status = job.job.status, 0
                raise RuntimeError(f"CPU expert kernel failed ({status})")
        for job, _, _, _ in self._jobs.values():
            if job.status:
                status, job.status = job.status, 0
                raise RuntimeError(f"CPU expert kernel failed ({status})")

    def graph_pointer_tables(self):
        # Warmup prepares these tables. Elastic moves update their contents in place;
        # replacing a placement or releasing its execution state clears its graphs.
        if self.gpu_branch:
            residency = self._residency()
            if residency.table is not None:
                yield residency.table_views[self]
        elif self._pointer_table is not None:
            yield self._pointer_table
        if self.gpu_share is not None:
            yield self.gpu_share

    def _pointers(self, device):
        if self.gpu_branch:
            return self._residency().pointers(self, device)
        if self._pointer_version != self.residency_version or self._pointer_table is None:
            rows = [[resident[name].data_ptr() for name in self.expert_tensor_names] if (resident := self._resident.get(expert)) else [0] * len(self.expert_tensor_names)
                    for expert in range(self.num_experts)]
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("The GPU expert pointer table must be prepared before graph capture")
            with allocator.normal_allocations():  # read by the graphs of the placement, not graph scratch
                self._pointer_table = torch.tensor(rows, dtype=torch.int64, device=device)
            self._pointer_version = self.residency_version
        return self._pointer_table

    @staticmethod
    def pack(x, topk_ids, topk_weights):
        """forward()'s routing payload as one int32 tensor: float32 activations, float32 probabilities, int32 ids. Graph-safe:
        computing it in the graphed stage that routes saves its launches."""
        return torch.cat((x.reshape(-1).float().view(torch.int32), topk_weights.reshape(-1).float().view(torch.int32), topk_ids.reshape(-1).to(torch.int32)))

    @torch.inference_mode()
    def forward(self, x, topk_ids, topk_weights, packed=None):
        shape = x.shape
        x = x.reshape(-1, self.hidden)
        tokens, topk = topk_ids.shape
        cuda = x.device.type == "cuda"
        if cuda and self.streamed_pairs is not None and tokens * topk >= self.streamed_pairs:
            if not self.use_triton and self.reports_usage:
                self.add_usage(topk_ids)
            streamed = self._streamed_gpu_forward if self.use_triton else self._streamed_forward
            return streamed(x, topk_ids, topk_weights).to(dtype=x.dtype).reshape(shape)
        if packed is None:
            packed = self.pack(x, topk_ids, topk_weights)
        if cuda:
            host = _HostStaging.buffer("inputs", packed.numel(), torch.int32)
            host[:packed.numel()].copy_(packed)  # blocking: the CPU reads it next
        else:
            host = packed
        x_offset, ids_offset = tokens * self.hidden, tokens * (self.hidden + topk)
        ids = host[ids_offset:ids_offset + tokens * topk].numpy()
        with self.lease() as resident:
            gpu_output = None
            if resident and self._flags[ids].any():
                if not cuda:
                    raise ValueError("A managed expert bank with GPU residents expects CUDA activations")
                if self.use_triton and tokens * topk <= TRITON_PAIRS:
                    gpu_output = self.format.gpu_forward(self, x.contiguous(), topk_ids.contiguous(), topk_weights.contiguous(), self._pointers(x.device))
                else:
                    # PyTorch path (legacy/cg, and passes of many rows: each expert is decoded once for all its rows, while the Triton
                    # kernels read an expert's weights again for every (token, slot) pair). No dependency on Triton or FlashAttention.
                    gpu_output = torch.zeros_like(x, dtype=torch.float32)
                    cpu_ids = torch.from_numpy(ids).view(tokens, topk)
                    for expert in sorted(set(ids.tolist()).intersection(resident)):
                        rows, slots = torch.where(cpu_ids == expert)
                        rows, slots = rows.to(x.device), slots.to(x.device)
                        w13, w2 = self.format.dequantize(self, resident[expert])
                        output = F.linear(self.activate(F.linear(x[rows].float(), w13)), w2)
                        gpu_output.index_add_(0, rows, output * topk_weights[rows, slots, None].float())
            if cuda:
                result = _HostStaging.buffer("outputs", x_offset, torch.float32)
                if _HostStaging.uploaded is not None:
                    _HostStaging.uploaded.synchronize()
            else:
                result = torch.empty(x_offset, dtype=torch.float32, device="cpu")
            base = host.data_ptr()
            count = self.format.cpu_forward(self, base, base + 4 * ids_offset, base + 4 * x_offset, self.resident_flags.data_ptr(), result.data_ptr(), tokens, topk, cpu_threads())
            if count:
                output = result[:x_offset].view(tokens, self.hidden)
                if cuda:
                    output = torch.empty_like(output, device=x.device).copy_(output, non_blocking=True)
                    _HostStaging.uploaded = _HostStaging.uploaded or torch.cuda.Event()
                    _HostStaging.uploaded.record()
                if gpu_output is not None:
                    output.add_(gpu_output)
            else:
                output = gpu_output if gpu_output is not None else torch.zeros_like(x, dtype=torch.float32)
            return output.to(dtype=x.dtype).reshape(shape)


class SwiGLUExperts(RoutedExperts):
    """Routed SwiGLU experts (RoutedExperts with the "swiglu" activation)."""
    def __init__(self, num_experts, hidden, intermediate, **kwargs):
        super().__init__(num_experts, hidden, intermediate, activation="swiglu", **kwargs)
