# Adapted from nano-vllm (https://github.com/GeeeekExplorer/nano-vllm), Copyright (c) 2025 Xingkai Yu,
# MIT License (see docs/third_party_licenses/MIT.txt). Modified for WanGP.
# Modifications Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import functools
import gc
import importlib.util
import os
import time
import math
import torch

from mmgp import cuda_graphs, transfer
from ..config import Config
from .sequence import Sequence
from ..layers import kv_formats as kvf
from . import chain_verdicts
from .draft_sources import CompactDrafts, ConfidentDrafts, DeviceDrafts, MeasuredDrafts, SuffixDrafter, WindowCosts
from .speculative_sampling import bounded_support, capture_sampling_graph, draft_probabilities
from ..layers.sampler import Sampler, _REPETITION_INCREMENT_LIMIT, apply_min_p_mask_, apply_sparse_repetition_penalty_
from ..utils.context import set_context, get_context, reset_context, use_context

_OUTPUT_STAGE = "output_stage" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # the logits of a window in a graph, until the switches are removed
ROPE_POSITION_MARGIN = 256  # positions beyond the context a pass may reach (drafts, verification windows): the RoPE tables cover them
_DRAFT = "draft" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # the drafter of models with routed experts as MMGP stages (decoding A/B: specs/QWEN38_FLASH_NEXT_STRATA_DRAFT.md)
_SUFFIX = "suffix" in os.environ.get("WGP_FN_ENABLE", "").split(",")  # drafts from repeated text, until proven
_FIRST_ALWAYS = "firstdraft" in os.environ.get("WGP_FN_ENABLE", "").split(",")  # measuring only: the first draft always goes out, another while the one before was sure
_CHAIN = "chain" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # the drafts of a window read from mapped RAM, the switch goes with the others at the end
_DRAFT_COSTS = "draftcost" in os.environ.get("WGP_FN_ENABLE", "").split(",")  # a greedy window's drafts decided by what they bring at the measured costs, until proven
_TRITON = importlib.util.find_spec("triton") is not None  # its kernels (sampling, draft chains, the single decode's context) are optional
_SINGLE_DECODE = "host_py" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # _prepare_single_decode and its kept sampling parameters, proven: the switch goes with the others at the end
# a decoding step of one sequence (its context read from mapped RAM, the pass, the head and the greedy choice) replayed as one MMGP graph while the model is in VRAM: the host launches
# it alone, with no Python between the pass and the head (Qwen4-35B-A3B drafts off: see specs), until proven
_STEP_GRAPH = "step_graph" not in os.environ.get("WGP_FN_DISABLE", "").split(",")
_GPU_CHAIN = "gpu_chain" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # a sampled window's drafts drawn on the GPU in one graph, no host wait per draft: MTP-4 on Deepy's prose 17.1 -> 16.75 ms per pass
_LONG_CHAIN = "long_chain" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # the model's long draft chain while its recent drafts are accepted (Qwen3.8 27B Q4_K_M on Deepy's tool calls: 4.6 -> 5.8 tokens per pass, 12% faster)
# The acceptance from which the drafts beyond the usual chain bring more than they cost: their drafter passes, and from a sixth row a second
# reading of the KV cache by the verification attention (32 query rows per program: 1.2 ms of a pass at 20K tokens, 3.6 ms at 60K on Qwen3.8 27B).
_LONG_CHAIN_RATE = 0.9  # until the passes of both lengths are measured on this machine (_LONG_CHAIN_SAMPLES of each)
_LONG_CHAIN_FADE = 0.8  # what the verifications before one weigh against it: a tool call takes the long chain three windows after the thought before it
_LONG_CHAIN_SAMPLES = 8
_LONG_CHAIN_MARGIN = 1.07  # the long chain has to bring this many times what it costs: the recent rate is that of the first drafts, the later ones hold less often
_LONG_CHAIN_RATES = (0.85, 0.99)  # the rule's bounds; at the upper one the long chain runs on text accepted almost whole


@functools.lru_cache(maxsize=256)
def long_chain_rate(usual: int, long: int, cost_ratio: float, floor: float = 0.0) -> float:
    """The acceptance rate of the recent drafts from which a window of `long` drafts brings more tokens per millisecond than one of `usual` drafts
    when its pass costs cost_ratio times as much, as measured on the machine (GPU, kernels, weights in VRAM or streamed, length of the context):
    at a rate p per draft a chain of n drafts brings (1 - p^(n+1)) / (1 - p) tokens. Qwen3.8 27B Q4_K_M on an RTX 5090 at 20K tokens of
    context: 7 drafts cost 1.3 times 4 drafts, rate 0.9; where they cost 1.4 times, 0.96; from 1.5 times, the upper bound. Where the long pass
    costs as much as its drafts can bring at best ((long + 1) / (usual + 1) times: no rate pays), 1.0: only a request whose every draft was
    accepted so far takes it, which keeps its time measured. floor: the rule's lower bound for this drafter (0: the usual one)."""
    if cost_ratio * (usual + 1) >= long + 1:
        return 1.0
    low, high = _LONG_CHAIN_RATES
    low = floor or low
    need = _LONG_CHAIN_MARGIN * cost_ratio
    gain = lambda rate: (1 - rate ** (long + 1)) / (1 - rate ** (usual + 1))
    if gain(low) >= need:
        return low
    if gain(high) <= need:
        return high
    for _ in range(24):
        middle = (low + high) / 2
        low, high = (middle, high) if gain(middle) < need else (low, middle)
    return high
_GREEDY_TOP_P = 1e-30  # a greedy window on the GPU chain: _select_draw keeps the best token alone (the host chain's ids[0]), drawn whatever the uniform
_DRAFT_PREFETCH = "draft_prefetch" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # the n-gram rows of a window read while its drafts are computed: Deepy's context 141 -> 147 tok/s, a short prompt 168 -> 184 (drive calm); the switch goes with the others at the end



_PROMPT_GRAPH_MIN_SIZE = 0  # (a comparison: the smallest padded size a prompt pass may take, to measure what more padding changes)
_PROMPT_GRAPHS = "prompt_graphs" not in os.environ.get("WGP_LMGP_DISABLE", "").split(",")  # short prompt passes of the models that offer it padded and replayed as MMGP graphs (lm_engine_prompt_graph_rows)

class _DraftStage:
    """A pass of a drafter as an MMGP stage, under the replay() of the graphs it stands for."""
    def __init__(self, model, buffers):
        self.model, self.buffers = model, buffers

    def replay(self):
        buffers = self.buffers
        with cuda_graphs.scope(gated=False):
            cuda_graphs.run(self.model.mtp, buffers["input_ids"], buffers["positions"], buffers["hidden_states"], buffers["outputs"], buffers["logits"], buffers["next_token"], owner=self.model, method="lm_engine_graph_forward")


def _decode_step(model, words, input_ids, positions, slot_mapping, context_lens, overlay_mapping, overlay_base, ring_start, outputs, logits, token, draft_features):
    """A decoding step of one sequence as one MMGP stage of its model (cuda_graphs.run with this function as the method): the values the host wrote to mapped RAM (words) reach the
    buffers the pass reads, then the pass, its logits into their buffer and the likeliest token into a word of mapped RAM, which the host reads once the step has run."""
    from ..layers.decode_context import load_decode_context
    load_decode_context(words, input_ids, positions, slot_mapping, context_lens, overlay_mapping, overlay_base, ring_start)
    model.lm_engine_graph_forward(input_ids, positions, outputs, draft_features)
    logits.copy_(model.compute_logits(outputs))
    token.copy_(logits.argmax(dim=-1))


def _verify_step(model, words, drafts, input_ids, positions, slot_mapping, cu_seqlens_k, overlay_mapping, overlay_base, ring_start, outputs, logits, draft_features):
    """A verification window of one sequence as one MMGP stage of its model: its context read from mapped RAM (load_verify_context), the pass, and the logits of its rows
    (the model's output stage) into their buffer."""
    from ..layers.decode_context import load_verify_context
    load_verify_context(words, drafts, input_ids, positions, slot_mapping, cu_seqlens_k, overlay_mapping, overlay_base, ring_start)
    model.lm_engine_graph_forward(input_ids, positions, outputs, draft_features)
    logits.copy_(model.output(outputs))


def _advance_step(mtp, ids, start, arange, hidden_source, cache_length, input_ids, positions, hidden_states, outputs, logits, next_token, kept_logits, kept_hidden, kept_next):
    """The drafter's pass over the tokens a window emitted, as one MMGP stage of the drafter: the tokens (ids, a view of mapped RAM), their positions (start + arange) and
    the drafter cache's length (cache_length, mapped RAM) written in the graph, the target's states of those rows copied from the window's outputs, and the state the
    next drafts start from written to kept buffers (no copies after the pass)."""
    input_ids.copy_(ids)
    torch.add(arange, start, out=positions)
    hidden_states.copy_(hidden_source)
    mtp._cache.cache_seqlens.copy_(cache_length)
    mtp.lm_engine_graph_forward(input_ids, positions, hidden_states, outputs, logits, next_token)
    kept_logits.copy_(logits[0, -1])
    kept_hidden.copy_(outputs[:, -1:])
    kept_next.copy_(next_token)


def _state_tensors(value, depth=0):
    """The plain tensors held by a module attribute: a cache or state buffer, in containers or in WanGP's own state objects (a speculative
    replay, a static cache); weights (parameters, quantized subclasses), modules and foreign objects (configs) are not state."""
    if type(value) is torch.Tensor:
        return [value]
    if depth > 2:
        return []
    if isinstance(value, (list, tuple)):
        items = value
    elif isinstance(value, dict):
        items = value.values()
    elif type(value).__module__.startswith("shared.") and hasattr(value, "__dict__") and not isinstance(value, torch.nn.Module):
        items = vars(value).values()
    else:
        return []
    return [tensor for item in items for tensor in _state_tensors(item, depth + 1)]


def _kv_page_tensors(runner) -> list[tuple[str, torch.Tensor, int]]:
    """(attribute name, tensor, page axis) of the runner's paged cache tensors."""
    layout = getattr(runner, "kv_layout", None)
    if layout is not None and layout.mixed and getattr(runner, "kv_views", None) is not None:
        tensors = [("kv_cache", runner.kv_views[0], 1), ("kv_cache", runner.kv_views[1], 1), ("kv_cache_scales", runner.kv_cache_scales, 2)]
        if getattr(runner, "kv_cache_mins", None) is not None:
            tensors.append(("kv_cache_mins", runner.kv_cache_mins, 2))
        if getattr(runner, "kv_index_pool", None) is not None:
            tensors.append(("kv_index_pool", runner.kv_index_pool, 1))
        return tensors
    tensors = [("kv_cache", runner.kv_cache, 2)]
    if runner.config.kv_cache_int8:
        tensors.append(("kv_cache_scales", runner.kv_cache_scales, 2))
    if getattr(runner, "kv_index_pool", None) is not None:
        tensors.append(("kv_index_pool", runner.kv_index_pool, 1))
    return tensors


_OUTSIDE_SPANS = (False, False, False)  # (code fence, inline backticks, double quotes)


def _advance_spans(span: tuple[bool, bool, bool], text: str) -> tuple[bool, bool, bool]:
    """The span state after a token's text: ``` toggles a code fence, a single backtick inline code, a double quote a quoted string (outside
    code); a newline closes inline code and quotes, which never span lines."""
    fence, inline, quote = span
    index = 0
    while index < len(text):
        character = text[index]
        if character == "`":
            run = len(text) - index - len(text[index:].lstrip("`"))
            if run >= 3:
                fence, inline = not fence, False
            elif not fence and run % 2:
                inline = not inline
            index += run
            continue
        if character == '"' and not fence and not inline:
            quote = not quote
        elif character == "\n":
            inline = quote = False
        index += 1
    return fence, inline, quote


_HELD_STATE = ("kv_cache", "kv_cache_scales", "kv_cache_mins", "kv_overlay", "kv_overlay_scales", "kv_index_pool")  # the runtime buffers suspend_runtime gives back


def _held_zeros(shape, dtype, device):
    """A runtime buffer of zeros on an MMGP held buffer, whose VRAM suspend_runtime gives back with its addresses kept (a plain tensor without
    the VMM allocator)."""
    from mmgp import allocator
    nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    with torch.inference_mode(False):  # also written outside inference mode (an assistant's runner thread)
        buffer = allocator.held_empty(nbytes, device) if nbytes and torch.device(device).type == "cuda" else None
    if buffer is None:
        return torch.zeros(shape, device=device, dtype=dtype)
    return buffer.view(dtype).view(shape).zero_()


class ModelRunner:

    _MAX_SPECULATIVE_DRAFT_TOKENS = 8
    mmgp = False  # set from the model in __init__: MMGP manages the weights (dynamic preload, streamed blocks), with or without its graphs
    mmgp_graphs = False  # set from the model in __init__ (MMGP owns the weights and the target model's decoding graphs)

    def __init__(self, config: Config, model_object=None, graph_pool_handle=None):
        # Enable capturing scalar outputs to avoid graph breaks from Tensor.item() calls
        torch._dynamo.config.capture_scalar_outputs = True
        
        self.config = config
        hf_config = config.hf_config
        self.use_triton_sampling = _TRITON and not bool(getattr(hf_config, "_prompt_enhancer_safe_legacy", False))
        self.block_size = config.kvcache_block_size
        self.kv_layout = kvf.layout_of(config)  # None: BF16 cache; otherwise the body formats and exact overlays
        if self.kv_layout is not None and getattr(model_object, "_lm_engine_ring_rows", False):
            self.kv_layout = self.kv_layout.with_row_rings()  # its attention starts each row's exact range at the row's own position: twice the ring's slots
        self.enforce_eager = config.enforce_eager
        self.world_size, self.rank = 1, 0  # one process on one GPU
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        default_dtype = torch.get_default_dtype()
        # Use dtype instead of deprecated torch_dtype
        config_dtype = getattr(hf_config, 'dtype', getattr(hf_config, 'torch_dtype', None))

        # Validate and convert config_dtype to a valid torch floating-point dtype
        # Default to bfloat16 for CUDA (required for Flash Attention 2)
        if config_dtype is None:
            config_dtype = torch.bfloat16
        elif isinstance(config_dtype, str):
            # Convert string dtype to torch dtype
            dtype_map = {
                'float32': torch.float32,
                'float16': torch.float16,
                'bfloat16': torch.bfloat16,
                'float64': torch.float64,
                'torch.float32': torch.float32,
                'torch.float16': torch.float16,
                'torch.bfloat16': torch.bfloat16,
                'torch.float64': torch.float64,
            }
            config_dtype = dtype_map.get(config_dtype.lower(), torch.bfloat16)
        elif not isinstance(config_dtype, torch.dtype) or not config_dtype.is_floating_point:
            # If not a valid floating-point torch dtype, default to bfloat16
            config_dtype = torch.bfloat16

        self.dtype = config_dtype  # Save for later use
        self._runtime_ready = False
        self._runtime_initializing = False
        self._suspended = False  # suspend_runtime: its held buffers and graph pools gave their VRAM back, resumed by ensure_runtime_ready
        self.rebuilt = 0  # executables of its graphs made again from their templates (mmgp.cuda_graphs.Graph)
        self._state_pool = None  # the pool of the models' sequence state (recurrent states, drafter cache), suspended with its contents in RAM
        self._saved_state = []  # while suspended: (storage on the GPU, its contents in RAM)
        self._saved_graph_pools = []  # while suspended: the graph pools cuda_graphs.suspend_graph_pools suspended, with their contents
        self._graph_cache = {}
        self._graph_cache_order = []
        self._logits_bias_cache = {}
        self._repetition_token_cache = {}
        self._speculative_sampling_graphs = {}
        self._sampling_graph_pool = None
        self._sampling_generator = None
        self._runtime_signature = None
        self._model_storage_signature = None
        self._graph_pool_seed = graph_pool_handle
        self._guard_counts = {}
        self._guard_seen_details = set()
        self._speculative_drafts = {}
        self._draft_chain = None
        self._speculative_pending = {}
        self._speculative_commit_destinations = []
        self._speculative_commit_sources = {}
        self._speculative_replay_modules = []
        self._speculative_fold = False
        self.speculative_commit_graphs = {}
        self._mtp_sample_params = None
        self._mtp_profile_enabled = False
        self._mtp_profile_epoch = 0
        self._mtp_profile_passes = 0
        self._mtp_profile_event_sets = None
        self._mtp_profile_pending = []
        self._mtp_profile_samples = []
        torch.set_default_dtype(config_dtype)
        if model_object is None:
            raise RuntimeError(
                "The LM engine requires a preloaded MMGP model object. "
                "Pass model_object=... when creating LLM."
            )
        self.model = model_object
        # MMGP owns the weights (dynamic preload, streamed blocks): the target model's decoding graphs are MMGP graph stages, the engine's
        # own graphs read only the base block (always in VRAM while the model is loaded) or the engine state.
        self.mmgp_graphs = bool(getattr(model_object, "_lm_engine_mmgp_graphs", False))
        self.mmgp = self.mmgp_graphs or bool(getattr(model_object, "_lm_engine_mmgp", False))
        if self.mmgp_graphs:  # only MMGP moves its weights: the weights key of a whole-model graph is checked in constant time
            model_object._mm_graph_placement_key = True
            # its decoding graphs (the decode step, a verify step per window of drafts, the prompt sizes, the drafter's) are one setting: kept
            # together while the model is suspended between turns (otherwise only the windows of the last turns stay and the others are
            # captured again at their next use), up to 32 of them
            model_object._mm_graph_keys = 32
            for module in (model_object, getattr(model_object, "mtp", None)):
                if isinstance(module, torch.nn.Module):
                    module._mm_graph_pass = "decoding"
        self._max_speculative_draft_tokens = min(self._MAX_SPECULATIVE_DRAFT_TOKENS, max(1, int(getattr(self.model, "_prompt_enhancer_speculative_tokens", 2)), self._long_chain_tokens()))
        self._wide_rows = tuple(getattr(self.model, "lm_engine_wide_rows", ()))  # the rows of the copy windows past the drafter's the model offers (draft_sources.WIDE_ROWS), ascending
        self.speculative_stats = self._new_speculative_stats()
        self._window_counts = [0, 0, 0]  # since the last report (suspend_runtime): decoding passes, those that verified drafts, tokens they gave
        self.sampler = Sampler()
        
        # Pre-allocate buffers for sampling (optimization: avoid repeated tensor creation)
        # Must be called before model execution paths that use these buffers.
        self._allocate_sample_buffers()
        
        torch.set_default_device(None if tuple(map(int, torch.__version__.split("+", 1)[0].split(".")[:2])) >= (2, 8) else "cpu")
        torch.set_default_dtype(default_dtype)


    def ensure_runtime_ready(self):
        if self._suspended:
            self._resume_runtime()
        if self.mmgp_graphs:
            from mmgp import runtime
            runtime.ensure_loaded(self.model)  # the base block's addresses are those the engine's graphs capture
        elif not self.enforce_eager:
            from mmgp import runtime
            if runtime.requires_layer_offload(self.model):
                self.enforce_eager = True
                self._note_guard("layer_offload", "Whole-model CUDA graphs disabled while MMGP can move layers; decoder kernels are unchanged")
        if self._runtime_ready:
            # In eager mode MMGP may move parameter storage between CPU/GPU after prefill.
            # That changes data_ptr() without invalidating the live KV cache or sequence state.
            # Resetting here drops the prompt context and makes legacy decode drift off-topic.
            if self.enforce_eager:
                return
            current_sig = self._get_graph_capture_signature()
            if current_sig == self._runtime_signature:
                return
            self._note_guard("runtime_reprepare_signature_change")
            self.reset_runtime_state()
        if self.model is None:
            raise RuntimeError("LLM model object is not available.")
        self._tie_word_embeddings_if_needed()
        self._runtime_initializing = True
        try:
            self.allocate_kv_cache()
            from mmgp import allocator
            if self._state_pool is None and allocator.active == "vmm":
                self._state_pool = torch.cuda.graph_pool_handle()
            with allocator.pool_allocations(self._state_pool):  # suspend_runtime gives this state's VRAM back, its contents saved
                self._prepare_model_sequence_state()
            if not self.enforce_eager:
                self.capture_cudagraph()
            self._register_graph_state()
            self._runtime_signature = self._get_graph_capture_signature()
            self._runtime_ready = True
        except BaseException:
            self.reset_runtime_state()
            raise
        finally:
            self._runtime_initializing = False

    def _held_state(self):
        return [tensor for tensor in (getattr(self, name, None) for name in _HELD_STATE) if tensor is not None]

    def suspend_runtime(self):
        """The runtime stays prepared and gives its VRAM back, its addresses kept, so that its graphs replay once it resumes
        (ensure_runtime_ready) instead of being captured again: its KV cache (held buffers, contents lost: the sequences go), the models'
        sequence state (its pool, contents copied to RAM and back) and the pools of its own graphs (cuda_graphs.suspend_graph_pools: the
        contents of their live allocations, such as the state the MTP drafter keeps between replays, copied to RAM and back). Without the MMGP
        VRAM allocator, it is reset."""
        if not self._runtime_ready or self._suspended:
            return
        from mmgp import allocator
        held = self._held_state()
        if allocator.active != "vmm" or not all(allocator.held_mapped(tensor) for tensor in held):
            self.reset_runtime_state()
            return
        torch.cuda.synchronize()
        for tensor in held:
            allocator.suspend_held(tensor)
        if self._state_pool is not None:
            self._saved_state = allocator.save_pool(self._state_pool)
            if not allocator.suspend_pool(self._state_pool):  # it keeps its VRAM, and its contents
                self._saved_state = []
        self._saved_graph_pools = cuda_graphs.suspend_graph_pools(self)
        self._suspended = True
        cuda_graphs.owners_changed()  # its graphs idle: their executables give their VRAM to the next graphs made
        self._report(f"suspended: its graphs kept ({self.rebuilt} rebuilt from their templates since it resumed), its KV cache and state out of VRAM")
        passes, drafted, tokens = self._window_counts
        self._window_counts = [0, 0, 0]
        from mmgp import runtime
        if passes and runtime.verbose_level(self.model) >= 1:  # what the drafts gave since the model was loaded, at each unload
            from tqdm import tqdm
            tqdm.write(f"[LM Engine] Speculative decoding since the model was loaded: {passes:,} passes, {100 * drafted / passes:.0f} % of them with drafts, {tokens / passes:.2f} tokens per pass.")
        self.rebuilt = 0

    @torch.inference_mode()
    def _resume_runtime(self):
        from mmgp import allocator
        self._suspended = False
        held = self._held_state()
        saved, self._saved_state = self._saved_state, []
        graph_pools, self._saved_graph_pools = self._saved_graph_pools, []
        if (not all(allocator.resume_held(tensor) for tensor in held) or self._state_pool is not None and not allocator.resume_pool(self._state_pool)
                or not cuda_graphs.resume_graph_pools(graph_pools)):
            self._note_guard("runtime_resume_no_room", "VRAM had no room for the suspended runtime: prepared again, graphs captured again")
            self.reset_runtime_state()
            return
        # A cache allocated during growth or snapshot restore can contain inference
        # tensors even when the caller resumes outside inference mode.
        for tensor in held:  # zeros, as at their allocation (the attention reads the unwritten slots of a sequence's last page)
            tensor.zero_()
        allocator.restore_pool(saved)
        self._report("resumed: its graphs replay without a capture")

    def _report(self, text):
        from mmgp import runtime
        if runtime.verbose_level(self.model) >= 2:
            from tqdm import tqdm
            tqdm.write(f"[LM Engine] Runtime {text}.")

    @property
    def graphs_idle(self):
        return self._suspended

    def _register_graph_state(self):
        """MMGP mode: the CUDA tensors the target model's graphs read besides weights and arguments (KV pages, recurrent and speculative
        states, the context buffers of the decoding passes), read in place at their fixed addresses until the runtime is reset."""
        if not self.mmgp_graphs or self.enforce_eager:
            return
        from mmgp import cuda_graphs
        tensors = self._held_state()
        for graph_vars in (getattr(self, "graph_vars", None) or {}, *(getattr(self, "speculative_graph_vars", None) or {}).values(), getattr(self, "_tree_graph_vars", None) or {},
                           *(getattr(self, "prompt_graph_vars", None) or {}).values()):
            tensors.extend(graph_vars.values())
        if isinstance(getattr(self, "mtp_graph", None), _DraftStage):
            for graph_vars in (self.mtp_graph_vars, *self.mtp_refresh_graphs.values()):
                tensors.extend(graph_vars.values())
        for module in self.model.modules():
            for name, value in vars(module).items():
                if name not in ("_parameters", "_buffers", "_modules", "_hf_hook") and not name.startswith("_mm_"):  # MMGP's own records hold the weights
                    tensors.extend(_state_tensors(value))
        cuda_graphs.register_state(self.model, "lmgp", tensors)

    def _prompt_graph_pass(self, input_ids: torch.Tensor | None, inputs_embeds: torch.Tensor | None) -> torch.Tensor | None:
        """MMGP mode: a short prompt pass of a model with prompt graphs (lm_engine_prompt_graph_rows) padded to the smallest of its sizes and replayed as an MMGP graph, recorded at
        its first use: the hidden states of its real rows [1, rows, hidden]; None where it runs eagerly (another model, embeddings, a pass longer than the largest size, the model
        not ready: experts out of VRAM). The padded rows write nothing: their KV slots are -1 and the model's rings take the real rows only (real)."""
        buckets = getattr(self, "prompt_graph_vars", None)
        stats = self.__dict__.setdefault("prompt_graph_stats", {})  # why each prompt pass ran as it did (diagnostics)
        if not buckets or inputs_embeds is not None or input_ids is None:
            stats["no buckets or embeddings"] = stats.get("no buckets or embeddings", 0) + 1
            return None
        rows = input_ids.numel()
        size = next((size for size in sorted(buckets) if size >= rows and size >= _PROMPT_GRAPH_MIN_SIZE), None)
        context = get_context()
        if size is None or context.block_tables is None or context.cu_seqlens_q is None or context.cu_seqlens_q.numel() != 2:
            stats["size or context"] = stats.get("size or context", 0) + 1
            return None
        from mmgp import runtime
        if not runtime.weights_resident(self.model) or not self.model.lm_engine_prompt_graph_ready():
            stats["not resident"] = stats.get("not resident", 0) + 1
            return None
        with cuda_graphs.scope(gated=False):
            ready = cuda_graphs.is_enabled(self.model)
        if not ready:  # no graph manager now (released, being rebuilt): run() would run the pass eagerly in its scope, where the blocks capture their own graphs
            stats["graphs off"] = stats.get("graphs off", 0) + 1
            return None
        stats[size] = stats.get(size, 0) + 1
        graph_vars = buckets[size]
        graph_vars["input_ids"][:rows].copy_(input_ids.reshape(-1))
        graph_vars["slot_mapping"].fill_(-1)
        graph_vars["slot_mapping"][:rows].copy_(context.slot_mapping)
        graph_vars["overlay_mapping"].fill_(-1)
        if context.overlay_mapping is not None:
            graph_vars["overlay_mapping"][:rows].copy_(context.overlay_mapping)
            graph_vars["overlay_base"].copy_(context.overlay_base[:1])
            graph_vars["ring_start"].copy_(context.ring_start[:1])
        else:
            graph_vars["overlay_base"].fill_(-1)
            graph_vars["ring_start"].fill_(1 << 30)
        table = context.block_tables[0]
        graph_vars["block_tables"][0, :table.shape[0]].copy_(table)
        graph_vars["cu_seqlens_k"].copy_(context.cu_seqlens_k)
        graph_vars["cu_seqlens_k"][1:].add_(size - rows)  # the padded rows after the real ones: the first position stays
        graph_vars["real"].fill_(rows)
        draft_features = self._draft_feature_buffer(graph_vars, size, register=False)
        set_context(True, graph_vars["cu_seqlens_q"], graph_vars["cu_seqlens_k"], size, self.config.max_model_len, graph_vars["slot_mapping"], None, graph_vars["block_tables"],
                    has_previous_state=context.has_previous_state, overlay_mapping=graph_vars["overlay_mapping"], overlay_base=graph_vars["overlay_base"], ring_start=graph_vars["ring_start"],
                    real_rows=graph_vars["real"])
        try:
            with cuda_graphs.scope(gated=False):
                cuda_graphs.run(self.model, graph_vars["input_ids"], graph_vars["positions"], graph_vars["outputs"], graph_vars["real"], draft_features, method="lm_engine_prompt_forward")
        finally:
            use_context(context)
        if draft_features is not None:
            self.model._draft_features = draft_features[:, :rows]
        return graph_vars["outputs"][:, :rows].clone()

    def _run_target_stage(self, input_ids: torch.Tensor, positions: torch.Tensor, outputs: torch.Tensor, draft_features: torch.Tensor | None = None) -> None:
        """MMGP mode: a decoding pass of the target model into outputs, one MMGP graph while its weights are all in VRAM; otherwise its
        tower runs block by block, each run of blocks kept in VRAM replayed as one graph, the others streamed."""
        from mmgp import cuda_graphs, runtime
        segmented = getattr(self.model, "lm_engine_segmented_graph_forward", None)
        if segmented is not None:
            # A stage with host-side routing owns its graph scopes. Its device-only
            # blocks still use the registered KV/recurrent state and MMGP block hooks.
            segmented(input_ids, positions, outputs, draft_features)
            return
        with cuda_graphs.scope(gated=False):
            cuda_graphs.run(self.model, input_ids, positions, outputs, draft_features, method="lm_engine_graph_forward", enabled=runtime.weights_resident(self.model))
        if draft_features is not None:
            self.model._draft_features = draft_features

    def _capture_target_stages(self, slot_mapping: torch.Tensor, context_lens: torch.Tensor, block_tables: torch.Tensor, overlay_mapping: torch.Tensor, overlay_base: torch.Tensor,
                               ring_start: torch.Tensor) -> None:
        """Prepare MMGP decoding buffers. A resident model records its decoding passes on dummy pages unless it opts
        into first-use capture after the prompt has established expert placement."""
        from mmgp import allocator, runtime
        for rows, graph_vars in [(self.graph_bs[-1], self.graph_vars), *self.speculative_graph_vars.items()]:
            self._draft_feature_buffer(graph_vars, rows, register=False)  # all made before the state is registered once
        self._prepare_decode_step()
        self._prepare_verify_step()
        if _OUTPUT_STAGE and getattr(getattr(self.model, "output", None), "lm_engine_graph_forward", None) is not None:
            for graph_vars in self.speculative_graph_vars.values():  # the logits of the verification windows too: a buffer made at a window's first pass registers the state again, which drops the model's graphs
                logits = self.model.output(graph_vars["outputs"])  # (outside the pool: see _prepare_decode_step)
                with allocator.pool_allocations(self._state_pool):  # (with the sequence state: out of VRAM while the runtime is suspended)
                    graph_vars["verify_logits"] = torch.empty_like(logits)
                del logits
        if getattr(self.model, "_lm_engine_capture_on_demand", False):
            # One eager pass starts MMGP's preload plan before the prompt. Capture each decoding shape on its first real use,
            # with the expert placement of that pass. ensure_runtime_ready registers state after this initialization.
            if runtime.weights_resident(self.model):
                set_context(False, slot_mapping=slot_mapping[:1], context_lens=context_lens[:1], block_tables=block_tables[:1],
                            overlay_mapping=overlay_mapping[:1], overlay_base=overlay_base[:1], ring_start=ring_start[:1])
                try:
                    self.model(input_ids=self.graph_vars["input_ids"][:1], positions=self.graph_vars["positions"][:1])
                finally:
                    reset_context()
                    if getattr(self.model, "_block_draft", False):
                        self.model._draft_features = None
            return
        self._register_graph_state()
        if not runtime.weights_resident(self.model):
            return  # the runs of resident blocks change with the dynamic preload: their graphs are recorded as they run
        graph_vars = self.graph_vars
        for bs in reversed(self.graph_bs):
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs],
                        overlay_mapping=overlay_mapping[:bs], overlay_base=overlay_base[:bs], ring_start=ring_start[:bs])
            self._run_target_stage(graph_vars["input_ids"][:bs], graph_vars["positions"][:bs], graph_vars["outputs"][:bs], self._draft_feature_buffer(graph_vars, bs))
            reset_context()
        for verify_length, graph_vars in sorted(self.speculative_graph_vars.items(), reverse=True):
            set_context(True, graph_vars["cu_seqlens_q"], graph_vars["cu_seqlens_k"], verify_length, self.config.max_model_len, graph_vars["slot_mapping"], None, graph_vars["block_tables"], has_previous_state=True, speculative_verify=True,
                        overlay_mapping=graph_vars["overlay_mapping"], overlay_base=graph_vars["overlay_base"], ring_start=graph_vars["ring_start"])
            self._run_target_stage(graph_vars["input_ids"], graph_vars["positions"], graph_vars["outputs"], self._draft_feature_buffer(graph_vars, verify_length))
            reset_context()
        graph_vars = self.graph_vars
        if graph_vars.get("step_token") is not None:  # the step on a dummy context (the first page, as the pass above): recorded now
            self._decode_words[:7] = (0, 0, 0, 0, -1, -1, 1 << 30)
            set_context(False, slot_mapping=graph_vars["slot_mapping"], context_lens=graph_vars["context_lens"], block_tables=graph_vars["block_tables"], overlay_mapping=graph_vars["overlay_mapping"],
                        overlay_base=graph_vars["overlay_base"], ring_start=graph_vars["ring_start"])
            self._run_decode_step()
            reset_context()
        for verify_length, graph_vars in sorted(self.speculative_graph_vars.items(), reverse=True) if self._verify_words is not None else ():
            words, dummy = self._verify_words, int(graph_vars["slot_mapping"][0])  # (as the pass above: the dummy page)
            words[:8] = (0, 0, dummy, verify_length, -1, 1 << 30, 0, 0)
            words[16:16 + verify_length - 1] = 0
            set_context(True, graph_vars["cu_seqlens_q"], graph_vars["cu_seqlens_k"], verify_length, self.config.max_model_len, graph_vars["slot_mapping"], None, graph_vars["block_tables"], has_previous_state=True,
                        speculative_verify=True, overlay_mapping=graph_vars["overlay_mapping"], overlay_base=graph_vars["overlay_base"], ring_start=graph_vars["ring_start"])
            self._run_verify_step(verify_length)
            reset_context()
        torch.cuda.synchronize()

    def _prepare_decode_step(self) -> None:
        """MMGP mode, one sequence decoded at a time: the buffers of its decoding step as one graph (_decode_step), made before the graph state is registered: the logits
        (with the sequence state, out of VRAM while the runtime is suspended), the token chosen in a word of mapped RAM, which the host reads without a copy."""
        graph_vars = self.graph_vars
        if not (_STEP_GRAPH and _SINGLE_DECODE and self._single_decode_supported()) or getattr(self.model, "lm_engine_segmented_graph_forward", None) is not None:
            return
        from mmgp import allocator, mapped
        device = self._get_runtime_device()
        if self._decode_words is None:
            host, gpu = mapped.empty(8 * 8, device, "lm")
            self._decode_words, self._decode_words_gpu = host.view(torch.int64).numpy(), gpu.view(torch.int64)
        host, gpu = mapped.empty(8 * 8, device, "lm")
        self._step_token, self._step_done = host.view(torch.int64).numpy(), torch.cuda.Event()
        # The head runs outside the pool: a stream's first cuBLAS call allocates the stream's workspace, which PyTorch keeps; in the pool, suspend_runtime
        # would unmap it and the next product on that stream (the DiT after ACE Music's LM) would read unmapped memory. Only the buffer goes in.
        logits = self.model.compute_logits(graph_vars["outputs"])
        with allocator.pool_allocations(self._state_pool):
            graph_vars["step_logits"] = torch.empty_like(logits)
        del logits
        graph_vars["step_words"], graph_vars["step_token"] = self._decode_words_gpu, gpu.view(torch.int64)[:1]

    def _prepare_verify_step(self) -> None:
        """MMGP mode with a drafter: the buffers of each verification window as one graph (_verify_step), made before the graph state is registered: the words of mapped RAM
        the host writes its context to, a device buffer for drafts drawn on the GPU, the logits of each window size."""
        self._verify_words = None
        if not (_STEP_GRAPH and self.speculative_graph_vars) or getattr(self.model, "lm_engine_segmented_graph_forward", None) is not None or getattr(self.model, "output", None) is None:
            return
        from mmgp import allocator, mapped
        if not mapped.supported():  # ROCm keeps the regular verification graphs and their tensor inputs.
            return
        device = self._get_runtime_device()
        host, gpu = mapped.empty(max(64, 32 + max(self._wide_rows, default=0)) * 8, device, "lm")  # (load_verify_context: the overlay rows from word 32 on)
        self._verify_words, words = host.view(torch.int64).numpy(), gpu.view(torch.int64)
        with allocator.pool_allocations(self._state_pool):
            drafts = torch.zeros(max(16, max(self._wide_rows, default=0)), dtype=torch.int64, device=device)
        for graph_vars in self.speculative_graph_vars.values():
            if graph_vars.get("verify_logits") is None:
                logits = self.model.output(graph_vars["outputs"])  # (outside the pool: see _prepare_decode_step)
                with allocator.pool_allocations(self._state_pool):
                    graph_vars["verify_logits"] = torch.empty_like(logits)
                del logits
            graph_vars["verify_words"], graph_vars["verify_drafts"] = words, drafts

    def _verify_step_ready(self) -> bool:
        """Whether this verification window runs as the verify step graph: its buffers made, the model's weights all in VRAM."""
        if self._verify_words is None or self.enforce_eager:
            return False
        from mmgp import runtime
        return runtime.weights_resident(self.model)

    def _run_verify_step(self, verify_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The verify step graph (_verify_step) on the context _prepare_speculative_verify wrote: (the window's hidden states, its logits [rows, vocabulary])."""
        graph_vars = self.speculative_graph_vars[verify_length]
        draft_features = self._draft_feature_buffer(graph_vars, verify_length)
        with cuda_graphs.scope(gated=False):
            cuda_graphs.run(self.model, graph_vars["verify_words"], graph_vars["verify_drafts"], graph_vars["input_ids"], graph_vars["positions"], graph_vars["slot_mapping"], graph_vars["cu_seqlens_k"],
                            graph_vars["overlay_mapping"], graph_vars["overlay_base"], graph_vars["ring_start"], graph_vars["outputs"], graph_vars["verify_logits"], draft_features, method=_verify_step)
        if draft_features is not None:
            self.model._draft_features = draft_features
        return graph_vars["outputs"], graph_vars["verify_logits"][0]

    def _decode_step_ready(self, seqs: list[Sequence]) -> bool:
        """Whether this decoding pass runs as the step graph: one sequence, the model's weights all in VRAM."""
        if self.enforce_eager or len(seqs) != 1 or self.graph_vars.get("step_token") is None or not self._single_decode_supported():
            return False
        from mmgp import runtime
        return runtime.weights_resident(self.model)

    def _run_decode_step(self) -> torch.Tensor:
        """The step graph (_decode_step) on the context _prepare_single_decode wrote: its logits buffer (the token chosen is read by _step_token_value)."""
        graph_vars = self.graph_vars
        draft_features = self._draft_feature_buffer(graph_vars, 1)
        with cuda_graphs.scope(gated=False):
            cuda_graphs.run(self.model, graph_vars["step_words"], graph_vars["input_ids"], graph_vars["positions"], graph_vars["slot_mapping"], graph_vars["context_lens"], graph_vars["overlay_mapping"],
                            graph_vars["overlay_base"], graph_vars["ring_start"], graph_vars["outputs"], graph_vars["step_logits"], graph_vars["step_token"], draft_features, method=_decode_step)
        if draft_features is not None:
            self.model._draft_features = draft_features
        return graph_vars["step_logits"]

    def _step_token_value(self) -> int:
        """The token the step graph chose, once it has run: read in mapped RAM."""
        self._step_done.record()
        self._step_done.synchronize()
        return int(self._step_token[0])

    def _draft_feature_buffer(self, graph_vars: dict, rows: int, register: bool = True) -> torch.Tensor | None:
        if not getattr(self.model, "_block_draft", False):
            return None
        buffer = graph_vars.get("draft_features")
        if buffer is None:
            width = len(self.model.mtp.target_layer_ids) * self.config.hf_config.hidden_size
            buffer = graph_vars["draft_features"] = torch.zeros((1, rows, width), dtype=self.dtype, device=self._get_runtime_device())
            if register:
                self._register_graph_state()
        return buffer

    def reset_generation_state(self):
        if self.model is None:
            return
        for module in self.model.modules():  # a reset that fails raises: a partly reset model would carry the last request's state
            reset_sequence_state = getattr(module, "reset_sequence_state", None)
            if callable(reset_sequence_state):
                reset_sequence_state()
                continue
            if hasattr(module, "conv_state"):
                module.conv_state = None
            if hasattr(module, "recurrent_state"):
                module.recurrent_state = None
        self._logits_bias_cache.clear()
        self._repetition_token_cache.clear()
        self._speculative_drafts.clear()
        self._speculative_pending.clear()
        self._mtp_sample_params = None
        self.speculative_stats = self._new_speculative_stats()
        reset_context()

    _REQUEST_STATE = ("_logits_bias_cache", "_repetition_token_cache", "_speculative_drafts", "_speculative_pending", "_mtp_sample_params", "speculative_stats", "_sampling_generator")

    def runtime_current(self) -> bool:
        """The runtime is prepared and ensure_runtime_ready() would keep it (its KV cache and the sequences in it stay valid)."""
        return self._runtime_ready and (self.enforce_eager or self._get_graph_capture_signature() == self._runtime_signature)

    @torch.inference_mode()
    def save_sequence_state(self, lending=()) -> list:
        """The per-sequence state of the live sequences, which a side request (LLMEngine.aside) resets or overwrites: what
        reset_generation_state resets (the snapshot_sequence_state of each module with a reset_sequence_state, the conv/recurrent states
        the others drop), the overlay rows of the sequences lending their slot, and the runner's per-request caches and sampler. Pages,
        weights and per-step scratch (speculative snapshots, metadata tables) are not saved."""
        modules, attributes = [], []
        for module in self.model.modules():
            if callable(getattr(module, "reset_sequence_state", None)):
                modules.append((module, module.snapshot_sequence_state()))
            else:
                attributes.extend((module, name, getattr(module, name)) for name in ("conv_state", "recurrent_state") if hasattr(module, name))
        overlays = [(seq, self.snapshot_overlay(seq)) for seq in lending]
        generator = self._sampling_generator
        requests = {name: getattr(self, name) for name in self._REQUEST_STATE}
        requests = {name: (value.copy() if isinstance(value, dict) else value) for name, value in requests.items()}
        return [modules, attributes, overlays, None if generator is None else generator.get_state(), requests]

    @torch.inference_mode()
    def restore_sequence_state(self, saved: list) -> None:
        """Writes back what save_sequence_state saved, into the same tensors (the addresses that graphs read), then registers the graph
        state again."""
        modules, attributes, overlays, generator_state, requests = saved
        for module, snapshot in modules:
            module.restore_sequence_state(snapshot)
        for module, name, value in attributes:
            setattr(module, name, value)
        for seq, overlay in overlays:
            self.restore_overlay(seq, overlay)
        for name, value in requests.items():
            setattr(self, name, value)
        if generator_state is not None:
            self._sampling_generator.set_state(generator_state)
        self._register_graph_state()

    def _widest_window(self) -> int:
        """The rows of the widest verification window: the drafter's, or a wide copy window's."""
        return max((self._max_speculative_draft_tokens + 1, *self._wide_rows))

    def _new_speculative_stats(self) -> dict:
        return {
            "drafted": 0,
            "accepted": 0,
            "target_passes": 0,
            "emitted_tokens": 0,
            "drafted_by_position": [0] * (self._widest_window() - 1),
            "accepted_by_position": [0] * (self._widest_window() - 1),
            "lookup_windows": 0,
            "lookup_drafted": 0,
            "lookup_accepted": 0,
            "rows_by_window": {},  # rows -> [windows, milliseconds, accepted drafts]
            "recent_accepted": 0.0,  # the drafts of the latest verifications, fading: those accepted, and those verified (the accepted ones and the one refused)
            "recent_verified": 0.0,
        }

    def _long_chain_tokens(self) -> int:
        """The drafts of a window while the recent ones are accepted (0: the usual count always)."""
        return int(getattr(self.model, "_prompt_enhancer_speculative_long_tokens", 0)) if _LONG_CHAIN else 0

    def speculative_telemetry(self, seq_id: int, sequence_tokens: int) -> dict:
        stats = self.speculative_stats
        mtp_cache_tokens = self.model.mtp.get_cache_length()
        usual, long_drafts = int(getattr(self.model, "_prompt_enhancer_speculative_tokens", 1)), min(self._max_speculative_draft_tokens, self._long_chain_tokens())
        return {
            "pass_ms": {drafts: round(entry[1], 2) for drafts, entry in sorted(self._draft_costs().passes.items())},  # what a pass costs here, by its drafts
            "long_chain_rate": round(self._long_chain_rate(usual, long_drafts), 3) if long_drafts > usual else None,  # the acceptance the long chain asks for
            "drafted": int(stats["drafted"]),
            "accepted": int(stats["accepted"]),
            "target_passes": int(stats["target_passes"]),
            "emitted_tokens": int(stats["emitted_tokens"]),
            "drafted_by_position": [int(value) for value in stats["drafted_by_position"]],
            "accepted_by_position": [int(value) for value in stats["accepted_by_position"]],
            "lookup_windows": int(stats["lookup_windows"]), "lookup_drafted": int(stats["lookup_drafted"]), "lookup_accepted": int(stats["lookup_accepted"]),  # the windows of drafts copied from the text
            "sequence_tokens": int(sequence_tokens),
            "mtp_cache_tokens": int(mtp_cache_tokens),
            "sync_delta": int(mtp_cache_tokens) - max(0, int(sequence_tokens) - 1),
            "pending": seq_id in self._speculative_pending,
            "draft": seq_id in self._speculative_drafts,
        }

    def set_mtp_stage_profile_enabled(self, enabled: bool) -> None:
        if self._mtp_profile_enabled:
            self._collect_mtp_stage_profiles()
        self._mtp_profile_enabled = bool(enabled)
        self._mtp_profile_epoch += 1
        self._mtp_profile_passes = 0
        self._mtp_profile_samples.clear()
        if self._mtp_profile_enabled and self._mtp_profile_event_sets is None:
            self._mtp_profile_event_sets = [
                {
                    "busy": False,
                    "events": [torch.cuda.Event(enable_timing=True) for _ in range(11)],
                    "distribution_counts": torch.empty((5, 2), dtype=torch.int64, device=self._get_runtime_device()),
                    "distribution_masses": torch.empty(5, dtype=torch.float32, device=self._get_runtime_device()),
                    "cpu_distribution_counts": torch.empty((5, 2), dtype=torch.int64, device="cpu", pin_memory=torch.cuda.is_available()),
                    "cpu_distribution_masses": torch.empty(5, dtype=torch.float32, device="cpu", pin_memory=torch.cuda.is_available()),
                }
                for _ in range(2)
            ]

    def _collect_mtp_stage_profiles(self) -> None:
        for profile in tuple(self._mtp_profile_pending):
            events = profile["slot"]["events"]
            if not events[-1].query():
                continue
            profile["gpu_ms"] = {name: events[index].elapsed_time(events[index + 1]) for index, name in enumerate(("draft", "verify_setup", "verify", "output", "pre_sampling_idle", "sampling", "commit", "truncate", "mtp_advance"))}
            for index, distribution in enumerate(profile["distributions"]):
                distribution["min_p_survivors"] = int(profile["slot"]["cpu_distribution_counts"][index, 0])
                distribution["top_p_survivors"] = int(profile["slot"]["cpu_distribution_counts"][index, 1])
                distribution["excluded_mass"] = float(profile["slot"]["cpu_distribution_masses"][index])
            profile["slot"]["busy"] = False
            del profile["slot"]
            self._mtp_profile_samples.append(profile)
            self._mtp_profile_pending.remove(profile)

    def _start_mtp_stage_profile(self) -> dict | None:
        if not self._mtp_profile_enabled:
            return None
        self._collect_mtp_stage_profiles()
        self._mtp_profile_passes += 1
        if self._mtp_profile_passes % 64:
            return None
        slot = next((candidate for candidate in self._mtp_profile_event_sets if not candidate["busy"]), None)
        if slot is None:
            return None
        slot["busy"] = True
        slot["events"][0].record(torch.cuda.current_stream())
        return {"slot": slot, "epoch": self._mtp_profile_epoch, "cpu_ms": {}, "distributions": []}

    @staticmethod
    def _mark_mtp_stage_profile(profile: dict | None, event_index: int, stage: str, started_at: float) -> None:
        if profile is None:
            return
        profile["cpu_ms"][stage] = 1000.0 * (time.perf_counter() - started_at)
        profile["slot"]["events"][event_index].record(torch.cuda.current_stream())

    def _finish_mtp_stage_profile(self, profile: dict | None, accepted_count: int, emitted_count: int, commit_start: int, context_tokens: int) -> None:
        if profile is None:
            return
        profile.update(accepted_count=int(accepted_count), emitted_count=int(emitted_count), commit_start=int(commit_start), context_tokens=int(context_tokens))
        slot = profile["slot"]
        distribution_count = len(profile["distributions"])
        slot["cpu_distribution_counts"][:distribution_count].copy_(slot["distribution_counts"][:distribution_count], non_blocking=True)
        slot["cpu_distribution_masses"][:distribution_count].copy_(slot["distribution_masses"][:distribution_count], non_blocking=True)
        slot["events"][-1].record(torch.cuda.current_stream())
        self._mtp_profile_pending.append(profile)

    @staticmethod
    def _cancel_mtp_stage_profile(profile: dict | None) -> None:
        if profile is not None:
            profile["slot"]["busy"] = False

    def mtp_stage_profile_samples(self) -> list[dict]:
        self._collect_mtp_stage_profiles()
        return [sample for sample in self._mtp_profile_samples if sample["epoch"] == self._mtp_profile_epoch]

    def _prepare_model_sequence_state(self):
        if self.model is None:
            return
        runtime_device = self._get_runtime_device()
        # Derived decoders use the same length-independent FLA kernels as their base model.
        if self.use_triton_sampling and any(cls.__name__ in ("Qwen3_5ForCausalLM", "Qwen4ExpForCausalLM") for cls in type(self.model).__mro__):
            from ..models.qwen3_5 import configure_qwen35_fla_prefill_autotune
            configure_qwen35_fla_prefill_autotune(runtime_device)
        shared_state = {}  # immutable tables shared by modules in this preparation, never borrowed from a suspended pool
        for module in self.model.modules():
            prepare_shared = getattr(module, "prepare_shared_sequence_state", None)
            if callable(prepare_shared):
                prepare_shared(runtime_device, shared_state, self.config.max_model_len + ROPE_POSITION_MARGIN)
                continue
            prepare = getattr(module, "prepare_sequence_state", None)
            if callable(prepare):
                prepare(self.config.max_num_seqs, runtime_device, self.dtype)
        mtp = getattr(self.model, "mtp", None)
        if mtp is not None and bool(getattr(self.model, "_prompt_enhancer_speculative_decoding", False)):
            graph_options = {"graph_owner": self} if getattr(self.model, "_block_draft", False) else {}
            mtp.prepare_cache(self.config.max_model_len, self._get_runtime_device(), self.dtype, **graph_options)
            max_num_blocks = (self.config.max_model_len + self.block_size - 1) // self.block_size
            for module in self._get_kv_cache_modules():
                prepare = getattr(module, "prepare_speculative_metadata", None)
                if callable(prepare):
                    prepare(self._max_speculative_draft_tokens + 1, max_num_blocks)
            self._prepare_target_speculative_state()

    def _speculative_tree(self):
        """The static draft tree verified in one pass instead of a chain (block drafters with a tree), or None."""
        return None

    def _prepare_target_speculative_state(self) -> None:
        tree = self._speculative_tree()
        for module in self.model.blk:
            prepare_speculative_state = getattr(module, "prepare_speculative_state", None)
            if callable(prepare_speculative_state):
                prepare_speculative_state(self._max_speculative_draft_tokens + 1, *(() if tree is None else (tree.size,)))
        stateful_modules = [module for module in self.model.blk if getattr(module, "layer_type", None) == "linear_attention" and not getattr(module, "_gdn_ref", False)]
        # (layers on the reference's kernels write records at a verification: one fold of the accepted rows commits them all, models.gdn_ref)
        self._speculative_fold = any(getattr(module, "_gdn_ref", False) for module in self.model.blk)
        # Recurrent states of replaying layers are recomputed from one saved state; the others are copied from their snapshots.
        snapshot_modules = [module for module in stateful_modules if module.speculative_replay is None]
        self._speculative_replay_modules = [module for module in stateful_modules if module.speculative_replay is not None]
        self._speculative_commit_destinations = [module.conv_state_buffer for module in stateful_modules] + [module.recurrent_state_buffer for module in snapshot_modules]
        self._speculative_commit_sources = {
            processed_tokens: [module.speculative_conv_state_buffer[processed_tokens - 1] for module in stateful_modules] + [module.speculative_recurrent_state_buffer[processed_tokens - 1] for module in snapshot_modules]
            for processed_tokens in range(1, self._max_speculative_draft_tokens + 1)
        }

    def _prepare_speculative_graph_state(self) -> None:
        # MMGP mode: registered again only when the preparation replaced a buffer (its walk over the modules is not free)
        def buffers():  # addresses and sizes: an empty placeholder assigned again changes nothing the graphs read
            return [(module.speculative_conv_state_buffer.data_ptr(), module.speculative_conv_state_buffer.numel(), module.speculative_recurrent_state_buffer.data_ptr(),
                     module.speculative_recurrent_state_buffer.numel(), id(module.speculative_replay)) for module in self.model.blk if getattr(module, "layer_type", None) == "linear_attention"]
        before = buffers() if self.mmgp_graphs else None
        self._prepare_target_speculative_state()
        if self.mmgp_graphs and buffers() != before:
            self._register_graph_state()

    def _get_tied_embeddings(self):
        if self.model is None:
            return None
        hf_config = getattr(self.config, "hf_config", None)
        if not bool(getattr(hf_config, "tie_word_embeddings", False)):
            return None
        lm_head = getattr(self.model, "lm_head", None)
        embed = getattr(self.model, "embed_tokens", None)
        if lm_head is None or embed is None:
            return None
        lm_w = getattr(lm_head, "weight", None)
        emb_w = getattr(embed, "weight", None)
        if lm_w is None or emb_w is None:
            return None
        return lm_head, embed

    def _tie_word_embeddings_if_needed(self):
        tied = self._get_tied_embeddings()
        if tied is None:
            return
        lm_head, embed = tied
        if lm_head.weight is not embed.weight:
            lm_head.register_parameter("weight", embed.weight)
        if lm_head.weight is not embed.weight:
            raise RuntimeError("Failed to retie lm_head.weight with embed_tokens.weight.")

    def reset_runtime_state(self):
        if not self._runtime_ready and not self._runtime_initializing:
            return
        # Steering/interruption may reach teardown while the last CUDA-graph replay
        # is still in flight.  Every object released below can own storage whose raw
        # address is embedded in a decode/speculative/MTP graph, so the device must
        # finish using those addresses before graph/cache/module references are
        # destroyed and their allocations become reusable.
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        if self.mmgp_graphs and self.model is not None:
            from mmgp import cuda_graphs
            cuda_graphs.release_state(self.model, "lmgp")  # the model's MMGP graphs read the state released below
        self._speculative_commit_destinations.clear()
        self._speculative_commit_sources.clear()
        self._speculative_replay_modules = []
        reset_context()
        # Clear attention KV cache refs so we don't write into freed storage later.
        try:
            if self.model is not None:
                for module in self.model.modules():
                    if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                        module.k_cache = module.v_cache = torch.tensor([])
                        module.k_scale = module.v_scale = torch.tensor([])
                    if hasattr(module, "k_overlay"):  # the mixed layouts' exact overlays and asymmetric minimums, views of the runner's tensors
                        module.k_overlay = module.v_overlay = module.k_overlay_scale = module.v_overlay_scale = module.k_min = module.v_min = None
                    if hasattr(module, "_q8_speculative_metadata"):
                        module._q8_speculative_metadata.clear()
                    release_sequence_state = getattr(module, "release_sequence_state", None)
                    if callable(release_sequence_state):
                        release_sequence_state()
                        continue
                    reset_sequence_state = getattr(module, "reset_sequence_state", None)
                    if callable(reset_sequence_state):
                        reset_sequence_state()
                    else:
                        if hasattr(module, "conv_state"):
                            module.conv_state = None
                        if hasattr(module, "recurrent_state"):
                            module.recurrent_state = None
        except Exception:
            pass
        # the cache and every view of it (kv_views keep the whole cache alive), the minimums and the exact overlays
        for name in ("kv_cache", "kv_cache_scales", "kv_cache_mins", "kv_views", "kv_min_views", "kv_overlay", "kv_overlay_scales", "kv_index_pool"):
            if hasattr(self, name):
                delattr(self, name)
        self._suspended = False
        self._saved_state, self._saved_graph_pools = [], []  # (their pools go with the graphs cleared below)
        # CUDA graphs captured against previous model/KV pointers are unsafe after runtime reset.
        # Force recapture on next prepare to avoid stale-pointer illegal memory access.
        try:
            self.clear_graph_cache()
        except Exception:
            pass
        try:
            for attr_name in ("graphs", "graph_vars", "graph_bs", "graph_pool", "speculative_graphs", "speculative_graph_vars", "speculative_commit_graphs", "mtp_graph", "mtp_graph_pool", "mtp_graph_vars", "mtp_refresh_graphs"):
                if hasattr(self, attr_name):
                    delattr(self, attr_name)
        except Exception:
            pass
        # The GGUF CUDA scratch arena is process-global, not owned by this runner.
        # Releasing it here can invalidate pointers captured by a newer live runner
        # when this stale runner is reset or finalized later.  It is a single small
        # reusable allocation and is released automatically when the process exits.
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
        self._logits_bias_cache.clear()
        self._repetition_token_cache.clear()
        self._speculative_drafts.clear()
        self._draft_chain = None
        self._speculative_pending.clear()
        self._mtp_sample_params = None
        self._sampling_generator = None
        self._runtime_signature = None
        self._model_storage_signature = None
        self._runtime_ready = False
        gc.collect()

    def _get_model_storage_signature(self):
        signature = []
        # MMGP mode: the blocks of the tower move with the dynamic preload under MMGP's own graphs; the engine's graphs read the base block
        tensors = (tensor for name, tensor in (*self.model.named_parameters(), *self.model.named_buffers()) if not name.startswith(self.model._lm_engine_tower_prefix)) if self.mmgp_graphs else (*self.model.parameters(), *self.model.buffers())
        for tensor in tensors:
            getter = getattr(tensor, "get_quantized_subtensors", None)
            subtensors = getter() if callable(getter) else None
            tensors = [value for _name, value in (subtensors.items() if isinstance(subtensors, dict) else subtensors or ()) if torch.is_tensor(value)] or [tensor]
            for value in tensors:
                signature.append((value.device.type, value.device.index, int(value.data_ptr()), int(value.numel())))
        return tuple(signature)

    def invalidate_graphs_if_model_storage_changed(self) -> bool:
        if not self._runtime_ready or self.enforce_eager:
            return False
        if self.mmgp_graphs:  # its base back in VRAM first: unloaded (suspended), its tensors are their RAM copies until it loads again
            from mmgp import runtime
            runtime.ensure_loaded(self.model)
            # Loading the base can purge this suspended runner under RAM pressure. Its graphs
            # are already gone; the owner will recreate the engine and restore the saved context.
            if not self._runtime_ready:
                return True
        current_signature = self._get_model_storage_signature()
        if current_signature == self._model_storage_signature:
            return False
        self._note_guard("runtime_reprepare_model_storage_change")
        self.reset_runtime_state()
        return True

    def _get_graph_capture_signature(self):
        # Note: this only samples the first parameter, so it can miss a partial address
        # reuse after an offloader (e.g. MMGP) evicts and reloads the model. Integrations
        # that interleave other models must explicitly call reset_runtime_state() (engine
        # release_runtime_allocations()) when their phase ends, like Chain-of-Zoom does.
        model_ptr = -1
        kv_ptr = -1
        try:
            holder = self.__dict__.get("_first_parameter")  # (the holder of the model's first parameter, its name): MMGP installs the tensors there, read at each pass without a walk over the modules
            if holder is None or holder[0] is not self.model:
                holder = self._first_parameter = (self.model, *next((module._parameters, name) for module in self.model.modules() for name, value in module._parameters.items() if value is not None))
            first_param = holder[1][holder[2]]
            if first_param.is_cuda:
                model_ptr = int(first_param.data_ptr())
        except Exception:
            pass
        try:
            if hasattr(self, "kv_cache") and torch.is_tensor(self.kv_cache) and self.kv_cache.is_cuda:
                kv_ptr = int(self.kv_cache.data_ptr())
        except Exception:
            pass
        return (model_ptr, kv_ptr, int(self.config.max_model_len), int(self.config.max_num_seqs), self._max_speculative_draft_tokens)

    def _get_model_device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except Exception:
            return torch.device("cpu")

    def _get_runtime_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return self._get_model_device()

    def _pin_memory_enabled(self) -> bool:
        return self._get_runtime_device().type == "cuda"

    def _to_runtime_device(self, tensor: torch.Tensor) -> torch.Tensor:
        device = self._get_runtime_device()
        return tensor.to(device=device, non_blocking=device.type == "cuda")

    def _drop_graph_cache_entry(self, cache_key):
        entry = self._graph_cache.pop(cache_key, None)
        if cache_key in self._graph_cache_order:
            self._graph_cache_order.remove(cache_key)
        if entry is None:
            return
        try:
            del entry["graphs"]
            del entry["pool"]
            del entry["vars"]
            del entry["bs"]
            entry.pop("speculative_graphs", None)
            entry.pop("speculative_vars", None)
            entry.pop("speculative_commit_graphs", None)
            entry.pop("mtp_graph", None)
            entry.pop("mtp_pool", None)
            entry.pop("mtp_vars", None)
            entry.pop("mtp_refresh_graphs", None)
        except Exception:
            pass

    def clear_graph_cache(self):
        self._speculative_sampling_graphs.clear()
        self._speculative_acceptance_graphs = {}
        self._sampling_graph_pool = None
        if self._graph_cache:
            for key in list(self._graph_cache.keys()):
                self._drop_graph_cache_entry(key)
            self._graph_cache.clear()
            self._graph_cache_order.clear()

    def _note_guard(self, name: str, detail: str | None = None):
        count = self._guard_counts.get(name, 0) + 1
        self._guard_counts[name] = count
        if detail:
            detail_key = (name, detail)
            if detail_key not in self._guard_seen_details:
                print(f"[LM Engine][guard] {name}: {detail}")
                self._guard_seen_details.add(detail_key)
            return
        if count == 1:
            print(f"[LM Engine][guard] {name}")

    def _get_logits_bias(self, seq: Sequence, logits: torch.Tensor):
        bias = getattr(seq, "logits_bias", None)
        if bias is None or not torch.is_tensor(bias):
            return None
        key = (id(bias), logits.device, logits.dtype)
        cached = self._logits_bias_cache.get(key)
        if cached is not None:
            return cached
        cached = bias.to(device=logits.device, dtype=logits.dtype)
        self._logits_bias_cache[key] = cached
        return cached

    def set_sampling_seed(self, seed: int | None):
        if seed is None:
            self._sampling_generator = None
            return
        device = self._get_runtime_device()
        try:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(seed))
            self._sampling_generator = generator
        except Exception:
            self._sampling_generator = None

    @staticmethod
    def _apply_logits_bias(logits_row: torch.Tensor, bias: torch.Tensor):
        logits_row.add_(bias)

    @staticmethod
    def _call_logits_processor(seq: Sequence, processor, logits: torch.Tensor, virtual_tokens=()):
        input_ids = None
        if getattr(processor, "_requires_input_ids", True):
            input_ids = torch.tensor([seq.token_ids + list(virtual_tokens)], dtype=torch.long, device=logits.device)
        return processor(input_ids, logits)

    def _allocate_sample_buffers(self):
        """Pre-allocate reusable buffers for sampling to avoid repeated tensor creation: on CUDA, views of one buffer of locked RAM
        (mmgp.pinned: exact size, counted with MMGP's pinned memory), not one power-of-two block of PyTorch's pinned allocator each."""
        from mmgp import pinned
        max_bs = self.config.max_num_seqs
        max_tokens = self.config.max_num_batched_tokens
        max_num_blocks = (self.config.max_model_len + self.block_size - 1) // self.block_size
        drafts = self._widest_window()
        buffers = {  # name: (shape, dtype, initial value)
            # sampling
            "_cpu_temperatures": ((max_bs,), torch.float32, 0), "_cpu_cfg_scales": ((max_bs,), torch.float32, 0), "_cpu_top_ks": ((max_bs,), torch.int32, 0),
            "_cpu_top_ps": ((max_bs,), torch.float32, 0), "_cpu_min_ps": ((max_bs,), torch.float32, 0), "_cpu_repetition_penalties": ((max_bs,), torch.float32, 0),
            # decoding
            "_cpu_input_ids": ((max_bs,), torch.int64, 0), "_cpu_speculative_input_ids": ((drafts,), torch.int64, 0), "_cpu_speculative_overlay_mapping": ((drafts,), torch.int32, -1),
            "_cpu_positions": ((max_bs,), torch.int64, 0), "_cpu_slot_mapping": ((max_bs,), torch.int32, 0), "_cpu_context_lens": ((max_bs,), torch.int32, 0),
            "_cpu_overlay_mapping": ((max_bs,), torch.int32, -1), "_cpu_overlay_base": ((max_bs,), torch.int32, -1), "_cpu_ring_start": ((max_bs,), torch.int32, 1 << 30),
            # prefill (prepare_prefill)
            "_cpu_prefill_input_ids": ((max_tokens,), torch.int64, 0), "_cpu_prefill_positions": ((max_tokens,), torch.int64, 0), "_cpu_prefill_slot_mapping": ((max_tokens,), torch.int32, 0),
            "_cpu_prefill_cu_seqlens": ((max_bs + 1,), torch.int32, 0), "_cpu_prefill_cu_seqlens_k": ((max_bs + 1,), torch.int32, 0),
            # block tables (decoding and prefill), the sequences' token ids (logits processors and sampler)
            "_cpu_block_tables": ((max_bs, max_num_blocks), torch.int32, 0), "_seq_token_ids_buffer": ((max_bs, self.config.max_model_len), torch.int64, 0),
        }
        offsets, total = {}, 0
        for name, (shape, dtype, _) in buffers.items():
            offsets[name] = total = -(-total // 64) * 64
            total += math.prod(shape) * dtype.itemsize
        self._pinned_buffers = pinned.empty(total, "lm") if self._pin_memory_enabled() else None
        # refused by the reserved RAM or the driver: pageable buffers, whose copies synchronize
        storage = self._pinned_buffers if self._pinned_buffers is not None else torch.empty(total, dtype=torch.uint8, device="cpu")
        for name, (shape, dtype, value) in buffers.items():
            setattr(self, name, storage[offsets[name]:offsets[name] + math.prod(shape) * dtype.itemsize].view(dtype).view(shape).fill_(value))
        self._prefill_copied = None  # the event of the last copies from the prefill buffers: chunked prefills queue without synchronizing
        self._decode_words = self._decode_words_gpu = self._single_decode = None  # mapped RAM of _prepare_single_decode, whether it runs here
        self._step_token, self._step_done, self._step_now = None, None, False  # the step graph's token in mapped RAM, its event, whether the pass prepared runs as it
        self._verify_words, self._verify_now = None, False  # the verify step graph's context in mapped RAM, whether the window prepared runs as it
        self._advance_words = None  # the advance stage's tokens and lengths in mapped RAM
        self._kept_sample_params = None

    def _release_sample_buffers(self):
        buffer_names = [
            "_cpu_temperatures",
            "_cpu_cfg_scales",
            "_cpu_top_ks",
            "_cpu_top_ps",
            "_cpu_min_ps",
            "_cpu_repetition_penalties",
            "_cpu_input_ids",
            "_cpu_speculative_input_ids",
            "_cpu_speculative_overlay_mapping",
            "_cpu_positions",
            "_cpu_slot_mapping",
            "_cpu_context_lens",
            "_cpu_overlay_mapping",
            "_cpu_overlay_base",
            "_cpu_ring_start",
            "_cpu_prefill_input_ids",
            "_cpu_prefill_positions",
            "_cpu_prefill_cu_seqlens",
            "_cpu_prefill_cu_seqlens_k",
            "_cpu_prefill_slot_mapping",
            "_cpu_block_tables",
            "_seq_token_ids_buffer",
            "_prefill_copied",
            "_decode_words",
            "_decode_words_gpu",
            "_single_decode",
            "_step_token",
            "_step_done",
            "_verify_words",
            "_kept_sample_params",
        ]
        if getattr(self, "_pinned_buffers", None) is not None:
            from mmgp import pinned
            pinned.retire(self._pinned_buffers)  # unlocked at MMGP's next quiet point, once no copy reads it
            self._pinned_buffers = None
        for name in buffer_names:
            if hasattr(self, name):
                try:
                    delattr(self, name)
                except Exception:
                    pass

    def exit(self):
        try:
            self.reset_runtime_state()
        except Exception:
            pass
        self._release_sample_buffers()
        self._logits_bias_cache.clear()
        self._repetition_token_cache.clear()
        self._guard_counts.clear()
        self._guard_seen_details.clear()
        if hasattr(self, "sampler"):
            self.sampler = None
        if hasattr(self, "model"):
            self.model = None
        if not self.enforce_eager:
            if hasattr(self, "graphs"):
                del self.graphs
            if hasattr(self, "graph_vars"):
                del self.graph_vars
            if hasattr(self, "graph_bs"):
                del self.graph_bs
            if hasattr(self, "graph_pool"):
                del self.graph_pool
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass

    def call(self, method_name, *args):
        return getattr(self, method_name)(*args)

    def _get_kv_cache_modules(self):
        if self.model is None:
            return []
        return [module for module in self.model.modules() if hasattr(module, "k_cache") and hasattr(module, "v_cache") and not bool(getattr(module, "_exclude_paged_kv_cache", False))]

    def _allocate_kv_tensors(self, layers: int, num_kv_heads: int, head_dim: int, scale_elements: int, runtime_device) -> None:
        """The cache tensors (zeros, as vLLM: the attention reads the unwritten slots of a sequence's last page with a zero weight, and 0 * NaN
        is NaN). A BF16 or Q8 cache is one [2, layers, pages, ...] tensor; a mixed layout keeps the two bodies in one byte buffer with a
        view per component (keys then values, their widths differ), plus the exact Q8 overlays allocated once per runtime."""
        config, layout = self.config, self.kv_layout
        blocks = config.num_kvcache_blocks
        if layout is None or not layout.mixed:
            self.kv_cache = _held_zeros((2, layers, blocks, self.block_size, num_kv_heads, head_dim), torch.int8 if config.kv_cache_int8 else self.dtype, runtime_device)
            self.kv_views = (self.kv_cache[0], self.kv_cache[1])
            self.kv_min_views = (None, None)
            if config.kv_cache_int8:
                self.kv_cache_scales = _held_zeros((2, layers, blocks, self.block_size, num_kv_heads, scale_elements), torch.float16, runtime_device)
            return
        shape = lambda width: (layers, blocks, self.block_size, num_kv_heads, width)
        widths = (layout.k.width(head_dim), layout.v.width(head_dim))
        sizes = [math.prod(shape(width)) for width in widths]
        self.kv_cache = _held_zeros((sum(sizes),), torch.uint8, runtime_device)
        self.kv_views = tuple(self.kv_cache[offset:offset + size].view(fmt.dtype).view(shape(width))
                              for fmt, width, size, offset in zip((layout.k, layout.v), widths, sizes, (0, sizes[0])))
        self.kv_cache_scales = _held_zeros((2, *shape(scale_elements)), torch.float16, runtime_device)
        asymmetric = [fmt.asymmetric for fmt in (layout.k, layout.v)]
        self.kv_cache_mins = _held_zeros((sum(asymmetric), *shape(scale_elements)), torch.float16, runtime_device) if any(asymmetric) else None
        mins = iter(self.kv_cache_mins) if self.kv_cache_mins is not None else None
        self.kv_min_views = tuple(next(mins) if flag else None for flag in asymmetric)
        if layout.overlay and getattr(self, "kv_overlay", None) is None:
            rows = config.max_num_seqs * layout.overlay_rows(self.block_size) + 1  # plus a scratch row for tokens without an overlay (PyTorch store path)
            self.kv_overlay = _held_zeros((2, layers, rows, num_kv_heads, head_dim), torch.int8, runtime_device)
            self.kv_overlay_scales = _held_zeros((2, layers, rows, num_kv_heads, scale_elements), torch.float16, runtime_device)

    def _allocate_index_pool(self, modules, runtime_device) -> None:
        """The paged cache of indexed attention (attention_indexed): a row per block of tokens, per layer."""
        indexed = [module for module in modules if hasattr(module, "index_pool")]
        if indexed:
            shape = (len(indexed), self.config.num_kvcache_blocks + 1, self.block_size // indexed[0].ratio, indexed[0].index_dim)  # one more page for writes that land nowhere
            self.kv_index_pool = _held_zeros(shape, torch.bfloat16, runtime_device)

    def _bind_kv_modules(self, modules) -> None:
        config, layout = self.config, self.kv_layout
        for layer_id, module in enumerate(modules):
            module.k_cache, module.v_cache = self.kv_views[0][layer_id], self.kv_views[1][layer_id]
            if hasattr(module, "index_pool"):
                module.index_pool = self.kv_index_pool[layer_id]
            if not config.kv_cache_int8:
                continue
            module.k_scale, module.v_scale = self.kv_cache_scales[0, layer_id], self.kv_cache_scales[1, layer_id]
            module.kv_layout = layout
            module.dense_prefill = bool(getattr(self.model, "_prompt_enhancer_dense_prefill", False))
            module.k_min = None if self.kv_min_views[0] is None else self.kv_min_views[0][layer_id]
            module.v_min = None if self.kv_min_views[1] is None else self.kv_min_views[1][layer_id]
            if layout.overlay:
                module.k_overlay, module.v_overlay = self.kv_overlay[0, layer_id], self.kv_overlay[1, layer_id]
                module.k_overlay_scale, module.v_overlay_scale = self.kv_overlay_scales[0, layer_id], self.kv_overlay_scales[1, layer_id]

    def kv_snapshot_items(self) -> dict:
        """name -> (tensor, page axis) of the paged cache tensors, for page-range snapshots."""
        items = {}
        if self.kv_layout is not None and self.kv_layout.mixed:
            items["k_body"], items["v_body"] = (self.kv_views[0], 1), (self.kv_views[1], 1)
        else:
            items["kv_cache"] = (self.kv_cache, 2)
        if getattr(self, "kv_cache_scales", None) is not None:
            items["kv_cache_scales"] = (self.kv_cache_scales, 2)
        if getattr(self, "kv_cache_mins", None) is not None:
            items["kv_cache_mins"] = (self.kv_cache_mins, 2)
        if getattr(self, "kv_index_pool", None) is not None:
            items["kv_index_pool"] = (self.kv_index_pool, 1)
        return items

    def snapshot_overlay(self, seq: Sequence) -> dict | None:
        if getattr(self, "kv_overlay", None) is None or seq.overlay_slot < 0:
            return None
        rows = self.kv_layout.overlay_rows(self.block_size)
        base = seq.overlay_slot * rows
        return {"data": transfer.move(self.kv_overlay[:, :, base:base + rows], "cpu"), "scales": transfer.move(self.kv_overlay_scales[:, :, base:base + rows], "cpu"), "ring_high": int(seq.ring_high),
                "sink_kept": int(seq.sink_kept), "ring_kept": tuple(seq.ring_kept), "rewind_windows": self.kv_layout.rewind_windows}

    def restore_overlay(self, seq: Sequence, saved: dict | None) -> None:
        """saved: a snapshot_overlay of the same layout (its ring holds the positions before its ring_high, or after a rewind the rows it kept)."""
        if saved is None or getattr(self, "kv_overlay", None) is None or seq.overlay_slot < 0:
            return
        rows = self.kv_layout.overlay_rows(self.block_size)
        base = seq.overlay_slot * rows
        if saved["data"].shape[2] != rows:
            raise RuntimeError(f"KV snapshot of another exact-token layout ({saved['data'].shape[2]} overlay rows, {rows} expected).")
        transfer.copy_(self.kv_overlay[:, :, base:base + rows], saved["data"])
        transfer.copy_(self.kv_overlay_scales[:, :, base:base + rows], saved["scales"])
        seq.ring_high, seq.sink_kept, seq.ring_kept = int(saved["ring_high"]), int(saved["sink_kept"]), tuple(saved["ring_kept"])

    def rewind_overlay(self, seq: Sequence, length: int) -> None:
        """A sequence cut back to its first length positions: the rows of the sink and of the ring that still hold kept positions stay exact (no later position wrote
        them); the next pass refills the others from the body (_fill_overlays_from_body), since the ring may hold positions of the discarded future."""
        layout = self.kv_layout
        if seq.ring_high and layout is not None and layout.overlay:
            sink = layout.sink_tokens(self.block_size)
            seq.sink_kept, seq.ring_kept = min(seq.ring_high, length, sink), (max(seq.ring_high - layout.slots, sink), min(seq.ring_high, length))
        else:  # a rewind before any pass refilled the overlays: what the last one kept
            seq.sink_kept, seq.ring_kept = min(seq.sink_kept, length), (seq.ring_kept[0], min(seq.ring_kept[1], length))
        seq.ring_high = 0

    def _fill_overlays_from_body(self, seq: Sequence, count: int) -> None:
        """The exact overlays of positions [0, count) that were cached from other sequences (prefix cache) or cut by a rewind: requantized from the body, except the rows
        a rewind kept (requantized, they would lose their Q8 precision)."""
        layout, page = self.kv_layout, self.block_size
        sink = layout.sink_tokens(page)
        ring = torch.arange(max(count - layout.slots, sink), count)
        low, high = seq.ring_kept
        positions = torch.cat((torch.arange(min(seq.sink_kept, count, sink), min(count, sink)), ring[(ring < low) | (ring >= high)]))
        seq.ring_high, seq.sink_kept, seq.ring_kept = max(seq.ring_high, count), 0, (0, 0)
        if positions.numel() == 0:
            return
        device = self.kv_overlay.device
        table = torch.tensor(seq.block_table, dtype=torch.long)
        pages, slots = table[positions // page].to(device), (positions % page).to(device)
        rows = (seq.overlay_slot * layout.overlay_rows(page) + torch.where(positions < sink, positions, sink + (positions & (layout.slots - 1)))).to(device)
        for component, fmt in enumerate((layout.k, layout.v)):
            mins = self.kv_min_views[component]
            values = kvf.dequantize_heads(self.kv_views[component][:, pages, slots], self.kv_cache_scales[component][:, pages, slots], None if mins is None else mins[:, pages, slots], fmt)
            data, scale, _ = kvf.quantize_heads(values, kvf.Q8)
            self.kv_overlay[component][:, rows] = data
            self.kv_overlay_scales[component][:, rows] = scale

    def _fill_overlay_buffers(self, seq: Sequence, start: int, count: int) -> bool:
        """The overlay rows of positions [start, start + count) of one sequence into the pinned speculative buffers, its base and ring start
        into the first decode buffers; False without overlays."""
        layout = self.kv_layout
        if layout is None or not layout.overlay:
            return False
        page = self.block_size
        base = seq.overlay_slot * layout.overlay_rows(page) if seq.overlay_slot >= 0 and seq.block_table else -1
        if base >= 0 and seq.ring_high < start:
            self._fill_overlays_from_body(seq, start)
        buffer = self._cpu_speculative_overlay_mapping
        for index in range(count):
            buffer[index] = base + layout.overlay_row(start + index, page) if base >= 0 else -1
        seq.ring_high = max(seq.ring_high, start + count)
        self._cpu_overlay_base[0] = base
        self._cpu_ring_start[0] = layout.ring_start(seq.ring_high, page)
        return True

    def _overlay_context(self, seqs: list[Sequence], ranges: list[tuple[int, int]]):
        """(overlay_mapping, overlay_base, ring_start) tensors of a pass writing the positions [start, end) of each sequence; Nones without
        overlays. Advances each sequence's ring_high."""
        layout = self.kv_layout
        if layout is None or not layout.overlay:
            return None, None, None
        page = self.block_size
        rows, sink = layout.overlay_rows(page), layout.sink_tokens(page)
        mapping, bases, starts = [], [], []
        for seq, (start, end) in zip(seqs, ranges):
            base = seq.overlay_slot * rows if seq.overlay_slot >= 0 and seq.block_table else -1
            if base >= 0:
                if seq.ring_high < start:
                    self._fill_overlays_from_body(seq, start)
                positions = torch.arange(start, end, dtype=torch.int32)
                targets = base + torch.where(positions < sink, positions, sink + (positions & (layout.slots - 1)))
                # A pass stored whole: a ring row that a later position of the pass writes again is not written (one writer per row; these positions are read from the
                # body). Row rings store a long prompt pass a launch at a time (IndexedAttention._staged), each row read before a later launch overwrites it.
                mapping.append(targets if layout.ring_slots else torch.where((positions >= sink) & (positions < end - layout.slots), -1, targets))
                seq.ring_high = max(seq.ring_high, end)
            else:
                mapping.append(torch.full((end - start,), -1, dtype=torch.int32))
            bases.append(base)
            starts.append(layout.ring_start(seq.ring_high, page))
        return (self._to_runtime_device(torch.cat(mapping)), self._to_runtime_device(torch.tensor(bases, dtype=torch.int32)), self._to_runtime_device(torch.tensor(starts, dtype=torch.int32)))

    def allocate_kv_cache(self, generation_tokens=None):
        config = self.config
        hf_config = config.hf_config
        runtime_device = self._get_runtime_device()
        is_cuda_runtime = runtime_device.type == "cuda"
        num_kv_heads = hf_config.num_key_value_heads
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        if config.kv_cache_int8 and head_dim % 32:
            raise RuntimeError(f"INT8 KV cache requires a head dimension divisible by 32; got {head_dim}.")
        kv_cache_modules = self._get_kv_cache_modules()
        kv_cache_layer_count = len(kv_cache_modules)
        scale_elements = head_dim // 32 if config.kv_cache_int8 else 0
        block_bytes = kvf.paged_kv_bytes(kv_cache_layer_count, num_kv_heads, head_dim, self.block_size, self.kv_layout if config.kv_cache_int8 else None, dtype_bytes=self.dtype.itemsize, overlays=False)

        # Default consumers reserve the full limit; token generators can opt into growth.
        cache_length = config.max_model_len
        if config.kv_cache_initial_tokens:
            self._kv_cache_generation_tokens = min(config.kv_cache_initial_tokens, config.kv_cache_max_tokens) if generation_tokens is None else generation_tokens
            cache_length = config.kv_cache_prompt_tokens + self._kv_cache_generation_tokens
        required_blocks_per_seq = (cache_length + self.block_size - 1) // self.block_size
        required_total_blocks = required_blocks_per_seq * max(1, config.max_num_seqs)
        config.num_kvcache_blocks = max(1, int(required_total_blocks))
        required_kv_bytes = config.num_kvcache_blocks * block_bytes
        # MMGP mode: the blocks kept in VRAM by the dynamic preload leave room for the cache when the allocator needs it
        if is_cuda_runtime and not self.mmgp:
            free, total = torch.cuda.mem_get_info()
            current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
            target_total_usage = total * config.gpu_memory_utilization
            allowed_kv_bytes = max(0, target_total_usage - current)
            if required_kv_bytes > allowed_kv_bytes:
                raise RuntimeError(
                    f"Insufficient GPU memory for strict KV cache sizing under gpu_memory_utilization={config.gpu_memory_utilization:.2f}. "
                    f"Required KV: {required_kv_bytes / 1024**3:.2f} GB "
                    f"(blocks={config.num_kvcache_blocks}, block={block_bytes / 1024**2:.2f} MB), "
                    f"Allowed by limit: {allowed_kv_bytes / 1024**3:.2f} GB, "
                    f"Free: {free / 1024**3:.2f} GB, Current: {current / 1024**3:.2f} GB, "
                    f"Requested max_model_len={config.max_model_len}, max_num_seqs={config.max_num_seqs}."
                )
        try:
            self._allocate_kv_tensors(kv_cache_layer_count, num_kv_heads, head_dim, scale_elements, runtime_device)
            self._allocate_index_pool(kv_cache_modules, runtime_device)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                extra = ""
                if is_cuda_runtime:
                    free_now, total_now = torch.cuda.mem_get_info()
                    extra = f" Current free VRAM: {free_now / 1024**3:.2f} GB / {total_now / 1024**3:.2f} GB total."
                raise RuntimeError(
                    f"Failed to allocate strict KV cache ({required_kv_bytes / 1024**3:.2f} GB) for "
                    f"max_model_len={config.max_model_len}, max_num_seqs={config.max_num_seqs} on {runtime_device}.{extra}"
                ) from exc
            raise
        self._bind_kv_modules(kv_cache_modules)

        if config.kv_cache_initial_tokens and generation_tokens is None:
            from tqdm import tqdm
            tqdm.write(f"[LM Engine] KV cache: {self._kv_cache_generation_tokens}/{config.kv_cache_max_tokens} generation tokens + {config.kv_cache_prompt_tokens} prompt tokens per branch; {config.num_kvcache_blocks} pages ({required_kv_bytes / 1024**2:.1f} MiB).")

    @torch.inference_mode()
    def grow_kv_cache(self, minimum_blocks, preserve_ranges=None):
        from shared.llm_engines.snapshot_cache import restore_cache, snapshot_cache
        config = self.config
        old_tokens = tokens = self._kv_cache_generation_tokens
        blocks = config.num_kvcache_blocks
        while blocks < minimum_blocks and tokens < config.kv_cache_max_tokens:
            tokens = min((tokens * 3 + 1) // 2, config.kv_cache_max_tokens)
            blocks = ((config.kv_cache_prompt_tokens + tokens + self.block_size - 1) // self.block_size) * config.max_num_seqs
        if blocks < minimum_blocks:
            raise RuntimeError("KV cache growth would exceed the request's maximum token budget.")
        if self._get_runtime_device().type == "cuda":
            torch.cuda.synchronize()
        managed_graphs = getattr(self, "mmgp_graphs", False) and not self.enforce_eager
        if managed_graphs:
            cuda_graphs.release_state(self.model, "lmgp")  # no replay may read the previous page addresses
        if not self.enforce_eager:
            self.clear_graph_cache()
            if not managed_graphs:
                self.graphs.clear()
                self.graph_vars.clear()
                self.graph_pool = None
        # Stage live pages in RAM before allocating their larger GPU replacement (the exact overlays are not paged and stay in place).
        page_tensors = _kv_page_tensors(self)
        staged = [snapshot_cache(tensor, [(0, tensor.shape[axis])] if preserve_ranges is None else preserve_ranges, axis=axis)
                  for _name, tensor, axis in page_tensors]
        for module in self._get_kv_cache_modules():
            module.k_cache = module.v_cache = torch.empty(0, device="cpu")
            if hasattr(module, "index_pool"):
                module.index_pool = None
            if config.kv_cache_int8:
                module.k_scale = module.v_scale = torch.empty(0, device="cpu")
                module.k_min = module.v_min = None
        for name in {name for name, _tensor, _axis in page_tensors}:
            delattr(self, name)
        # Drop the old storage before requesting the larger one. Both the list and the asymmetric
        # minimum views would keep the previous held buffers live across this allocation.
        del page_tensors
        self.kv_views = self.kv_min_views = None
        self.allocate_kv_cache(tokens)
        # MMGP's block tables already cover max_model_len. Reuse the step buffers and let
        # MMGP record the next real call. Dummy passes would advance live recurrent state.
        if not self.enforce_eager and not managed_graphs:
            # Capture writes dummy KV slots. Restore live pages only AFTER capture.
            self.capture_cudagraph()
        for (_name, tensor, _axis), saved in zip(_kv_page_tensors(self), staged):
            restore_cache(tensor, saved)
        del staged
        if managed_graphs:
            self._register_graph_state()
        self._runtime_signature = self._get_graph_capture_signature()
        from tqdm import tqdm
        tqdm.write(f"[LM Engine] KV cache grew: {old_tokens} -> {tokens}/{config.kv_cache_max_tokens} generation tokens per branch; {config.num_kvcache_blocks} pages.")
        return config.num_kvcache_blocks

    def prepare_block_tables(self, seqs: list[Sequence]):
        bs = len(seqs)
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = self._cpu_block_tables[:bs, :max_len]
        block_tables.fill_(-1)
        for row, seq in enumerate(seqs):
            if not seq.block_table:
                continue
            block_tables[row, :len(seq.block_table)] = torch.tensor(seq.block_table, dtype=torch.int32, device="cpu")
        return self._to_runtime_device(block_tables)

    def prepare_prefill(self, seqs: list[Sequence]):
        use_prompt_embeds = any(getattr(seq, "prompt_embeds", None) is not None for seq in seqs)
        if use_prompt_embeds and not all(getattr(seq, "prompt_embeds", None) is not None for seq in seqs):
            raise RuntimeError("Mixed embedded/non-embedded prefill batches are not supported.")
        input_ids = []
        positions = []
        prompt_embeds = []
        prompt_position_ids = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        has_previous_state = any(int(getattr(seq, "num_cached_tokens", 0) or 0) > 0 for seq in seqs)
        if has_previous_state and getattr(self.model, "_lm_engine_adaptive_experts", False):
            # the suffix of a live context (a turn): its working storage exists, so the experts are placed in VRAM first when the model has just come back, and the pass is
            # computed as when the model stays loaded (a first prompt keeps its measuring pass: the placement follows it)
            from mmgp import runtime
            runtime.ensure_loaded(self.model)  # (its blocks first: the placement waits for them, and a pass replayed as a kept graph would then run before it)
            runtime.place_experts(self.model)
        for seq in seqs:
            seqlen = len(seq)
            input_ids.extend(seq[seq.num_cached_tokens:])
            seqlen_q = seqlen - seq.num_cached_tokens
            seqlen_k = seqlen
            if use_prompt_embeds:
                seq_prompt_embeds = getattr(seq, "prompt_embeds", None)
                seq_position_ids = getattr(seq, "prompt_position_ids", None)
                if seq_prompt_embeds is None or seq_position_ids is None:
                    raise RuntimeError("Embedded prefill requires both prompt_embeds and prompt_position_ids.")
                seq_prompt_embeds = seq_prompt_embeds[seq.num_cached_tokens:seqlen]
                if seq_prompt_embeds.ndim != 2 or seq_prompt_embeds.shape[0] != seqlen_q:
                    raise RuntimeError("Embedded prefill prompt_embeds shape does not match uncached prompt length.")
                if seq_position_ids.ndim == 3:
                    seq_position_ids = seq_position_ids[:, 0]
                if seq_position_ids.ndim != 2 or seq_position_ids.shape[0] != 3:
                    raise RuntimeError("Embedded prefill prompt_position_ids must have shape [3, seq_len].")
                seq_position_ids = seq_position_ids[:, seq.num_cached_tokens:seqlen]
                if seq_position_ids.shape[1] != seqlen_q:
                    raise RuntimeError("Embedded prefill prompt_position_ids shape does not match uncached prompt length.")
                prompt_embeds.append(seq_prompt_embeds)
                prompt_position_ids.append(seq_position_ids)
            else:
                positions.extend(list(range(seq.num_cached_tokens, seqlen)))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup: no blocks allocated yet
                slot_mapping.extend([-1] * seqlen_q)
                continue
            cached_tokens = max(0, int(seq.num_cached_tokens or 0))
            cached_partial_tokens = cached_tokens % self.block_size
            for i in range(seq.num_cached_blocks, seq.num_blocks):
                start = seq.block_table[i] * self.block_size
                if i == seq.num_cached_blocks and cached_partial_tokens > 0:
                    start += cached_partial_tokens
                if i != seq.num_blocks - 1:
                    end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    end = seq.block_table[i] * self.block_size + seq.last_block_num_tokens
                if end > start:
                    slot_mapping.extend(list(range(start, end)))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1] or getattr(self.model, "_lm_engine_prefill_block_tables", False):    # prefix cache, or a model reading the cache in every pass
            block_tables = self.prepare_block_tables(seqs)
        overlay_mapping, overlay_base, ring_start = self._overlay_context(seqs, [(seq.num_cached_tokens, len(seq)) for seq in seqs])
        if self._prefill_copied is not None:
            self._prefill_copied.synchronize()  # the previous prefill's copies have read the buffers refilled below
        staged = lambda buffer, values: self._to_runtime_device(buffer[:len(values)].copy_(torch.tensor(values, dtype=buffer.dtype)))
        if use_prompt_embeds:
            input_ids = staged(self._cpu_prefill_input_ids, input_ids) if getattr(self.model, "_lm_engine_ids_with_embeds", False) else None
            positions = self._to_runtime_device(torch.cat(prompt_position_ids, dim=1).unsqueeze(1).contiguous())
            inputs_embeds = self._to_runtime_device(torch.cat(prompt_embeds, dim=0).unsqueeze(0).contiguous())
        else:
            input_ids = staged(self._cpu_prefill_input_ids, input_ids)
            positions = staged(self._cpu_prefill_positions, positions)
            inputs_embeds = None
        cu_seqlens_q = staged(self._cpu_prefill_cu_seqlens, cu_seqlens_q)
        cu_seqlens_k = staged(self._cpu_prefill_cu_seqlens_k, cu_seqlens_k)
        slot_mapping = staged(self._cpu_prefill_slot_mapping, slot_mapping)
        self._prefill_copied = torch.cuda.current_stream().record_event() if self._pin_memory_enabled() else None
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables, has_previous_state=has_previous_state,
                    overlay_mapping=overlay_mapping, overlay_base=overlay_base, ring_start=ring_start)
        return input_ids, positions, inputs_embeds

    @torch.inference_mode()
    def prefill_only(self, seqs: list[Sequence]) -> None:
        self.ensure_runtime_ready()
        input_ids, positions, inputs_embeds = self.prepare_prefill(seqs)
        if self._prompt_graph_pass(input_ids, inputs_embeds) is None:  # (a short prompt pass replayed as a graph: its logits are not read here)
            self.run_model(input_ids, positions, True, inputs_embeds=inputs_embeds)
        for seq in seqs:
            seq.clear_prompt_data()
        reset_context()

    @torch.inference_mode()
    def _prefill_prefix_chunks(self, seq: Sequence, chunk_tokens: int) -> None:
        """Prefill all but the final chunk without sampling or retaining logits."""
        num_tokens = seq.num_tokens
        token_ids = seq.token_ids
        try:
            for chunk_end in range(seq.num_cached_tokens + chunk_tokens, num_tokens, chunk_tokens):
                seq.num_tokens = chunk_end
                seq.token_ids = token_ids[:chunk_end]
                input_ids, positions, inputs_embeds = self.prepare_prefill([seq])
                self.model(input_ids=input_ids, positions=positions, inputs_embeds=inputs_embeds)
                seq.num_cached_tokens = chunk_end
                reset_context()
        finally:
            seq.num_tokens = num_tokens
            seq.token_ids = token_ids

    def _single_decode_supported(self) -> bool:
        if self._single_decode is None:
            from shared.kernels import host_doorbell
            self._single_decode = _TRITON and self.mmgp_graphs and not self.enforce_eager and self.graph_vars["input_ids"].shape[0] == 1 and host_doorbell.supported(self._get_runtime_device())
        return self._single_decode

    def _prepare_single_decode(self, seq: Sequence):
        """One sequence in MMGP graphs: its values are written where a kernel reads them for the buffers the graphs read, which keep them between passes; no tensor is made and the page table goes only when it changed.
        The GPU waits for this between two passes, while what the host does after the launch costs it nothing."""
        graph_vars, length = self.graph_vars, len(seq)
        prefetch = getattr(self.model, "lm_engine_prefetch", None)
        if prefetch is not None:
            prefetch(seq.token_ids, length - 1)
        words = self._decode_words
        if words is None:
            from mmgp import mapped
            host, gpu = mapped.empty(8 * 8, self._get_runtime_device(), "lm")
            words = self._decode_words = host.view(torch.int64).numpy()
            self._decode_words_gpu = gpu.view(torch.int64)
        words[0], words[1], words[2], words[3] = seq.last_token, length - 1 + int(getattr(seq, "position_offset", 0) or 0), seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1, length
        layout = self.kv_layout
        if layout is not None and layout.overlay:
            base = seq.overlay_slot * layout.overlay_rows(self.block_size) if seq.overlay_slot >= 0 else -1
            if base >= 0 and seq.ring_high < length - 1:
                self._fill_overlays_from_body(seq, length - 1)
            seq.ring_high = max(seq.ring_high, length)
            words[4], words[5], words[6] = base + layout.overlay_row(length - 1, self.block_size) if base >= 0 else -1, base, layout.ring_start(seq.ring_high, self.block_size)
        else:
            words[4], words[5], words[6] = -1, -1, 1 << 30
        from ..layers.decode_context import load_decode_context
        if not self._step_now:  # (the step graph loads them itself)
            load_decode_context(self._decode_words_gpu, graph_vars["input_ids"], graph_vars["positions"], graph_vars["slot_mapping"], graph_vars["context_lens"], graph_vars["overlay_mapping"], graph_vars["overlay_base"], graph_vars["ring_start"])
        block_tables = graph_vars["block_tables"]
        if graph_vars.get("decode_block_table") != seq.block_table:
            count = len(seq.block_table)
            self._cpu_block_tables[0, :count] = torch.tensor(seq.block_table, dtype=torch.int32, device="cpu")
            block_tables.fill_(-1)
            block_tables[:, :count].copy_(self._cpu_block_tables[:1, :count], non_blocking=True)
            graph_vars["decode_block_table"] = list(seq.block_table)
        set_context(False, slot_mapping=graph_vars["slot_mapping"], context_lens=graph_vars["context_lens"], block_tables=block_tables, overlay_mapping=graph_vars["overlay_mapping"], overlay_base=graph_vars["overlay_base"], ring_start=graph_vars["ring_start"])
        return graph_vars["input_ids"], graph_vars["positions"]

    def prepare_decode(self, seqs: list[Sequence]):
        """Optimized decode preparation using pre-allocated buffers."""
        if _SINGLE_DECODE and len(seqs) == 1 and self._single_decode_supported():
            return self._prepare_single_decode(seqs[0])
        bs = len(seqs)
        
        # Use pre-allocated CPU buffers
        for i, seq in enumerate(seqs):
            self._cpu_input_ids[i] = seq.last_token
            self._cpu_positions[i] = len(seq) - 1 + int(getattr(seq, "position_offset", 0) or 0)
            self._cpu_context_lens[i] = len(seq)
            self._cpu_slot_mapping[i] = seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
        layout = self.kv_layout
        overlay = layout is not None and layout.overlay
        if overlay:
            rows = layout.overlay_rows(self.block_size)
            for i, seq in enumerate(seqs):
                base = seq.overlay_slot * rows if seq.overlay_slot >= 0 else -1
                if base >= 0 and seq.ring_high < len(seq) - 1:
                    self._fill_overlays_from_body(seq, len(seq) - 1)
                seq.ring_high = max(seq.ring_high, len(seq))
                self._cpu_overlay_mapping[i] = base + layout.overlay_row(len(seq) - 1, self.block_size) if base >= 0 else -1
                self._cpu_overlay_base[i] = base
                self._cpu_ring_start[i] = layout.ring_start(seq.ring_high, self.block_size)
        
        # Transfer to the runtime device using sliced views
        input_ids = self._to_runtime_device(self._cpu_input_ids[:bs])
        positions = self._to_runtime_device(self._cpu_positions[:bs])
        slot_mapping = self._to_runtime_device(self._cpu_slot_mapping[:bs])
        context_lens = self._to_runtime_device(self._cpu_context_lens[:bs])
        block_tables = self.prepare_block_tables(seqs)
        overlay_tensors = (self._to_runtime_device(self._cpu_overlay_mapping[:bs]), self._to_runtime_device(self._cpu_overlay_base[:bs]), self._to_runtime_device(self._cpu_ring_start[:bs])) if overlay else (None, None, None)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables, overlay_mapping=overlay_tensors[0], overlay_base=overlay_tensors[1], ring_start=overlay_tensors[2])
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence], is_cfg_batch: bool = False):
        """Optimized sample preparation using pre-allocated buffers."""
        if _SINGLE_DECODE and len(seqs) == 1 and not is_cfg_batch:
            seq = seqs[0]
            key = (seq.temperature, seq.cfg_scale, seq.top_k, seq.top_p, seq.min_p, seq.repetition_penalty)
            if self._kept_sample_params is None or self._kept_sample_params[0] != key:
                self._kept_sample_params = None
                self._kept_sample_params = key, self._prepare_sample(seqs, is_cfg_batch)
            return self._kept_sample_params[1]
        return self._prepare_sample(seqs, is_cfg_batch)

    def _prepare_sample(self, seqs: list[Sequence], is_cfg_batch: bool = False):
        if is_cfg_batch:
            num_seqs = len(seqs) // 2
            target_seqs = seqs[:num_seqs]
        else:
            num_seqs = len(seqs)
            target_seqs = seqs
        
        # Fill pre-allocated CPU buffers
        top_ks_is_zero = True
        top_ps_is_one = True
        min_ps_is_zero = True
        repetition_penalties_is_one = True
        for i, seq in enumerate(target_seqs):
            self._cpu_temperatures[i] = seq.temperature
            self._cpu_cfg_scales[i] = seq.cfg_scale
            self._cpu_top_ks[i] = seq.top_k if seq.top_k is not None else 0
            if seq.top_k is not None and seq.top_k > 0:
                top_ks_is_zero = False
            self._cpu_top_ps[i] = seq.top_p if seq.top_p is not None else 1.0
            if seq.top_p is not None and seq.top_p != 1.0:
                top_ps_is_one = False
            self._cpu_min_ps[i] = seq.min_p if seq.min_p is not None else 0.0
            if seq.min_p is not None and seq.min_p > 0.0:
                min_ps_is_zero = False
            self._cpu_repetition_penalties[i] = seq.repetition_penalty if seq.repetition_penalty is not None else 1.0
            if seq.repetition_penalty is not None and seq.repetition_penalty != 1.0:
                repetition_penalties_is_one = False
        
        # Transfer to the runtime device using sliced views (single batched transfer)
        temperatures = self._to_runtime_device(self._cpu_temperatures[:num_seqs])
        cfg_scales = self._to_runtime_device(self._cpu_cfg_scales[:num_seqs])
        top_ks = self._to_runtime_device(self._cpu_top_ks[:num_seqs]) if not top_ks_is_zero else None
        top_ps = self._to_runtime_device(self._cpu_top_ps[:num_seqs]) if not top_ps_is_one else None
        min_ps = self._to_runtime_device(self._cpu_min_ps[:num_seqs]) if not min_ps_is_zero else None
        repetition_penalties = self._cpu_repetition_penalties[:num_seqs] if not repetition_penalties_is_one else None
        
        return temperatures, cfg_scales, top_ks, top_ps, min_ps, repetition_penalties

    def _sync_repetition_token_cache(self, seq: Sequence) -> dict:
        boundary = int(seq.repetition_penalty_start)
        completion_count = int(seq.num_tokens) - boundary
        cache = self._repetition_token_cache.get(seq.seq_id)
        rules = (id(seq.repetition_exempt_ids), id(seq.repetition_span_marks))
        if cache is None or cache["boundary"] != boundary or cache["synced_tokens"] > completion_count or cache["rules"] != rules:
            if cache is None and len(self._repetition_token_cache) >= max(1, int(self.config.max_num_seqs)) * 2:
                self._repetition_token_cache.pop(next(iter(self._repetition_token_cache)))
            if cache is None:
                cache = {"device_states": {}}
                self._repetition_token_cache[seq.seq_id] = cache
            cache.update(boundary=boundary, synced_tokens=0, seen=set(), token_ids=[], span=_OUTSIDE_SPANS, rules=rules)
            for state in cache["device_states"].values():
                state["count"] = 0
                state["cursor"] = 0
        new_tokens = seq.token_ids[boundary + cache["synced_tokens"]:boundary + completion_count]
        full_vocab_size = int(self.config.hf_config.vocab_size)
        exempt, marks, span = seq.repetition_exempt_ids or (), seq.repetition_span_marks, cache["span"]
        for token_id in new_tokens:
            token_id = int(token_id)
            inside = span != _OUTSIDE_SPANS
            if marks is not None and token_id in marks:
                span = _advance_spans(span, marks[token_id])
            if not inside and 0 <= token_id < full_vocab_size and token_id not in exempt and token_id not in cache["seen"]:
                cache["seen"].add(token_id)
                cache["token_ids"].append(token_id)
        cache["span"] = span
        cache["synced_tokens"] = completion_count
        return cache

    @staticmethod
    def _repetition_virtual_tokens(seq: Sequence, cache: dict, virtual_tokens, vocab_size: int) -> tuple[bool, list[int]]:
        """Whether the position after the drafted tokens lies inside a code, quote or backtick span (no penalty there), and the drafted tokens that
        count as repeated so far."""
        exempt, marks, span = seq.repetition_exempt_ids or (), seq.repetition_span_marks, cache["span"]
        extra_ids = []
        extra_seen = set()
        for token_id in virtual_tokens:
            token_id = int(token_id)
            inside = span != _OUTSIDE_SPANS
            if marks is not None and token_id in marks:
                span = _advance_spans(span, marks[token_id])
            if not inside and 0 <= token_id < vocab_size and token_id not in exempt and token_id not in cache["seen"] and token_id not in extra_seen:
                extra_seen.add(token_id)
                extra_ids.append(token_id)
        return span != _OUTSIDE_SPANS, extra_ids

    def _apply_repetition_penalty(self, seq: Sequence, logits: torch.Tensor, penalty: float, virtual_tokens=()) -> None:
        if penalty == 1.0:
            return
        vocab_size = int(logits.shape[-1])
        cache = self._sync_repetition_token_cache(seq)
        suspended, virtual_ids = self._repetition_virtual_tokens(seq, cache, virtual_tokens, vocab_size)
        if suspended:
            return
        device_key = (logits.device.type, logits.device.index, vocab_size)
        state = cache["device_states"].get(device_key)
        if state is None:
            capacity = int(self.config.max_model_len) + _REPETITION_INCREMENT_LIMIT
            state = {
                "indices": torch.empty(capacity, dtype=torch.long, device=logits.device),
                "values": torch.empty(capacity, dtype=logits.dtype, device=logits.device),
                "count": 0,
                "cursor": 0,
            }
            cache["device_states"][device_key] = state
        new_ids = [token_id for token_id in cache["token_ids"][state["cursor"]:] if token_id < vocab_size]
        state["cursor"] = len(cache["token_ids"])
        if len(new_ids) > _REPETITION_INCREMENT_LIMIT:
            valid_ids = [token_id for token_id in cache["token_ids"] if token_id < vocab_size]
            state["indices"][:len(valid_ids)].copy_(torch.tensor(valid_ids, dtype=torch.long, device=logits.device))
            state["count"] = len(valid_ids)
            new_ids = []
        apply_sparse_repetition_penalty_(logits, state["indices"], state["count"], new_ids, virtual_ids, penalty, state["values"], use_triton=self.use_triton_sampling)
        state["count"] += len(new_ids)

    @staticmethod
    def _speculative_logits_processor(seq: Sequence, predictive: bool):
        processor = seq.logits_processor
        if predictive and not seq.predictive_penalty and processor is not None and hasattr(processor, "_without_penalty"):
            processor = processor._without_penalty
        return processor

    def _apply_speculative_logit_rules(self, seq: Sequence, logits: torch.Tensor, repetition_penalty: float, virtual_tokens: list[int], vocab_size: int | None = None, predictive: bool = False) -> torch.Tensor:
        logits = logits.clone()
        logits_processor = self._speculative_logits_processor(seq, predictive)
        if predictive and not seq.predictive_penalty:
            repetition_penalty = 1.0
        supports_partial_vocab = getattr(logits_processor, "_supports_partial_vocab", False)
        if callable(supports_partial_vocab):
            supports_partial_vocab = supports_partial_vocab()
        if vocab_size is not None and logits_processor is not None and not supports_partial_vocab:
            expanded_logits = logits.new_full((int(self.config.hf_config.vocab_size),), float("-inf"))
            expanded_logits[:vocab_size].copy_(logits)
            logits = expanded_logits
            vocab_size = None
        self._apply_repetition_penalty(seq, logits, repetition_penalty, virtual_tokens)
        bias = self._get_logits_bias(seq, logits.unsqueeze(0))
        if bias is not None:
            if vocab_size is not None:
                bias = bias[..., :vocab_size]
            self._apply_logits_bias(logits, bias)
        if logits_processor is not None:
            logits = self._call_logits_processor(seq, logits_processor, logits.unsqueeze(0), virtual_tokens)[0]
        return logits

    def _sample_speculative_target(self, seq: Sequence, logits: torch.Tensor, sample_params, virtual_tokens: list[int], profile: dict | None = None, profile_role: str = "target") -> int:
        if seq.top_k == 1:
            repetition_penalties = sample_params[-1]
            penalty = 1.0 if repetition_penalties is None else float(repetition_penalties[0].item())
            logits = self._apply_speculative_logit_rules(seq, logits, penalty, virtual_tokens)
            token_id = int(torch.argmax(logits).item())
        else:
            token_id = self._sample_distribution(self._speculative_distribution(seq, logits, sample_params, virtual_tokens, profile=profile, profile_role=profile_role))
        if seq.logits_processor_update_state is not None:
            seq.logits_processor_update_state(token_id)
        return token_id

    def _speculative_distribution(self, seq: Sequence, logits: torch.Tensor, sample_params, virtual_tokens: list[int], vocab_size: int | None = None, predictive: bool = False, profile: dict | None = None, profile_role: str = "target", rules_applied: bool = False) -> torch.Tensor:
        temperatures, _cfg_scales, _top_ks, _top_ps, _min_ps, repetition_penalties = sample_params
        penalty = 1.0 if repetition_penalties is None else float(repetition_penalties[0].item())
        if not rules_applied:
            logits = self._apply_speculative_logit_rules(seq, logits, penalty, virtual_tokens, vocab_size, predictive=predictive)
        if (predictive and logits.is_cuda and self.use_triton_sampling and not self.enforce_eager
                and not getattr(self.model, "_block_draft", False)
                and not getattr(self, "_disable_mtp_gpu_draft", False)
                and seq.top_k != 1 and bounded_support(seq)):
            return draft_probabilities(self, seq, logits)
        logits = logits.float().div_(temperatures[0])
        top_k = int(seq.top_k) if seq.top_k is not None and 0 < int(seq.top_k) < logits.numel() else None
        top_p = float(seq.top_p) if seq.top_p is not None and 0.0 < float(seq.top_p) < 1.0 else None
        min_p = float(seq.min_p) if seq.min_p is not None and float(seq.min_p) > 0.0 else None
        if top_k is None and top_p is None and min_p is None:
            return torch.softmax(logits, dim=-1)
        if top_k is None:
            universe_logits = logits
            universe_ids = None
        else:
            threshold = torch.topk(logits, top_k).values[-1]
            universe_ids = torch.nonzero(logits >= threshold, as_tuple=False).flatten()
            universe_logits = logits[universe_ids]
        if self.enforce_eager or not logits.is_cuda or profile is not None:
            return self._filter_speculative_distribution(logits, universe_logits, universe_ids, top_p, min_p, profile, profile_role, predictive)
        # Retain compact candidates, including top-k ties. Sorting a padded full
        # vocabulary changes PyTorch's tie order at the nucleus cutoff.
        key = (logits.device, logits.numel(), universe_logits.numel(), universe_ids is None, top_p, min_p)
        state = self._speculative_sampling_graphs.pop(key, None)
        if state is None:
            if len(self._speculative_sampling_graphs) >= 8:
                self._speculative_sampling_graphs.pop(next(iter(self._speculative_sampling_graphs)))
            values = universe_logits.clone()
            ids = None if universe_ids is None else universe_ids.clone()
            self._filter_speculative_distribution(logits, values, ids, top_p, min_p)
            graph, probabilities = capture_sampling_graph(self, lambda: self._filter_speculative_distribution(logits, values, ids, top_p, min_p))
            state = graph, values, ids, probabilities
        self._speculative_sampling_graphs[key] = state
        graph, values, ids, probabilities = state
        values.copy_(universe_logits)
        if ids is not None:
            ids.copy_(universe_ids)
        graph.replay()
        # Draft distributions remain live while later drafts use the same graph.
        return probabilities.clone()

    def _filter_speculative_distribution(self, logits: torch.Tensor, universe_logits: torch.Tensor, universe_ids: torch.Tensor | None, top_p: float | None, min_p: float | None, profile: dict | None = None, profile_role: str = "target", predictive: bool = False) -> torch.Tensor:
        log_normalizer = torch.logsumexp(universe_logits, dim=0) if top_p is not None else None
        candidate_logits = apply_min_p_mask_(universe_logits, min_p, use_triton=self.use_triton_sampling) if min_p is not None else universe_logits
        candidate_ids = universe_ids
        distribution_index = None
        if profile is not None:
            distribution_index = len(profile["distributions"])
            if distribution_index < profile["slot"]["distribution_counts"].size(0):
                profile["distributions"].append({"role": profile_role, "predictive": bool(predictive), "vocab": int(logits.numel()), "top_p": top_p, "min_p": min_p})
                min_p_survivors = profile["slot"]["distribution_counts"][distribution_index, 0]
                if min_p is None:
                    min_p_survivors.fill_(candidate_logits.numel())
                else:
                    torch.sum(torch.isfinite(candidate_logits), dim=(0,), out=min_p_survivors)
            else:
                distribution_index = None
        if top_p is not None:
            excluded_mass = 1.0 - torch.exp(candidate_logits - log_normalizer).sum()
            candidate_logits, order = torch.sort(candidate_logits)
            candidate_ids = order if candidate_ids is None else candidate_ids[order]
            keep = excluded_mass + torch.exp(candidate_logits - log_normalizer).cumsum(dim=0) > 1.0 - top_p
            candidate_logits[:-1].masked_fill_(~keep[:-1], float("-inf"))
            if distribution_index is not None:
                torch.sum(torch.isfinite(candidate_logits), dim=(0,), out=profile["slot"]["distribution_counts"][distribution_index, 1])
                profile["slot"]["distribution_masses"][distribution_index].copy_(excluded_mass)
        elif candidate_ids is None:
            if distribution_index is not None:
                profile["slot"]["distribution_counts"][distribution_index, 1].fill_(candidate_logits.numel())
                profile["slot"]["distribution_masses"][distribution_index].zero_()
            return torch.softmax(candidate_logits, dim=-1)
        elif distribution_index is not None:
            profile["slot"]["distribution_counts"][distribution_index, 1].fill_(candidate_logits.numel())
            profile["slot"]["distribution_masses"][distribution_index].zero_()
        probabilities = torch.zeros_like(logits)
        probabilities.scatter_(0, candidate_ids, torch.softmax(candidate_logits, dim=-1))
        return probabilities

    def _sample_distribution_tensor(self, probabilities: torch.Tensor) -> torch.Tensor:
        noise = torch.empty_like(probabilities).exponential_(1, generator=self._sampling_generator).clamp_min_(1e-10)
        return probabilities.div(noise).argmax()

    def _sample_distribution(self, probabilities: torch.Tensor) -> int:
        return int(self._sample_distribution_tensor(probabilities).item())

    def _fold_speculative_state(self, processed_tokens: int, verified_tokens: int) -> None:
        """The commit of the layers whose verification left their states as they were: the records of the processed rows folded into them, in one launch."""
        from ..models import gdn_ref
        control, graph, side = self.model._gdn_ref_control, self.speculative_commit_graphs.get(("fold", verified_tokens)), getattr(self, "_commit_stream", None)
        main = torch.cuda.current_stream(control.device)
        with torch.cuda.stream(main if side is None else side):
            control[2] = processed_tokens
            if graph is not None:
                graph.replay()
            else:
                gdn_ref.fold(self.model, verified_tokens)
        if side is not None:
            main.wait_stream(side)

    def _commit_speculative_target_state(self, processed_tokens: int, verified_tokens: int) -> None:
        if verified_tokens > self._max_speculative_draft_tokens + 1:  # a wide copy window: the model takes its accepted rows into its states itself (_wide_ready)
            self.model.lm_engine_commit_wide(int(processed_tokens), int(verified_tokens))
            return
        if self._speculative_fold:
            self._fold_speculative_state(int(processed_tokens), int(verified_tokens))
        if processed_tokens == verified_tokens or not self._speculative_commit_destinations and not self._speculative_replay_modules:
            return  # (a model whose state is kept by position has nothing to commit: its rejected rows are overwritten)
        graph = self.speculative_commit_graphs.get(int(processed_tokens))
        side = getattr(self, "_commit_stream", None)  # a runner whose stream is busy with passes launched ahead: the commit runs beside them (the next pass waits for it)
        if graph is not None and side is not None:
            main = torch.cuda.current_stream(side.device)
            with torch.cuda.stream(side):
                graph.replay()
            main.wait_stream(side)
        elif graph is not None:
            graph.replay()
        else:
            self._commit_speculative_target_state_eager(int(processed_tokens))

    def _commit_speculative_target_state_eager(self, processed_tokens: int) -> None:
        torch._foreach_copy_(self._speculative_commit_destinations, self._speculative_commit_sources[processed_tokens])
        for module in self._speculative_replay_modules:
            module.replay_speculative_state(processed_tokens)

    def _store_speculative_pending(self, seq: Sequence, target_logits: torch.Tensor, hidden_states: torch.Tensor, positions: torch.Tensor) -> None:
        self._speculative_drafts.pop(seq.seq_id, None)
        pending_position = positions[0, 0, -1:] if positions.ndim == 3 else positions[-1:]
        self._speculative_pending[seq.seq_id] = {
            "target_logits": target_logits.detach().clone(),
            "hidden_states": hidden_states[:, -1:].detach().clone(),
            "positions": pending_position.detach().clone(),
        }

    def _prefill_chunk(self, tokens: int) -> int:
        """The tokens of a prompt of this length read together: the model's choice (by the free VRAM), or its fixed chunks, 0: no chunks."""
        choose = getattr(self.model, "lm_engine_prefill_chunk", None)
        return choose(tokens) if choose is not None else int(getattr(self.model, "_prefill_chunk_tokens", 0))

    def _prime_mtp_context(self, seq: Sequence) -> None:
        chunk_tokens = self._prefill_chunk(len(seq))
        if chunk_tokens and (seq.prompt_embeds is not None or getattr(self.model, "_lm_engine_prefill_block_tables", False)) and len(seq) > chunk_tokens:
            self._prime_embedded_mtp_chunks(seq, chunk_tokens)
            return
        self.model.mtp.reset_sequence_state()
        input_ids, positions, inputs_embeds = self.prepare_prefill([seq])
        hidden_states = self.model(input_ids=input_ids, positions=positions, inputs_embeds=inputs_embeds)
        self._prepare_speculative_graph_state()  # the prefill made the weights resident: the state replay may have replaced snapshots
        target_logits = self.model.compute_logits(hidden_states)[0]
        if len(seq) > 1:
            shifted_ids = torch.tensor(seq.token_ids[1:], dtype=torch.long, device=hidden_states.device).unsqueeze(0)
            shifted_embeds = None if inputs_embeds is None else inputs_embeds[:, 1:]
            mtp_positions = positions[..., :-1] if positions.ndim == 3 else positions[:-1]
            self.model.mtp(shifted_ids, mtp_positions, hidden_states[:, :-1], inputs_embeds=shifted_embeds, compute_logits=False)
        self._store_speculative_pending(seq, target_logits, hidden_states, positions)
        seq.clear_prompt_data()
        reset_context()
        self.speculative_stats["target_passes"] += 1

    def _prime_embedded_mtp_chunks(self, seq: Sequence, chunk_tokens: int) -> None:
        self.model.mtp.reset_sequence_state()
        self._prepare_speculative_graph_state()
        token_ids = seq.token_ids
        num_tokens = seq.num_tokens
        previous_hidden = previous_positions = None
        try:
            for start in range(0, num_tokens, chunk_tokens):
                end = min(start + chunk_tokens, num_tokens)
                seq.token_ids = token_ids[:end]
                seq.num_tokens = end
                seq.num_cached_tokens = start
                input_ids, positions, inputs_embeds = self.prepare_prefill([seq])
                hidden_states = self.model(input_ids=input_ids, positions=positions, inputs_embeds=inputs_embeds)
                if previous_hidden is None:
                    mtp_hidden = hidden_states[:, :-1]
                    mtp_positions = positions[..., :-1]
                    mtp_embeds = None if inputs_embeds is None else inputs_embeds[:, 1:]
                    shifted_ids = token_ids[start + 1:end]
                else:
                    # Carry the preceding target hidden state and its full 3D position.
                    # Pair each target state with the next token's visual embedding.
                    mtp_hidden = torch.cat((previous_hidden, hidden_states[:, :-1]), dim=1)
                    mtp_positions = torch.cat((previous_positions, positions[..., :-1]), dim=-1)
                    mtp_embeds = inputs_embeds
                    shifted_ids = token_ids[start:end]
                if shifted_ids:
                    shifted_ids = torch.tensor(shifted_ids, dtype=torch.long, device=hidden_states.device).unsqueeze(0)
                    self.model.mtp(shifted_ids, mtp_positions, mtp_hidden, inputs_embeds=mtp_embeds, compute_logits=False)
                previous_hidden = hidden_states[:, -1:].clone()
                previous_positions = positions[..., -1:].clone()
                reset_context()
            self._store_speculative_pending(seq, self.model.compute_logits(hidden_states[:, -1:])[0], hidden_states, positions)
            seq.clear_prompt_data()
            self.speculative_stats["target_passes"] += 1
        finally:
            seq.token_ids = token_ids
            seq.num_tokens = num_tokens
            reset_context()

    @torch.inference_mode()
    def prefill_mtp_only(self, seqs: list[Sequence]) -> None:
        self.ensure_runtime_ready()
        self._prime_mtp_context(seqs[0])

    @torch.inference_mode()
    def prefill_mtp_suffix(self, seqs: list[Sequence], previous_token_count: int) -> None:
        self.ensure_runtime_ready()
        seq = seqs[0]
        previous_token_count = int(previous_token_count)
        previous_pending = self._speculative_pending.pop(seq.seq_id, None)
        seq.num_cached_tokens = previous_token_count if previous_pending is not None else previous_token_count - 1
        input_ids, positions, inputs_embeds = self.prepare_prefill([seq])
        hidden_states = self._prompt_graph_pass(input_ids, inputs_embeds)
        if hidden_states is None:
            hidden_states = self.model(input_ids=input_ids, positions=positions, inputs_embeds=inputs_embeds)
        target_logits = self.model.compute_logits(hidden_states)[0]
        suffix_ids = torch.tensor(seq.token_ids[previous_token_count:], dtype=torch.long, device=hidden_states.device).unsqueeze(0)
        if previous_pending is None:
            mtp_hidden = hidden_states[:, :-1]
            mtp_positions = positions[:-1]
        else:
            mtp_hidden = torch.cat((previous_pending["hidden_states"], hidden_states[:, :-1]), dim=1)
            mtp_positions = torch.cat((previous_pending["positions"], positions[:-1]), dim=0)
        self.model.mtp(suffix_ids, mtp_positions, mtp_hidden, compute_logits=False)
        self._store_speculative_pending(seq, target_logits, hidden_states, positions)
        seq.clear_prompt_data()
        reset_context()
        self.speculative_stats["target_passes"] += 1

    def snapshot_speculative_state(self, seq_id: int, previous: dict | None = None, reuse_tokens: int = 0) -> dict:
        pending = self._speculative_pending.get(seq_id)
        draft = self._speculative_drafts.get(seq_id)
        return {
            "mtp_cache": self.model.mtp.snapshot_sequence_state(previous=None if previous is None else previous["mtp_cache"], reuse_tokens=reuse_tokens),
            "draft": None if draft is None else {name: tensor.detach().as_subclass(torch.Tensor).to("cpu", copy=True) for name, tensor in draft.items()},
            "pending": None if pending is None else {name: tensor.detach().as_subclass(torch.Tensor).to("cpu", copy=True) for name, tensor in pending.items()},
        }

    def restore_speculative_state(self, seq_id: int, snapshot: dict) -> None:
        self.model.mtp.restore_sequence_state(snapshot["mtp_cache"])
        self._speculative_drafts.clear()
        self._speculative_pending.clear()
        device = self._get_runtime_device()
        draft = snapshot.get("draft")
        if draft is not None:
            self._speculative_drafts[seq_id] = {name: tensor.to(device=device) for name, tensor in draft.items()}
        pending = snapshot.get("pending")
        if pending is not None:
            self._speculative_pending[seq_id] = {name: tensor.to(device=device) for name, tensor in pending.items()}

    def snapshot_speculative_rewind_state(self, seq_id: int) -> dict:
        pending = self._speculative_pending.get(seq_id)
        draft = self._speculative_drafts.get(seq_id)
        return {
            "mtp_cache_length": self.model.mtp.get_cache_length(),
            "draft": None if draft is None else {name: tensor.detach().as_subclass(torch.Tensor).to("cpu", copy=True) for name, tensor in draft.items()},
            "pending": None if pending is None else {name: tensor.detach().as_subclass(torch.Tensor).to("cpu", copy=True) for name, tensor in pending.items()},
        }

    def restore_speculative_rewind_state(self, seq_id: int, snapshot: dict) -> None:
        self.model.mtp.truncate_cache(int(snapshot["mtp_cache_length"]))
        self._speculative_drafts.clear()
        self._speculative_pending.clear()
        device = self._get_runtime_device()
        draft = snapshot.get("draft")
        if draft is not None:
            self._speculative_drafts[seq_id] = {name: tensor.to(device=device) for name, tensor in draft.items()}
        pending = snapshot.get("pending")
        if pending is not None:
            self._speculative_pending[seq_id] = {name: tensor.to(device=device) for name, tensor in pending.items()}

    def _prepare_speculative_verify(self, seq: Sequence, draft_tokens: list[int] | torch.Tensor):
        verify_length = len(draft_tokens) + 1
        prefetch = getattr(self.model, "lm_engine_prefetch", None) if _SINGLE_DECODE and not torch.is_tensor(draft_tokens) else None
        if prefetch is not None:
            prefetch([*seq.token_ids[-8:], *draft_tokens], min(len(seq.token_ids), 8) - 1, len(seq.token_ids) - min(len(seq.token_ids), 8))
        current_slot = seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
        start_position = len(seq) - 1 + int(getattr(seq, "position_offset", 0) or 0)
        if self.enforce_eager:
            if torch.is_tensor(draft_tokens):
                input_ids = torch.cat((torch.tensor([seq.last_token], dtype=torch.long, device=draft_tokens.device), draft_tokens))
            else:
                input_ids = torch.tensor([seq.last_token, *draft_tokens], dtype=torch.long, device=self._get_runtime_device())
            positions = torch.arange(start_position, start_position + verify_length, dtype=torch.long, device=self._get_runtime_device())
            slot_mapping = torch.arange(current_slot, current_slot + verify_length, dtype=torch.int32, device=self._get_runtime_device())
            cu_seqlens_q = torch.tensor([0, verify_length], dtype=torch.int32, device=self._get_runtime_device())
            cu_seqlens_k = torch.tensor([0, len(seq) + len(draft_tokens)], dtype=torch.int32, device=self._get_runtime_device())
            block_tables = self.prepare_block_tables([seq])
            overlay_mapping, overlay_base, ring_start = self._overlay_context([seq], [(len(seq) - 1, len(seq) - 1 + verify_length)])
        elif self._verify_now:
            graph_vars = self.speculative_graph_vars[verify_length]
            overlay_mapping, overlay_base, ring_start = graph_vars["overlay_mapping"], graph_vars["overlay_base"], graph_vars["ring_start"]
            words, on_device = self._verify_words, torch.is_tensor(draft_tokens)
            words[0], words[1], words[2], words[3], words[6] = seq.last_token, start_position, current_slot, len(seq) + len(draft_tokens), on_device
            if on_device:
                graph_vars["verify_drafts"][:len(draft_tokens)].copy_(draft_tokens)
            else:
                words[16:16 + len(draft_tokens)] = draft_tokens
            words[7] = self._fill_overlay_buffers(seq, len(seq) - 1, verify_length)
            if words[7]:
                words[32:32 + verify_length] = self._cpu_speculative_overlay_mapping[:verify_length].numpy()
                words[4], words[5] = int(self._cpu_overlay_base[0]), int(self._cpu_ring_start[0])
            input_ids, positions, slot_mapping, cu_seqlens_q, cu_seqlens_k = graph_vars["input_ids"], graph_vars["positions"], graph_vars["slot_mapping"], graph_vars["cu_seqlens_q"], graph_vars["cu_seqlens_k"]
            block_tables = graph_vars["block_tables"]
            block_table_signature = tuple(seq.block_table)
            if graph_vars.get("block_table_signature") != block_table_signature:
                cpu_block_table = self._cpu_block_tables[:1, :len(block_table_signature)]
                cpu_block_table[0].copy_(torch.tensor(block_table_signature, dtype=torch.int32))
                block_tables.fill_(-1)
                block_tables[:, :len(block_table_signature)].copy_(cpu_block_table, non_blocking=cpu_block_table.is_pinned())
                graph_vars["block_table_signature"] = block_table_signature
        else:
            graph_vars = self.speculative_graph_vars[verify_length]
            overlay_mapping, overlay_base, ring_start = graph_vars["overlay_mapping"], graph_vars["overlay_base"], graph_vars["ring_start"]
            if self._fill_overlay_buffers(seq, len(seq) - 1, verify_length):  # pinned CPU buffers: no host synchronization in the MTP loop
                overlay_mapping.copy_(self._cpu_speculative_overlay_mapping[:verify_length], non_blocking=True)
                overlay_base.copy_(self._cpu_overlay_base[:1], non_blocking=True)
                ring_start.copy_(self._cpu_ring_start[:1], non_blocking=True)
            input_ids = graph_vars["input_ids"]
            if torch.is_tensor(draft_tokens):
                input_ids[0].fill_(seq.last_token)
                input_ids[1:].copy_(draft_tokens)
            else:
                cpu_input_ids = self._cpu_speculative_input_ids[:verify_length]
                cpu_input_ids[0] = seq.last_token
                for index, token_id in enumerate(draft_tokens, start=1):
                    cpu_input_ids[index] = token_id
                input_ids.copy_(cpu_input_ids, non_blocking=cpu_input_ids.is_pinned())
            positions = graph_vars["positions"]
            torch.arange(start_position, start_position + verify_length, device=positions.device, out=positions)
            slot_mapping = graph_vars["slot_mapping"]
            torch.arange(current_slot, current_slot + verify_length, device=slot_mapping.device, out=slot_mapping)
            cu_seqlens_q = graph_vars["cu_seqlens_q"]
            cu_seqlens_k = graph_vars["cu_seqlens_k"]
            cu_seqlens_k[1].fill_(len(seq) + len(draft_tokens))
            block_tables = graph_vars["block_tables"]
            block_table_signature = tuple(seq.block_table)
            if graph_vars.get("block_table_signature") != block_table_signature:
                cpu_block_table = self._cpu_block_tables[:1, :len(block_table_signature)]
                cpu_block_table[0].copy_(torch.tensor(block_table_signature, dtype=torch.int32))
                block_tables.fill_(-1)
                block_tables[:, :len(block_table_signature)].copy_(cpu_block_table, non_blocking=cpu_block_table.is_pinned())
                graph_vars["block_table_signature"] = block_table_signature
        # an MMGP graph keeps the bound of its capture, as the engine's graphs of the verification do
        max_seqlen_k = self.config.max_model_len if self.mmgp_graphs and not self.enforce_eager else len(seq) + len(draft_tokens)
        set_context(True, cu_seqlens_q, cu_seqlens_k, verify_length, max_seqlen_k, slot_mapping, None, block_tables, has_previous_state=True, speculative_verify=True,
                    overlay_mapping=overlay_mapping, overlay_base=overlay_base, ring_start=ring_start)
        return input_ids, positions

    def _prepare_draft_stages(self, output_size: int, device: torch.device) -> None:
        """The buffers of the drafter's passes, for a drafter that reads what MMGP places (routed experts). Its passes are MMGP stages, captured as they run and dropped with MMGP's graphs when a placement changes;
        a graph captured here would keep the placement of this moment, before any expert has its GPU copy: experts missing from the graph, and skipped by the CPU once placed."""
        vocab = int(getattr(self.model.mtp, "draft_vocab_size", None) or self.config.hf_config.vocab_size)

        def stage(count):
            buffers = dict(input_ids=torch.zeros((1, count), dtype=torch.int64, device=device), positions=torch.arange(count, dtype=torch.int64, device=device),
                           hidden_states=torch.zeros((1, count, output_size), dtype=self._output_dtype, device=device), outputs=torch.zeros((1, 1, output_size), dtype=torch.float32, device=device),
                           logits=torch.zeros((1, 1, vocab), dtype=self.dtype, device=device), next_token=torch.zeros(1, dtype=torch.int64, device=device))
            return buffers, _DraftStage(self.model, buffers)
        self.mtp_graph_vars, self.mtp_graph = stage(1)
        self.mtp_graph_pool = torch.cuda.graph_pool_handle()
        for count in range(2, self._max_speculative_draft_tokens + 2):
            buffers, graph = stage(count)
            self.mtp_refresh_graphs[count] = dict(buffers, graph=graph)
        from mmgp import mapped
        self._advance_words = None
        if _STEP_GRAPH and getattr(self, "_verify_outputs", None) is not None and mapped.supported():  # the advance after a window as one stage (_advance_step), its tokens and lengths in mapped RAM
            host, gpu = mapped.empty(16 * 8, device, "lm")
            self._advance_words, words = host.view(torch.int64).numpy(), gpu.view(torch.int64)
            kept = dict(advance_arange=torch.arange(self._max_speculative_draft_tokens + 1, dtype=torch.int64, device=device), kept_logits=torch.zeros(vocab, dtype=self.dtype, device=device),
                        kept_hidden=torch.zeros((1, 1, output_size), dtype=torch.float32, device=device), kept_next=torch.zeros(1, dtype=torch.int64, device=device),
                        advance_start=words[8:9], advance_length=words[9:10])
            self.mtp_graph_vars.update(kept)
            for count in range(1, self._max_speculative_draft_tokens + 2):
                buffers = self.mtp_graph_vars if count == 1 else self.mtp_refresh_graphs[count]
                buffers["advance_ids"], buffers["advance_hidden"], buffers["advance_positions"] = words[:count].view(1, count), self._verify_outputs[:, :count], kept["advance_arange"][:count]
        # its kernels launch once here, while VRAM is free: their first launches take the driver's memory, which the placement that follows leaves little of
        vars = self.mtp_graph_vars
        self.model.mtp._cache.cache_seqlens.zero_()
        self.model.mtp(vars["input_ids"], vars["positions"], vars["hidden_states"], last_logits_only=True, cache_prepared=True)

    def _run_mtp_forward(self, input_ids: torch.Tensor, positions: torch.Tensor, hidden_states: torch.Tensor, inputs_embeds: torch.Tensor | None = None, compute_logits: bool = True, last_logits_only: bool = False):
        if self.enforce_eager or inputs_embeds is not None or positions.numel() != input_ids.numel() or getattr(self, "mtp_graph", None) is None:
            return self.model.mtp(input_ids, positions, hidden_states, inputs_embeds=inputs_embeds, compute_logits=compute_logits, last_logits_only=last_logits_only)
        count = input_ids.numel()
        graph_vars = self.mtp_graph_vars if count == 1 else self.mtp_refresh_graphs[count]
        if input_ids is not graph_vars["input_ids"]:
            graph_vars["input_ids"].copy_(input_ids.reshape_as(graph_vars["input_ids"]))
        if positions is not graph_vars["positions"]:
            graph_vars["positions"].copy_(positions.reshape_as(graph_vars["positions"]))
        graph_vars["hidden_states"].copy_(hidden_states.reshape_as(graph_vars["hidden_states"]))
        self.model.mtp._cache.prepare_append()
        graph = self.mtp_graph if count == 1 else graph_vars["graph"]
        graph.replay()
        self.model.mtp._cache.advance(count)
        return graph_vars["outputs"], graph_vars["logits"]

    def _advance_mtp(self, seq: Sequence, token_ids: list[int], positions: torch.Tensor, hidden_states: torch.Tensor, start: int | None = None) -> None:
        count = len(token_ids)
        if start is not None and self._advance_ready(count, hidden_states):
            return self._run_advance_step(seq, token_ids, start)
        graph_vars = None
        if not self.enforce_eager and positions.numel() == count and getattr(self, "mtp_graph", None) is not None:
            graph_vars = self.mtp_graph_vars if count == 1 else self.mtp_refresh_graphs[count]
        if graph_vars is None:
            mtp_input_ids = torch.tensor([token_ids], dtype=torch.long, device=hidden_states.device)
        else:
            mtp_input_ids = graph_vars["input_ids"]
            if count == 1:
                mtp_input_ids.fill_(token_ids[0])
            else:
                mtp_input_ids.copy_(torch.tensor([token_ids], dtype=torch.long, device="cpu"))
        mtp_hidden, mtp_logits = self._run_mtp_forward(mtp_input_ids, positions, hidden_states, last_logits_only=True)
        next_token = graph_vars["next_token"] if graph_vars is not None else torch.argmax(mtp_logits[0, -1]).reshape(1)
        self._speculative_drafts[seq.seq_id] = {"logits": mtp_logits[0, -1].clone(), "hidden_states": mtp_hidden[:, -1:].clone(), "next_token": next_token.clone()}

    def _advance_ready(self, count: int, hidden_states: torch.Tensor) -> bool:
        """Whether the drafter's pass after a window runs as the advance stage: its buffers made, the window's rows the first rows of the windows' outputs."""
        if getattr(self, "_advance_words", None) is None or self.enforce_eager or count > self._max_speculative_draft_tokens + 1:
            return False
        source = (self.mtp_graph_vars if count == 1 else self.mtp_refresh_graphs[count])["advance_hidden"]
        return hidden_states.data_ptr() == source.data_ptr() and hidden_states.shape == source.shape

    def _run_advance_step(self, seq: Sequence, token_ids: list[int], start: int) -> None:
        """The drafter's pass over the tokens a window emitted, as one stage (_advance_step): the state of the next drafts in the kept buffers, read by reference."""
        count, words, cache = len(token_ids), self._advance_words, self.model.mtp._cache
        words[:count], words[8], words[9] = token_ids, start, cache.get_seq_length()
        kept, buffers = self.mtp_graph_vars, self.mtp_graph_vars if count == 1 else self.mtp_refresh_graphs[count]
        with cuda_graphs.scope(gated=False):
            cuda_graphs.run(self.model.mtp, buffers["advance_ids"], kept["advance_start"], buffers["advance_positions"], buffers["advance_hidden"], kept["advance_length"], buffers["input_ids"],
                            buffers["positions"], buffers["hidden_states"], buffers["outputs"], buffers["logits"], buffers["next_token"], kept["kept_logits"], kept["kept_hidden"], kept["kept_next"],
                            owner=self.model, method=_advance_step)
        cache.advance(count)
        self._speculative_drafts[seq.seq_id] = {"logits": kept["kept_logits"], "hidden_states": kept["kept_hidden"], "next_token": kept["kept_next"]}

    def _draft_costs(self) -> WindowCosts:
        costs = getattr(self, "_window_costs", None)
        if costs is None:
            costs = self._window_costs = WindowCosts(self._max_speculative_draft_tokens + 1, wide_rows=self._wide_rows)
        return costs

    def _wide_ready(self) -> bool:
        """Whether a copy window may be wider than the drafter's now: the model offers it, its verification runs eagerly or as MMGP graphs, the model's weights and experts in
        VRAM (a wide window runs the rows of a prompt, which a graph cannot stream), its states committed by the model alone (lm_engine_commit_wide)."""
        if not self._wide_rows or not (self.enforce_eager or self.mmgp_graphs) or self._speculative_commit_destinations or self._speculative_replay_modules:
            return False
        from mmgp import runtime
        return runtime.weights_resident(self.model) and self.model.lm_engine_wide_ready()

    def _prepare_wide(self, rows: int) -> None:
        """Before a copy window's first verification of `rows` rows (a wide size): the model's buffers for the widest (lm_engine_prepare_wide) and, in MMGP mode, the buffers of a
        verification of these rows as capture_graphs makes them for the drafter's windows (their outputs, logits and drafter features: views of one set for every wide size),
        registered with the graphs' state. In the sequence state's pool: out of VRAM while the runtime is suspended."""
        from mmgp import allocator
        if not self.enforce_eager and rows in self.speculative_graph_vars:
            return
        device, widest = self._get_runtime_device(), self._wide_rows[-1]
        shared = self.__dict__.get("_wide_buffers")
        probe = None if self.enforce_eager or shared is not None else self.model.output(self._verify_outputs[:, :1])  # the logits of one row: their width and dtype (outside the pool)
        with allocator.pool_allocations(self._state_pool):
            self.model.lm_engine_prepare_wide(widest, device)  # (made once)
            if self.enforce_eager:
                return
            if shared is None:
                outputs = torch.zeros(1, widest, self._verify_outputs.shape[-1], dtype=self._verify_outputs.dtype, device=device)
                shared = self._wide_buffers = dict(outputs=outputs, verify_logits=torch.empty((1, widest, probe.shape[-1]), dtype=probe.dtype, device=device))
                if getattr(self.model, "_block_draft", False):
                    shared["draft_features"] = torch.zeros((1, widest, len(self.model.mtp.target_layer_ids) * self.config.hf_config.hidden_size), dtype=self.dtype, device=device)
            first, max_num_blocks = self.speculative_graph_vars[2], (self.config.max_model_len + self.block_size - 1) // self.block_size
            graph_vars = dict(input_ids=torch.zeros(rows, dtype=torch.int64, device=device), positions=torch.arange(rows, dtype=torch.int64, device=device),
                              slot_mapping=torch.zeros(rows, dtype=torch.int32, device=device), cu_seqlens_q=torch.tensor([0, rows], dtype=torch.int32, device=device),
                              cu_seqlens_k=torch.tensor([0, rows], dtype=torch.int32, device=device), block_tables=torch.full((1, max_num_blocks), -1, dtype=torch.int32, device=device),
                              overlay_mapping=torch.full((rows,), -1, dtype=torch.int32, device=device), overlay_base=torch.full((1,), -1, dtype=torch.int32, device=device),
                              ring_start=torch.full((1,), 1 << 30, dtype=torch.int32, device=device), **{name: buffer[:, :rows] for name, buffer in shared.items()})
            if "verify_words" in first:
                graph_vars["verify_words"], graph_vars["verify_drafts"] = first["verify_words"], first["verify_drafts"]
        self.speculative_graph_vars[rows] = graph_vars
        self._register_graph_state()

    def _suffix_proposal(self, seq: Sequence, count: int) -> tuple[list[int], int]:
        state = getattr(self, "_suffix_state", None)
        if state is None or state[0] != seq.seq_id:
            state = self._suffix_state = (seq.seq_id, SuffixDrafter())
        self._draft_costs()
        state[1].sync(seq.token_ids)
        return state[1].propose(count)

    def _text_repeats(self, seq: Sequence) -> bool:
        """Whether the text repeats at this point of the sequence, for the runners that take it into account (BlockDraftRunner)."""
        return False

    def _observe_window(self, rows: int, started: float, accepted: int) -> None:
        milliseconds = 1000.0 * (time.perf_counter() - started)
        stats = self.speculative_stats
        entry = stats["rows_by_window"].setdefault(rows, [0, 0.0, 0])
        entry[0] += 1
        entry[1] += milliseconds
        entry[2] += accepted
        counts = self._window_counts
        counts[0], counts[1], counts[2] = counts[0] + 1, counts[1] + (rows > 1), counts[2] + accepted + 1
        lookup = getattr(self, "_window_lookup", 0)
        if lookup:
            stats["lookup_windows"] += 1
            stats["lookup_drafted"] += rows - 1
            stats["lookup_accepted"] += accepted
        if rows > 1 and not lookup:  # (the drafter's own drafts: copied ones say nothing of its long chain)
            stats["recent_accepted"] = _LONG_CHAIN_FADE * stats["recent_accepted"] + accepted
            stats["recent_verified"] = _LONG_CHAIN_FADE * stats["recent_verified"] + min(accepted + 1, rows - 1)
        costs = self._draft_costs()
        if rows > 1 and not lookup:
            self._measured_drafts().observe(rows - 1, accepted)
        costs.observe(rows, milliseconds, accepted, bool(lookup), lookup)
        costs.observe_confidences(getattr(self, "_window_confidences", ()), accepted)

    def _measured_drafts(self) -> MeasuredDrafts:
        measured = getattr(self, "_measured_draft_counts", None)
        if measured is None:
            measured = self._measured_draft_counts = MeasuredDrafts(self._draft_costs(), self._max_speculative_draft_tokens)
        return measured

    def _confident_drafts(self) -> ConfidentDrafts:
        confident = getattr(self, "_confident_draft_counts", None)
        if confident is None:
            confident = self._confident_draft_counts = ConfidentDrafts(self._measured_drafts())
        return confident

    def _long_chain_rate(self, usual: int, long: int) -> float:
        ratio = self._draft_costs().pass_ratio(usual, long, _LONG_CHAIN_SAMPLES)
        return _LONG_CHAIN_RATE if ratio is None else long_chain_rate(usual, long, round(ratio, 2), getattr(self.model, "_lm_engine_long_chain_floor", 0.0))

    def _verdict_key(self) -> str:
        """The key of this machine's verdict on the long chain for the share of the model's experts in VRAM now ("" without a key)."""
        base = self.model._prompt_enhancer_long_chain_key
        if not base:
            return ""
        from mmgp import runtime
        return chain_verdicts.with_residency(base, runtime.resident_experts(self.model))

    def _long_chain_allowed(self, key: str) -> bool:
        """Whether a pass may take the long chain: no verdict for the experts in VRAM now (key: it is measured), or one for it. A verdict
        against it holds for its range of experts in VRAM only: the other ranges measure their own."""
        verdict = chain_verdicts.verdict(key) if key else None
        if verdict is None or verdict["pays"]:
            return True
        announced = self.__dict__.setdefault("_long_chain_refused", set())
        if key not in announced:
            announced.add(key)
            print(f"[Deepy / Prompt Enhancer] Long draft chain left out ({key.rsplit('|', 1)[-1] if '|' in key else 'this model'}): a pass with its drafts was measured at {verdict['ratio']:.2f} times one with the usual drafts ({verdict['date']}).")
        return False

    def _record_long_chain(self, usual: int, long: int, context: int, key: str) -> None:
        """Once both pass lengths are measured in the range of experts in VRAM of key: whether the long chain pays there on this machine,
        for the passes and the loads that follow (chain_verdicts). A verdict against it is taken from a short context only."""
        costs = self._draft_costs()
        if not key or key in costs.verdict_recorded:
            return
        ratio = costs.pass_ratio(usual, long, _LONG_CHAIN_SAMPLES, key)
        if ratio is None:
            return
        costs.verdict_recorded.add(key)
        pays = ratio * (usual + 1) < long + 1
        if pays or context <= chain_verdicts.SHORT_CONTEXT:
            chain_verdicts.record(key, ratio, pays, context)

    def _chain_drafts(self, seq: Sequence, draft_state: dict, draft_count: int, start_position: int, cache_length: int, rejection_sampling: bool, threshold: float):
        """The drafts of a window read from mapped RAM (layers/draft_chain.py): a proposal that ignores the sampler's rules, which the verification of the window applies. threshold: the confidence a draft must reach to go out."""
        chain = self._draft_chain
        graph_vars, cache = self.mtp_graph_vars, self.model.mtp._cache
        temperature, top_p = (float(seq.temperature), float(seq.top_p) if seq.top_p is not None and 0.0 < float(seq.top_p) < 1.0 else 1.0) if rejection_sampling else (1.0, 1.0)
        prefetch = getattr(self.model, "lm_engine_prefetch", None) if _DRAFT_PREFETCH else None
        recent = seq.token_ids[-8:]
        first, offset = len(recent) - 1, len(seq.token_ids) - len(recent)
        if threshold <= 0.0 and _GPU_CHAIN and (rejection_sampling or getattr(self.model, "_lm_engine_greedy_gpu_chain", False)):
            # no confidence gate: the window's drafts in one graph, the host waits for none of them. A model reading n-gram rows (lm_engine_prefetch) has the row of the
            # window's known token read ahead; its drafts' rows are read by the verification (Qwen4 greedy, RTX 5090, warm: 6.2 -> ms per step, see _lm_engine_greedy_gpu_chain)
            if prefetch is not None:
                prefetch(recent, first, offset)
            return self._gpu_chain_drafts(draft_state, draft_count, start_position, cache_length, temperature, top_p if rejection_sampling else _GREEDY_TOP_P, greedy=not rejection_sampling)
        logits, hidden = draft_state["logits"], draft_state["hidden_states"]
        chain.seqlens = cache.cache_seqlens
        step_logits = graph_vars["logits"][0, -1]
        confidences = self._window_confidences = []
        tokens = []
        # the n-gram rows of the window (a drive read per row the cache misses) start while the drafter works: its first token's now, each draft's once drawn
        if prefetch is not None:
            prefetch(recent, first, offset)
        for index in range(draft_count):
            count = chain.top(logits, index, temperature, top_p)
            if rejection_sampling:
                top = float(chain.probs[index, 0] / chain.probs[index, :count].sum())
                if top < threshold:  # before the draw: stopping does not depend on it, and each draft stays a draw of its law
                    break
                token = chain.draw(index, count, self._sampling_generator)
            else:
                top = float(chain.probs[index, 0])
                if top < threshold:
                    break
                token = int(chain.ids[index, 0])
            confidences.append(top)
            chain.draft_ids[index] = token
            tokens.append(token)
            if index + 1 == draft_count:
                if prefetch is not None:
                    prefetch([*recent, *tokens], first, offset)
                break
            chain.feed(token, start_position + index, cache.get_seq_length(), graph_vars, hidden)
            self.mtp_graph.replay()
            if prefetch is not None:  # while the GPU computes the next draft
                prefetch([*recent, *tokens], first, offset)
            cache.advance(1)
            logits, hidden = step_logits, graph_vars["outputs"]
        if not rejection_sampling:
            return tokens, cache_length, None
        return (chain.draft_ids_gpu[:len(tokens)], cache_length, CompactDrafts(chain, len(tokens))) if tokens else ([], cache_length, None)

    def _gpu_chain_drafts(self, draft_state: dict, draft_count: int, start_position: int, cache_length: int, temperature: float, top_p: float, greedy=False):
        """The drafts of a sampled window in one CUDA graph: each proposal drawn on the GPU (draft_chain._select_draw) from a uniform of the
        sampling generator, the drafter's passes in between; the host waits for none of them. The acceptance reads the same normalized
        proposals, so verification stays exact."""
        chain, cache = self._draft_chain, self.model.mtp._cache
        key = (id(self.mtp_graph), id(cache), cache.key_cache[0].data_ptr(), draft_count, temperature, top_p)
        entry = chain.graphs.get(key)
        if entry is None:
            chain.graphs = {k: v for k, v in chain.graphs.items() if k[:3] == key[:3]}  # the drafter's graph or cache changed: their chains go with them
            entry = chain.graphs[key] = self._capture_gpu_chain(draft_state, draft_count, start_position, temperature, top_p)
        if entry["logits"] is not draft_state["logits"]:  # (the advance stage's kept state is the chain's input itself)
            entry["logits"].copy_(draft_state["logits"])
        if entry["hidden"] is not draft_state["hidden_states"]:
            entry["hidden"].copy_(draft_state["hidden_states"].reshape_as(entry["hidden"]))
        entry["host_bases"][0], entry["host_bases"][1] = start_position, cache.get_seq_length()
        entry["bases"].copy_(entry["host_bases"], non_blocking=True)  # pinned: the previous pass's copy has completed (its acceptance read back)
        entry["uniforms"].uniform_(generator=self._sampling_generator)
        entry["graph"].replay()
        cache.advance(draft_count - 1)
        self._window_confidences = ()
        return chain.device_draft_ids[:draft_count], cache_length, None if greedy else DeviceDrafts(chain, draft_count)

    def _capture_gpu_chain(self, draft_state: dict, draft_count: int, start_position: int, temperature: float, top_p: float) -> dict:
        from mmgp import allocator
        chain, mtp, graph_vars = self._draft_chain, self.model.mtp, self.mtp_graph_vars
        cache = mtp._cache
        device = graph_vars["input_ids"].device
        kept_logits, kept_hidden = graph_vars.get("kept_logits"), graph_vars.get("kept_hidden")  # the advance stage writes the next drafts' state there: the chain reads it in place
        logits = kept_logits if kept_logits is not None and kept_logits.dtype == draft_state["logits"].dtype and kept_logits.shape == draft_state["logits"].shape else draft_state["logits"].clone()
        hidden = (kept_hidden if kept_hidden is not None and kept_hidden.dtype == graph_vars["hidden_states"].dtype and kept_hidden.shape == graph_vars["hidden_states"].shape
                  else graph_vars["hidden_states"].clone())
        if hidden is not draft_state["hidden_states"]:
            hidden.copy_(draft_state["hidden_states"].reshape_as(hidden))
        if logits is not draft_state["logits"] and logits is kept_logits:
            logits.copy_(draft_state["logits"])
        entry = dict(logits=logits, hidden=hidden,
                     uniforms=torch.full((draft_count,), 0.5, device=device), bases=torch.tensor([start_position, cache.get_seq_length()], dtype=torch.int64, device=device),
                     host_bases=torch.zeros(2, dtype=torch.int64, device="cpu", pin_memory=True), input_ids=torch.zeros((1, 1), dtype=torch.int64, device=device),
                     positions=torch.zeros(1, dtype=torch.int64, device=device))

        def run():
            logits, hidden = entry["logits"], entry["hidden"]
            for index in range(draft_count):
                feed = index + 1 < draft_count
                chain.select_draw(logits, index, temperature, top_p, entry["uniforms"], entry["bases"], entry["input_ids"], entry["positions"], cache.cache_seqlens, feed)
                if feed:
                    hidden, step_logits = mtp(entry["input_ids"], entry["positions"], hidden, last_logits_only=True, cache_prepared=True)
                    logits = step_logits[0, -1]
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        # the warmup compiles the kernels; its drafter passes write the cache rows past its length, which every replay rewrites before reading
        with torch.cuda.stream(stream), allocator.graph_warmup(pool):
            run()
        graph = cuda_graphs.Graph(self)
        with torch.cuda.graph(graph, pool, stream=stream, capture_error_mode="thread_local"):
            run()
        torch.cuda.synchronize()
        entry["graph"] = graph
        return entry

    def _chain_ready(self, graph_vars, target_vocab: int) -> bool:
        if self._draft_chain is None:
            device = self._get_runtime_device()
            vocab = int(graph_vars["logits"].shape[-1])
            self._draft_chain = False
            if _CHAIN and not (_SUFFIX or _DRAFT_COSTS or _FIRST_ALWAYS) and self.use_triton_sampling:
                from ..layers import draft_chain  # Triton kernels
                if draft_chain.supported(device, vocab):
                    self._draft_chain = draft_chain.DraftChain(device, vocab, target_vocab, self._max_speculative_draft_tokens)
        return self._draft_chain is not False

    def _build_mtp_drafts(self, seq: Sequence, sample_params, draft_count: int, start_position: int, profile: dict | None = None) -> tuple[list[int] | torch.Tensor, int, list[torch.Tensor] | None]:
        draft_state = self._speculative_drafts[seq.seq_id]
        graph_vars = self.mtp_graph_vars if getattr(self, "mtp_graph", None) is not None and not self.enforce_eager else None
        draft_vocab_size = getattr(self.model.mtp, "draft_vocab_size", None)
        cache_length = self.model.mtp.get_cache_length()
        rejection_sampling = seq.top_k != 1
        confidence_threshold = 0.0 if rejection_sampling else float(getattr(self.model, "_prompt_enhancer_speculative_confidence", 0.0))
        if graph_vars is not None and profile is None and self._chain_ready(graph_vars, int(self.config.hf_config.vocab_size)):
            self._window_lookup = 0
            return self._chain_drafts(seq, draft_state, draft_count, start_position, cache_length, rejection_sampling, float(getattr(self.model, "_prompt_enhancer_speculative_sampling_confidence", 0.0)) if rejection_sampling else confidence_threshold)
        predictive_processor = self._speculative_logits_processor(seq, predictive=True)
        predictive_repetition = sample_params[-1] is not None and seq.predictive_penalty
        sampling_gate = float(getattr(self.model, "_prompt_enhancer_speculative_sampling_confidence", 0.0)) if rejection_sampling else 0.0
        suffix, match = self._suffix_proposal(seq, draft_count) if _SUFFIX else ((), 0)
        self._window_lookup = 0
        costs = self._draft_costs() if _DRAFT_COSTS and not rejection_sampling else None
        confidences = self._window_confidences = []
        if costs is not None:
            costs.start_chain()
        if not suffix and costs is None and not rejection_sampling and draft_count == 2 and confidence_threshold <= 0.0 and not predictive_repetition and predictive_processor is None:
            initial_logits = draft_state["logits"]
            bias = self._get_logits_bias(seq, initial_logits.unsqueeze(0))
            if bias is not None:
                initial_logits = initial_logits + (bias[..., :draft_vocab_size] if draft_vocab_size is not None else bias)
            first_draft = torch.argmax(initial_logits).reshape(1) if bias is not None else draft_state["next_token"]
            if graph_vars is not None:
                draft_position = graph_vars["positions"]
                draft_position.fill_(start_position)
            else:
                draft_position = torch.tensor([start_position], dtype=torch.long, device=draft_state["hidden_states"].device)
            _draft_hidden, draft_logits = self._run_mtp_forward(first_draft.view(1, 1), draft_position, draft_state["hidden_states"], last_logits_only=True)
            if bias is None and getattr(self, "mtp_graph", None) is not None and not self.enforce_eager:
                second_draft = self.mtp_graph_vars["next_token"]
            else:
                second_logits = draft_logits[0, -1]
                if bias is not None:
                    second_logits = second_logits + (bias[..., :draft_vocab_size] if draft_vocab_size is not None else bias)
                second_draft = torch.argmax(second_logits).reshape(1)
            return torch.cat((first_draft, second_draft)), cache_length, None
        sample_drafts_on_device = rejection_sampling and not predictive_repetition and (predictive_processor is None or not getattr(predictive_processor, "_requires_input_ids", True))
        draft_tokens = []
        draft_distributions = [] if rejection_sampling else None
        draft_logits = draft_state["logits"]
        draft_hidden = draft_state["hidden_states"]
        for draft_idx in range(draft_count):
            if rejection_sampling:
                probabilities = self._speculative_distribution(seq, draft_logits, sample_params, () if sample_drafts_on_device else draft_tokens, draft_vocab_size, predictive=True, profile=profile, profile_role=f"draft{draft_idx}")
                if sampling_gate > 0.0 and float(probabilities.max()) < sampling_gate:  # before the draw: stopping does not depend on it, and each draft stays a draw of its law
                    break
                draft_index = self._sample_distribution_tensor(probabilities) if sample_drafts_on_device else self._sample_distribution(probabilities)
                draft_distributions.append(probabilities)
            else:
                repetition_penalties = sample_params[-1]
                penalty = 1.0 if repetition_penalties is None else float(repetition_penalties[0].item())
                processed_logits = self._apply_speculative_logit_rules(seq, draft_logits, penalty, draft_tokens, draft_vocab_size, predictive=True)
                top_logit, top_token = torch.max(processed_logits, dim=0)
                if confidence_threshold > 0.0 or costs is not None:
                    confidence = torch.exp(top_logit.float() - torch.logsumexp(processed_logits.float(), dim=0))
                    draft_index, confidence = torch.stack((top_token.float(), confidence)).tolist()
                    keep = costs.keep_draft(draft_idx + 1, confidence) if costs is not None else (draft_idx == 0 or confidences[-1] >= confidence_threshold) if _FIRST_ALWAYS else confidence >= confidence_threshold
                    if not keep and not (suffix and draft_idx == 0 and int(draft_index) == suffix[0]):
                        break
                    confidences.append(confidence)
                else:
                    draft_index = int(top_token.item())
            draft_token = draft_index.reshape(1) if sample_drafts_on_device else int(draft_index)
            draft_tokens.append(draft_token)
            if suffix and draft_idx == 0 and int(draft_index) == suffix[0]:  # the text repeats where the drafter's guess agrees: its first draft stays a draw of its law, what follows depends on it alone
                rows = self._window_costs.lookup_rows(len(suffix), match)
                if rows:
                    self._window_lookup = match
                    for token in suffix[1:rows - 1]:
                        draft_tokens.append(torch.tensor([token], device=draft_hidden.device) if sample_drafts_on_device else token)
                        if rejection_sampling:
                            point = torch.zeros(max(probabilities.numel(), token + 1), dtype=probabilities.dtype, device=probabilities.device)
                            point[token] = 1.0  # a draft that is certain: accepted with the target's probability of it, the target's other tokens take the rejection
                            draft_distributions.append(point)
                    break
            if draft_idx + 1 == draft_count:
                break
            if graph_vars is not None:
                draft_position = graph_vars["positions"]
                draft_position.fill_(start_position + draft_idx)
                mtp_input_ids = graph_vars["input_ids"]
                if sample_drafts_on_device:
                    mtp_input_ids.copy_(draft_token.view_as(mtp_input_ids))
                else:
                    mtp_input_ids.fill_(draft_token)
            else:
                draft_position = torch.tensor([start_position + draft_idx], dtype=torch.long, device=draft_hidden.device)
                mtp_input_ids = draft_token.view(1, 1) if sample_drafts_on_device else torch.tensor([[draft_token]], dtype=torch.long, device=draft_hidden.device)
            draft_hidden, draft_logits = self._run_mtp_forward(mtp_input_ids, draft_position, draft_hidden, last_logits_only=True)
            draft_logits = draft_logits[0, -1]
        return torch.cat(draft_tokens) if sample_drafts_on_device and draft_tokens else draft_tokens, cache_length, draft_distributions

    def _run_native_mtp_target_token(self, seq: Sequence, sample_params, started: float | None = None) -> list[list[int]]:
        started = time.perf_counter() if started is None else started  # a pass whose drafts were computed then not verified counts their time
        input_ids, positions = self.prepare_decode([seq])
        hidden_states = self._run_decode_hidden(input_ids, positions)
        target_token = self._sample_speculative_target(seq, self.model.compute_logits(hidden_states)[0], sample_params, [])
        self._window_lookup, self._window_confidences = 0, ()
        self._observe_window(1, started, 0)
        if not self._chain_captured:
            self._measured_drafts().observe_pass(0, 1000.0 * (time.perf_counter() - started))
        self._advance_mtp(seq, [target_token], positions, hidden_states)
        reset_context()
        self.speculative_stats["target_passes"] += 1
        self.speculative_stats["emitted_tokens"] += 1
        return [[target_token]]

    def _emit_pending_mtp_token(self, seq: Sequence, sample_params) -> list[list[int]]:
        pending = self._speculative_pending.pop(seq.seq_id)
        sampled_token = self._sample_speculative_target(seq, pending["target_logits"], sample_params, [])
        self._advance_mtp(seq, [sampled_token], pending["positions"], pending["hidden_states"])
        self.speculative_stats["emitted_tokens"] += 1
        return [[sampled_token]]

    _chain_captured = False  # this window captured the graph of a drafts' chain: its time says nothing of its draft count (MeasuredDrafts)

    @torch.inference_mode()
    def _run_native_mtp(self, seq: Sequence, is_prefill: bool) -> list[list[int]]:
        self._chain_captured = False
        if not self.model._prompt_enhancer_speculative_method_logged:
            sampling_method = "rejection sampling" if seq.top_k != 1 else "greedy exact-match"
            execution = "eager" if self.enforce_eager else "CUDA graph"
            draft_tokens = self.model._prompt_enhancer_speculative_sampling_tokens if seq.top_k != 1 else self.model._prompt_enhancer_speculative_tokens
            method = self.model.mtp.method if getattr(self.model, "_block_draft", False) else "native MTP"
            long_chain = f", {self._long_chain_tokens()} while they are accepted" if self._long_chain_tokens() > draft_tokens else ""
            if long_chain and getattr(self.model, "_lm_engine_measured_drafts", False):
                drafts = f"0 to {self._long_chain_tokens()} draft tokens per window, chosen from the measured passes and acceptance"
            else:
                drafts = f"up to {draft_tokens} draft tokens{long_chain}"
            print(f"[Deepy][Speculative] method={method} ({sampling_method}, {drafts}, {execution} verification).")
            self.model._prompt_enhancer_speculative_method_logged = True
        sample_key = (seq.temperature, seq.cfg_scale, seq.top_k, seq.top_p, seq.min_p, seq.repetition_penalty)
        if self._mtp_sample_params is None or self._mtp_sample_params[0] != sample_key:
            sample_params = self.prepare_sample([seq], is_cfg_batch=False)
            if sample_params[-1] is not None:
                sample_params = (*sample_params[:-1], sample_params[-1].clone())
            self._mtp_sample_params = (sample_key, sample_params)
        else:
            sample_params = self._mtp_sample_params[1]
        if is_prefill:
            self._prime_mtp_context(seq)
        if seq.seq_id in self._speculative_pending:
            return self._emit_pending_mtp_token(seq, sample_params)

        max_emission = int(getattr(seq, "speculative_max_emission", seq.max_tokens - seq.num_completion_tokens))
        remaining_tokens = min(seq.max_tokens - seq.num_completion_tokens, max_emission)
        max_drafts = min(self._max_speculative_draft_tokens, max(1, int(getattr(self.model, "_prompt_enhancer_speculative_tokens", 1))))
        if seq.top_k != 1:
            max_drafts = min(max_drafts, max(1, int(getattr(self.model, "_prompt_enhancer_speculative_sampling_tokens", max_drafts))))
        stats = self.speculative_stats
        long_drafts = min(self._max_speculative_draft_tokens, self._long_chain_tokens())
        confident = verdict_key = None  # verdict_key: the range of experts in VRAM whose long chain verdict this pass measures
        if long_drafts > max_drafts and getattr(self.model, "_lm_engine_measured_drafts", False) and getattr(self.model.mtp, "confident_drafts", False):
            confident = self._confident_drafts()
            max_drafts = confident.span(long_drafts, seq.top_k != 1)  # the chain the count is chosen from, once its drafts' probabilities are known
        elif long_drafts > max_drafts and getattr(self.model, "_lm_engine_measured_drafts", False):
            max_drafts = self._measured_drafts().choose(long_drafts)  # an automatic count of a drafter whose block comes in one pass: 0 to all its drafts, by what they bring here
        elif long_drafts > max_drafts and self._long_chain_allowed(verdict_key := self._verdict_key()):
            self._record_long_chain(max_drafts, long_drafts, len(seq), verdict_key)
            if stats["recent_accepted"] >= self._long_chain_rate(max_drafts, long_drafts) * stats["recent_verified"] > 0 or self._text_repeats(seq):
                max_drafts = long_drafts  # predictable text (a tool call, code, a list, a text written again): the drafts beyond the usual chain are accepted too, often enough for what they cost here
        tree = self._speculative_tree()
        if tree is not None and remaining_tokens > tree.depth and seq.last_block_num_tokens + tree.size - 1 <= self.block_size:
            return self._run_tree_pass(seq, sample_params)  # its rows fit the last KV page and its longest path the token budget
        draft_count = min(max_drafts, remaining_tokens - 1, self.block_size - seq.last_block_num_tokens - 1)
        if draft_count < 1:
            return self._run_native_mtp_target_token(seq, sample_params)

        profile = self._start_mtp_stage_profile()
        start_position = len(seq) - 1 + int(getattr(seq, "position_offset", 0) or 0)
        stage_started = pass_started = time.perf_counter()
        self._window_limit = min(long_drafts, remaining_tokens - 1, self.block_size - seq.last_block_num_tokens - 1)  # the most drafts this round may verify (drafts copied from the text take them whatever the drafter's count)
        self._wide_limit = min(self._wide_rows[-1] - 1, remaining_tokens - 1, self.block_size - seq.last_block_num_tokens - 1) if self._wide_rows else 0  # those of a wide copy window (in its KV page too)
        draft_tokens, mtp_cache_length, draft_distributions = self._build_mtp_drafts(seq, sample_params, draft_count, start_position, profile=profile)
        self._mark_mtp_stage_profile(profile, 1, "draft", stage_started)
        if len(draft_tokens) > 1 and not self._window_lookup:
            self._draft_costs().observe_draft(1000.0 * (time.perf_counter() - stage_started) / (len(draft_tokens) - 1))
        if len(draft_tokens) == 0:
            self._cancel_mtp_stage_profile(profile)
            return self._run_native_mtp_target_token(seq, sample_params)
        window_confidences = None
        if self._window_lookup:  # drafts copied from the text: their count is theirs (WindowCosts.lookup_rows)
            confident = None
        if confident is not None and getattr(self, "_draft_confidences", None) is not None:
            # the window's count from its drafts' probabilities: one readback of the chain's few values, before the verification it sizes
            values = torch.cat((self._draft_confidences[:len(draft_tokens)], self._draft_valid_length.reshape(1).to(self._draft_confidences.dtype))).tolist()
            available = min(len(draft_tokens), int(values[-1]))
            chosen = confident.choose(values[:available], available, seq.top_k != 1)
            if chosen == 0:
                self._cancel_mtp_stage_profile(profile)
                return self._run_native_mtp_target_token(seq, sample_params, started=pass_started)
            draft_tokens, window_confidences = draft_tokens[:chosen], values[:chosen]
            draft_distributions = None if draft_distributions is None else draft_distributions[:chosen]
            self._draft_valid_length = self._draft_valid_length.clamp(max=chosen)
        elif confident is not None:  # drafts of the reference chain (rules the GPU chain cannot take): the count from the measured history
            chosen = self._measured_drafts().choose(len(draft_tokens))
            if chosen == 0:
                self._cancel_mtp_stage_profile(profile)
                return self._run_native_mtp_target_token(seq, sample_params, started=pass_started)
            draft_tokens = draft_tokens[:chosen]
            draft_distributions = None if draft_distributions is None else draft_distributions[:chosen]
            if torch.is_tensor(getattr(self, "_draft_valid_length", None)):
                self._draft_valid_length = self._draft_valid_length.clamp(max=chosen)
        stage_started = window_started = time.perf_counter()
        wide = len(draft_tokens) + 1 > self._max_speculative_draft_tokens + 1  # a wide copy window (BlockDraftRunner._copied_drafts)
        if wide:
            self._prepare_wide(len(draft_tokens) + 1)
        step = self._verify_now = self._verify_step_ready()
        input_ids, positions = self._prepare_speculative_verify(seq, draft_tokens)
        self._verify_now = False
        self._mark_mtp_stage_profile(profile, 2, "verify_setup", stage_started)
        stage_started = time.perf_counter()
        hidden_states, logits = self._run_verify_step(len(draft_tokens) + 1) if step else (self._run_speculative_verify_graph(input_ids, positions), None)
        self._mark_mtp_stage_profile(profile, 3, "verify", stage_started)
        if getattr(self.model, "_lm_engine_adaptive_experts", False):
            from mmgp import runtime
            runtime.plan_experts(self.model)
        stage_started = time.perf_counter()
        if logits is None:
            logits = self._verify_logits(hidden_states)
        self._mark_mtp_stage_profile(profile, 4, "output", stage_started)
        reset_context()
        self.speculative_stats["target_passes"] += 1
        if wide:  # its drafts copied from the text, each certain: their acceptance on the rows of the window alone (no acceptance graph of its size)
            from .copy_acceptance import accept_copies
            emitted, accepted_count = accept_copies(self, seq, logits, draft_tokens, sample_params)
            self._commit_stream = None  # (no drafter pass launched ahead: the commit runs on the main stream)
        else:
            emitted, accepted_count = self._sample_verified_block(seq, logits, draft_tokens, draft_distributions, sample_params, profile)
        self._observe_window(len(draft_tokens) + 1, window_started, accepted_count)
        if window_confidences is not None:
            confident.observe(window_confidences, len(draft_tokens), accepted_count, seq.top_k != 1)
        if not self._window_lookup:
            self._draft_costs().observe_pass(len(draft_tokens), 1000.0 * (time.perf_counter() - pass_started), verdict_key)
            if not self._chain_captured:
                self._measured_drafts().observe_pass(len(draft_tokens), 1000.0 * (time.perf_counter() - pass_started))
        stage_started = time.perf_counter()
        self._commit_speculative_target_state(len(emitted), len(draft_tokens) + 1)
        self._mark_mtp_stage_profile(profile, 7, "commit", stage_started)
        stage_started = time.perf_counter()
        # Replace all speculative MTP entries with the verified target states.
        self.model.mtp.truncate_cache(mtp_cache_length)
        commit_start = 0
        self._mark_mtp_stage_profile(profile, 8, "truncate", stage_started)
        mtp_positions = positions[..., commit_start:len(emitted)] if positions.ndim == 3 else positions[commit_start:len(emitted)]
        stage_started = time.perf_counter()
        self._advance_mtp(seq, emitted[commit_start:], mtp_positions, hidden_states[:, commit_start:len(emitted)], start=start_position + commit_start)
        self._mark_mtp_stage_profile(profile, 9, "mtp_advance", stage_started)
        self._finish_mtp_stage_profile(profile, accepted_count, len(emitted), commit_start, len(seq))
        self.speculative_stats["emitted_tokens"] += len(emitted)
        return [emitted]

    def _device_sampled_token(self, seq, logits) -> bool:
        """Whether a token decoded without drafts is drawn by device_acceptance.sample_token: the sequence's rules are the batch rules and the library's sampler takes its law."""
        from shared.kernels import lm_parts
        from . import speculative_sampling
        if not (speculative_sampling._ALL_MODELS and "sampled" in lm_parts.PARTS and torch.is_tensor(logits) and logits.is_cuda and logits.numel() == logits.shape[-1]
                and speculative_sampling.can_batch_acceptance(self, seq)):
            return False
        from . import device_acceptance  # (imports Triton: can_batch_acceptance holds only where the runner samples with it)
        return device_acceptance.kernels_supported(seq, logits)

    def _sample_verified_block(self, seq, logits, draft_tokens, draft_distributions, sample_params, profile=None):
        from .speculative_sampling import can_batch_acceptance, sample_verified_block
        if (torch.is_tensor(draft_tokens) and logits.is_cuda
                and not getattr(self, "_disable_mtp_gpu_acceptance", False)
                and can_batch_acceptance(self, seq)):
            return sample_verified_block(self, seq, logits, draft_tokens, draft_distributions, sample_params, profile)
        return self._sample_verified_block_reference(seq, logits, draft_tokens, draft_distributions, sample_params, profile)

    def _sample_verified_block_reference(self, seq, logits, draft_tokens, draft_distributions, sample_params, profile=None):
        greedy_target_tokens = None
        if seq.top_k == 1 and sample_params[-1] is None and seq.logits_processor is None:
            bias = self._get_logits_bias(seq, logits)
            if bias is not None:
                logits.add_(bias)
            greedy_target_tokens = torch.argmax(logits, dim=-1).tolist()
        emitted = []
        accepted_count = 0
        speculative_stop_token_ids = set(getattr(seq, "speculative_stop_token_ids", ()))
        stopped = False
        sync_started = time.perf_counter()
        draft_token_ids = draft_tokens.tolist() if torch.is_tensor(draft_tokens) else draft_tokens
        if profile is not None:
            profile["cpu_ms"]["host_wait_at_draft_sync"] = 1000.0 * (time.perf_counter() - sync_started)
            self._collect_mtp_stage_profiles()
            profile["slot"]["events"][5].record(torch.cuda.current_stream())
        stage_started = time.perf_counter()
        for draft_idx, draft_token in enumerate(draft_token_ids):
            if draft_distributions is not None:
                target_distribution = self._speculative_distribution(seq, logits[draft_idx], sample_params, emitted, profile=profile, profile_role=f"target{draft_idx}")
                draft_distribution = draft_distributions[draft_idx]
                acceptance = torch.clamp(target_distribution[draft_token] / draft_distribution[draft_token], max=1.0)
                accepted = bool((torch.rand((), device=logits.device, generator=self._sampling_generator) < acceptance).item())
                if accepted:
                    target_token = draft_token
                else:
                    residual = target_distribution.clone()
                    residual[:draft_distribution.numel()].sub_(draft_distribution)
                    target_token = self._sample_distribution(residual.clamp_min_(0))
                if seq.logits_processor_update_state is not None:
                    seq.logits_processor_update_state(target_token)
            else:
                target_token = greedy_target_tokens[draft_idx] if greedy_target_tokens is not None else self._sample_speculative_target(seq, logits[draft_idx], sample_params, emitted, profile=profile, profile_role=f"target{draft_idx}")
            emitted.append(target_token)
            self.speculative_stats["drafted"] += 1
            self.speculative_stats["drafted_by_position"][draft_idx] += 1
            if target_token != draft_token:
                break
            self.speculative_stats["accepted"] += 1
            self.speculative_stats["accepted_by_position"][draft_idx] += 1
            accepted_count += 1
            stopped = ((not seq.ignore_eos and target_token == self.config.eos) or target_token in speculative_stop_token_ids)
            if stopped:
                break
        if accepted_count == len(draft_token_ids) and not stopped:
            emitted.append(greedy_target_tokens[len(draft_token_ids)] if greedy_target_tokens is not None else self._sample_speculative_target(seq, logits[len(draft_token_ids)], sample_params, emitted, profile=profile, profile_role="bonus"))
        self._mark_mtp_stage_profile(profile, 6, "sampling", stage_started)
        return emitted, accepted_count

    def _replay_decode_graph_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if input_ids is self.graph_vars["input_ids"]:  # already in the buffers of the graphs (_prepare_single_decode)
            self._run_target_stage(input_ids, positions, self.graph_vars["outputs"], self._draft_feature_buffer(self.graph_vars, 1))
            return self.graph_vars["outputs"]
        bs = input_ids.size(0)
        context = get_context()
        graph_bs = next((x for x in self.graph_bs if x >= bs), None)
        if graph_bs is None:
            raise RuntimeError(f"CUDA graph batch size {bs} exceeds captured graph sizes {self.graph_bs} (max_num_seqs={self.config.max_num_seqs})")
        graph_vars = self.graph_vars
        graph_vars["input_ids"][:graph_bs].zero_()
        graph_vars["positions"][:graph_bs].zero_()
        graph_vars["slot_mapping"][:graph_bs].fill_(self.config.num_kvcache_blocks * self.block_size - 1)
        graph_vars["context_lens"][:graph_bs].zero_()
        graph_vars["block_tables"][:graph_bs].fill_(-1)
        graph_vars["input_ids"][:bs] = input_ids
        graph_vars["positions"][:bs] = positions
        graph_vars["slot_mapping"][:bs] = context.slot_mapping
        graph_vars["context_lens"][:bs] = context.context_lens
        graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
        graph_vars["overlay_mapping"][:graph_bs].fill_(-1)
        graph_vars["overlay_base"][:graph_bs].fill_(-1)
        graph_vars["ring_start"][:graph_bs].fill_(1 << 30)
        if context.overlay_mapping is not None:
            graph_vars["overlay_mapping"][:bs] = context.overlay_mapping
            graph_vars["overlay_base"][:bs] = context.overlay_base
            graph_vars["ring_start"][:bs] = context.ring_start
        if self.mmgp_graphs:
            # the graphs read the context from the buffers registered with the model's graph state (whole buffers when they are the size)
            rows = (lambda t: t) if graph_bs == graph_vars["input_ids"].shape[0] else (lambda t: t[:graph_bs])
            set_context(False, slot_mapping=rows(graph_vars["slot_mapping"]), context_lens=rows(graph_vars["context_lens"]), block_tables=rows(graph_vars["block_tables"]),
                        overlay_mapping=rows(graph_vars["overlay_mapping"]), overlay_base=rows(graph_vars["overlay_base"]), ring_start=rows(graph_vars["ring_start"]))
            self._run_target_stage(rows(graph_vars["input_ids"]), rows(graph_vars["positions"]), rows(graph_vars["outputs"]), self._draft_feature_buffer(graph_vars, graph_bs))
            return graph_vars["outputs"][:bs]
        self.graphs[graph_bs].replay()
        if getattr(self.model, "_block_draft", False):
            self.model._draft_features = graph_vars["draft_features"]
        return graph_vars["outputs"][:bs]

    def _run_decode_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self.enforce_eager:
            return self.model(input_ids=input_ids, positions=positions)
        hidden_states = self._replay_decode_graph_hidden(input_ids, positions)
        return hidden_states.unsqueeze(1) if hidden_states.ndim == 2 else hidden_states

    def _verify_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The logits of a verification window: with the model's weights in VRAM, a graph stage after the pass, for the models that have it: the head and its mix cost a few launches, but about 2 ms of Python."""
        from mmgp import cuda_graphs, runtime
        stage = getattr(self.model.output, "lm_engine_graph_forward", None)
        if not _OUTPUT_STAGE or stage is None or not self.mmgp_graphs or self.enforce_eager or not runtime.weights_resident(self.model):
            return self.model.output(hidden_states)[0]
        graph_vars = self.speculative_graph_vars[hidden_states.shape[1]]
        logits = graph_vars.get("verify_logits")
        if logits is None:
            first = self.model.output(hidden_states)
            logits = graph_vars["verify_logits"] = torch.empty_like(first)
            self._register_graph_state()
            return first[0]
        with cuda_graphs.scope(gated=False):
            cuda_graphs.run(self.model.output, hidden_states, logits, owner=self.model, method="lm_engine_graph_forward")
        return logits[0]

    def _run_speculative_verify_graph(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self.enforce_eager:
            return self.model(input_ids=input_ids, positions=positions)
        verify_length = int(input_ids.numel())
        graph_vars = self.speculative_graph_vars[verify_length]
        if self.mmgp_graphs:
            self._run_target_stage(graph_vars["input_ids"], graph_vars["positions"], graph_vars["outputs"], self._draft_feature_buffer(graph_vars, verify_length))
            return graph_vars["outputs"]
        self.speculative_graphs[verify_length].replay()
        if getattr(self.model, "_block_draft", False):
            self.model._draft_features = graph_vars["draft_features"]
        return graph_vars["outputs"]

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor | None, positions: torch.Tensor, is_prefill: bool, inputs_embeds: torch.Tensor | None = None):
        decode_batch_size = input_ids.size(0) if input_ids is not None else int(inputs_embeds.shape[0])
        model_kwargs = {"input_ids": input_ids, "positions": positions}
        if inputs_embeds is not None:
            model_kwargs["inputs_embeds"] = inputs_embeds
        if is_prefill or self.enforce_eager or decode_batch_size > 512:
            return self.model.compute_logits(self.model(**model_kwargs))
        else:
            bs = decode_batch_size
            context = get_context()
            
            # Check if block_tables size exceeds pre-allocated buffer size
            # This can happen when conditional and unconditional sequences have different lengths
            # in CFG mode, causing block_tables to have more columns than expected
            max_num_blocks = self.graph_vars["block_tables"].size(1)
            if context.block_tables.size(1) > max_num_blocks:
                # Fall back to eager mode when block_tables is too large for CUDA graph
                self._note_guard(
                    "cudagraph_fallback_block_table_cols",
                    f"requested={context.block_tables.size(1)} max={max_num_blocks}",
                )
                return self.model.compute_logits(self.model(**model_kwargs))
            
            # Fix: Also check if block_tables row count matches batch size
            # Dimension mismatch can cause CUDA illegal memory access during graph replay
            if context.block_tables.size(0) != bs:
                # Fall back to eager mode when block_tables row count doesn't match batch size
                self._note_guard(
                    "cudagraph_fallback_block_table_rows",
                    f"rows={context.block_tables.size(0)} bs={bs}",
                )
                return self.model.compute_logits(self.model(**model_kwargs))
            
            # Fix: Verify slot_mapping and context_lens dimensions match batch size
            if context.slot_mapping.size(0) != bs or context.context_lens.size(0) != bs:
                # Fall back to eager mode when dimensions don't match
                self._note_guard(
                    "cudagraph_fallback_context_shape",
                    f"slot={context.slot_mapping.size(0)} ctx={context.context_lens.size(0)} bs={bs}",
                )
                return self.model.compute_logits(self.model(**model_kwargs))
            
            return self.model.compute_logits(self._replay_decode_graph_hidden(input_ids, positions))

    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        """Run model forward and sampling. For CFG sequences, batch is structured as:
        [cond_seq1, cond_seq2, ..., uncond_seq1, uncond_seq2, ...]
        where uncond_seqi is the paired unconditional sequence of cond_seqi.
        In inference mode whoever calls it (Deepy's worker thread is not): its buffers and the decode graphs' are inference tensors written in place."""
        self.ensure_runtime_ready()
        if not is_prefill and getattr(self.model, "_lm_engine_adaptive_experts", False):
            from mmgp import runtime
            runtime.adapt_experts(self.model)
        # Check if this is a CFG batch (contains paired conditional and unconditional sequences)
        is_cfg_batch = seqs[0].cfg_scale > 1.0 and seqs[0].paired_seq is not None
        if not is_cfg_batch and len(seqs) == 1 and getattr(self.model, "mtp", None) is not None and bool(getattr(self.model, "_prompt_enhancer_speculative_decoding", False)):
            return self._run_native_mtp(seqs[0], is_prefill)
        if is_cfg_batch:
            # CFG batch: seqs = [cond_seq1, cond_seq2, ..., uncond_seq1, uncond_seq2, ...]
            num_cond = len(seqs) // 2
            cond_seqs = seqs[:num_cond]
            # uncond_seqs = seqs[num_cond:]
            
            # Prepare inputs for both conditional and unconditional (they're already in the batch)
            if is_prefill:
                input_ids, positions, inputs_embeds = self.prepare_prefill(seqs)
            else:
                input_ids, positions = self.prepare_decode(seqs)
                inputs_embeds = None
            sample_params = self.prepare_sample(seqs, is_cfg_batch=True) if self.rank == 0 else None
            if sample_params is not None:
                temperatures, cfg_scales, top_ks, top_ps, min_ps, repetition_penalties = sample_params
            else:
                temperatures = cfg_scales = top_ks = top_ps = min_ps = repetition_penalties = None
            
            # Run model forward (processes entire batch: cond + uncond)
            logits_all = self.run_model(input_ids, positions, is_prefill, inputs_embeds=inputs_embeds)
            if is_prefill:
                for seq in seqs:
                    seq.clear_prompt_data()
            reset_context()
            
            if self.rank == 0:
                # Split logits: first half is conditional, second half is unconditional
                logits_cond = logits_all[:num_cond].clone()
                logits_uncond = logits_all[num_cond:]
                
                # Apply repetition penalty to conditional logits (before CFG)
                if repetition_penalties is not None:
                    for i, seq in enumerate(cond_seqs):
                        penalty = repetition_penalties[i].item()
                        self._apply_repetition_penalty(seq, logits_cond[i], float(penalty))
                
                # Apply CFG formula: logits_cfg = logits_uncond + cfg_scale * (logits_cond - logits_uncond)
                cfg_scales_tensor = cfg_scales.unsqueeze(1)  # [num_cond, 1]
                logits_cfg = logits_uncond + cfg_scales_tensor * (logits_cond - logits_uncond)

                # Apply optional per-sequence logits bias before processors/sampling.
                for i, seq in enumerate(cond_seqs):
                    bias = self._get_logits_bias(seq, logits_cfg)
                    if bias is not None:
                        self._apply_logits_bias(logits_cfg[i], bias)
                
                # Apply logits processor for constrained decoding (if any sequence has one)
                for i, seq in enumerate(cond_seqs):
                    if seq.logits_processor is not None:
                        logits_cfg[i:i+1] = self._call_logits_processor(seq, seq.logits_processor, logits_cfg[i:i+1])

                # Prepare input_ids for sampler (for repetition penalty, though we already applied it)
                # cond_input_ids = torch.tensor([seq.token_ids for seq in cond_seqs], device=logits_cfg.device)
                
                # Sample from CFG logits
                token_ids_cfg = self.sampler(
                    logits_cfg, 
                    temperatures,
                    top_ks=top_ks if top_ks is not None else None,
                    top_ps=top_ps if top_ps is not None else None,
                    min_ps=min_ps if min_ps is not None else None,
                    repetition_penalties=None,  # Already applied above
                    generator=self._sampling_generator,
                    # input_ids=cond_input_ids,
                ).tolist()
                
                # Update logits processor state after sampling
                # NOTE: Only update for the first sequence since all sequences share the same processor
                # Updating multiple times would cause duplicate state updates (e.g., codes_count += N instead of += 1)
                if cond_seqs and cond_seqs[0].logits_processor_update_state is not None:
                    cond_seqs[0].logits_processor_update_state(token_ids_cfg[0])
                
                # Return token_ids (will be applied to both conditional and unconditional sequences)
                return token_ids_cfg
            else:
                return None
        else:
            # Normal batch (non-CFG)
            step = False
            if is_prefill:
                chunk_tokens = self._prefill_chunk(seqs[0].num_tokens)
                if chunk_tokens and len(seqs) == 1:
                    self._prefill_prefix_chunks(seqs[0], chunk_tokens)
                input_ids, positions, inputs_embeds = self.prepare_prefill(seqs)
            else:
                step = self._step_now = self._decode_step_ready(seqs)
                input_ids, positions = self.prepare_decode(seqs)
                self._step_now = False
                inputs_embeds = None
            sample_params = self.prepare_sample(seqs, is_cfg_batch=False) if self.rank == 0 else None
            if sample_params is not None:
                temperatures, cfg_scales, top_ks, top_ps, min_ps, repetition_penalties = sample_params
            else:
                temperatures = cfg_scales = top_ks = top_ps = min_ps = repetition_penalties = None
            logits = self._run_decode_step() if step else self.run_model(input_ids, positions, is_prefill, inputs_embeds=inputs_embeds)
            if is_prefill:
                for seq in seqs:
                    seq.clear_prompt_data()
            reset_context()
            
            if self.rank == 0:
                if repetition_penalties is None and all(seq.top_k == 1 and seq.logits_processor is None and getattr(seq, "logits_bias", None) is None for seq in seqs):
                    # greedy rows only: the sampler's own greedy choice (the first token at the largest logit, the temperature changing no order)
                    # without its copy, softmax and noise over the vocabulary
                    token_ids = [self._step_token_value()] if step else logits.argmax(dim=-1).reshape(-1).tolist()
                    if seqs and seqs[0].logits_processor_update_state is not None:
                        seqs[0].logits_processor_update_state(token_ids[0])
                    return token_ids
                if len(seqs) == 1 and seqs[0].top_k != 1 and self._device_sampled_token(seqs[0], logits):  # a sampled token on the LM decoding parts' sampler
                    from . import device_acceptance
                    token_ids = [device_acceptance.sample_token(self, seqs[0], logits)]
                    if seqs[0].logits_processor_update_state is not None:
                        seqs[0].logits_processor_update_state(token_ids[0])
                    return token_ids
                logits = logits.clone()
                # Apply repetition penalty to logits
                if repetition_penalties is not None:
                    for i, seq in enumerate(seqs):
                        penalty = repetition_penalties[i].item()
                        self._apply_repetition_penalty(seq, logits[i], float(penalty))
                
                # Apply logits processor for constrained decoding (if any sequence has one)
                for i, seq in enumerate(seqs):
                    bias = self._get_logits_bias(seq, logits)
                    if bias is not None:
                        self._apply_logits_bias(logits[i], bias)
                for i, seq in enumerate(seqs):
                    if seq.logits_processor is not None:
                        # Apply processor to this sequence's logits (clone to avoid inference mode issues)
                        processed = self._call_logits_processor(seq, seq.logits_processor, logits[i:i+1].clone())
                        logits[i] = processed[0]

                # Prepare input_ids for sampler
                # seq_input_ids = torch.tensor([seq.token_ids for seq in seqs], device=logits.device)
                
                # what the sampler would read back from the GPU is known here: nothing waits for the host before its result
                k_max = (seqs[0].top_k if 0 < (seqs[0].top_k or 0) < logits.shape[-1] else 1) if _SINGLE_DECODE and len(seqs) == 1 and top_ks is not None else None
                token_ids = self.sampler(
                    logits, 
                    temperatures,
                    top_ks=top_ks if top_ks is not None else None,
                    top_ps=top_ps if top_ps is not None else None,
                    min_ps=min_ps if min_ps is not None else None,
                    repetition_penalties=None,  # Already applied above
                    generator=self._sampling_generator,
                    k_max=k_max,
                    min_p_active=_SINGLE_DECODE,
                    # input_ids=seq_input_ids,
                ).tolist()
                
                # Update logits processor state after sampling
                # NOTE: Only update for the first sequence since all sequences may share the same processor
                # (when using a single SamplingParams for batch generation)
                # Updating multiple times would cause duplicate state updates (e.g., codes_count += N instead of += 1)
                if seqs and seqs[0].logits_processor_update_state is not None:
                    seqs[0].logits_processor_update_state(token_ids[0])
                
                return token_ids
            else:
                return None

    @torch.inference_mode()
    def capture_cudagraph(self):
        if self._get_runtime_device().type != "cuda":
            self.enforce_eager = True
            return
        config = self.config
        cache_key = (config.max_model_len, config.max_num_seqs, self._max_speculative_draft_tokens)
        model_device = torch.device("cuda") if torch.cuda.is_available() else self._get_model_device()
        cached = self._graph_cache.get(cache_key)
        if cached is not None:
            current_sig = self._get_graph_capture_signature()
            if cached.get("sig") == current_sig:
                self.graphs = cached["graphs"]
                self.graph_pool = cached["pool"]
                self.graph_vars = cached["vars"]
                self.graph_bs = cached["bs"]
                self.speculative_graphs = cached.get("speculative_graphs", {})
                self.speculative_graph_vars = cached.get("speculative_vars", {})
                self.prompt_graph_vars = cached.get("prompt_vars", {})
                self.speculative_commit_graphs = cached.get("speculative_commit_graphs", {})
                self.mtp_graph = cached.get("mtp_graph")
                self.mtp_graph_pool = cached.get("mtp_pool")
                self.mtp_graph_vars = cached.get("mtp_vars", {})
                self.mtp_refresh_graphs = cached["mtp_refresh_graphs"]
                if cache_key in self._graph_cache_order:
                    self._graph_cache_order.remove(cache_key)
                self._graph_cache_order.append(cache_key)
                return
            # signature mismatch: free the stale graphs before capturing new ones
            self._drop_graph_cache_entry(cache_key)
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64, device=model_device)
        positions = torch.zeros(max_bs, dtype=torch.int64, device=model_device)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32, device=model_device)
        context_lens = torch.zeros(max_bs, dtype=torch.int32, device=model_device)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32, device=model_device)
        overlay_mapping = torch.full((max_bs,), -1, dtype=torch.int32, device=model_device)
        overlay_base = torch.full((max_bs,), -1, dtype=torch.int32, device=model_device)
        ring_start = torch.full((max_bs,), 1 << 30, dtype=torch.int32, device=model_device)
        output_size = getattr(self.model, "_lm_engine_output_size", None) or hf_config.hidden_size  # what the target model's forward returns per token
        self._output_dtype = output_dtype = getattr(self.model, "_lm_engine_output_dtype", None) or self.dtype  # and in which dtype (Flash-Next: float32 streams, unrounded up to the output norm)
        outputs = torch.zeros(max_bs, output_size, device=model_device, dtype=output_dtype)
        base_graph_bs = [1, 2, 4, 8]
        self.graph_bs = [bs for bs in base_graph_bs if bs <= max_bs]
        if max_bs > 8:
            self.graph_bs.extend(range(16, max_bs + 1, 16))
        if max_bs not in self.graph_bs:
            self.graph_bs.append(max_bs)
            self.graph_bs.sort()
        if not self.graph_bs:
            self.graph_bs = [max_bs]
        self.graphs = {}
        self.graph_pool = self._graph_pool_seed
        # Kitchen's CUTLASS workspace is per stream and must exist before capture.
        capture_stream = cuda_graphs.capture_stream(torch.cuda.current_device())

        choose_short_batch_kernels = None
        try:
            import llamacpp_gguf_cuda
            prepare_runtime_buffers = getattr(llamacpp_gguf_cuda, "prepare_runtime_buffers", None)
            if prepare_runtime_buffers is not None:
                prepare_runtime_buffers(model_device)
            from shared.kernels import gguf_short_batch
            choose_short_batch_kernels = lambda: gguf_short_batch.prepare(self.model, llamacpp_gguf_cuda)
        except ImportError:
            pass

        if self.mmgp_graphs and choose_short_batch_kernels is not None:
            # The target model's passes are MMGP stages, captured at their first call: decide the kernels of its weights kept in VRAM now.
            torch.cuda.synchronize()
            choose_short_batch_kernels()
            choose_short_batch_kernels = None
        for bs in reversed(self.graph_bs if not self.mmgp_graphs else ()):
            graph = cuda_graphs.Graph(self)
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs],
                        overlay_mapping=overlay_mapping[:bs], overlay_base=overlay_base[:bs], ring_start=ring_start[:bs])
            capture_stream.wait_stream(torch.cuda.current_stream(model_device))
            with torch.cuda.stream(capture_stream):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            if choose_short_batch_kernels is not None:
                # MMGP makes the weights resident during the first warm-up. Capture bakes the
                # short-batch kernel of each 2-8 row linear, so choose them before any capture.
                torch.cuda.synchronize()
                choose_short_batch_kernels()
                choose_short_batch_kernels = None
            with torch.cuda.graph(graph, self.graph_pool, stream=capture_stream, capture_error_mode="thread_local"):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            overlay_mapping=overlay_mapping,
            overlay_base=overlay_base,
            ring_start=ring_start,
            outputs=outputs,
        )
        if getattr(self.model, "mtp", None) is not None and bool(getattr(self.model, "_prompt_enhancer_speculative_decoding", False)):
            # The warm-up made the weights resident: GDN layers with checked launches decide on state replay before capture.
            self._prepare_target_speculative_state()
        self.speculative_graphs = {}
        self.speculative_graph_vars = {}
        self.speculative_commit_graphs = {}
        self.mtp_graph = None
        self.mtp_graph_pool = None
        self.mtp_graph_vars = {}
        self.mtp_refresh_graphs = {}
        if getattr(self.model, "_block_draft", False) and not self.mmgp_graphs:
            self.graph_vars["draft_features"] = self.model._draft_features
        if getattr(self.model, "mtp", None) is not None and bool(getattr(self.model, "_prompt_enhancer_speculative_decoding", False)):
            dummy_block = config.num_kvcache_blocks - 1
            self._verify_outputs = torch.zeros(1, self._max_speculative_draft_tokens + 1, output_size, device=model_device, dtype=output_dtype)  # the windows' outputs are its first rows (_advance_step)
            for verify_length in reversed(range(2, self._max_speculative_draft_tokens + 2)):
                speculative_input_ids = torch.zeros(verify_length, dtype=torch.int64, device=model_device)
                speculative_positions = torch.arange(verify_length, dtype=torch.int64, device=model_device)
                speculative_slot_mapping = torch.arange(dummy_block * self.block_size, dummy_block * self.block_size + verify_length, dtype=torch.int32, device=model_device)
                speculative_cu_seqlens_q = torch.tensor([0, verify_length], dtype=torch.int32, device=model_device)
                speculative_cu_seqlens_k = torch.tensor([0, verify_length], dtype=torch.int32, device=model_device)
                speculative_block_tables = torch.full((1, max_num_blocks), -1, dtype=torch.int32, device=model_device)
                speculative_block_tables[0, 0] = dummy_block
                speculative_outputs = self._verify_outputs[:, :verify_length]
                speculative_overlay_mapping = torch.full((verify_length,), -1, dtype=torch.int32, device=model_device)
                speculative_overlay_base = torch.full((1,), -1, dtype=torch.int32, device=model_device)
                speculative_ring_start = torch.full((1,), 1 << 30, dtype=torch.int32, device=model_device)
                if not self.mmgp_graphs:
                    graph = cuda_graphs.Graph(self)
                    set_context(True, speculative_cu_seqlens_q, speculative_cu_seqlens_k, verify_length, config.max_model_len, speculative_slot_mapping, None, speculative_block_tables, has_previous_state=True, speculative_verify=True,
                                overlay_mapping=speculative_overlay_mapping, overlay_base=speculative_overlay_base, ring_start=speculative_ring_start)
                    capture_stream.wait_stream(torch.cuda.current_stream(model_device))
                    with torch.cuda.stream(capture_stream):
                        speculative_outputs[:] = self.model(speculative_input_ids, speculative_positions)
                    with torch.cuda.graph(graph, self.graph_pool, stream=capture_stream, capture_error_mode="thread_local"):
                        speculative_outputs[:] = self.model(speculative_input_ids, speculative_positions)
                    torch.cuda.synchronize()
                    reset_context()
                    self.speculative_graphs[verify_length] = graph
                self.speculative_graph_vars[verify_length] = {
                    "input_ids": speculative_input_ids,
                    "positions": speculative_positions,
                    "slot_mapping": speculative_slot_mapping,
                    "cu_seqlens_q": speculative_cu_seqlens_q,
                    "cu_seqlens_k": speculative_cu_seqlens_k,
                    "block_tables": speculative_block_tables,
                    "overlay_mapping": speculative_overlay_mapping,
                    "overlay_base": speculative_overlay_base,
                    "ring_start": speculative_ring_start,
                    "outputs": speculative_outputs,
                }
                if getattr(self.model, "_block_draft", False) and not self.mmgp_graphs:
                    self.speculative_graph_vars[verify_length]["draft_features"] = self.model._draft_features
            def capture_commits(pool):
                # A commit replays every layer's accepted prefix: one graph per accepted count instead of a launch per layer.
                for processed_tokens in range(1, self._max_speculative_draft_tokens + 1) if self._speculative_commit_destinations or self._speculative_replay_modules else ():
                    capture_stream.wait_stream(torch.cuda.current_stream(model_device))
                    with torch.cuda.stream(capture_stream):
                        self._commit_speculative_target_state_eager(processed_tokens)    # warmup
                    graph = cuda_graphs.Graph(self)
                    with torch.cuda.graph(graph, pool, stream=capture_stream, capture_error_mode="thread_local"):
                        self._commit_speculative_target_state_eager(processed_tokens)
                    self.speculative_commit_graphs[processed_tokens] = graph
                if self._speculative_fold:  # a fold per width of verification (the rows it takes are read on the device)
                    from ..models import gdn_ref
                    self.model._gdn_ref_control[2] = 0
                    for width in range(2, self._max_speculative_draft_tokens + 2):
                        capture_stream.wait_stream(torch.cuda.current_stream(model_device))
                        with torch.cuda.stream(capture_stream):
                            gdn_ref.fold(self.model, width)    # warmup (no row taken)
                        graph = cuda_graphs.Graph(self)
                        with torch.cuda.graph(graph, pool, stream=capture_stream, capture_error_mode="thread_local"):
                            gdn_ref.fold(self.model, width)
                        self.speculative_commit_graphs["fold", width] = graph
                torch.cuda.synchronize()
            # MMGP mode: the decoding passes are MMGP graphs in MMGP's pool; the commits share the MTP graphs' pool instead (one pool fewer)
            defer_commits = self.mmgp_graphs and not getattr(self.model, "_block_draft", False)
            if (self._speculative_replay_modules or self._speculative_fold) and not defer_commits:
                capture_commits(self.graph_pool)
            if not getattr(self.model, "_block_draft", False) and _DRAFT and self.mmgp_graphs and hasattr(self.model.mtp, "lm_engine_graph_forward"):
                self._prepare_draft_stages(output_size, model_device)
                self.model.mtp._cache.cache_seqlens.zero_()
                if (self._speculative_replay_modules or self._speculative_fold) and defer_commits:
                    capture_commits(self.mtp_graph_pool)
            elif not getattr(self.model, "_block_draft", False):
                mtp_input_ids = torch.zeros((1, 1), dtype=torch.int64, device=model_device)
                mtp_positions = torch.zeros(1, dtype=torch.int64, device=model_device)
                mtp_hidden_states = torch.zeros((1, 1, output_size), dtype=output_dtype, device=model_device)
                self.model.mtp._cache.cache_seqlens.zero_()
                capture_stream.wait_stream(torch.cuda.current_stream(model_device))
                # the warmups run on the MTP graphs' pool: their temporaries are the memory the graphs then use, not memory beside it
                from mmgp import allocator
                mtp_pool = torch.cuda.graph_pool_handle()
                with torch.cuda.stream(capture_stream), allocator.graph_warmup(mtp_pool):
                    self.model.mtp(mtp_input_ids, mtp_positions, mtp_hidden_states, last_logits_only=True, cache_prepared=True)
                mtp_graph = cuda_graphs.Graph(self)
                with torch.cuda.graph(mtp_graph, mtp_pool, stream=capture_stream, capture_error_mode="thread_local"):
                    mtp_outputs, mtp_logits = self.model.mtp(mtp_input_ids, mtp_positions, mtp_hidden_states, last_logits_only=True, cache_prepared=True)
                    mtp_next_token = torch.argmax(mtp_logits[0, -1]).reshape(1)
                torch.cuda.synchronize()
                self.mtp_graph = mtp_graph
                self.mtp_graph_pool = mtp_graph.pool()
                self.mtp_graph_vars = {
                    "input_ids": mtp_input_ids,
                    "positions": mtp_positions,
                    "hidden_states": mtp_hidden_states,
                    "outputs": mtp_outputs,
                    "logits": mtp_logits,
                    "next_token": mtp_next_token,
                }
                for count in reversed(range(2, self._max_speculative_draft_tokens + 2)):
                    refresh_ids = torch.zeros((1, count), dtype=torch.int64, device=model_device)
                    refresh_positions = torch.arange(count, dtype=torch.int64, device=model_device)
                    refresh_hidden = torch.zeros((1, count, output_size), dtype=output_dtype, device=model_device)
                    self.model.mtp._cache.cache_seqlens.zero_()
                    capture_stream.wait_stream(torch.cuda.current_stream(model_device))
                    with torch.cuda.stream(capture_stream), allocator.graph_warmup(self.mtp_graph_pool):
                        self.model.mtp(refresh_ids, refresh_positions, refresh_hidden, last_logits_only=True, cache_prepared=True)
                    refresh_graph = cuda_graphs.Graph(self)
                    with torch.cuda.graph(refresh_graph, self.mtp_graph_pool, stream=capture_stream, capture_error_mode="thread_local"):
                        refresh_outputs, refresh_logits = self.model.mtp(refresh_ids, refresh_positions, refresh_hidden, last_logits_only=True, cache_prepared=True)
                        refresh_next_token = refresh_logits[0, -1].argmax().reshape(1)
                    self.mtp_refresh_graphs[count] = {
                        "graph": refresh_graph,
                        "input_ids": refresh_ids,
                        "positions": refresh_positions,
                        "hidden_states": refresh_hidden,
                        "outputs": refresh_outputs,
                        "logits": refresh_logits,
                        "next_token": refresh_next_token,
                    }
                torch.cuda.synchronize()
                self.model.mtp._cache.cache_seqlens.zero_()
                if (self._speculative_replay_modules or self._speculative_fold) and defer_commits:
                    capture_commits(self.mtp_graph_pool)
        self.prompt_graph_vars = {}
        if self.mmgp_graphs and _PROMPT_GRAPHS:
            for rows in getattr(self.model, "lm_engine_prompt_graph_rows", ()):  # short prompt passes padded to these sizes: MMGP graphs recorded at their first use
                graph_vars = self.prompt_graph_vars[rows] = dict(
                    input_ids=torch.zeros(rows, dtype=torch.int64, device=model_device), positions=torch.zeros(rows, dtype=torch.int64, device=model_device),
                    slot_mapping=torch.full((rows,), -1, dtype=torch.int32, device=model_device), cu_seqlens_q=torch.tensor([0, rows], dtype=torch.int32, device=model_device),
                    cu_seqlens_k=torch.tensor([0, rows], dtype=torch.int32, device=model_device), block_tables=torch.full((1, max_num_blocks), -1, dtype=torch.int32, device=model_device),
                    overlay_mapping=torch.full((rows,), -1, dtype=torch.int32, device=model_device), overlay_base=torch.full((1,), -1, dtype=torch.int32, device=model_device),
                    ring_start=torch.full((1,), 1 << 30, dtype=torch.int32, device=model_device), real=torch.zeros(1, dtype=torch.int32, device=model_device),
                    outputs=torch.zeros(1, rows, output_size, device=model_device, dtype=output_dtype))
                self._draft_feature_buffer(graph_vars, rows, register=False)
        if self.mmgp_graphs:
            self._capture_target_stages(slot_mapping, context_lens, block_tables, overlay_mapping, overlay_base, ring_start)
        self._graph_cache[cache_key] = {
            "prompt_vars": self.prompt_graph_vars,
            "graphs": self.graphs,
            "pool": self.graph_pool,
            "vars": self.graph_vars,
            "bs": self.graph_bs,
            "speculative_graphs": self.speculative_graphs,
            "speculative_vars": self.speculative_graph_vars,
            "speculative_commit_graphs": self.speculative_commit_graphs,
            "mtp_graph": self.mtp_graph,
            "mtp_pool": self.mtp_graph_pool,
            "mtp_vars": self.mtp_graph_vars,
            "mtp_refresh_graphs": self.mtp_refresh_graphs,
            "sig": self._get_graph_capture_signature(),
        }
        if cache_key in self._graph_cache_order:
            self._graph_cache_order.remove(cache_key)
        self._graph_cache_order.append(cache_key)
        while len(self._graph_cache_order) > 5:
            old_key = self._graph_cache_order.pop(0)
            self._drop_graph_cache_entry(old_key)
        self._model_storage_signature = self._get_model_storage_signature()
