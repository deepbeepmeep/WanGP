# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The DFlash2 block drafter on the LM decoding parts (shared.kernels.lm_parts, WGPKernels' lmparts library: the reference engine's drafter kernels): an alternate
implementation of BlockDraft's two passes, behind the same interface.

- context rows: the verified target features through the fusion projection, its norm, then per layer the k | v projection with the keys normed and rotated, in one
  recorded graph for every count of a decoding round (the kernels read the position and the count from the device);
- a block: the anchor's token and 7 masks through the 5 layers (dynamic convolutions, q | k | v, sliding-window attention over the context rows and the block, SwiGLU
  MLP), then the head's best tokens of every draft row as BlockDraft returns them.

The context rows live in BlockDraft's own cache tensors, a row of position p at p & (ring - 1): the same normed, rotated keys and values as its own path writes, so a
sequence can leave the parts at any time (leave), and snapshots are exchanged in BlockDraft's format. A sequence stays on the parts while its positions are its row
numbers (text); prompts with other positions (images) use BlockDraft's own path.

Weights: a parts file of the drafter, its tensors as the kernels read them and in their order (weights() made it from the drafter's BF16 checkpoint, the projections
quantized to row-scaled FP8), read in place beside the drafter's own.
The kernels are built for one drafter shape (Qwen4's DFlash2) and for RTX 50: eligible() and lm_parts.available() decide."""
from types import SimpleNamespace

import torch

from mmgp import cuda_graphs
from shared.kernels import lm_parts

PROJECTION_ROWS = 512  # a dynamic convolution's kernel projection: 2 sides x 2 taps x 128 groups


def eligible(draft):
    """The drafter the kernels are built for."""
    c = draft.config
    return (draft.method == "dflash2" and c.hidden_size == 2048 and c.num_hidden_layers == 5 and c.intermediate_size == 6144 and c.num_attention_heads == 16 and c.num_key_value_heads == 2
            and c.head_dim == 128 and draft.block_size == 8 and len(draft.target_layer_ids) == 5 and c.dflash_config["conv_kernel_size"] == 2 and c.dflash_config["conv_group_size"] == 16
            and bool(c.use_sliding_window) and not c.attention_bias)


class HeadRows(torch.nn.Module):
    """A drafter's head over the first rows of its target's head as the LM decoding parts read it (row-scaled FP8, the model's own: no second copy of the head): float32
    logits [..., rows] of 1 to 16 hidden rows."""
    def __init__(self, output, rows):
        super().__init__()
        import weakref
        self._output, self.row_count = weakref.ref(output), rows

    @staticmethod
    def serves(model, rows):
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
        library = None if device is None or "draft_head" not in lm_parts.PARTS else lm_parts.library(device)
        return library is not None and getattr(model, "_lm_engine_parts", False) and "parts_head_codes" in model.output._buffers and rows in library.DRAFT_HEAD_ROWS

    def forward(self, hidden):
        codes, scales = lm_parts.registered(self._output(), ("head_codes", "head_scales"))
        x = hidden.reshape(-1, hidden.shape[-1]).to(torch.bfloat16).contiguous()
        out = torch.empty(x.shape[0], self.row_count, dtype=torch.float32, device=x.device)
        lm_parts.library(x.device).draft_head(x, codes[:self.row_count], scales[:self.row_count], out)
        return out.view(*hidden.shape[:-1], self.row_count)


def _fp8_rows(weight):
    """(E4M3 codes [n, k] as bytes, BF16 scales [n]) of float rows: a scale per row, absmax / 448 rounded to BF16 (the reference engine's quantization)."""
    weight = weight.float()
    scale = (weight.abs().amax(1) / 448).to(torch.bfloat16)
    divisor = torch.where(scale == 0, torch.ones_like(scale), scale).float()
    return (weight / divisor[:, None]).clamp_(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8).contiguous(), scale.contiguous()


def attach(draft, path, device):
    """The drafter's weights of its parts file (the tensors of weights(), named by their place), read in place as buffers of the drafter beside its own (MMGP places
    them with its weights); returns whether the parts serve it."""
    library = lm_parts.library(device) if "drafter" in lm_parts.PARTS else None
    if library is None or not eligible(draft):
        return False
    from mmgp import offload
    tensors = offload.load_sd(path)[0]
    draft.parts = tuple(str(index) for index in range(len(tensors)))  # the buffers' names (lm_parts.register)
    lm_parts.register(draft, draft.parts, [tensors[name] for name in draft.parts])
    return True


def weights(draft, path, device):
    """The drafter's weights in the kernels' layouts and order from its BF16 checkpoint, the projections quantized on `device`: what its parts file holds."""
    from safetensors import safe_open
    with safe_open(path, "pt", device="cpu") as file:
        get = lambda name: file.get_tensor(name).to(device)
        bf16 = lambda name: get(name).to(torch.bfloat16).contiguous()
        tensors = [*_fp8_rows(get("fc.weight")), bf16("hidden_norm.weight"), bf16("norm.weight")]
        for layer in range(len(draft.layers)):  # the order of lm_parts.cu
            prefix = f"layers.{layer}."
            attention = prefix + "self_attn."
            tensors += [bf16(prefix + "input_layernorm.weight"), bf16(prefix + "post_attention_layernorm.weight"), bf16(attention + "q_norm.weight"), bf16(attention + "k_norm.weight"),
                        bf16(prefix + "attention_conv.base_kernel"), *_fp8_rows(get(prefix + "attention_conv.kernel_projection.weight")),
                        bf16(prefix + "mlp_conv.base_kernel"), *_fp8_rows(get(prefix + "mlp_conv.kernel_projection.weight")),
                        *_fp8_rows(torch.cat([get(attention + f"{name}_proj.weight") for name in "qkv"])), *_fp8_rows(get(attention + "o_proj.weight")),
                        *_fp8_rows(torch.cat((get(prefix + "mlp.gate_proj.weight"), get(prefix + "mlp.up_proj.weight")))), *_fp8_rows(get(prefix + "mlp.down_proj.weight"))]
        tensors.append(bf16("candidate_selector.hidden_projection.weight"))  # last: the selector's projection of the drafts' hidden states
    return [tensor.cpu() for tensor in tensors]


def prepare(draft, device):
    """After BlockDraft.prepare_cache: the ring over its cache rows and the passes' tensors."""
    draft._parts_state, draft._parts_on = None, False
    window = draft.config.sliding_window
    ring = 1 << (draft._capacity.bit_length() - 1)  # the largest power of two the cache holds
    tensors = None if draft.parts is None or ring < window else lm_parts.registered(draft, draft.parts)
    if tensors is None:  # (or the drafter's weights are not in VRAM)
        return
    library, hidden, block = lm_parts.library(device), draft.config.hidden_size, draft.block_size
    kv = draft.config.num_key_value_heads * draft.config.head_dim
    buffer = lambda *shape: torch.empty(shape, dtype=torch.bfloat16, device=device)
    scalar = lambda: torch.zeros(1, dtype=torch.int32, device=device)
    work = [buffer(block, hidden), buffer(block, hidden), buffer(block, PROJECTION_ROWS), buffer(block, hidden), buffer(block, hidden + 2 * kv), buffer(block, hidden), buffer(block, kv), buffer(block, kv),
            buffer(block, hidden), torch.empty(library.dflash_attention_workspace_bytes() // 4, dtype=torch.float32, device=device), buffer(block, hidden),
            buffer(block, draft.config.intermediate_size), torch.zeros(4, dtype=torch.int32, device=device)]
    keys, values = [draft._keys[layer, 0] for layer in range(len(draft.layers))], [draft._values[layer, 0] for layer in range(len(draft.layers))]
    slots, top, selector = block - 1, draft.candidate_selector.top_k, draft.candidate_selector
    topk_bytes, distribution_bytes, config_bytes = library.dflash_sizes()
    codebooks = (selector.predecessor_codebook, selector.successor_codebook)
    # the drafts chosen in the block's own graph by the parts' selection kernel (greedy, no logit rule): its codebooks read where the drafter keeps them
    select = "select" in lm_parts.PARTS and top == 16 and all(code.is_cuda and code.dtype == torch.bfloat16 and code.is_contiguous() for code in codebooks)
    draft._parts_state = SimpleNamespace(
        tensors=tensors, weights=library.pointers(tensors), ring=ring, window=window, eps=float(draft.config.rms_norm_eps), causal=bool(getattr(draft.config, "is_causal", True)), position=scalar(), count=scalar(), anchor=scalar(),
        work=work, work_pointers=library.pointers(work), key_rows=keys, value_rows=values, keys=library.pointers(keys), values=library.pointers(values),
        features=buffer(block, len(draft.target_layer_ids) * hidden), context=buffer(block, hidden), context_kv=buffer(block, 2 * kv), append_graph=None,
        ids=torch.full((1, 2), draft.mask_token_id, dtype=torch.long, device=device), table=buffer(2, hidden), block_position=scalar(), block_graph=None, proposal=None,
        topk_work=torch.empty(topk_bytes // 8, dtype=torch.int64, device=device), topk_values=torch.empty(slots, top, dtype=torch.float32, device=device),
        topk_ids=torch.empty(slots, top, dtype=torch.int32, device=device), projected=torch.empty(slots, selector.hidden_projection.out_features, dtype=torch.float32, device=device),
        anchor_token=scalar(), draw=scalar(), config=torch.zeros(config_bytes, dtype=torch.uint8, device=device), drafts=torch.zeros(slots, dtype=torch.int32, device=device),
        distributions=torch.zeros(slots * distribution_bytes, dtype=torch.uint8, device=device), select=select, sampling=None, kind=torch.ones(1, dtype=torch.int32, device=device),
        ahead=None, ahead_block=None)  # what launch_ahead did, once the host knows it: (position, count) of the rows appended, (anchor, position) of the block computed
    draft._parts_on = True


def _context(draft, features, position, count, context, context_kv):
    state = draft._parts_state
    lm_parts.library(features.device).dflash_context(state.weights, features, context, context_kv, position, count, state.ring, state.eps, state.keys, state.values)


def append(draft, features, positions):
    """BlockDraft.append_context on the parts: features [1, count, taps * hidden], positions [count]. False when the rows are not at their row numbers: the sequence leaves the parts."""
    state, count, device = draft._parts_state, features.shape[1], features.device
    done, state.ahead, state.ahead_block = state.ahead, None, None
    if done is not None and done[:2] == (draft._length, count):  # these rows were written by launch_ahead, and the block after them computed
        state.ahead_block = (done[2], draft._length + count)
        draft._length += count
        return True
    if count > draft.block_size:  # a prompt: its newest rows, in one pass
        if not torch.equal(positions.to(torch.long), torch.arange(draft._length, draft._length + count, device=positions.device)):
            leave(draft)
            return False
        keep = min(count, state.ring)
        rows = features[0, count - keep:].to(torch.bfloat16).contiguous()
        position = torch.full((1,), draft._length + count - keep, dtype=torch.int32, device=device)
        kept = torch.full((1,), keep, dtype=torch.int32, device=device)
        hidden, kv = draft.config.hidden_size, state.context_kv.shape[1]
        _context(draft, rows, position, kept, torch.empty(keep, hidden, dtype=torch.bfloat16, device=device), torch.empty(keep, kv, dtype=torch.bfloat16, device=device))
    else:
        if state.append_graph is None:
            state.features[:count].copy_(features[0])
            _context(draft, state.features, state.position, state.count, state.context, state.context_kv)
            graph = cuda_graphs.Graph()
            with torch.cuda.graph(graph, stream=cuda_graphs.capture_stream(torch.cuda.current_device()), capture_error_mode="thread_local"):
                _context(draft, state.features, state.position, state.count, state.context, state.context_kv)
            state.append_graph = graph
        state.features[:count].copy_(features[0])
        state.position.fill_(draft._length)
        state.count.fill_(count)
        state.append_graph.replay()
    draft._length += count
    return True


def _block(draft, embedding, output):
    state = draft._parts_state
    state.table.copy_(embedding(state.ids)[0])  # the anchor's embedding and the mask's
    lm_parts.library(state.table.device).dflash_block(state.weights, state.table, state.anchor, 1, state.block_position, state.work_pointers, state.keys, state.values, state.window, state.ring,
                                                      state.causal, state.eps)
    library, selector = lm_parts.library(state.table.device), draft.candidate_selector
    hidden = state.work[1][:draft.block_size - 1]  # the masks' final normalized hidden states
    logits = (output if draft.head is None else draft.head)(hidden[None])[0].float()
    if selector.top_k != 16 or not logits.is_contiguous():
        return hidden, logits.topk(selector.top_k), None
    library.dflash_topk16(logits, state.topk_work, state.topk_values, state.topk_ids)
    drafts = None
    if state.select:
        library.linear_bf16(hidden, state.tensors[-1], library.STORE_F32, state.projected)
        library.dflash_select(state.topk_values, state.topk_ids, state.projected, selector.predecessor_codebook, selector.successor_codebook, state.anchor_token, state.work[12], state.draw,
                              state.config, state.drafts, state.distributions)
        drafts = state.drafts.long()
    return hidden, (state.topk_values, state.topk_ids.long()), drafts


def propose(draft, anchor, start_position, embedding, output):
    """BlockDraft.propose on the parts: (hidden [drafts, hidden], (head scores, token ids) of every draft row's best tokens)."""
    state = draft._parts_state
    ready, state.ahead_block = state.ahead_block == (anchor, start_position), None
    if ready:  # computed by launch_ahead while the host read the acceptance
        return state.proposal[:2]
    state.ids[0, 0].fill_(anchor)
    state.anchor_token.fill_(anchor)
    state.block_position.fill_(start_position)
    if state.block_graph is None:
        _block(draft, embedding, output)
        graph = cuda_graphs.Graph()
        with torch.cuda.graph(graph, stream=cuda_graphs.capture_stream(torch.cuda.current_device()), capture_error_mode="thread_local"):
            state.proposal = _block(draft, embedding, output)
        state.block_graph = graph
    state.block_graph.replay()
    return state.proposal[:2]


def set_sampling(draft, values):
    """The law the block's own pass draws its drafts with: values = (temperature, top_k, top_p, min_p, seed), or None for its best candidates. Written when it changes; a
    block computed ahead under the previous law is dropped."""
    state = draft._parts_state
    if state is None or not state.select or state.sampling == values:
        return
    device = state.config.device
    state.config.zero_() if values is None else state.config.copy_(lm_parts.library(device).sampling_config(*values, device))
    state.sampling, state.ahead_block = values, None


def distributions(draft):
    """(the distributions the last block's drafts were drawn from, as the parts' acceptance reads them; the flag that says so), set_sampling having given a law."""
    state = draft._parts_state
    return state.distributions, state.kind


def selected(draft):
    """The drafts of the last block chosen in its own graph (int64 [drafts]: its best candidates, or drawn with the law of set_sampling; no logit rule), or None: the
    runner's chain chooses them."""
    state = draft._parts_state
    return None if state is None or state.proposal is None else state.proposal[2]


def launch_ahead(draft, features, packed):
    """After the acceptance graph of a verification, before the host reads its result: the context rows of the tokens it emitted and the block that follows them, from
    what the device holds - packed = [count, accepted, visited, fallback, valid length, tokens...] (dflash_sampling.accept_block): the count of rows, the last emitted token
    as the anchor, the position after the rows. features [1, rows, taps * hidden]: the verification's. False when the passes are not recorded yet (their usual calls
    record them). confirm() then tells append() and propose() what was done."""
    state = draft._parts_state
    if state.append_graph is None or state.block_graph is None:
        return False
    state.features[:features.shape[1]].copy_(features[0])
    state.position.fill_(draft._length)
    state.count.copy_(packed[0])
    state.append_graph.replay()
    anchor = packed.gather(0, packed[:1] + 4)[0]
    state.ids[0, 0].copy_(anchor)
    state.anchor_token.copy_(anchor)
    state.block_position.copy_(packed[0] + draft._length)
    state.block_graph.replay()
    return True


def confirm(draft, count, anchor):
    """The host's reading of what launch_ahead used: append() of these count rows, then propose() of this anchor after them, find their work done."""
    draft._parts_state.ahead = (draft._length, count, anchor)


def _order(draft):
    """(rows held, their cache rows by position) of the context."""
    state = draft._parts_state
    rows = min(draft._length, state.ring)
    return rows, torch.arange(draft._length - rows, draft._length, device=draft._keys.device) & (state.ring - 1)


def leave(draft):
    """The sequence continues on BlockDraft's own path: its context rows from ring order to row order."""
    rows, order = _order(draft)
    if draft._length > rows:  # wrapped
        for cache in (draft._keys, draft._values):
            for layer in cache:
                layer[:, :rows] = layer[:, order]
    draft._offset = draft._length - rows
    draft._positions[:rows] = torch.arange(draft._offset, draft._length, device=draft._positions.device)
    draft._cache_lengths.fill_(rows)
    draft._parts_on = False


def snapshot(draft):
    """BlockDraft.snapshot_sequence_state's format, from the ring."""
    from mmgp import transfer
    rows, order = _order(draft)
    wrapped = draft._length > rows
    keys, values = (draft._keys[:, :, order], draft._values[:, :, order]) if wrapped else (draft._keys[:, :, :rows], draft._values[:, :, :rows])
    return {"seq_length": draft._length, "offset": draft._length - rows, "keys": transfer.move(keys, "cpu"), "values": transfer.move(values, "cpu"),
            "positions": torch.arange(draft._length - rows, draft._length, dtype=torch.long, device="cpu")}


def restore(draft, snapshot):
    """A snapshot of either path into the ring; False when its rows are not at their row numbers (BlockDraft restores it on its own path)."""
    state = draft._parts_state
    length, offset = snapshot["seq_length"], snapshot["offset"]
    rows = length - offset
    if rows > state.ring or not torch.equal(snapshot["positions"], torch.arange(offset, length, dtype=snapshot["positions"].dtype)):
        return False
    slots = torch.arange(offset, length, device=draft._keys.device) & (state.ring - 1)
    draft._keys[:, :, slots] = snapshot["keys"].to(draft._keys.device)
    draft._values[:, :, slots] = snapshot["values"].to(draft._values.device)
    draft._length, draft._offset, draft._parts_on = length, 0, True
    return True
