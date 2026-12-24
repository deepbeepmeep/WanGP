# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Qwen4's Gated DeltaNet layers on the LM decoding parts (shared.kernels.lm_parts: the reference engine's kernels as they are).

The convolution histories and recurrent states of the 30 layers live in the kernels' own layout (one pool: recurrent float32 [30, 32 value heads, 128 values, 128 keys],
histories BF16 [30, 3, 8192], the value heads in the original checkpoint's order); a layer's `conv_state_buffer` / `recurrent_state_buffer` are views of its part, so the
engine resets, snapshots and restores them as any other state. Every pass of such a layer goes through mixer():
  - a decoding pass of one row updates the states in place;
  - a speculative verification leaves them as they are and writes records; fold() then takes the accepted rows' records into the states of the 30 layers in one launch
    (bit for bit what as many decoding passes leave);
  - a wide copy window (more rows than the records take: draft_sources.WIDE_ROWS) keeps the states and its rows' inputs (prepare_wide), runs its rows in place as a
    prompt's, and commit_wide() brings the states back and runs the accepted rows again when not all of them were;
  - any other pass (a prompt) uses the kernels' prompt forms on WanGP's own projections, whose rows are brought into the kernels' order of value heads.
Short passes (lm_parts.MAX_ROWS) read the layer's weights of the parts file (row-scaled FP8 q | k | v | gate, BF16 alpha | beta); so do the others with the parts' forms
for any number of rows (lm_parts.serves_rows)."""
import torch

from shared.kernels import lm_parts

from ..layers import branches
from ..utils.context import get_context

NAMES = ("ref_qkvz_codes", "ref_qkvz_scales", "ref_ab", "ref_conv", "ref_a_log", "ref_dt_bias", "ref_norm", "ref_columns", "ref_heads", "ref_order")
CHANNELS, VALUES, HEADS = 8192, 4096, 32
PREFILL_ROWS = 24 * 64  # whole 64-row recurrence chunks, so only the end of the prompt pass can take the direct tail kernel


def attach(block, index, weights, prefix):
    """The layer's weights of the parts file as its buffers, and what brings WanGP's projections into the kernels' order (the GGUF conversion's value head r * key heads + j
    is head j * ratio + r of the original checkpoint, the kernels')."""
    ratio, key_heads, width, keys = block.num_v_heads // block.num_k_heads, block.num_k_heads, block.head_v_dim, 2 * block.key_dim
    order = torch.arange(block.num_v_heads).view(key_heads, ratio).T.reshape(-1)  # the original head of each head of WanGP's order
    head_rows = (order[:, None] * width + torch.arange(width)).reshape(-1)
    rows = torch.cat((torch.arange(keys), keys + head_rows, keys + block.value_dim + head_rows))  # the kernels' column of each of WanGP's q | k | v | gate columns
    lm_parts.register(block, NAMES, (weights[f"{prefix}.qkvz.codes"], weights[f"{prefix}.qkvz.scales"], weights[f"{prefix}.ab"], weights[f"{prefix}.conv"].view(-1, 4).contiguous(),
                                     weights[f"{prefix}.A_log"], weights[f"{prefix}.dt_bias"], weights[f"{prefix}.norm"], torch.argsort(rows), torch.argsort(order), order))
    block._gdn_ref, block._gdn_index = True, index


def states(model, device):
    """The states of the 30 layers, their records and the control the kernels read (wgpkernels.lmparts.GdnStates), made with the first layer's state."""
    held = getattr(model, "_gdn_ref_states", None)
    if held is None or held.pool.device != device:
        held = model._gdn_ref_states = lm_parts.library(device).GdnStates(device)
        model._gdn_ref_records, model._gdn_ref_control = held.records, held.control  # (plain attributes: registered with the graphs' state)
    return held


def release(model):
    model._gdn_ref_states = model._gdn_ref_records = model._gdn_ref_control = model._gdn_wide = None


def prepare_wide(model, rows, device):
    """The buffers of wide copy windows of up to `rows` rows, made once (plain attributes: registered with the graphs' state): the states of the 30 layers before a
    window, and each layer's q | k | v | gate rows and gates of the window, for a replay of its accepted rows (commit_wide)."""
    held, wide = states(model, device), getattr(model, "_gdn_wide", None)
    if wide is not None and wide[2].shape[1] >= rows and wide[2].device == device:
        return
    layers = held.recurrent.shape[1]
    model._gdn_wide = (torch.empty_like(held.conv[0]), torch.empty_like(held.recurrent[0]), torch.empty(layers, rows, CHANNELS + VALUES, dtype=torch.bfloat16, device=device),
                       torch.empty(layers, rows, HEADS, dtype=torch.float32, device=device), torch.empty(layers, rows, HEADS, dtype=torch.float32, device=device))


def commit_wide(model, processed, rows):
    """After a wide copy window of `rows` rows: the states of the 30 layers after its first `processed` rows. All accepted, the window left them so; otherwise the states
    kept before it come back and the accepted rows' inputs run again through the prompt forms (eagerly: their number changes at each window)."""
    if processed == rows:
        return
    held, (conv, recurrent, qkvz, gates, betas) = model._gdn_ref_states, model._gdn_wide
    device = held.pool.device
    parts = lm_parts.library(device)
    held.conv[0].copy_(conv)
    held.recurrent[0].copy_(recurrent)
    conv_out, core = torch.empty(processed, CHANNELS, dtype=torch.bfloat16, device=device), torch.empty(processed, VALUES, dtype=torch.bfloat16, device=device)
    for block in model.blk:
        if block._gdn_ref:
            layer = block._gdn_index
            parts.gdn_conv_prefill(qkvz[layer, :processed], lm_parts.registered(block, NAMES)[3], held.conv[0, layer], conv_out)
            parts.gdn_prefill(conv_out, gates[layer, :processed], betas[layer, :processed], held.recurrent[0, layer], core)


def fold(model, width):
    """After a verification of `width` rows: the records of its first control[2] rows into the states of the 30 layers (the caller sets control[2])."""
    held = model._gdn_ref_states
    lm_parts.library(held.pool.device).gdn_fold(held, width)


def mixer(block, x):
    """The mixer of a Gated DeltaNet layer on x [1, rows, hidden]: None when the output projection wrote the residual streams itself (a short pass on the parts), else its
    float32 output [1, rows, hidden]."""
    from shared.kernels.gdn_fused import _float_output
    parts, tokens, device, rows = lm_parts.library(x.device), x.shape[1], x.device, x[0]
    weights = lm_parts.registered(block, NAMES)
    if weights is None:
        raise RuntimeError("A Gated DeltaNet layer on the LM decoding parts ran without its weights in VRAM")
    codes, scales, ab_weight, conv_weight, a_log, dt_bias, norm, columns, heads, order = weights
    held, layer = block._owner()._gdn_ref_states, block._gdn_index
    context = get_context()
    previous = bool(context.has_previous_state) if context.is_prefill else True
    verify = bool(context.speculative_verify) and previous and tokens > 1
    wide = verify and tokens > parts.MAX_ROWS  # a wide copy window: more rows than the kernels' records take
    gate, beta = torch.empty(tokens, HEADS, dtype=torch.float32, device=device), torch.empty(tokens, HEADS, dtype=torch.float32, device=device)
    short = tokens <= lm_parts.MAX_ROWS
    real = context.real_rows if context.is_prefill and not verify else None
    # Below 2,048 rows a second launch saves little scratch and can be slower, especially for a short tail.
    tile = PREFILL_ROWS if tokens >= 2048 and not verify and real is None else tokens
    workspace = None
    if (short or lm_parts.serves_rows(rows)) and rows.dtype == torch.bfloat16 and rows.is_contiguous():
        def gates():
            if tokens <= parts.MAX_ROWS:
                ab = parts.linear_bf16(rows, ab_weight, parts.STORE_F32, torch.empty(tokens, 2 * HEADS, dtype=torch.float32, device=device))
            else:  # a BF16 weight beyond the rows of its kernel: BLAS (exact products, float32 sums)
                ab = torch.matmul(rows.float(), ab_weight.float().t())
            parts.gdn_gating(ab, a_log, dt_bias, gate, beta)

        branch = branches.fork(block._owner, rows) if short else None  # the gates beside the projection: they read the layer's input alone
        if branch is not None:
            with branch:
                gates()
        # For long prompts release the FP32 gate input before allocating QKVZ. Up to 8K rows it fits under the recurrence peak.
        early_gates = tile < tokens and tokens > 8192
        if early_gates:
            gates()
        if tile < tokens:
            # One tile of scratch before the projection. Each tile consumes its QKVZ rows before the next tile uses them as scratch.
            workspace = torch.empty(tokens + tile, codes.shape[0], dtype=torch.bfloat16, device=device)
            projected = workspace[tile:]
        else:
            projected = torch.empty(tokens, codes.shape[0], dtype=torch.bfloat16, device=device)
        qkvz = parts.linear_fp8(rows, codes, scales, parts.STORE_BF16, projected)
        if branch is not None:
            branch.join(gate, beta)
        elif not early_gates:
            gates()
    else:  # a pass of many rows without the parts' forms for them: WanGP's projections, their columns in the kernels' order
        qkvz = torch.cat((block.attn_qkv(x)[0], block.attn_gate(x)[0]), -1).to(torch.bfloat16).index_select(1, columns)
        ab = torch.cat((block.ssm_alpha(x)[0].float().index_select(1, heads), block.ssm_beta(x)[0].float().index_select(1, heads)), -1).contiguous()
        parts.gdn_gating(ab, a_log, dt_bias, gate, beta)
    if real is not None:  # no decay and no update (gate 0, beta 0): the recurrence leaves the state untouched past the real rows
        padded = (torch.arange(tokens, device=device) >= real)[:, None]
        gate.masked_fill_(padded, 0.0)
        beta.masked_fill_(padded, 0.0)
    if workspace is None:
        conv_out = torch.empty(tile, CHANNELS, dtype=torch.bfloat16, device=device)
        core, out = torch.empty(tile, VALUES, dtype=torch.bfloat16, device=device), torch.empty(tokens, VALUES, dtype=torch.bfloat16, device=device)
    else:
        out = workspace.view(-1, VALUES)[:tokens]
    if not previous:
        held.conv[0, layer].zero_()
        held.recurrent[0, layer].zero_()
    if tile < tokens:
        # Keep both projections whole. Only the history and FP32 state cross tiles, in the same order as in one launch.
        history, state = held.conv[0, layer], held.recurrent[0, layer]
        for start in range(0, tokens, tile):
            count = min(tokens - start, tile)
            span = slice(start, start + count)
            if workspace is None:
                conv, values = conv_out[:count], core[:count]
            else:
                # The output advances at a third of the scratch stride. Its first tile reuses the spent convolution, never the core or the gate.
                scratch = workspace[span].view(-1)
                conv = scratch[:count * CHANNELS].view(count, CHANNELS)
                values = scratch[count * CHANNELS:].view(count, VALUES)
            parts.gdn_conv_prefill(qkvz[span], conv_weight, history, conv)
            parts.gdn_prefill(conv, gate[span], beta[span], state, values)
            parts.gdn_out_norm(values, qkvz[span, CHANNELS:], norm, out[span])
        if workspace is not None:
            torch.autograd.graph.increment_version(workspace)
    elif wide:  # the layer's states and the window's inputs kept (commit_wide), its rows in place as a prompt's
        kept_conv, kept_recurrent, kept_qkvz, kept_gates, kept_betas = block._owner()._gdn_wide
        history, state = held.conv[0, layer], held.recurrent[0, layer]
        kept_conv[layer].copy_(history)
        kept_recurrent[layer].copy_(state)
        kept_qkvz[layer, :tokens].copy_(qkvz)
        kept_gates[layer, :tokens].copy_(gate)
        kept_betas[layer, :tokens].copy_(beta)
        parts.gdn_conv_prefill(qkvz, conv_weight, history, conv_out)
        parts.gdn_prefill(conv_out, gate, beta, state, core)
    elif verify or tokens == 1 and previous:  # a verification (records, the states left as they are) or a decoding pass (in place)
        parts.gdn_conv(held, layer, qkvz, conv_weight, conv_out, verify)
        parts.gdn_recurrent(held, layer, conv_out, gate, beta, core, verify)
    else:
        history, state = held.conv[0, layer], held.recurrent[0, layer]
        old = None if real is None else history.clone()
        parts.gdn_conv_prefill(qkvz, conv_weight, history, conv_out)
        if old is not None:  # the history of the last 3 real rows, as the kernel leaves it after a pass of them alone (older history where they are fewer)
            history.copy_(torch.cat((old, qkvz[:, :CHANNELS])).index_select(0, real.long() + torch.arange(3, device=device)))
        parts.gdn_prefill(conv_out, gate, beta, state, core)
    if tile == tokens:
        parts.gdn_out_norm(core, qkvz[:, CHANNELS:], norm, out)
    write = block._stream_write
    if write is not None:
        from .qwen4_exp import write_streams
        return write_streams(write, out)
    out = out.view(tokens, HEADS, VALUES // HEADS).index_select(1, order).reshape(1, tokens, VALUES)  # WanGP's output projection reads the value heads in its own order
    return _float_output(block.ssm_out, out.to(x.dtype))
