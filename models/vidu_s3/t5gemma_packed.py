# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Unpadded direction encoding. T5Gemma projects real rows together, with separate attention per caption."""
from copy import copy
from functools import partial

import torch
from mmgp import runtime
from transformers.models.t5gemma import modeling_t5gemma as t5

from shared.kernels.int8_backend import independent_rows
from shared.utils.layerwise_encoding import encode_together
from shared.utils.phase_progress import text_encoding_progress

# Set to 2048 for lower peak MLP memory. Groups still share one load per layer.
PACK_ROWS = 8192


def _attention(module, query, key, value, attention_mask, **kwargs):
    lengths, masks, attend = attention_mask
    queries, keys, values = (tensor.split(lengths, dim=2) for tensor in (query, key, value))
    outputs = [attend(module, q, k, v, mask, **kwargs)[0] for q, k, v, mask in zip(queries, keys, values, masks)]
    return torch.cat(outputs, dim=1), None


_NAME = "wangp_vidu_t5gemma_packed"
if hasattr(getattr(t5, "ALL_ATTENTION_FUNCTIONS", None), "register"):
    t5.ALL_ATTENTION_FUNCTIONS.register(_NAME, _attention)


def _call(model, inputs, lengths, backend):
    tokens = torch.cat([x["input_ids"] for x in inputs], dim=1)
    positions = torch.cat([torch.arange(n, device=tokens.device) for n in lengths])[None]
    if backend == "sdpa":
        attend = t5.ALL_ATTENTION_FUNCTIONS[backend]
        device = runtime.execution_device(model.encoder)
        masks = [torch.ones((1, 1, n, n), dtype=torch.bool, device=device) for n in lengths]
    else:
        attend = t5.eager_attention_forward
        masks = [None] * len(lengths)
    spans = lengths, masks, attend
    return partial(model, input_ids=tokens, position_ids=positions,
                   attention_mask={"full_attention": spans, "sliding_attention": spans})


def encode_packed(model, inputs):
    """Return None to use the ordinary layerwise path outside the supported encoder layout."""
    encoder = model.encoder
    config = encoder.config
    backend = config._attn_implementation
    if (backend not in ("sdpa", "eager") or _NAME not in getattr(t5, "ALL_ATTENTION_FUNCTIONS", {})
            or not hasattr(t5, "sliding_window_bidirectional_mask_function")):
        return None
    lengths = [x["input_ids"].shape[1] for x in inputs]
    # Each input is tokenized separately, with no padding. Every token within
    # one caption is visible in both full and bidirectional sliding layers.
    if not config.sliding_window or max(lengths) > config.sliding_window or sum(lengths) > 8192:
        return None
    groups = []
    start = rows = 0
    for i, size in enumerate(lengths):
        if rows and rows + size > PACK_ROWS:
            groups.append(lengths[start:i])
            start, rows = i, 0
        rows += size
    groups.append(lengths[start:])
    if len(groups) == len(inputs):
        return None
    calls = []
    start = 0
    for group in groups:
        calls.append(_call(model, inputs[start:start + len(group)], group, backend))
        start += len(group)
    # Route only this encoder's attention calls. Keep the original Transformers
    # layers, RoPE, MMGP hooks, projections and feed-forward blocks intact.
    layers = encoder.layers
    configs = [layer.self_attn.config for layer in layers]
    packed = copy(configs[0])
    packed._attn_implementation = _NAME
    try:
        for layer in layers:
            layer.self_attn.config = packed
        if len(calls) == 1:
            with independent_rows(lengths), text_encoding_progress(layers, prompt_count=len(inputs), title="Encoding Text Prompts"):
                outputs = [calls[0]()]
        else:
            plans = [{} for _ in calls]
            outputs = encode_together(calls, layers, prompt_count=len(inputs),
                                      layer_context=lambda i: independent_rows(groups[i], plans[i]))
        return [x for output, group in zip(outputs, groups) for x in output.last_hidden_state[0].split(group)]
    finally:
        for layer, original in zip(layers, configs):
            layer.self_attn.config = original
