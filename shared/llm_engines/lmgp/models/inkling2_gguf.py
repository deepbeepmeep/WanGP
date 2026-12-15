# Copyright (c) 2026 DeepBeepMeep - WanGP Community License 2.0 (see LICENSE.txt)
"""Restore the Inkling 2 module layout from llama.cpp's inkling2_loop GGUF.
The expert gate and up projections are stored apart in the WanGP checkpoint
and mapped as they are; llama.cpp's own files pack them as consecutive halves
of one tensor, which are copied apart. The checkpoint's GGUF linears use the
shared loader and the drafter shares its target's packed vocabulary projection.
"""
import torch

from shared.qtypes.gguf import GGUFFirstRowsLinear
from .inkling2 import OutputStage, softcap
from .inkling2_draft import draft_state_dict


_BLOCK = {
    "attn_gate": "attn.gate_attn.weight", "attn_q": "attn.wq_du.weight",
    "attn_k": "attn.wk_dv.weight", "attn_v": "attn.wv_dv.weight",
    "attn_output": "attn.wo_ud.weight", "attn_rel": "attn.wr_du.weight",
    "attn_sink_proj": "attn.attn_sink_proj.weight", "attn_rel_bias": "attn.rel_logits_proj.proj",
    "attn_q_clip": "attn.q_l2_clip.scale", "attn_rel_clip": "attn.rel_l2_clip.scale",
    "attn_norm": "attn_norm.weight", "attn_q_inp_norm": "q_input_norm.weight",
    "attn_k_inp_norm": "k_input_norm.weight", "attn_v_inp_norm": "v_input_norm.weight",
    "ffn_gate_inp": "mlp.gate.weight", "exp_probs_b": "mlp.gate.bias",
    "ffn_norm": "mlp_norm.weight", "attn_post_conv": "attn_sconv.weight",
    "ffn_post_conv": "mlp_sconv.weight", "attn_v_conv_proj": "attn.v_sconv.weight_proj",
    "attn_k_conv_proj": "attn.k_sconv.weight_proj",
}
_GLOBAL = {"output_norm.weight": "norm.weight", "output_res_query.weight": "attn_res.output_query",
           "token_embd.weight": "embed.weight", "token_embd_norm.weight": "embed_norm.weight"}


class PackedHead(OutputStage, torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.vocab, self.cap = c.vocab, c.logit_softcap
        self.proj = torch.nn.Linear(c.hidden, c.vocab_rows, bias=False, dtype=torch.bfloat16)

    def bind_weight(self):
        self.proj = GGUFFirstRowsLinear(self.proj, self.proj.out_features, packed_only=True)

    def forward(self, hidden):
        rows = hidden.reshape(-1, hidden.shape[-1])
        if 4 < rows.shape[0] <= 8:
            # DSpark verifies up to eight rows. Above four the Q5_K kernel can round a row
            # differently from single-token decode. Short MMVQ batches preserve the row's logits.
            logits = torch.cat([self.proj(group) for group in rows.split(4)])
        else:
            logits = self.proj(rows)
        return softcap(logits[:, :self.vocab].float(), self.cap).reshape(*hidden.shape[:-1], self.vocab)


def preprocess(model):
    expected = model.state_dict()

    def convert(sd, quant_map=None, tied_map=None):
        if "fuse_weight" in sd:
            return draft_state_dict(sd), quant_map, tied_map
        result, queries, kv_queries = {}, {}, {}
        for key, source in sd.items():
            raw = source.as_subclass(torch.Tensor)
            value = raw
            if key == "output.weight":
                result["unembed.proj.weight"] = source
                continue
            elif key in _GLOBAL:
                name = _GLOBAL[key]
            else:
                _, number, field, suffix = key.split(".")
                layer = int(number)
                prefix = f"layers.{layer}."
                if field == "ffn_gate_up_exps":
                    # llama.cpp's own layout: the two halves alternate per expert, and MMGP pages each bank by consecutive per-expert
                    # byte ranges: copied apart, into private RAM
                    gate, up = raw.chunk(2, dim=1)
                    result[prefix + "mlp.experts.gate_exps"] = gate.contiguous()
                    result[prefix + "mlp.experts.up_exps"] = up.contiguous()
                    continue
                if field in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):  # gate and up stored apart in the WanGP checkpoint: every bank is the file's own bytes
                    result[prefix + "mlp.experts." + field[4:]] = raw
                    continue
                if field == "loop_msg_query":
                    queries[layer], kv_queries[layer] = raw[[0, 3]], raw[1:3]
                    continue
                if field.endswith("_res_query"):
                    name = f"attn_res.attn_queries.{layer-1}" if field == "attn_res_query" else f"attn_res.mlp_queries.{layer}"
                elif field.startswith("loop_"):
                    _, role, _, part = field.split("_")
                    role = {"q": "attn", "ffn": "mlp"}.get(role, role)
                    name = prefix + f"controllers.{role}.{part}_weight"
                elif field in ("attn_k_conv", "attn_v_conv"):
                    side = field[5]
                    module = prefix + f"attn.{side}_sconv."
                    if module + "static_w" in expected:
                        name, value = module + "static_w", raw.T.flip(0).contiguous()
                    else:
                        name, value = module + "weight", raw.unsqueeze(1)
                else:
                    name = prefix + _BLOCK[field]
                    if field == "attn_rel_bias":
                        value = raw.T.contiguous()
                    elif field.endswith("_post_conv"):
                        value = raw.unsqueeze(1)
            if value.is_floating_point():
                result[name] = value.to(expected[name].dtype).reshape(expected[name].shape)
            else:
                result[name] = source
        result["middle_cycle_cross_pass_queries"] = torch.cat([queries[k] for k in sorted(queries)])
        result["middle_cycle_cross_pass_kv_queries"] = torch.cat([kv_queries[k] for k in sorted(kv_queries)])
        return result, quant_map, tied_map

    return convert
