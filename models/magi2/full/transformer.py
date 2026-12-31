# Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. See LICENSE and NOTICE.
# Modified for WanGP by DeepBeepMeep, 2026. Single GPU, MMGP weight streaming and shared WanGP kernels.
"""Full MAGI-2 (inference/model/magi2.py). The shared transformer handles attention, routing and LoRA splitting."""

import hashlib
import json
import os

import torch
import torch.nn.functional as F
from mmgp import expert_plan, offload, runtime
from torch import nn

from ..preview_model import (AUDIO, VIDEO, ROWS, Attention, Magi2Transformer, ModalityLinear, ModalityRMSNorm, MultiHeadMoE,
                             PreAdapter, checkpoint_splits, hyper_connect_, make_linear, mhc_norm_project, rms_norm)
from . import SCALE_MODULES, SINGLE_FILE_MODULES, mhc_mix, mhc_projection
from shared import attention_kit
from shared.kernels import dispatch, kernel_policy, ops
from shared.utils import files_locator as fl
from shared.utils.hf import remaining_checkpoint_urls

HIDDEN = 6144
STREAMS = 4
WIDTH = HIDDEN * STREAMS
ROUTED = 8192
ROUTED_HEADS = 16
TOP_K = 8
# Bound the FP32 working set of the weightless norms on the 24576-wide residual.
NORM_ROWS = mhc_projection.ROWS
PROJECTION_ROWS = 16384
MLP_ROWS = 4096
EXPERT_ROWS = 32768
EXPERT_WIDTH = 2048
# At four full expert batches the routed matrix alone reaches 2 GiB.
# The longer bank kernels give MMGP more time to refill each transfer slot.
LONG_PASS_ROWS = 4 * EXPERT_ROWS
LONG_RING_BYTES = 384 << 20
# The split and merge scratch is free while the banks run. Use the same budget
# for routed pairs, allowing two 16-bit intermediate vectors for each pair.
TILED_SCRATCH = MLP_ROWS * HIDDEN * 2 * 4
TILED_EXPERT_ROWS = TILED_SCRATCH // (TOP_K * EXPERT_WIDTH * 4)


def _block_plan(device, tokens, ring_bytes, workspace, *, ring_key=None, row_limit=EXPERT_ROWS, owner=None):
    """Four BF16 streams stay live. Each bank replaces its slice of the routed heads."""
    if tokens >= LONG_PASS_ROWS and attention_kit.chunker != "off":
        row_limit = min(row_limit, EXPERT_ROWS // 2)
    return attention_kit.expert_input_plan(
        device, ("magi2 block", tokens), tokens, workspace, residual=tokens * WIDTH * 2,
        routed=ROUTED * 2, projection=HIDDEN * 2, scratch=TILED_SCRATCH, batch_rows=EXPERT_ROWS, row_limit=row_limit,
        tile_batch_rows=TILED_EXPERT_ROWS, ring_bytes=ring_bytes, ring_key=ring_key, min_tile=MLP_ROWS, owner=owner)


class HyperConnection(nn.Module):
    def __init__(self, modalities, by_rows=False):
        super().__init__()
        self.by_rows = by_rows
        self.proj = make_linear(WIDTH, 24, modalities, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(24, dtype=torch.float32))

    def _project(self, s, seq):
        h = torch.empty(s.shape[0], 24, device=s.device, dtype=torch.float32)
        eligible = mhc_mix.eligible(s)
        approximate = kernel_policy.allow_approximate()
        spans = seq.spans() if isinstance(self.proj, ModalityLinear) else [(0, 0, s.shape[0])]
        for modality, first, last in spans:
            proj = self.proj.experts[modality] if isinstance(self.proj, ModalityLinear) else self.proj
            # Bypassing the linear is only valid for a resident, unmodified FP32 projection.
            plain = (eligible and proj.weight.device == s.device and proj.weight.dtype == torch.float32
                     and proj.weight.is_contiguous() and proj.bias is None and not offload.lora_active(proj))
            plan = None
            if plain and not approximate and last - first >= NORM_ROWS:
                plan = mhc_projection.verified_plan(s[first:first + NORM_ROWS].flatten(1), proj.weight)
            fused = dispatch.choose("MAGI-2 Full mHC Projection", owned_triton=(plain and approximate) or plan is not None)
            if fused and approximate:
                phi = proj.weight.t().contiguous()
                mhc_norm_project(s[first:last].flatten(1), None, phi, 1e-6, h[first:last])
                del phi
                continue
            # A shorter final GEMM can use a different reduction order. Keep it native.
            if fused:
                stop = first + (last - first) // NORM_ROWS * NORM_ROWS
                mhc_projection.project(s[first:stop].flatten(1), proj.weight, h[first:stop], plan)
                first = stop
            for start in range(first, last, NORM_ROWS):
                stop = min(start + NORM_ROWS, last)
                rows = F.rms_norm(s[start:stop].flatten(1).float(), (WIDTH,), eps=1e-6)
                h[start:stop] = proj(rows)
                del rows
        return h

    def forward(self, s, seq, *, ranged=False):
        h = self._project(s, seq)
        pre, post, mix = mhc_mix.gates(h, self.bias, s)
        del h
        if ranged or (self.by_rows and len(s) > PROJECTION_ROWS):
            # The residual is borrowed until the branch returns. Recreate just the mixed
            # rows the next projection needs, including the shared experts after routing.
            x = offload.RowSource((len(s), HIDDEN), s.dtype, s.device,
                                  lambda first, last: mhc_mix.mixed_input(s[first:last], pre[first:last]))
        else:
            x = mhc_mix.mixed_input(s, pre)
        return [x], post, mix


class DenseMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_norm = ModalityRMSNorm(HIDDEN, 3, unit_offset=False)
        self.gate_up_proj = ModalityLinear(HIDDEN, 2 * 16384, 3)
        self.down_proj = ModalityLinear(16384, HIDDEN, 3)

    def forward(self, x_list, seq):
        x = x_list.pop()
        self.pre_norm(x, seq, out=x)
        for m, first, last in seq.spans():
            ops.mlp([x[first:last]], self.gate_up_proj.experts[m], self.down_proj.experts[m], "swiglu7_split")
        return x


class MoELayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_norm = ModalityRMSNorm(HIDDEN, 3, unit_offset=False)
        self.split_linear = make_linear(HIDDEN, ROUTED, 1)
        self.merge_linear = make_linear(ROUTED, HIDDEN, 1)
        self.moe_mlp = MultiHeadMoE(ROUTED, heads=ROUTED_HEADS, top_k=TOP_K, expert_size=EXPERT_WIDTH, route_scale=5.16, ema=False)
        self.max_prefill_rows = EXPERT_ROWS
        self.shared_gate_up_proj = make_linear(HIDDEN, 4096, 1)
        self.shared_down_proj = make_linear(2048, HIDDEN, 1)
        self.modality_gate_up_proj = ModalityLinear(HIDDEN, 4096, 3)
        self.modality_down_proj = ModalityLinear(2048, HIDDEN, 3)

    def _normalized(self, source, m, first, last):
        norm = self.pre_norm
        weight = norm.weight.view(norm.modalities, norm.dim)[m]
        return rms_norm(source.fill(first, last), weight, norm.eps, source.dtype, norm.unit_offset)

    def forward(self, x_list, seq, *, tiled=False, residual=None, expert_rows=None):
        x = x_list.pop()
        ranged = isinstance(x, offload.RowSource)
        limit = min(self.max_prefill_rows, expert_rows or (TILED_EXPERT_ROWS if tiled else EXPERT_ROWS))
        for bank in self.moe_mlp.banks:
            bank.max_prefill_rows = limit
        if ranged:
            # Keep only one routed matrix. Neither the full mixed input nor its prepared
            # copy has to live across the 16 banks. Each expert streams once per tile.
            chunk = MLP_ROWS if tiled else PROJECTION_ROWS
            # Each bank consumes one contiguous head. Store that layout from
            # the split onward, joining only the rows about to be merged.
            if residual is not None and x.rows() > chunk:
                heads = torch.empty((ROUTED_HEADS, x.rows(), ROUTED // ROUTED_HEADS), device=x.device, dtype=x.dtype).transpose(0, 1)
            else:
                heads = torch.empty((x.rows(), ROUTED), device=x.device, dtype=x.dtype)
            for m, first, last in seq.chunks(rows=chunk):
                prepared = offload.prepare_linear_input([self._normalized(x, m, first, last)], [self.split_linear])
                if heads.ndim == 3:
                    split = offload.linear_rows(self.split_linear, prepared, 0, ROUTED)
                    heads[first:last].copy_(split.view_as(heads[first:last]))
                    del split
                else:
                    offload.linear_rows(self.split_linear, prepared, 0, ROUTED, out=heads[first:last])
                del prepared
            heads = self.moe_mlp(heads, None, x.rows(), x.device)
            out = heads[:, :HIDDEN] if residual is None else None
        else:
            self.pre_norm(x, seq, out=x)
            prepared = offload.prepare_linear_input([x], [self.split_linear])
            heads = self.moe_mlp(prepared, self.split_linear, x.shape[0], x.device)
            del prepared
            out = x
        # Both shared branches have consumed these input rows before the merge writes them back.
        # Keep the trained BF16 addition order, routed + (shared + modality).
        for m, first, last in seq.chunks(rows=MLP_ROWS if tiled else ROWS):
            rows = self._normalized(x, m, first, last) if ranged else x[first:last]
            shared = ops.mlp([rows.clone()], self.shared_gate_up_proj, self.shared_down_proj, "swiglu7_split")
            pending, rows = [rows], None
            ops.mlp(pending, self.modality_gate_up_proj.experts[m], self.modality_down_proj.experts[m], "swiglu7_split", residual=shared)
            routed = self.merge_linear(heads[first:last].reshape(last - first, ROUTED))
            if residual is None:
                torch.add(routed, shared, out=out[first:last])
            else:
                streams, post, mix = residual
                mhc_mix.moe_residual_(streams[first:last], routed, shared, post[first:last], mix[first:last])
            del routed, shared
        return out if residual is None else None


class Layer(nn.Module):
    def __init__(self, index):
        super().__init__()
        dense = index in (0, 1, 38, 39)
        modalities = 3 if dense else 1
        self.attention = Attention(HIDDEN, 64, 128, modalities, kv_heads=8, unit_offset=False, gate_dtype=torch.float32)
        self.attention.projection_rows = PROJECTION_ROWS
        self.mlp = DenseMLP() if dense else MoELayer()
        self.mhc_attn = HyperConnection(modalities)
        self.mhc_mlp = HyperConnection(modalities, by_rows=not dense)

    def forward(self, x, seq, tile_rows=0, attention_room=None, expert_rows=None):
        streams = x.view(-1, STREAMS, HIDDEN)
        tiles = self.attention.input_plan(x, seq, attention_room) if attention_room is not None else None
        for mix, branch in ((self.mhc_attn, self.attention), (self.mhc_mlp, self.mlp)):
            ranged = tiles is not None if branch is self.attention else bool(tile_rows)
            rows, post, res = mix(streams, seq, ranged=ranged)
            if not ranged:
                if isinstance(branch, MoELayer):
                    branch(rows, seq, residual=(streams, post, res), expert_rows=expert_rows)
                else:
                    hyper_connect_(streams, branch(rows, seq), post, res)
                continue
            def update(first, last, out):
                hyper_connect_(streams[first:last], out, post[first:last], res[first:last])
            if branch is self.attention:
                branch(rows, seq, tiles=tiles, update=update)
                continue
            source = rows.pop()
            moe = isinstance(branch, MoELayer)
            step = tile_rows if moe else MLP_ROWS
            for first in range(0, len(x), step):
                last = min(len(x), first + step)
                local = seq.row_slice(first, last)
                if moe:
                    part = offload.RowSource((last - first, HIDDEN), x.dtype, x.device,
                                             lambda a, b, offset=first: source.fill(offset + a, offset + b))
                    branch([part], local, tiled=True, residual=(streams[first:last], post[first:last], res[first:last]), expert_rows=expert_rows)
                else:
                    update(first, last, branch([source.fill(first, last)], local))
        return x


class PostAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.final_linear_video = make_linear(WIDTH, 48, 1, dtype=torch.float32)
        self.final_linear_audio = make_linear(WIDTH, 64, 1, dtype=torch.float32)

    @staticmethod
    def _project(x, linear):
        out = torch.empty(len(x), linear.out_features, device=x.device, dtype=torch.float32)
        for start in range(0, len(x), NORM_ROWS):
            part = x[start:start + NORM_ROWS]
            out[start:start + NORM_ROWS] = linear(F.rms_norm(part.float(), (WIDTH,), eps=1e-6))
        return out

    def forward(self, x, seq):
        video = seq.sizes[VIDEO]
        return (self._project(x[:video], self.final_linear_video),
                self._project(x[video:video + seq.sizes[AUDIO]], self.final_linear_audio))


class FullTransformer(Magi2Transformer):
    # The 480 MiB FP32 text projection is only live during embedding. Give
    # MMGP the option to reuse its slot when streaming the transformer.
    _offload_separate_blocks = ("pre_adapter.text_embedder",)

    def __init__(self):
        block = nn.Module()
        block.layers = nn.ModuleList(Layer(i) for i in range(40))
        super().__init__({"hidden_size": HIDDEN}, PreAdapter(WIDTH, None, 48, 64, 5120), PostAdapter(), block)
        runtime.next_block(self.pre_adapter.text_embedder, self.block.layers[0])

    def _ring_limit(self, tokens):
        if tokens >= LONG_PASS_ROWS and attention_kit.chunker != "off":
            return min(self.expert_ring_bytes, LONG_RING_BYTES)
        return self.expert_ring_bytes

    def _block_plan(self, device, tokens):
        # All routed layers in Full share the same expert geometry and format.
        mlp = next((layer.mlp for layer in self.block.layers if isinstance(layer.mlp, MoELayer)), None)
        if mlp is None:
            sizes, ring, key = expert_plan.Workspace(0, 0, 0), 0, None
        else:
            moe = mlp.moe_mlp
            bank = moe.banks[0]
            sizes = expert_plan.workspace(bank, moe.top_k)
            ring, key = runtime.expert_ring(self, bank, tokens, self.expert_ring_bytes, initial=self._ring_limit(tokens),
                                            signature=(moe.top_k, sizes, attention_kit.chunker))
        plan = self._expert_plan = _block_plan(device, tokens, ring, sizes, ring_key=key, owner=self,
                                               row_limit=mlp.max_prefill_rows if mlp is not None else EXPERT_ROWS)
        return plan.tile_rows, plan.attention_room

    def limit_memory(self, capacity):
        """Set the streaming limits before MMGP plans the ordinary block slots."""
        if capacity > 16 << 30:
            return
        if capacity > 8 << 30:
            # A pass retaining both routed slots and intermediate rows can
            # need the two speculative block buffers (2 x 687 MiB) to fit a
            # single sweep. Expert transfers still overlap with attention.
            moe = next(layer.mlp.moe_mlp for layer in self.block.layers if isinstance(layer.mlp, MoELayer))
            workspace = expert_plan.workspace(moe.banks[0], moe.top_k)
            if workspace.slots and workspace.scratch:
                runtime.limit_streaming(self, prefetch_window=0, ram_floor=0)
            return
        # Bound both projection and expert scratch on an 8 GiB card.
        self.expert_ring_bytes = 256 << 20
        runtime.limit_streaming(self, prefetch_window=0, ram_floor=14 << 30)
        layers = self.block.layers
        for i, layer in enumerate(layers):
            if isinstance(layer.mlp, DenseMLP):
                layer.attention.projection_rows = 4096
                # The single-block shuttle can still load the next layer. Avoid a second
                # ordinary block during dense attention and at the transition into it.
                runtime.next_block(layer, None)
                if i:
                    runtime.next_block(layers[i - 1], None)
            else:
                layer.mlp.max_prefill_rows = 8192

    def split_map(self):
        return {name: {"mapped_modules": [target for target, _, _ in parts], "split_sizes": [stop - start for _, start, stop in parts]}
                for name, parts in checkpoint_splits(self).items()}


def _checkpoint_weights(first_path, index_path):
    expert_rows = (".moe_mlp.W_gate_up.", ".moe_mlp.W_down.")
    if index_path is None:
        if remaining_checkpoint_urls(first_path):
            raise ValueError("Missing index for multipart MAGI-2 checkpoint")
        return offload.load_sd(first_path, expert_rows=expert_rows)[0]
    with open(index_path, encoding="utf-8") as index:
        expected = json.load(index)["weight_map"]
    state = {}
    # Derive sibling paths from WanGP's resolved first part, never from untrusted filenames in an index.
    for path in [first_path, *remaining_checkpoint_urls(first_path)]:
        part = offload.load_sd(path, expert_rows=expert_rows)[0]
        name = os.path.basename(path)
        if any(expected.get(key) != name for key in part):
            raise ValueError(f"{name} does not match the MAGI-2 checkpoint index")
        state.update(part)
    if len(state) != len(expected):
        raise ValueError(f"MAGI-2 checkpoint is missing {len(expected) - len(state)} indexed tensors")
    return state


def _local_module(first_path):
    # Prefer the chosen checkpoint's own directory, including the original
    # local filename. Another checkpoint root can hold the published file.
    folder = os.path.dirname(first_path)
    release = os.path.basename(folder)
    names = (SCALE_MODULES[release],) if release in SCALE_MODULES else SCALE_MODULES.values()
    for name in (*names, "model.wangp.safetensors"):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    if release in SCALE_MODULES:
        return fl.locate_file(os.path.join(release, SCALE_MODULES[release]), error_if_none=False)


def _single_file_module(first_path):
    entry = SINGLE_FILE_MODULES.get(os.path.basename(first_path))
    if entry is None:
        return None, None
    if os.path.getsize(first_path) != entry.size:
        return None, None
    with open(first_path, "rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if length > (16 << 20) or hashlib.sha256(f.read(length)).hexdigest() != entry.header_sha256:
            return None, None
    local = os.path.join(os.path.dirname(first_path), entry.filename)
    if not os.path.isfile(local):
        local = fl.locate_file(entry.filename, error_if_none=False)
    return local, entry


def load_shards(first_path, index_path=None, modules=()):
    """Merge optional WanGP modules before quantization detection and projection splitting."""
    state = _checkpoint_weights(first_path, index_path)
    paths = list(modules)
    entry = None
    if index_path is None:
        local, entry = _single_file_module(first_path)
    else:
        local = _local_module(first_path)
    if local and not any(os.path.samefile(local, path) for path in paths):
        paths.append(local)
    for path in paths:
        name = os.path.basename(path)
        single = any(name == module.filename for module in SINGLE_FILE_MODULES.values())
        if single:
            from mmgp.safetensors2 import load_metadata_state_dict
            _, metadata = load_metadata_state_dict(str(path))
            if entry is None or name != entry.filename or not metadata or metadata.get("wangp_header_sha256") != entry.header_sha256:
                raise ValueError(f"WanGP module does not match the MAGI-2 checkpoint header: {path}")
        elif index_path is not None and name in (*SCALE_MODULES.values(), "model.wangp.safetensors"):
            from mmgp.safetensors2 import load_metadata_state_dict
            _, metadata = load_metadata_state_dict(str(path))
            with open(index_path, "rb") as index:
                digest = hashlib.sha256(index.read()).hexdigest()
            if not metadata or metadata.get("wangp_index_sha256") != digest:
                raise ValueError(f"WanGP module does not match the MAGI-2 checkpoint index: {path}")
        extra = offload.load_sd(path)[0]
        if single and (metadata.get("weight_count") != str(entry.weight_count) or len(extra) != 2 * entry.weight_count):
            raise ValueError(f"Incomplete MAGI-2 scale module: {path}")
        duplicate = state.keys() & extra.keys()
        if duplicate:
            raise ValueError(f"Duplicate MAGI-2 tensor in {path}: {min(duplicate)}")
        state.update(extra)
    return state


def prepare_weights(sd):
    """Expose views of the 16 heads of each expert bank before MMGP identifies the ordinary quantized linears."""
    for key in list(sd):
        if key.endswith(".comfy_quant") and ".moe_mlp.W_" in key:
            # MMGP identifies the split banks by their tensors. Leave each
            # ordinary projection's declaration for its quantization handler.
            del sd[key]
        elif key.endswith(".attention.sinks"):
            sd[key] = sd[key].view(1, -1)
        elif key.endswith(".moe_mlp.router.weight"):
            sd[key.removesuffix("router.weight") + "gate"] = sd.pop(key)
        elif ".moe_mlp.W_" in key:
            name, field = key.split(".moe_mlp.")
            matrix, suffix = field.split(".")
            dest = matrix + suffix.removeprefix("weight")
            tensor = sd.pop(key)
            if suffix != "weight" and tensor.shape[0] != 16 * 256:
                # Projection-wide fields are shared by every head and expert.
                sd[f"{name}.moe_mlp.{dest}"] = tensor
                continue
            if tensor.shape[0] != 16 * 256:
                raise ValueError(f"{key} must hold 16 heads of 256 experts")
            if tensor.ndim == 1:  # MMGP streams each expert as a row of bytes, including one scalar per matrix.
                tensor = tensor[:, None]
            for head, part in enumerate(tensor.split(256, dim=0)):
                sd[f"{name}.moe_mlp.banks.{head}.{dest}"] = part
    return sd
