# Adapted from MeiGen-AI/LiveVAE (1f32b0b), Apache-2.0. See shared/image_vae/livevae/LICENSE.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""One causal latent per call. Checkpoints store gate-first SwiGLU, the
fifth (zero) carrier, latent statistics and only the encoder mean rows."""
from accelerate import init_empty_weights
import torch
from torch import nn
import torch.nn.functional as F

from mmgp import cuda_graphs, offload, runtime
from shared.image_vae import output
from shared.kernels import ops, vae_ops
from shared.kernels.dispatch import choose, cuda_inference
from shared.utils.phase_progress import check_abort
from .attention import attention, fused, fused_attention_available, rotary_tables


class Stream:
    """One previous K/V pair per layer, scoped to one video or spatial tile."""
    def __init__(self):
        self.cache = {}
        self.tables = {}
        self.ring = None
        self.owner = None
        self.rotary = None
        self.delta = None

    def begin(self, stage, device):
        blocks = stage.transformer_blocks
        if runtime.dynamic_state(blocks) and (runtime.dynamic_preload(blocks) or not runtime.weights_resident(blocks)):
            self.ring = stage.parked_ring or runtime.state_ring(blocks, "LiveVAE", resident="dynamic")
            stage.parked_ring = None
        elif device.type == "cuda" and not runtime.weights_resident(blocks):
            self.ring = runtime.state_ring(blocks, "LiveVAE", resident=True)

    def layer(self, i, x, last):
        if i not in self.cache and not last:
            shape = (*x.shape[:2], x.size(-1) // 64, 64)
            if self.ring is None:
                self.cache[i] = [x.new_empty(shape) for _ in range(2)]
            else:
                self.cache[i] = self.ring.reserve(i, [(shape, x.dtype)] * 2)
        return self.cache.get(i)

    def prepare(self, stage, x, grid, delta, last):
        if not self.tables:
            self.tables = rotary_tables(stage.h3, *grid, x.device, last)
        rope = self.tables[delta]
        if self.owner is None:
            if not cuda_graphs.is_enabled(stage):
                return rope
            # One fixed table per stream for both H3 time strides. The first
            # latent has no history and uses a one-position view of this table.
            b, n, dim = x.shape
            shapes = [((2, *t.shape[1:]), t.dtype) for t in rope]
            if self.ring is None:
                shapes += [((b, n, dim // 64, 64), x.dtype)] * (2 * len(stage.transformer_blocks))
            state = cuda_graphs.state_tensors(stage, "livevae", shapes, x.device)
            self.owner = stage
            self.rotary = state[:2]
            for i in range(2, len(state), 2):
                self.cache[i // 2 - 1] = state[i:i + 2]
        table = tuple(t[:rope[0].size(0)] for t in self.rotary)
        if delta is None or delta != self.delta:
            for dst, src in zip(table, rope):
                dst.copy_(src)
            self.delta = delta
        return table

    def close(self):
        if self.owner is not None:
            if self.ring is not None and runtime.dynamic_state(self.owner.transformer_blocks):
                # The ring releases its pages but keeps the addresses bound by
                # the shared graph. reserve() refills them on the next clip.
                self.ring.park()
                self.owner.parked_ring, self.ring = self.ring, None
                runtime.on_release(self.owner, self.owner.release_ring)
            cuda_graphs.park_state(self.owner, "livevae")
            self.owner = self.rotary = self.delta = None
        if self.ring is not None:
            self.ring.release()
            self.ring = None
        self.cache.clear()
        self.tables.clear()


def _normalize(x, layer):
    rows = x.view(-1, x.size(-1))
    result = ops.gather_rms_norm(rows, layer.eps, len(rows), weight=layer.weight)
    if result is None:
        return F.rms_norm(x.float(), layer.normalized_shape, layer.weight.float(), layer.eps).to(x.dtype)
    return result.view_as(x)


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=1e-5)
        self.norm2 = nn.RMSNorm(dim, eps=1e-5)
        self.scale1 = nn.Parameter(torch.empty(dim))
        self.scale2 = nn.Parameter(torch.empty(dim))
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.up = nn.Linear(dim, 8 * dim)
        self.down = nn.Linear(4 * dim, dim)

    def _project(self, x):
        # Both raw and rotated Q/K are needed in the same attention row.
        # Share the prepared input across all three projections.
        modules = (self.q, self.k, self.v)
        b, length, dim = x.shape
        shape = (b, length, dim // 64, 64)
        if offload.linear_rows_supported(modules, x):
            holder, x = [x], None
            rows = offload.prepare_linear_input(holder, modules)
            return [offload.linear_rows(m, rows, 0, dim).view(shape) for m in modules]
        return [m(x).view(shape) for m in modules]

    # Only the two history inputs change addresses between layers. The rotary
    # table is common to the entire tower, and x is the only activation.
    cuda_graph_cache_inputs = slice(1, 3)

    def cuda_graph_replay_state(self):
        return ()  # All layer-local state is passed explicitly.

    def cuda_graph_replay_key(self, x, cache, grid, rope):
        if type(self) is not Block or cache is None:
            return None
        return (self.q.out_features, self.norm1.eps, self.norm2.eps, grid, rope[0].shape)

    def forward(self, x, cache, grid, rope):
        rows = attention(self._project(_normalize(x, self.norm1)), cache, grid, rope)
        vae_ops.scaled_residual([self.out(rows)], self.scale1, x, write_residual=True)
        del rows
        ops.mlp([_normalize(x, self.norm2)], self.up, self.down, "swiglu", residual=x, gate=self.scale2)
        return x


class Stage(nn.Module):
    def __init__(self, h3, encoding):
        super().__init__()
        self.h3, self.encoding = h3, encoding
        self.z_dim = 24 if h3 else 48
        dim = 64 * ((32 if encoding else 40) if h3 else (40 if encoding else 39))
        self.register_buffer("latent_mean", torch.empty(1, self.z_dim, 1, 1, 1))
        self.register_buffer("latent_std", torch.empty_like(self.latent_mean))
        self.register_tokens = nn.Parameter(torch.empty(1, 5, dim))
        self.proj_in = nn.Linear(3072 if encoding else self.z_dim, dim)
        self.transformer_blocks = nn.ModuleList(Block(dim) for _ in range(12))
        self.norm_out = nn.LayerNorm(dim, eps=1e-5)
        self.proj_out = nn.Linear(dim, self.z_dim if encoding else 3072)
        self._model_dtype = torch.bfloat16
        self._convertWeightsFloatTo = None
        self.parked_ring = None

    def release_ring(self):
        if self.parked_ring is not None:
            self.parked_ring.release()
            self.parked_ring = None

    def _embed(self, x, h, w, span):
        batch = x.size(0)
        if self.encoding:
            if span < 4:
                x = F.pad(x, (0, 0, 0, 0, 4 - span, 0))
            x = x.reshape(batch, 3, 4, h, 16, w, 16).permute(0, 3, 5, 1, 2, 4, 6)
        else:
            x = (x * self.latent_std + self.latent_mean).permute(0, 2, 3, 4, 1)
        x = self.proj_in(x.reshape(batch, h * w, -1))
        return torch.cat((x, self.register_tokens.expand(batch, -1, -1)), dim=1)

    def _output(self, x, h, w, span, rounding):
        batch = x.size(0)
        x = self.proj_out(self.norm_out(x[:, :h * w]))
        if self.encoding:
            x = x.view(batch, 1, h, w, self.z_dim).permute(0, 4, 1, 2, 3)
            return (x - self.latent_mean) / self.latent_std
        x = x.view(batch, h, w, 3, 4, 16, 16)
        if rounding and choose(owned_triton=fused is not None and x.is_contiguous() and cuda_inference(x)):
            return fused.unpatch_bytes(x, span, rounding == "truncate")
        x = x[:, :, :, :, -span:].permute(0, 3, 4, 1, 5, 2, 6).reshape(batch, 3, span, h * 16, w * 16)
        if rounding == "truncate":
            return output.float_to_video_bytes(x)
        return output.float_to_uint8(x.float()) if rounding else x

    def forward(self, x, stream, delta, span, last, rounding=None):
        h, w = x.shape[-2:]
        if self.encoding:
            h, w = h // 16, w // 16
        grid = (h, w)
        if delta is None:
            if stream.tables:
                stream.close()
            if not last:
                stream.begin(self, x.device)
        # A still has no replay. A streamed tower establishes its placement
        # on the initial pass. Keep the stream eager if it began with plain KV.
        eligible = (not last and stream.ring is None if delta is None
                    else stream.owner is not None or stream.ring is not None)
        enabled = eligible and choose(owned_triton=fused_attention_available(x, grid)) is not None
        with cuda_graphs.scope(enabled):
            x = cuda_graphs.pooled(self, self._embed, x, h, w, span)
            rope = stream.prepare(self, x, grid, delta, last)
            for i, block in enumerate(self.transformer_blocks):
                cache = stream.layer(i, x, last)
                x = block(x, cache, grid, rope)
                if stream.ring is not None and not last:
                    if delta is None:
                        stream.ring.store(i, cache, current=True)
                    else:
                        stream.ring.update(i, slice(0, x.size(0)))
                check_abort()
            return cuda_graphs.pooled(self, self._output, x, h, w, span, rounding)


def load_stage(path, h3, encoding):
    with init_empty_weights(include_buffers=True):
        stage = Stage(h3, encoding)
    offload.load_model_data(stage, path, default_dtype=torch.bfloat16)
    return stage.eval().requires_grad_(False)
