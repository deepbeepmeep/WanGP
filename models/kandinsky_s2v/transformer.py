# Copyright (c) 2026 Kandinsky Lab. MIT License (see LICENSE).
# Kandinsky S2V 1.0 speech-to-video DiT for WanGP. Same math and rounding points as the Diffusers port
# (diffusers.models.transformers.transformer_kandinsky_s2v), with the element-wise passes run by chunks of tokens so no FP32
# copy of the whole packed sequence is ever held. Module names match the released checkpoints.
import math
from itertools import pairwise

import torch
import torch.nn.functional as F
from shared.attention import pay_attention
from shared.utils.phase_progress import check_abort
from torch import nn

_CHUNK_ELEMENTS = 1 << 24  # FP32 scratch bound (64 MB) of the element-wise passes
_FFN_ELEMENTS = 1 << 29  # FFN intermediate bound per chunk of tokens (1 GB in BF16)


def get_freqs(dim, max_period=10000.0):
    return torch.exp(-math.log(max_period) * torch.arange(start=0, end=dim, dtype=torch.float32) / dim)


def _row_chunks(rows, width, elements=_CHUNK_ELEMENTS):
    step = max(1, elements // max(width, 1))
    return [(start, min(start + step, rows)) for start in range(0, rows, step)]


def scale_shift_norm(x, scale, shift, segments, norm=None):
    """(norm(x.float()) * (scale + 1) + shift).type_as(x) for x (tokens, dim). segments: (stop, row) pairs, the tokens before each
    stop take that row of scale / shift (the clean memory and reference rows, then the noisy ones)."""
    out = torch.empty_like(x)
    start = 0
    for stop, row in segments:
        scale_row, shift_row = scale[row].float() + 1.0, shift[row].float()
        for first, last in _row_chunks(stop - start, x.shape[-1]):
            part = x[start + first:start + last].float()
            part = F.layer_norm(part, x.shape[-1:]) if norm is None else norm(part)
            out[start + first:start + last] = part.mul_(scale_row).add_(shift_row)
        start = stop
    return out


def gate_add_(x, out, gate, segments):
    """x = (x.float() + gate.float() * out.float()).type_as(x), in place."""
    start = 0
    for stop, row in segments:
        gate_row = gate[row].float()
        for first, last in _row_chunks(stop - start, x.shape[-1]):
            rows = slice(start + first, start + last)
            x[rows] = (x[rows].float() + gate_row * out[rows].float()).type_as(x)
        start = stop
    return x


def apply_rotary(x, rope):
    """RoPE in FP32 of x (tokens, heads, head_dim) with rope (tokens, 1, head_dim / 2, 2, 2), by chunks of tokens."""
    out = torch.empty_like(x)
    for first, last in _row_chunks(x.shape[0], x.shape[1] * x.shape[2] * 2):
        part = x[first:last]
        part = part.reshape(*part.shape[:-1], -1, 1, 2).float()
        out[first:last] = (rope[first:last].float() * part).sum(dim=-1).reshape(out[first:last].shape).to(x.dtype)
    return out


class TimeEmbeddings(nn.Module):
    def __init__(self, model_dim, time_dim, max_period=10000.0):
        super().__init__()
        self.freqs = get_freqs(model_dim // 2, max_period)  # a CPU attribute, never a checkpoint weight
        self.in_layer = nn.Linear(model_dim, time_dim, bias=True)
        self.activation = nn.SiLU()
        self.out_layer = nn.Linear(time_dim, time_dim, bias=True)

    def forward(self, time):
        args = torch.outer(time.to(torch.float32), self.freqs.to(device=time.device))
        return self.out_layer(self.activation(self.in_layer(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))))


class GeneralEmbeddings(nn.Module):
    """Linear projection then an FP32 LayerNorm: text, pooled text and speech."""

    def __init__(self, dim, model_dim):
        super().__init__()
        self.in_layer = nn.Linear(dim, model_dim, bias=True)
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=True)

    def forward(self, embed):
        embed = self.in_layer(embed)
        return self.norm(embed.float()).type_as(embed)


class VisualEmbeddings(nn.Module):
    def __init__(self, visual_dim, model_dim, patch_size):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.in_layer = nn.Linear(math.prod(patch_size) * visual_dim, model_dim)

    def forward(self, x):
        duration, height, width, channels = x.shape
        p_t, p_h, p_w = self.patch_size
        x = x.view(duration // p_t, p_t, height // p_h, p_h, width // p_w, p_w, channels).permute(0, 2, 4, 1, 3, 5, 6).flatten(3, 6)
        return self.in_layer(x)


class Modulation(nn.Module):
    """AdaLN parameters, computed in FP32 from the BF16 checkpoint weights as the Diffusers port does."""

    def __init__(self, time_dim, model_dim, num_params):
        super().__init__()
        self.activation = nn.SiLU()
        self.out_layer = nn.Linear(time_dim, num_params * model_dim)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, dtype=torch.float32):
            return self.out_layer(self.activation(x.float()))


class FeedForward(nn.Module):
    def __init__(self, dim, ff_dim):
        super().__init__()
        self.in_layer = nn.Linear(dim, ff_dim, bias=False)
        self.activation = nn.GELU()
        self.out_layer = nn.Linear(ff_dim, dim, bias=False)

    def forward(self, x):
        return self.out_layer(self.activation(self.in_layer(x)))


class Attention(nn.Module):
    def __init__(self, num_channels, head_dim):
        super().__init__()
        self.num_heads = num_channels // head_dim
        self.to_query = nn.Linear(num_channels, num_channels, bias=True)
        self.to_key = nn.Linear(num_channels, num_channels, bias=True)
        self.to_value = nn.Linear(num_channels, num_channels, bias=True)
        self.query_norm = nn.RMSNorm(head_dim)
        self.key_norm = nn.RMSNorm(head_dim)
        self.out_layer = nn.Linear(num_channels, num_channels, bias=True)

    def _project(self, x, cond, rope):
        query = self.to_query(x).unflatten(-1, (self.num_heads, -1))
        key = self.to_key(cond).unflatten(-1, (self.num_heads, -1))
        value = self.to_value(cond).unflatten(-1, (self.num_heads, -1))
        query = self.query_norm(query.float()).type_as(query)
        key = self.key_norm(key.float()).type_as(key)
        if rope is not None:
            query, key = apply_rotary(query, rope), apply_rotary(key, rope)
        return query, key, value

    def forward(self, x, cond=None, rope=None):
        query, key, value = self._project(x, x if cond is None else cond, rope)
        qkv_list = [query[None], key[None], value[None]]
        del query, key, value
        return self.out_layer(pay_attention(qkv_list)[0].flatten(-2))

    def frame_aligned(self, x, cond, index, mask):
        """Latent frame i attends to its own speech tokens only: the frames are equal, the speech groups padded and masked. A plain
        masked SDPA, as the Diffusers port: the keys of a frame are a handful of tokens."""
        query, key, value = self._project(x, cond, None)
        query = query.reshape(index.shape[0], -1, *query.shape[1:]).transpose(1, 2)
        key, value = key[index].transpose(1, 2), value[index].transpose(1, 2)
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask[:, None, None, :])
        return self.out_layer(out.transpose(1, 2).flatten(0, 1).flatten(-2))


class TextEncoderBlock(nn.Module):
    def __init__(self, model_dim, time_dim, ff_dim, head_dim):
        super().__init__()
        self.text_modulation = Modulation(time_dim, model_dim, 6)
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = Attention(model_dim, head_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = FeedForward(model_dim, ff_dim)

    def forward(self, x, time_embed, rope):
        shift, scale, gate, ff_shift, ff_scale, ff_gate = torch.chunk(self.text_modulation(time_embed), 6, dim=-1)
        segments = [(x.shape[0], 0)]
        gate_add_(x, self.self_attention(scale_shift_norm(x, scale, shift, segments), rope=rope), gate, segments)
        return gate_add_(x, self.feed_forward(scale_shift_norm(x, ff_scale, ff_shift, segments)), ff_gate, segments)


class AudioEncoderBlock(nn.Module):
    """Plain pre-norm block: the speech tower is not time-modulated."""

    def __init__(self, model_dim, ff_dim, head_dim):
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=True)
        self.self_attention = Attention(model_dim, head_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=True)
        self.feed_forward = FeedForward(model_dim, ff_dim)

    def forward(self, x, rope):
        x = x + self.self_attention(self.self_attention_norm(x.float()).type_as(x), rope=rope)
        return x + self.feed_forward(self.feed_forward_norm(x.float()).type_as(x))


class DecoderBlock(nn.Module):
    """Visual block; enable_audio adds the frame-aligned speech adapter, which only reads the noisy tail."""

    def __init__(self, model_dim, time_dim, ff_dim, head_dim, enable_audio=False):
        super().__init__()
        self.ff_dim = ff_dim
        self.visual_modulation = Modulation(time_dim, model_dim, 9)
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = Attention(model_dim, head_dim)
        self.cross_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.cross_attention = Attention(model_dim, head_dim)
        self.enable_audio = enable_audio
        if enable_audio:
            self.cross_attention_norm_v2a = nn.LayerNorm(model_dim, elementwise_affine=True)
            self.cross_attention_v2a = Attention(model_dim, head_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = FeedForward(model_dim, ff_dim)

    def forward(self, x, text, audio, time_embed, rope, segments, num_visual_tokens, audio_index, audio_mask):
        shift, scale, gate, ca_shift, ca_scale, ca_gate, ff_shift, ff_scale, ff_gate = torch.chunk(self.visual_modulation(time_embed), 9, dim=-1)
        gate_add_(x, self.self_attention(scale_shift_norm(x, scale, shift, segments), rope=rope), gate, segments)
        gate_add_(x, self.cross_attention(scale_shift_norm(x, ca_scale, ca_shift, segments), cond=text), ca_gate, segments)
        if self.enable_audio:
            # ungated residual into the noisy tail only, as native generation with audio_adaln=False
            noisy = x[-num_visual_tokens:]
            noisy.add_(self.cross_attention_v2a.frame_aligned(self.cross_attention_norm_v2a(noisy.float()).type_as(noisy), audio, audio_index, audio_mask))
        for first, last in _row_chunks(x.shape[0], self.ff_dim, _FFN_ELEMENTS):
            rows = [(stop - first, row) for stop, row in _clip_segments(segments, first, last)]
            part = x[first:last]
            gate_add_(part, self.feed_forward(scale_shift_norm(part, ff_scale, ff_shift, rows)), ff_gate, rows)
        return x


def _clip_segments(segments, first, last):
    """The (stop, row) segments restricted to the tokens [first, last)."""
    out, start = [], 0
    for stop, row in segments:
        if stop > first and start < last:
            out.append((min(stop, last), row))
        start = stop
    return out


class OutLayer(nn.Module):
    def __init__(self, model_dim, time_dim, visual_dim, patch_size):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.modulation = Modulation(time_dim, model_dim, 2)
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.out_layer = nn.Linear(model_dim, math.prod(patch_size) * visual_dim, bias=True)

    def forward(self, x, grid_shape, time_embed):
        shift, scale = torch.chunk(self.modulation(time_embed), 2, dim=-1)
        x = self.out_layer(scale_shift_norm(x, scale, shift, [(x.shape[0], 0)]))
        duration, height, width = grid_shape
        x = x.view(duration, height, width, -1, *self.patch_size).permute(0, 4, 1, 5, 2, 6, 3)
        return x.flatten(0, 1).flatten(1, 2).flatten(2, 3)


def audio_group_lengths(num_audio_tokens, duration):
    """The first latent frame takes one speech token, the other frames split the rest evenly."""
    if duration < 2 or num_audio_tokens < duration:
        raise ValueError(f"{num_audio_tokens} speech tokens cannot cover {duration} latent frames")
    rest = num_audio_tokens - 1
    bounds = [rest * i // (duration - 1) for i in range(duration)]
    return [1] + [end - start for start, end in pairwise(bounds)]


class KandinskyS2VTransformer(nn.Module):
    """Packed visual stream [memory | reference | noisy]: the FramePack memory of the previous chunk (4x / 2x / 1x temporal
    downsampling, at negative temporal positions), the reference frame, then the latent being denoised. Memory and reference are
    clean and modulated at t = 0, the noisy tail at t. Batch size 1. The distilled checkpoints output the pi-Flow grid
    (out_visual_dim = n_grid * channels)."""

    def __init__(self, in_visual_dim=16, out_visual_dim=16, in_text_dim=3584, in_text_dim2=768, in_audio_dim=3584, time_dim=512,
                 patch_size=(1, 2, 2), frame_buckets=(2, 4, 24), enable_framepack=True, index_rope_ref_image=40, patch_proj1x_coef=(1, 1, 1),
                 patch_proj2x_coef=(2, 2, 2), patch_proj4x_coef=(4, 4, 4), model_dim=1792, ff_dim=7168, num_text_blocks=2, num_audio_blocks=2,
                 num_visual_blocks=32, axes_dims=(16, 24, 24), audio_inject_layers=(), text_rope_max_pos=4096, **kwargs):
        super().__init__()
        if patch_size[0] != 1:
            raise ValueError(f"temporal patch size must be 1, got {patch_size[0]}")
        head_dim = sum(axes_dims)
        self.model_dim, self.in_visual_dim = model_dim, in_visual_dim
        self.patch_size, self.frame_buckets = tuple(patch_size), tuple(frame_buckets)
        self.memory_coefs = (tuple(patch_proj1x_coef), tuple(patch_proj2x_coef), tuple(patch_proj4x_coef))
        self.enable_framepack, self.index_rope_ref_image = enable_framepack, index_rope_ref_image

        self.time_embeddings = TimeEmbeddings(model_dim, time_dim)
        self.text_embeddings = GeneralEmbeddings(in_text_dim, model_dim)
        self.pooled_text_embeddings = GeneralEmbeddings(in_text_dim2, time_dim)
        self.audio_embeddings = GeneralEmbeddings(in_audio_dim, model_dim)
        self.visual_embeddings = VisualEmbeddings(in_visual_dim, model_dim, patch_size)
        for name, coef in zip(("proj1x", "proj2x", "proj4x"), self.memory_coefs):
            setattr(self, f"visual_embeddings_{name}", VisualEmbeddings(in_visual_dim, model_dim, [p * c for p, c in zip(patch_size, coef)]))
        self.mask_embeddings = nn.Embedding(3, model_dim)  # 0 = noisy, 1 = reference frame, 2 = memory
        self.text_transformer_blocks = nn.ModuleList([TextEncoderBlock(model_dim, time_dim, ff_dim, head_dim) for _ in range(num_text_blocks)])
        self.audio_transformer_blocks = nn.ModuleList([AudioEncoderBlock(model_dim, ff_dim, head_dim) for _ in range(num_audio_blocks)])
        self.visual_transformer_blocks = nn.ModuleList([DecoderBlock(model_dim, time_dim, ff_dim, head_dim, enable_audio=i in audio_inject_layers)
                                                        for i in range(num_visual_blocks)])
        self.out_layer = OutLayer(model_dim, time_dim, out_visual_dim, patch_size)

        # RoPE angle tables, CPU FP32 attributes (never cast with the weights); the temporal axis spans negative memory positions
        self._text_args = torch.outer(torch.arange(text_rope_max_pos, dtype=torch.float32), get_freqs(head_dim // 2))
        self._audio_args = torch.outer(torch.arange(1024, dtype=torch.float32), get_freqs(head_dim // 2))
        self._max_t = 128
        self._visual_args = [torch.outer(torch.arange(-128, 128, dtype=torch.float32) if axis == 0 else torch.arange(128, dtype=torch.float32),
                                         get_freqs(dim // 2)) for axis, dim in enumerate(axes_dims)]

    def lock_fp32_modules(self):
        """The checkpoints store the time embedding and every normalization in FP32: MMGP keeps these modules in FP32. The root and the
        output layer hold no weights of their own: their locks only keep MMGP from rounding their FP32 arguments (the timestep, the
        time embedding) to BF16."""
        for module in self.modules():
            if isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
                module._lock_dtype = torch.float32
        for module in (self, self.time_embeddings, self.time_embeddings.in_layer, self.time_embeddings.out_layer, self.out_layer):
            module._lock_dtype = torch.float32

    @staticmethod
    def _rope(args):
        rope = torch.stack([torch.cos(args), -torch.sin(args), torch.sin(args), torch.cos(args)], dim=-1)
        return rope.view(*rope.shape[:-1], 2, 2).unsqueeze(-4)

    def rope_1d(self, table, pos):
        return self._rope(table.to(device=pos.device)[pos])

    def rope_3d(self, shape, pos, scale_factor):
        duration, height, width = shape
        args = [table.to(device=axis_pos.device) for table, axis_pos in zip(self._visual_args, pos)]
        args_t = args[0][pos[0] + self._max_t] / scale_factor[0]
        args_h = args[1][pos[1]] / scale_factor[1]
        args_w = args[2][pos[2]] / scale_factor[2]
        args = torch.cat([args_t.view(duration, 1, 1, -1).repeat(1, height, width, 1), args_h.view(1, height, 1, -1).repeat(duration, 1, width, 1),
                          args_w.view(1, 1, width, -1).repeat(duration, height, 1, 1)], dim=-1)
        return self._rope(args).flatten(0, 2)

    def memory_rope_pos(self, memory, device):
        """Per-axis positions of the [1x, 2x, 4x] memory buffers."""
        bounds = [0]
        for bucket in self.frame_buckets:
            bounds.append(bounds[-1] + bucket)
        out = []
        for i, (buffer, coef) in enumerate(zip(memory, self.memory_coefs)):
            height, width = buffer.shape[1] // self.patch_size[1], buffer.shape[2] // self.patch_size[2]
            out.append([torch.arange(-bounds[i + 1], -bounds[i], coef[0], device=device), torch.arange(0, height, coef[1], device=device),
                        torch.arange(0, width, coef[2], device=device)])
        return out

    def forward(self, x, text, pooled, audio, reference, memory, timestep, scale_factor=(1.0, 2.0, 2.0)):
        """x (T, H, W, C) noisy latent in the compute dtype, text (S_text, in_text_dim), pooled (1, in_text_dim2), audio
        (S_audio, in_audio_dim), reference (1, H, W, C), memory [1x, 2x, 4x] buffers, timestep (1,) FP32 on the 0-1000 scale.
        Returns (T, H, W, out_visual_dim)."""
        device, duration = x.device, x.shape[0]
        text = self.text_embeddings(text)
        audio = self.audio_embeddings(audio)
        pooled = self.pooled_text_embeddings(pooled)
        time_embed = self.time_embeddings(timestep) + pooled
        time_embed_full = torch.cat([self.time_embeddings(torch.zeros_like(timestep)) + pooled, time_embed])  # row 0 clean, row 1 noisy

        text_rope = self.rope_1d(self._text_args, torch.arange(text.shape[0], device=device))
        for block in self.text_transformer_blocks:
            text = block(text, time_embed, text_rope)
        del text_rope
        lengths = audio_group_lengths(audio.shape[0], duration)
        audio_rope = self.rope_1d(self._audio_args, torch.arange(duration, device=device).repeat_interleave(torch.tensor(lengths, device=device)))
        for block in self.audio_transformer_blocks:
            audio = block(audio, audio_rope)
        del audio_rope
        check_abort()

        visual = self.visual_embeddings(x)
        grid_shape = visual.shape[:-1]
        visual_pos = [torch.arange(duration, device=device), torch.arange(grid_shape[1], device=device), torch.arange(grid_shape[2], device=device)]
        reference_pos = [torch.tensor([self.index_rope_ref_image], device=device)] + visual_pos[1:]
        ref = self.visual_embeddings(reference)
        memory_pos = self.memory_rope_pos(memory, device)
        parts = [(self.visual_embeddings_proj1x(memory[0]), memory_pos[0])]
        if self.enable_framepack:
            parts = [(self.visual_embeddings_proj4x(memory[2]), memory_pos[2]), (self.visual_embeddings_proj2x(memory[1]), memory_pos[1])] + parts
        memory_embed = torch.cat([embed.flatten(0, 2) for embed, _ in parts]) + self.mask_embeddings(torch.tensor(2, device=device))
        rope = torch.cat([self.rope_3d(embed.shape[:-1], pos, scale_factor) for embed, pos in parts]
                         + [self.rope_3d(ref.shape[:-1], reference_pos, scale_factor), self.rope_3d(grid_shape, visual_pos, scale_factor)])
        del parts
        ref = ref.flatten(0, 2) + self.mask_embeddings(torch.tensor(1, device=device))
        visual = visual.flatten(0, 2) + self.mask_embeddings(torch.tensor(0, device=device))
        num_visual_tokens, num_clean_tokens = visual.shape[0], memory_embed.shape[0] + ref.shape[0]
        hidden = torch.cat([memory_embed, ref, visual])
        del memory_embed, ref, visual
        segments = [(num_clean_tokens, 0), (num_clean_tokens + num_visual_tokens, 1)]

        starts = torch.tensor([sum(lengths[:i]) for i in range(duration)], device=device)
        positions = torch.arange(max(lengths), device=device)
        audio_mask = positions < torch.tensor(lengths, device=device)[:, None]
        audio_index = starts[:, None] + positions  # the last group is the longest: every padded index stays in range
        for block in self.visual_transformer_blocks:
            hidden = block(hidden, text, audio, time_embed_full, rope, segments, num_visual_tokens, audio_index, audio_mask)
            check_abort()
        del rope
        return self.out_layer(hidden[-num_visual_tokens:], grid_shape, time_embed)
