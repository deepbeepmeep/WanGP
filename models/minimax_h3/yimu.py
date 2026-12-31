# Adapted from YiMu-v1 FastVideo autoregressive sampling and packing, Apache-2.0 (see YIMU_NOTICE and YIMU_LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""YiMu Ref2VA. The history contains [right-aligned caption | image | voice | circular audio/video rows].
The two references attend independently. Each caption sees itself and the fixed voice. Clean AV keys are
stored before rotation so the retained window can move back to the same time origin at each chunk.
"""
import math

import torch
from mmgp import cuda_graphs, offload, runtime
from tqdm import tqdm

from shared import attention_kit, kv_history
from shared.kernels import ops
from .components.packing import (
    MINIMAX_H3_AUDIO_TAG, MINIMAX_H3_TEXT_TAG, MINIMAX_H3_VIDEO_TAG,
    _fill_audio_positions, _frame_grid, _video_t_grid, patchify_video_latents, unpatchify_video_tokens,
)
from .pipeline import AUDIO_SAMPLE_RATE, _fit_audio_samples, _resolve_canvas, _to_pil
from .solarwm import CHUNK, _rotate_, _segments, shifted_times
from .transformer import _rope_table, pack_audio
from .yimu_prompt import FPS, FRAMES, WINDOW, captions


def audio_boundary(chunk):
    return round(chunk * FRAMES * 40 / FPS)


def _window_positions(grid, widths, origin, start, end):
    """Like the reference packing, restart RoPE at the start of the visible window, never the audio rounding clock."""
    frames = (end - start) * CHUNK
    rows = len(grid) * frames + 2 * (audio_boundary(end) - audio_boundary(start))
    positions = torch.zeros(rows, 3, dtype=torch.float64, device="cpu")
    times = _video_t_grid(frames, origin)
    offset = 0
    for i in range(start, end):
        first, stop = audio_boundary(i), audio_boundary(i + 1)
        video = offset + 2 * (stop - first)
        _fill_audio_positions(positions, slice(offset, video), stop - first, origin + first - audio_boundary(start), widths)
        offset = video + CHUNK * len(grid)
        block = positions[video:offset].view(CHUNK, len(grid), 3)
        block[:, :, 0] = times[(i - start)*CHUNK:(i - start + 1)*CHUNK, None]
        block[:, :, 1:] = grid
    return positions


def _join(current, heads, record, reads, rope, rotate, pack):
    if not reads:
        return current
    joined = attention_kit.join_history(current, heads, (record[0], record[1] if len(record) > 1 else None), reads,
                                        rope=rope, rotate=rotate, pack=pack)
    if joined is not None:
        return joined
    # Backends without the fused rolling gather. Dequantize into the final buffer one head group at a time.
    selected = slice(heads.start, heads.stop)
    visible = sum(r.stop - r.start for r in reads)
    joined = current.new_empty((1, visible + current.size(1), *current.shape[2:]))
    start = 0
    for rows in reads:
        end = start + rows.stop - rows.start
        data = record[0][None, rows, selected]
        if len(record) == 1:
            joined[:, start:end].copy_(data)
        else:
            attention_kit.dequantize_prefix_into(joined[:, start:end], data, record[1][None, rows, selected])
        start = end
    joined[:, visible:].copy_(current)
    if rope is not None:
        _rotate_(joined[:, rotate], rope)
    return joined


def history_attention(attn, x_list, residual, gate, segments, rope, window, bank, reads, writes):
    """Reference keys are rotated once. AV keys are rotated only after gathering the raw keys of this window."""
    def norm_rope(q, k, group):
        if window is None:
            ops.split_half_norm_rope_(q, k, rope, None, attn.q_norm, attn.k_norm)
        else:
            if q is not None:
                ops.split_half_norm_rope_(q, None, rope, None, attn.q_norm, attn.k_norm)
            if k is not None:
                ops.split_half_norm_rope_(None, k, None, None, attn.q_norm, attn.k_norm)

    @attention_kit.rolling_prefix
    def join(which, current, heads, *, pack=None):
        record = kv_history.plane(bank, which)
        table = window if which == 1 else None
        rotate = slice(reads[0].stop - reads[0].start, None) if table is not None else slice(None)
        joined = _join(current, heads, record, reads, table, rotate, pack)
        offset = 0
        for rows in writes:  # The last read of the oldest rows must precede the overwrite.
            end = offset + rows.stop - rows.start
            kv_history.store_rows(record, current[:, offset:end], heads, rows)
            offset = end
        return joined

    return attention_kit.qkv_attention(
        x_list, attn.q_proj, attn.k_proj, attn.v_proj, attn.heads, attn.head_dim, norm_rope, kv_prefix=join,
        fused_quant=lambda q, k, group, core, settings: ops.split_half_norm_rope_quant_(
            q, k, rope, attn.q_norm, attn.k_norm, core, settings),
        out_proj=attn.out_proj, residual=residual, gate=gate, segments=segments)


class Rollout:
    def __init__(self, pipe, height, width, conditions, count, settings):
        self.model, self.device, self.dtype = model, device, dtype = pipe.transformer, pipe.device, pipe.dtype
        self.height, self.width = height // 16, width // 16
        image, tags, texts, anchor, voice = conditions
        self.texts = texts
        self.grid, self.widths = _frame_grid(self.height, self.width, *model.patch_size[1:])
        self.video_rows = CHUNK * len(self.grid)
        self.window = kv_history.retained_steps(int(settings.get("yimu_window", WINDOW)), count)
        self.capacity = self.window * self.video_rows + 2 * math.ceil(self.window * FRAMES * 40 / FPS)
        self.image_start = max(map(len, texts))
        self.audio_start = self.image_start + len(image) + anchor.shape[-2] * anchor.shape[-1] // 4
        self.fixed = self.audio_start + len(voice)
        self.origin = len(image) + 1 + len(voice) // 2
        blocks = [model.blocks[i] for i in model.kept_blocks]
        attn = blocks[0].attn
        stream = settings.get("yimu_placement", "ram") == "ram" or not runtime.dynamic_state(blocks)
        self.cache = kv_history.History(blocks, "YiMu History", self.fixed + self.capacity, attn.heads, dtype,
                                        settings.get("yimu_precision", "int8"), dim=attn.head_dim, stream=stream)
        self.count = count
        self.pending = []
        self.first, self.last = blocks[0], blocks[-1]
        self.refiner = model.token_refiner.blocks[0]
        self.cache.open(model, device)

    def rope(self, positions):
        angles = positions.float().unsqueeze(-1) * self.inv_freq
        return _rope_table(torch.cat(angles.unbind(1), dim=-1), self.dtype).to(self.device)

    def blocks(self, x_list, times, segments, rope, reads, writes, *, window=None, initial=False, following=None):
        model = self.model
        # A clean chunk, then the next caption, then the next noisy chunk. At layer L all three need only their
        # own output from L-1 and keys already produced at L. Keep individual calls and RNG order unchanged.
        task = (x_list, times, segments, rope, window, reads, writes, initial)
        self.pending.append(task)
        if writes and runtime.joint_pass_useful(model, len(x_list[0]), model.hidden_size, tower="blocks"):
            return
        runtime.next_block(self.last, following)
        attn = self.first.attn
        rows = max(len(item[0][0]) for item in self.pending)
        extreme = attention_kit.plan_extreme(attn, self.device, self.dtype, rows, model.hidden_size, attn.heads,
                                             attn.heads, attn.head_dim, (attn.q_proj, attn.k_proj, attn.v_proj), attn.out_proj,
                                             projection_peak_width=model.projection_peak_width, graph_heads=False)
        with extreme:
            for i, index in enumerate(model.kept_blocks):
                bank = self.cache.layer(i)
                for inputs, temb, spans, query_table, table, visible, changed, _ in self.pending:
                    model._check_interrupt()
                    # Writes must reach the current ring slot, including on a streamed layer. Only the four
                    # read-only denoising evaluations can use a graph with a staged copy of the input bank.
                    with cuda_graphs.scope(enabled=not changed):
                        result = model.blocks[index](inputs, temb, spans, query_table, history=(table, bank, visible, changed))
                    inputs[:] = [result]
                    del result
                for *_, changed, first in self.pending:
                    for part in changed:
                        self.cache.commit(i, part.start, part.stop, first)
        model._check_interrupt()
        self.pending.clear()
        return x_list.pop()

    def times(self, *values):
        return self.model._time_embedding(torch.tensor(values, dtype=torch.float32, device=self.device))

    def text(self, embeddings):
        return self.model.preprocess_text_embeds(embeddings[None].to(self.device, self.dtype))[0]

    def references(self, conditions):
        model = self.model
        image, tags, _, anchor, voice = conditions
        runtime.ensure_loaded(model)
        self.inv_freq = model.rope.inv_freq.detach().cpu().view(1, 1, -1)
        image_grid, _ = _frame_grid(*anchor.shape[-2:], *model.patch_size[1:])
        positions = torch.zeros(len(image) + len(image_grid), 3, dtype=torch.float64, device="cpu")
        positions[:len(image), 0] = torch.arange(len(image), device="cpu")
        positions[len(image):, 0] = len(image)
        positions[len(image):, 1:] = image_grid
        noise = torch.randn(anchor.shape, generator=torch.Generator("cpu").manual_seed(42), device="cpu", dtype=torch.float32)
        rows = patchify_video_latents(anchor.float() * 0.999 + noise * 0.001, model.patch_size)
        # A joint traversal refines the first caption before visiting the main blocks.
        joint = runtime.joint_pass_useful(model, len(positions), model.hidden_size, tower="blocks")
        runtime.next_block(model.token_refiner.blocks[-1], self.refiner if joint else self.first)
        hidden = [torch.cat((self.text(image), model.video_patch_proj(rows.to(self.device)).to(self.dtype)))]
        segments = _segments(tags.tolist()) + [(len(image), len(positions), 3 + MINIMAX_H3_VIDEO_TAG)]
        self.blocks(hidden, self.times(1., .999), segments, self.rope(positions), (), (slice(self.image_start, self.audio_start),), initial=True, following=self.first)
        runtime.ensure_loaded(model)
        positions = torch.zeros(len(voice), 3, dtype=torch.float64, device="cpu")
        _fill_audio_positions(positions, slice(None), len(voice) // 2, len(image) + 1, self.widths)
        self.blocks([model.audio_patch_proj(voice.to(self.device, torch.float32)).to(self.dtype)], self.times(1.),
                    [(0, len(voice), MINIMAX_H3_AUDIO_TAG)], self.rope(positions), (), (slice(self.audio_start, self.fixed),), following=self.refiner)

    def boundary(self, index):
        return index * self.video_rows + 2 * audio_boundary(index)

    def prepare(self, i):
        runtime.ensure_loaded(self.model)
        text = self.texts[i]
        start = self.image_start - len(text)
        positions = torch.zeros(len(text), 3, dtype=torch.float64, device="cpu")
        positions[:, 0] = torch.arange(len(text), device="cpu")
        runtime.next_block(self.model.token_refiner.blocks[-1], self.first)
        self.blocks([self.text(text)], self.times(1.), [(0, len(text), MINIMAX_H3_TEXT_TAG)], self.rope(positions),
                    (slice(self.audio_start, self.fixed),), (slice(start, self.image_start),), following=self.first)
        first = max(0, i - self.window)
        before, here, after = map(self.boundary, (first, i, i+1))
        reads = (slice(start, self.fixed),)
        if here > before:
            reads += tuple(kv_history.spans(before, here - before, self.capacity, offset=self.fixed))
        writes = tuple(kv_history.spans(here, after - here, self.capacity, offset=self.fixed)) if i+1 < self.count else ()
        positions = _window_positions(self.grid, self.widths, self.origin, first, i+1)
        window = self.rope(positions)
        return reads, writes, window[:, here-before:], window

    def forward(self, video, audio, tv, ta, plan, commit=False, final=False):
        model = self.model
        runtime.ensure_loaded(model)
        reads, writes, rope, window = plan
        a = audio.transpose(1, 2).reshape(-1, 32)
        v = patchify_video_latents(video, model.patch_size)
        hidden = [torch.cat((model.audio_patch_proj(a).to(self.dtype), model.video_patch_proj(v).to(self.dtype)))]
        times = self.times(tv, ta)
        segments = [(0, len(a), 3 + MINIMAX_H3_AUDIO_TAG), (len(a), len(a) + len(v), MINIMAX_H3_VIDEO_TAG)]
        following = None if final else self.refiner if commit else self.first
        result = self.blocks(hidden, times, segments, rope, reads, writes if commit else (), window=window, following=following)
        if commit:
            return
        runtime.ensure_loaded(model)
        inputs, result = [result], None
        v, a = model.final_layer(inputs, times, (len(a), len(a) + len(v), 0), (0, len(a), 1))
        return (unpatchify_video_tokens(v, CHUNK, self.height, self.width, model.latents_dim, model.patch_size),
                a.view(2, -1, 32).transpose(1, 2))


def _conditions(pipe, prompts, image, audio, height, width, original):
    pipe._use_shared_components()
    voice = pack_audio(pipe._encode_audio(pipe._prepare_audio_references([audio])[0]))
    source = _to_pil(image)
    if max(source.size) > 4 * min(source.size):
        raise ValueError("YiMu accepts image proportions from 1:4 to 4:1.")
    if original:
        height, width = _resolve_canvas(*source.size, 2048)
    presentation, anchors = [], []
    pipe._add_image_reference(source, width, height, 100, presentation, anchors, [])
    key = pipe._prompt_cache_key("yimu", presentation)
    # Only the first caption carries the common prefix. Keep its cache key distinct even for repeated text.
    keys = [(key, caption, i == 0) for i, caption in enumerate(prompts)]
    cache = pipe.text_encoder_cache

    def encode(missing):
        image, tags, texts = pipe.text_encoder.encode("", presentation, pipe.device, pipe.dtype, captions=missing)
        if keys[0] not in cache:
            texts[0] = (image, tags, texts[0])
        return texts

    texts = cache.encode(encode, prompts, parallel=True, cache_keys=keys)
    image, tags, texts[0] = texts[0]
    return image, tags, texts, anchors[0], voice


def _sample(pipe, engine, seed, callback):
    device = engine.device
    count = engine.count
    times = list(zip(shifted_times(), shifted_times(shift=3.0)))
    total = count * len(times)
    videos, audios = [], []
    with tqdm(total=total, desc="Denoising YiMu") as bar:
        for i in range(count):
            pipe._check_abort()
            plan = engine.prepare(i)
            rng = torch.Generator(device=device).manual_seed((int(seed) + i) % (2**63))
            video = torch.randn((1, 24, CHUNK, engine.height, engine.width), device=device, generator=rng, dtype=torch.float32)
            audio = torch.randn((2, 32, audio_boundary(i+1) - audio_boundary(i)), device=device, generator=rng, dtype=torch.float32)
            if i == 0 and callback is not None:
                callback(-1, None, True, override_num_inference_steps=total)
            for step, (tv, ta) in enumerate(times):
                pipe._check_abort()
                dv, da = engine.forward(video, audio, tv, ta, plan, final=step + 1 == len(times))
                video = video + (1.0 - tv) * dv.float()
                audio = audio + (1.0 - ta) * da.float()
                del dv, da
                if callback is not None:
                    callback(i * len(times) + step, video[0].detach(), False, denoising_extra=f"Chunk {i+1}/{count}")
                bar.update()
                pipe._check_abort()
                if step + 1 < len(times):
                    vt, at = times[step+1]
                    video = vt * video + (1.0 - vt) * torch.randn(video.shape, device=device, generator=rng, dtype=torch.float32)
                    audio = at * audio + (1.0 - at) * torch.randn(audio.shape, device=device, generator=rng, dtype=torch.float32)
            if i + 1 < count:
                engine.forward(video, audio, 1., 1., plan, commit=True)
            videos.append(video.to("cpu", pipe.vae._model_dtype))
            audios.append(audio.cpu())
            del video, audio, plan
    return torch.cat(videos, dim=2), torch.cat(audios, dim=2)


def generate(pipe, prompt, image, audio, frames, height, width, seed, settings, callback, status):
    count = frames // FRAMES
    prompts = captions(prompt, count)
    if status is not None:
        status("Encoding YiMu Voice and Image")
    conditions = _conditions(pipe, prompts, image, audio, height, width, settings.get("yimu_reference") == "original")
    pipe._check_abort()
    pipe._use_transformer()
    if status is not None:
        status("Preparing YiMu Reference History")
    offload.set_step_no_for_lora(pipe.transformer, 0)
    engine = Rollout(pipe, height, width, conditions, count, settings)
    try:
        engine.references(conditions)
        video, audio = _sample(pipe, engine, seed, callback)
        runtime.finish_pass(pipe.transformer)
    finally:
        engine.cache.close(pipe.transformer)
        engine.cache.release()
    del engine, conditions
    pipe._check_abort()
    pipe._use_shared_components()
    if status is not None:
        status("VAE Decoding of Video and Audio")
    pixels = pipe.vae.decode(video.to(pipe.device), "round")[0, :, :frames]
    del video
    pipe._check_abort()
    if status is not None:
        status("Decoding H3 Stereo Audio")
    waveform = pipe.audio_vae.decode(audio.permute(1, 0, 2)[None].to(pipe.device))[0]
    waveform = _fit_audio_samples(waveform, math.ceil(frames * AUDIO_SAMPLE_RATE / FPS))
    pipe._check_abort()
    return {"x": pixels, "audio": waveform.T.float().contiguous().cpu().numpy(), "audio_sampling_rate": AUDIO_SAMPLE_RATE}
