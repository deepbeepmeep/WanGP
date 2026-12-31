# Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. See LICENSE and NOTICE.
# Modified for WanGP by DeepBeepMeep, 2026. Single GPU, MMGP weight streaming and shared WanGP kernels.
"""WanGP adaptation of MAGI-2's data_proxy, text encoder and samplers."""

import hashlib
import math

import torch
from mmgp import runtime
from tqdm import tqdm

from shared.steps_skipping import velocity_predictor
from shared.utils.phase_progress import GenerationAborted, text_encoding_progress
from . import S4_SOLVER, S4_STEPS
from ..preview_model import AUDIO, TEXT, VIDEO, Sequence, sinusoidal_embedding_1d

# Qwen3.5's user turn without reference slots. A first frame conditions the diffusion model directly.
PREFIX = (
    "<|im_start|>user\n"
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\nUser Prompt:"
)


def encode(encoder, tokenizer, prompts):
    # The released tokenizer processes the prefix, delimiter and prompt separately, even at a BPE boundary.
    tokens = lambda text: tokenizer.encode(text, add_special_tokens=False)
    prefix = tokens(PREFIX) + tokens("\n")
    suffix = tokens("<|im_end|>\n")
    ids = []
    for prompt in prompts:
        content = tokens(prompt)
        if len(content) > 16384:
            raise ValueError("MAGI-2 accepts up to 16384 prompt tokens")
        ids.append(torch.tensor([prefix + content + suffix], dtype=torch.long, device=runtime.execution_device(encoder)))
    with text_encoding_progress(encoder.layers[:-2], prompt_count=len(ids), calls=len(ids)):
        features = [x[0, len(prefix):].contiguous() for x in encoder(ids, skip_layers=2)]
    if not all(torch.isfinite(x).all() for x in features):
        raise ValueError("MAGI-2 text encoder returned nonfinite features")
    return features


class ReferenceSequence(Sequence):
    """Keep SandAI's token order, including repeated modalities across feed-forward tiles."""
    def __init__(self, kinds, *args):
        super().__init__(*args)
        self.kinds = kinds

    def spans(self):
        for index, first, last in super().spans():
            yield self.kinds[index], first, last

    def row_slice(self, first, last):
        parts = [(m, min(last, b) - max(first, a)) for m, a, b in self.spans() if first < b and last > a]
        kinds, sizes = zip(*parts)
        return ReferenceSequence(kinds, sizes, 0, 0, None, None, None)


def _reference_positions(refs, seconds, group, device):
    # Each independent asset starts a second after the preceding one. Soundtracks
    # share the video's group and origin even when the codec lengths differ.
    from .references import REFERENCE_VIDEO_FPS
    paired = {parent: len(audio) / 43.066 for parent, audio in zip(refs.parents, refs.audios) if parent >= 0}
    start = (seconds + 1) * 5
    slots = {}
    def slot(key, duration):
        nonlocal start, group
        slots[key] = group, start
        start += (duration + 1) * 5
        group += 1

    for index, (audio, parent) in enumerate(zip(refs.audios, refs.parents)):
        if parent == -1:
            slot(("audio", index), len(audio) / 43.066)
    for index in range(len(refs.images)):
        slot(("image", index), 0)
    fps = REFERENCE_VIDEO_FPS
    for index, video in enumerate(refs.videos):
        slot(("video", index), max((1 + 4 * (video.shape[1] - 1)) / fps, paired.get(index, 0)))

    arange = lambda count: torch.arange(count, device=device, dtype=torch.float32)
    for index, (audio, parent) in enumerate(zip(refs.audios, refs.parents)):
        label, origin = slots[("audio", index) if parent == -1 else ("video", parent)]
        pos = torch.zeros((len(audio), 4), dtype=torch.float32, device=device)
        pos[:, 0] = label
        pos[:, 1] = origin + (arange(len(audio)) + 0.5) * (1 / 43.066) * 5
        yield AUDIO, pos
    for kind, tensors in (("image", refs.images), ("video", refs.videos)):
        for index, latent in enumerate(tensors):
            label, origin = slots[kind, index]
            t, h, w = latent.shape[1:]
            pos = torch.empty((t, h, w, 4), dtype=torch.float32, device=device)
            pos[..., 0] = label
            pos[0, :, :, 1] = origin
            if t > 1:
                pos[1:, :, :, 1] = (origin + (1 / fps + (4 / fps) * (arange(t - 1) + 0.5)) * 5)[:, None, None]
            pos[..., 2] = (arange(h) - (h - 1) / 2)[:, None]
            pos[..., 3] = arange(w) - (w - 1) / 2
            yield VIDEO, pos.view(-1, 4)


def sequence(grid, fps, audio_count, text_count, device, refs=None):
    """The four axes are token group, shared audio/video clock, centered height and centered width.
    Full uses 12 frequency bands per axis (6144 / 64 / 8), rotating the first 96 of 128 features."""
    t, h, w = grid
    video_count = t * h * w
    sizes = video_count, audio_count, text_count
    seconds = max((1 + 4 * (t - 1)) / fps, audio_count / 43.066)
    positions = torch.zeros(sum(sizes), 4, device=device, dtype=torch.float32)
    video, audio, text = positions.split(sizes)
    video = video.view(t, h, w, 4)
    arange = lambda count: torch.arange(count, device=device, dtype=torch.float32)
    if t > 1:
        chunk = (seconds - 1.0 / fps) / (t - 1)
        video[1:, :, :, 1] = ((1.0 / fps + chunk * (arange(t - 1) + 0.5)) * 5.0)[:, None, None]
    video[..., 2] = (arange(h) - (h - 1) / 2)[:, None]
    video[..., 3] = arange(w) - (w - 1) / 2
    audio[:, 0] = 1
    audio[:, 1] = (arange(audio_count) + 0.5) * (seconds / audio_count) * 5.0
    text[:, 0] = arange(text_count) + 2
    if refs:
        kinds, extra = zip(*_reference_positions(refs, seconds, text_count + 3, device))
        sizes += tuple(len(x) for x in extra)
        positions = torch.cat((positions, *extra))
    angles = (positions.unsqueeze(-1) * (1.0 / (10000.0 ** (arange(12) / 12)))).flatten(1)
    rope = torch.stack((angles.cos(), angles.sin()), dim=-1)
    args = (sizes, video_count, audio_count, None, rope[..., 0], rope[..., 1])
    seq = ReferenceSequence((VIDEO, AUDIO, TEXT, *kinds), *args) if refs else Sequence(*args)
    seq.rope = rope
    return seq


def _noise(shape, seed, stream, device):
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu").to(device)


def _schedule(steps, shift, device, warped):
    # S4 from https://github.com/hibalos/magi2-single-gpu-bench/blob/main/patches/magi2_damped_ab2.py
    # Warp the common clock before the two shifts. S4 uses double precision for the integration
    # intervals and FP32 for the model. Keep the original Euler grid and arithmetic unchanged.
    if warped:
        times = torch.linspace(1.0, 0.0, steps + 1, device="cpu", dtype=torch.float64).pow_(1.25)
    else:
        times = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    video_ts, audio_ts = (s * times / (1 + (s - 1) * times) for s in (shift, 3.0))
    video_dt, audio_dt = (ts[:-1] - ts[1:] for ts in (video_ts, audio_ts))
    if warped:
        video_dt, audio_dt = video_dt.tolist(), audio_dt.tolist()
        video_ts, audio_ts = (ts.to(device=device, dtype=torch.float32) for ts in (video_ts, audio_ts))
    return video_ts, audio_ts, video_dt, audio_dt


def denoise(transformer, text, first_frame, *, seed, width, height, frames, fps, steps, shift, callback, interrupted, sample_solver="euler", refs=None):
    device = text.device
    warped = sample_solver == S4_SOLVER
    if warped:
        steps = S4_STEPS
    elif sample_solver and sample_solver != "euler":
        raise ValueError(f"Unsupported MAGI-2 Full sampler '{sample_solver}'.")
    if steps < 1 or shift <= 0 or not math.isfinite(shift):
        raise ValueError("MAGI-2 requires a positive step count and flow shift")
    # The VAE decodes 4k+1 frames. At 25 fps the upstream pipeline can repeat the last frame once.
    tail = int(fps == 25 and frames % 4 == 2)
    grid = (math.ceil((frames - 1 - tail) / 4) + 1, height // 16, width // 16)
    clip_frames = 1 + 4 * (grid[0] - 1) + tail
    audio_count = math.ceil(clip_frames * 44100 / (fps * 1024))
    seq = sequence(grid, fps, audio_count, text.shape[0], device, refs)
    if refs:
        # Only the noisy rows receive a nonzero diffusion time or an update.
        clean = refs.audios + tuple(latent.flatten(1).t() for latent in refs.images + refs.videos)
    video = _noise((48, *grid), seed, "base_video", device)
    audio = _noise((audio_count, 64), seed, "base_audio", device)
    start = grid[1] * grid[2] if first_frame is not None else 0
    if first_frame is not None:
        video[:, :1] = first_frame
    video_ts, audio_ts, video_dt, audio_dt = _schedule(steps, shift, device, warped)
    previous_audio = None
    cache = getattr(transformer, "cache", None)
    predictor = velocity_predictor(cache, video_ts, audio_ts)
    emb = sinusoidal_embedding_1d(64, torch.cat([video_ts, audio_ts]))
    seq.time_emb = emb[steps].expand(sum(seq.sizes), -1).clone()
    if callback is not None:
        callback(-1, None, True, override_num_inference_steps=steps)
    for i in tqdm(range(steps)):
        if interrupted():
            raise GenerationAborted
        prediction = predictor.predict(i) if predictor is not None else None
        if prediction is None:
            seq.time_emb[start:seq.video_tokens] = emb[i]
            seq.time_emb[seq.video_tokens:seq.video_tokens + audio_count] = emb[steps + 1 + i]
            tokens = (video.flatten(1).t(), audio, text, *clean) if refs else {VIDEO: video.flatten(1).t(), AUDIO: audio, TEXT: text}
            (v_video, v_audio), = transformer([seq], [tokens])
            if predictor is not None:
                predictor.observe(i, (v_video, v_audio))
            if warped and i < steps - 1:
                # Damped, variable-step AB2 on raw audio velocities. Both endpoints use Euler.
                current = v_audio.clone()
                if previous_audio is not None:
                    half_ratio = 0.5 * min(audio_dt[i] / audio_dt[i - 1], 1.2)
                    v_audio = v_audio.mul(1 + half_ratio).add_(previous_audio, alpha=-half_ratio)
                previous_audio = current
                del current
        else:
            v_video, v_audio = prediction
            del prediction
            previous_audio = None  # Restart AB2 after a Taylor prediction, which is not a measured velocity.
            cache.skipped_steps += 1
        video.sub_(v_video.t().reshape_as(video) * video_dt[i])
        audio.sub_(v_audio * audio_dt[i])
        del v_video, v_audio
        if first_frame is not None:
            video[:, :1] = first_frame
        if callback is not None:
            callback(i, video.detach())
    return video, audio
