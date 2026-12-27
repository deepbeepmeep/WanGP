# Adapted from SolarWM (https://github.com/Junchao-cs/SolarWM, solar/backends/minimax_h3 and deploy/solar_wm), Copyright 2026 SolarWM
# Contributors, Apache License 2.0: the Stage2 SGF chunk rollout of MiniMax-H3 (raw-KV W6 window, sliding local MM-RoPE, fixed-focal camera
# PRoPE on head dims 96:128), its Memory retrieval and the keyboard camera. The PRoPE transforms derive from PRoPE (Projective Positional
# Encoding for Multiview Transformers), Copyright (c) the PRoPE authors, MIT License. Rewritten for WanGP.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""SolarWM-H3 worlds: MiniMax-H3 FL2VA with SolarWM's camera (Stage2) and Memory LoRAs, generated causally by chunks of 5 latent frames
(17 video frames) whose camera follows the keys held. Each chunk is denoised in 4 steps (shift 12, no guidance) and committed by a fifth
pass at t = 1 that writes its keys and values into the history. A chunk attends the prefix (prompt with the first image, the anchor frame
and a fixed silence soundtrack), the 5 chunks before it, and up to 5 older latent frames retrieved by camera overlap (Memory).

History: one MMGP state ring per block (mmgp.runtime.state_ring, streamed from RAM with the weights, as Abot World Iris's history), rows
[text + anchor | audio | memory frames | 5 chunk slots, circular], keys and values in attention_kit's q8 format (int8 + FP16 scale per 32
channels). The prefix is written once per world by two short passes (text + anchor rows, which attend only themselves; then the audio
rows, which also attend them), its keys rotated. The memory frames (clean, time position -1, their own cameras) attend text, anchor,
themselves and the history, never the chunk: one pass per chunk writes their keys and values, read by its 5 passes. A chunk's slot is
written by its commit pass with its keys unrotated (dims 0:96): the window's positions are renumbered as it slides, and the attention
rotates them with those of the current window. Dims 96:128 of every key and value hold their camera transform already.

Camera PRoPE (per head, the 32 channels 96:128 as 8 groups of 4): P = [K 0; 0 1] @ w2c with w2c first-frame relative, its translation t
scaled by log1p(|t|) / (4 |t|), K the fixed Wan focal without principal point; queries q @ P, keys and values x @ P^-T, attention
outputs o @ P^T. Text, anchor and audio rows use the identity camera."""
import io
import json
import math
import queue
import time
import uuid
import zipfile

import numpy as np
import torch
from mmgp import runtime
from PIL import Image
from safetensors.torch import load, save
from tqdm import tqdm

from shared import attention_kit, kv_history
from shared.kernels import ops as kernels
from shared.utils.phase_progress import check_abort, set_phase_status
from shared.utils.world_exploration import EXPLORE_PROMPT, exploration_for
from shared.utils.world_instructions import split_instructions
from .components.packing import _frame_grid, _video_t_grid, build_packed_sequence, patchify_video_latents, unpatchify_video_tokens
from .transformer import MINIMAX_H3_AUDIO_TAG, MINIMAX_H3_VIDEO_TAG, _rope_table, pack_audio

CHUNK = 5  # latent frames generated at once
WINDOW = 5  # chunks of history a chunk attends
MEMORY_FRAMES = 5  # older latent frames retrieved by camera overlap
CHUNK_FRAMES = 17  # video frames of a chunk (the first one: the start frame + 16)
FPS = 24
CADENCE = (1, 4, 4, 4, 4)  # video frames per latent frame
PROPE_START = 96  # head channels the camera transforms (native MM-RoPE rotates 0:96)
FOCAL = (969.6969696969696 / 1920.0, 969.6969696969696 / 1080.0)  # Wan's fixed normalized focal (fx, fy)
VIDEO_SHIFT, AUDIO_SHIFT, STEPS = 12.0, 3.0, 4
ANCHOR_TIME, TEXT_TIME, CLEAN_TIME, MEMORY_POSITION = 0.999, 1.0, 1.0, -1.0
SILENCE_FILE, SILENCE_KEY = "h3_silence_153_158_170.safetensors", "silence_158f"  # the encoded silence the model was trained with
CAMERA_FPS, MOVE_SPEED, TURN_SPEED, ACCELERATION, PITCH_LIMIT = 16.0, 0.8, 15.0, 0.25, 85.0  # the realtime demo's keyboard camera
WORLD_CONTROLS = ("walk", "look")  # the shared explorer controls (shared.utils.world_instructions.CONTROLS)
KEY_NAMES = {"w": "w", "s": "s", "a": "a", "d": "d", "up": "i", "down": "k", "left": "j", "right": "l"}  # explorer key -> camera key
MOVE_CHUNKS = (1, 2, 4)  # the explorer's move lengths, in chunks
EXTENSION = ".wgpworld"
HISTORY_SETTINGS = [  # model settings, offered by the explorer before Explore (menus "start_setting") and kept with the world
    {"id": "solarwm_history", "name": "History", "label": "History Placement", "type": "dropdown", "default": "auto",
     "choices": [("Auto: VRAM first, RAM beyond", "auto"), ("RAM: least VRAM", "ram")],
     "info": "Where the keys and values of the last 3.5 s and of the memory frames are kept. Auto keeps what fits in VRAM beside the model's weights "
             "(faster moves); RAM streams them with the weights at every step (least VRAM, a little slower)."},
    {"id": "solarwm_history_precision", "name": "History Precision", "label": "History Precision", "type": "dropdown", "default": "q8",
     "choices": [("INT8", "q8"), ("BF16 (twice the memory)", "bf16")],
     "info": "INT8 halves the history's memory; BF16 is the reference, with the same picture in tests."},
]


def history_choices(settings):
    """(placement, precision) of a world from custom settings (missing ones: the defaults)."""
    settings = settings or {}
    return tuple(settings.get(setting["id"], setting["default"]) for setting in HISTORY_SETTINGS)


def shifted_times(steps=STEPS, shift=VIDEO_SHIFT):
    """The data-ward times t = 1 - sigma of H3's shifted grid, one per denoising step."""
    base = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32, device="cpu")
    sigmas = shift * base / (1.0 + (shift - 1.0) * base)
    return (1.0 - sigmas[:-1]).tolist()


# ---- camera


def _rotation(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]] if axis == "x" else [[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _towards(current, target, step):
    difference = target - current
    distance = float(np.linalg.norm(difference))
    return np.array(target, dtype=np.float64) if distance <= step or distance == 0 else current + difference * (step / distance)


class KeyboardCamera:
    """The camera the keys drive, one step per video frame (OpenCV axes: x right, y down, z forward; the start frame is the identity):
    w / s walk, a / d step sideways, i / k look up / down, j / l turn, speeds ramping over ACCELERATION seconds."""

    def __init__(self, state=None):
        state = state or {}
        self.c2w = np.array(state.get("c2w", np.eye(4)), dtype=np.float64)
        self.velocity = np.array(state.get("velocity", np.zeros(3)), dtype=np.float64)
        self.pitch_speed, self.yaw_speed, self.pitch = (float(state.get(name, 0.0)) for name in ("pitch_speed", "yaw_speed", "pitch"))

    def state(self):
        return {"c2w": self.c2w.tolist(), "velocity": self.velocity.tolist(), "pitch_speed": self.pitch_speed, "yaw_speed": self.yaw_speed, "pitch": self.pitch}

    def step(self, keys):
        dt, ramp = 1.0 / CAMERA_FPS, 1.0 / (CAMERA_FPS * ACCELERATION)
        target = np.array([MOVE_SPEED * (("d" in keys) - ("a" in keys)), 0.0, MOVE_SPEED * (("w" in keys) - ("s" in keys))])
        self.velocity = _towards(self.velocity, target, MOVE_SPEED * ramp)
        self.pitch_speed = float(_towards(np.array([self.pitch_speed]), np.array([TURN_SPEED * (("i" in keys) - ("k" in keys))]), TURN_SPEED * ramp)[0])
        self.yaw_speed = float(_towards(np.array([self.yaw_speed]), np.array([TURN_SPEED * (("l" in keys) - ("j" in keys))]), TURN_SPEED * ramp)[0])
        pitch_step, limit = math.radians(self.pitch_speed * dt), math.radians(PITCH_LIMIT)
        if abs(self.pitch + pitch_step) > limit:
            pitch_step, self.pitch_speed = math.copysign(limit, self.pitch + pitch_step) - self.pitch, 0.0
        self.pitch += pitch_step
        rotation = _rotation("y", math.radians(self.yaw_speed * dt)) @ self.c2w[:3, :3] @ _rotation("x", pitch_step)
        self.c2w = np.block([[rotation, (self.c2w[:3, 3] + rotation @ self.velocity * dt)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
        return self.c2w.copy()


def chunk_poses(camera, keys, first):
    """The camera-to-world matrices (17, 4, 4) of a chunk's video frames, the camera moved by keys (camera keys); the first chunk starts
    on the start frame."""
    poses = [camera.c2w.copy()] if first else []
    while len(poses) < CHUNK_FRAMES:
        poses.append(camera.step(keys))
    return np.stack(poses)


def latent_frame_indices(latents):
    """The video frame each latent frame shows (H3's cadence: 1, then 4 frames per latent)."""
    indices, frame = [0], 0
    for index in range(latents - 1):
        frame += CADENCE[index % len(CADENCE)]
        indices.append(frame)
    return indices


def prope_matrices(c2w, device):
    """(query, key / value, output) right-hand matrices (n, 4, 4) FP32 of cameras c2w (n, 4, 4): row vectors become x @ M."""
    c2w = torch.as_tensor(np.asarray(c2w), dtype=torch.float64, device="cpu")
    w2c = torch.linalg.inv(torch.linalg.inv(c2w[:1]) @ c2w)  # first-frame relative
    translation = w2c[:, :3, 3]
    norm = translation.norm(dim=-1, keepdim=True)
    w2c[:, :3, 3] = torch.where(norm > 0, translation * torch.log1p(norm) / (4.0 * norm.clamp_min(1e-30)), torch.zeros_like(translation))
    projection = torch.diag(torch.tensor([FOCAL[0], FOCAL[1], 1.0, 1.0], dtype=torch.float64, device="cpu")) @ w2c
    inverse = torch.linalg.inv(projection)
    return tuple(matrix.to(device=device, dtype=torch.float32) for matrix in (projection, inverse.transpose(-1, -2), projection.transpose(-1, -2)))


def retrieval_scores(query_c2w, candidate_c2w, width=1344, height=768):
    """SolarWM's memory score of candidate cameras for a query camera: the share of 8 x 8 rays x 4 log-depth points (2 to 60 units, all
    distances / 4) seen by the query that the candidate also sees, less 0.2 (distance + 4 x angle)."""
    q, c = np.array(query_c2w, dtype=np.float64), np.array(candidate_c2w, dtype=np.float64).reshape(-1, 4, 4)
    q[:3, 3] /= 4.0
    c[:, :3, 3] /= 4.0
    fx, fy, cx, cy = FOCAL[0] * width, FOCAL[1] * height, 0.5 * width, 0.5 * height
    uu, vv = np.meshgrid((np.arange(8) + 0.5) / 8 * width, (np.arange(8) + 0.5) / 8 * height, indexing="ij")
    rays = np.stack(((uu.ravel() - cx) / fx, (vv.ravel() - cy) / fy, np.ones(64)))
    edges = np.linspace(np.log(2.0 / 4), np.log(60.0 / 4), 5)
    points = (rays[:, :, None] * np.exp(0.5 * (edges[:-1] + edges[1:]))[None, None, :]).reshape(3, -1)
    world = q[:3, :3] @ points + q[:3, 3:4]
    rt = c[:, :3, :3].transpose(0, 2, 1)
    pc = np.einsum("mij,jp->mip", rt, world) - np.einsum("mij,mj->mi", rt, c[:, :3, 3])[:, :, None]
    z = pc[:, 2]
    zs = np.clip(z, 1e-9, None)
    pu, pv = pc[:, 0] * fx / zs + cx, pc[:, 1] * fy / zs + cy
    overlap = ((z > 0.5) & (z < 15) & (pu >= 0) & (pu <= width) & (pv >= 0) & (pv <= height)).mean(1)
    distance = np.linalg.norm(c[:, :3, 3] - q[:3, 3], axis=1)
    angle = np.arccos(np.clip(c[:, :3, 2] @ q[:3, 2], -1.0, 1.0))
    return overlap - 0.2 * (distance + 4 * angle)


def select_memory(latent_c2w, chunk):
    """The latent frames older than the window that chunk's memory sees: the MEMORY_FRAMES best scored for its last latent's camera."""
    stop = max(0, chunk - WINDOW) * CHUNK
    if not stop:
        return []
    scores = retrieval_scores(latent_c2w[CHUNK * chunk + CHUNK - 1], latent_c2w[:stop])
    return [int(index) for index in np.argsort(-scores, kind="stable")[:MEMORY_FRAMES]]


# ---- attention


def _camera_(x, matrices, frame_rows):
    """In place on x (batch, tokens, heads, 128): channels 96:128 of the rows of each frame (frame_rows tokens) times its matrix, in FP32
    rounded once."""
    kernels.frame_transform_4x4_(x[..., PROPE_START:], matrices, frame_rows)


def _rotate_(x, rope):
    """In place on x (batch, tokens, heads, head_dim): the split-half rotation of its first 2 * pairs channels by rope (1, tokens, 1,
    pairs, 2) cos / sin, in FP32 rounded once (by chunks of tokens)."""
    pairs = rope.shape[-2]
    rows = max(1, (64 << 20) // (x.shape[2] * pairs * 8))
    for start in range(0, x.shape[1], rows):
        first, second = x[:, start:start + rows, :, :pairs], x[:, start:start + rows, :, pairs:2 * pairs]
        cosine, sine = rope[:, start:start + rows, ..., 0].float(), rope[:, start:start + rows, ..., 1].float()
        a, b = first.float(), second.float()
        first.copy_(a * cosine - b * sine)
        second.copy_(b * cosine + a * sine)


def _segments(indices):
    """(start, stop, row) runs of a per-row AdaLN index list."""
    changes = [0] + [index for index in range(1, len(indices)) if indices[index] != indices[index - 1]] + [len(indices)]
    return [(changes[n], changes[n + 1], int(indices[changes[n]])) for n in range(len(changes) - 1)]


class SolarHistory:
    """The keys and values a pass attends besides its own rows (see the module), and the attention of the blocks during SolarWM's passes
    (set on each block's attention as `solar`: Attention.forward hands its input to it)."""

    def __init__(self, transformer, condition_rows, prefix_rows, rows_per_frame, placement="auto", precision="q8",
                 *, chunks=None, memory=True):
        self.blocks = [transformer.blocks[index] for index in transformer.kept_blocks]
        self.q8 = precision == "q8"
        attention = self.blocks[0].attn
        self.heads, self.head_dim = attention.heads, attention.head_dim
        self.condition_rows, self.prefix_rows, self.chunk_rows = condition_rows, prefix_rows, CHUNK * rows_per_frame
        # A retrieved frame must be older than the entire rolling window.
        retrieve = memory and (chunks is None or chunks > WINDOW + 1)
        self.memory_start = prefix_rows
        self.slots_start = prefix_rows + (MEMORY_FRAMES * rows_per_frame if retrieve else 0)
        self.capacity = self.slots_start + kv_history.retained_steps(WINDOW, chunks) * self.chunk_rows
        self.shapes = kv_history.plane_shapes(self.capacity, self.heads, self.head_dim, transformer.dtype or torch.bfloat16,
                                              "int8" if self.q8 else "bf16")
        dynamic = placement == "auto" and runtime.dynamic_state(self.blocks)  # in VRAM as far as the dynamic preload leaves room, in RAM beyond
        self.ring = runtime.state_ring(self.blocks, "SolarWM History", resident="dynamic" if dynamic else False)
        self.handles, self.stored, self.written = [None] * len(self.blocks), set(), 0
        for layer, block in enumerate(self.blocks):
            block.attn.solar = lambda attn, x_list, residual, gate, segments, layer=layer: self.attention(attn, layer, x_list, residual, gate, segments)

    def close(self):
        for block in self.blocks:
            block.attn.__dict__.pop("solar", None)
        self.ring.release()
        self.handles = [None] * len(self.blocks)

    def slot_rows(self, chunk):
        start = self.slots_start + (chunk % WINDOW) * self.chunk_rows
        return slice(start, start + self.chunk_rows)

    def history_rows(self, chunk):
        """The slots of the chunks a chunk attends, oldest first."""
        return [self.slot_rows(index) for index in range(max(0, chunk - WINDOW), chunk)]

    def prepare(self, reads, write, query_rope, key_rope, rotate, rotate_rope, cameras, frame_rows):
        """The next pass: reads, the ring rows the pass's rows attend before their own (in this order); write, the rows their keys and
        values go to (None: not kept); query_rope / key_rope, rotary tables of their queries / keys (key_rope None: keys normalized only);
        rotate, the rows of the joined keys rotated by rotate_rope after the join (None: none); cameras, the (query, key / value, output)
        PRoPE matrices of each frame of frame_rows rows."""
        self.reads, self.write, self.query_rope, self.key_rope, self.rotate, self.rotate_rope = reads, write, query_rope, key_rope, rotate, rotate_rope
        self.cameras, self.frame_rows = cameras, frame_rows

    def attention(self, attn, layer, x_list, residual, gate, segments):
        x = x_list.pop()
        x = x.materialize() if hasattr(x, "materialize") else x
        tokens = x.shape[0]
        query_matrices, kv_matrices, output_matrices = self.cameras
        if self.handles[layer] is None:
            self.handles[layer] = self.ring.reserve(layer, self.shapes)
        bank = self.handles[layer]

        def norm_rope(query, key, group):
            if query is not None:
                kernels.split_half_norm_rope_(query, None, self.query_rope, None, attn.q_norm, attn.k_norm)
                _camera_(query, query_matrices, self.frame_rows)
            if key is not None:
                kernels.split_half_norm_rope_(None, key, self.key_rope, None, attn.q_norm, attn.k_norm)
                _camera_(key, kv_matrices, self.frame_rows)

        def norm_v(value, group):
            _camera_(value, kv_matrices, self.frame_rows)

        @attention_kit.rolling_prefix
        def join(which, current, head_range, *, pack=None):
            heads = slice(head_range.start, head_range.stop)
            data, scales = bank[2 * (which - 1):2 * which] if self.q8 else (bank[which - 1], None)
            joined = attention_kit.join_history(current, head_range, (data, scales), self.reads,
                                                 rope=self.rotate_rope if which == 1 and self.rotate is not None else None,
                                                 rotate=self.rotate, pack=pack)
            fused = joined is not None
            if not fused:
                visible = sum(rows.stop - rows.start for rows in self.reads)
                joined = current.new_empty((current.shape[0], visible + current.shape[1], *current.shape[2:]))
                offset = 0
                for rows in self.reads:  # read before the write: the slot written may be the oldest chunk this pass still reads
                    stop = offset + rows.stop - rows.start
                    if self.q8:
                        attention_kit.dequantize_q8_into(joined[:, offset:stop], data[None, rows, heads], scales[None, rows, heads])
                    else:
                        joined[:, offset:stop].copy_(data[None, rows, heads])
                    offset = stop
                joined[:, offset:].copy_(current)
            if self.write is not None and self.q8:
                attention_kit.quantize_q8_into(current, data[None, self.write, heads], scales[None, self.write, heads])
            elif self.write is not None:
                data[None, self.write, heads].copy_(current)
            if which == 1 and self.rotate is not None and not fused:
                _rotate_(joined[:, self.rotate], self.rotate_rope)
            return joined

        output = attention_kit.qkv_attention([x.view(1, tokens, -1)], attn.q_proj, attn.k_proj, attn.v_proj, self.heads, self.head_dim,
                                             norm_rope, norm_v=norm_v, kv_prefix=join)
        x = None
        if self.write is not None:
            end = max(self.written, self.write.stop)  # rows never written yet are not fetched
            if layer in self.stored:
                self.ring.update(layer, self.write, skip=slice(end, self.capacity) if end < self.capacity else None)
            else:
                self.ring.store(layer, bank, current=True, rows=self.write)
                self.stored.add(layer)
        _camera_(output, output_matrices, self.frame_rows)
        return attn._out_projection([output], tokens, residual, gate, segments)


# ---- rollout


class SolarWM:
    """The chunk rollout of a MiniMaxH3Pipeline (models/minimax_h3/pipeline.py) whose transformer carries SolarWM's LoRAs: prepare() the
    conditions of a world, begin() its history, then denoise() each chunk (or replay() a known one)."""

    def __init__(self, pipeline, memory=True, placement="auto", precision="q8"):
        self.pipeline, self.transformer, self.memory = pipeline, pipeline.transformer, memory
        self.placement, self.precision = placement, precision
        self.history, self.latents = None, []
        self.window_table = None

    @property
    def device(self):
        return self.pipeline.device

    @property
    def dtype(self):
        return self.transformer.dtype or torch.bfloat16

    def prepare(self, prompt, image, height, width, seed, silence):
        """The tensors a world keeps (CPU): its prompt's encoding with the start image, the noised anchor latent's rows, the noised
        silence's rows and their time. image: the start image as WanGP gives it (a CTHW or CHW tensor in [-1, 1]); silence (2, 32, 263)."""
        from .pipeline import _as_video, _resize_video
        pipeline, model = self.pipeline, self.transformer
        generator = torch.Generator("cpu").manual_seed(seed)
        presentation, visual_latents, keyframes = [], [], []
        pipeline._add_image_condition(_resize_video(_as_video(image)[:, :1], height, width), 0, presentation, visual_latents, keyframes)
        prompt_embeds, text_tags = pipeline._encode_prompt(prompt, presentation)
        anchor = visual_latents[0].float()
        anchor = anchor * ANCHOR_TIME + torch.randn(anchor.shape, generator=generator, device="cpu") * (1.0 - ANCHOR_TIME)
        sigma = torch.rand((), generator=generator, device="cpu").item()  # the silence's noise level: a shifted uniform sigma, drawn once
        audio_time = 1.0 - AUDIO_SHIFT * sigma / (1.0 + (AUDIO_SHIFT - 1.0) * sigma)
        silence = silence.float().permute(1, 0, 2).unsqueeze(0)  # (1, 32, 2, frames)
        silence = silence * audio_time + torch.randn(silence.shape, generator=generator, device="cpu") * (1.0 - audio_time)
        return {"prompt_embeds": prompt_embeds.to("cpu", torch.bfloat16).contiguous(), "text_tags": text_tags.view(-1).to("cpu", torch.int64),
                "anchor_rows": patchify_video_latents(anchor, model.patch_size), "audio_rows": pack_audio(silence),
                "audio_time": torch.tensor([audio_time], dtype=torch.float32, device="cpu"),
                "latent_size": torch.tensor(anchor.shape[-2:], dtype=torch.int64, device="cpu")}

    def _rope(self, positions):
        frequencies = positions.to(torch.float32).unsqueeze(-1) * self.transformer.rope.inv_freq.detach().cpu().view(1, 1, -1)
        return _rope_table(torch.cat(frequencies.unbind(dim=1), dim=-1), self.dtype).to(self.device)

    def _frame_positions(self, times):
        positions = torch.empty(len(times), self.rows_per_frame, 3, dtype=torch.float64, device="cpu")
        positions[:, :, 0] = torch.as_tensor(times, dtype=torch.float64, device="cpu")[:, None]
        positions[:, :, 1:] = self.frame_grid[None]
        return positions.reshape(-1, 3)

    def _window_rope(self, chunk):
        """Rotary table of the window of chunk (its history, then itself): the positions SolarWM renumbers from the text's end."""
        frames = (chunk - max(0, chunk - WINDOW) + 1) * CHUNK
        # All denoising steps and the clean write see the same local positions.
        # Once the window fills, later chunks also reuse its renumbered rows.
        if self.window_table is not None and self.window_table.shape[1] == frames * self.rows_per_frame:
            return self.window_table
        with torch.device("cpu"):  # the packing helpers allocate on the default device, as in the model's _layout
            times = _video_t_grid(frames, float(self.text_len))
        self.window_table = self._rope(self._frame_positions(times))
        return self.window_table

    def _time_rows(self, times):
        return self.transformer._time_embedding(torch.tensor(times, dtype=torch.float32, device=self.device))

    def _run_blocks(self, hidden, temb, segments):
        model = self.transformer
        for block_index in model.kept_blocks:
            model._check_interrupt()
            hidden = model.blocks[block_index]([hidden], temb, segments, None)
        return hidden

    def begin(self, conditions, chunks=None):
        """Start the prefix passes. A bounded rollout counts restored and new chunks together."""
        model = self.transformer
        self.end()
        self.chunks = chunks
        self.latent_h, self.latent_w = (int(size) for size in conditions["latent_size"])
        text_tags = conditions["text_tags"]
        self.text_len = text_tags.numel()
        with torch.device("cpu"):  # the packing helpers allocate on the default device, as in the model's _layout
            audio_latents = conditions["audio_rows"].shape[0] // 2
            layout = build_packed_sequence(text_tags, CHUNK, self.latent_h, self.latent_w, audio_latents, model.patch_size, ("first",))
            self.frame_grid, _ = _frame_grid(self.latent_h, self.latent_w, model.patch_size[1], model.patch_size[2])
        self.rows_per_frame = self.frame_grid.shape[0]
        self.chunk_rows = CHUNK * self.rows_per_frame
        condition_rows = self.text_len + self.rows_per_frame
        prefix_rows = layout.sequence_length - layout.video_indices.numel() + layout.num_condition_video_rows
        positions = layout.position_ids[:prefix_rows]
        self.history = SolarHistory(model, condition_rows, prefix_rows, self.rows_per_frame, self.placement, self.precision,
                                    chunks=chunks, memory=self.memory)
        identity = prope_matrices(np.eye(4)[None], self.device)
        runtime.ensure_loaded(model)
        text = model.preprocess_text_embeds(conditions["prompt_embeds"].to(self.device, self.dtype))[0]
        anchor = model.video_patch_proj(conditions["anchor_rows"].to(self.device, torch.float32)).to(self.dtype)
        condition = torch.cat((text, anchor))
        del text, anchor
        rope = self._rope(positions[:condition_rows])
        indices = [int(tag) for tag in text_tags] + [3 + MINIMAX_H3_VIDEO_TAG] * self.rows_per_frame  # times (1.0, 0.999) x 3 + tag
        self.history.prepare([], slice(0, condition_rows), rope, rope, None, None, identity, condition_rows)
        self._run_blocks(condition, self._time_rows([TEXT_TIME, ANCHOR_TIME]), _segments(indices))
        self.history.written = condition_rows
        runtime.ensure_loaded(model)
        audio = model.audio_patch_proj(conditions["audio_rows"].to(self.device, torch.float32)).to(self.dtype)
        rope = self._rope(positions[condition_rows:prefix_rows])
        self.history.prepare([slice(0, condition_rows)], slice(condition_rows, prefix_rows), rope, rope, None, None, identity, audio.shape[0])
        self._run_blocks(audio, self._time_rows([float(conditions["audio_time"][0])]), [(0, audio.shape[0], MINIMAX_H3_AUDIO_TAG)])
        self.history.written = prefix_rows

    def release_history(self):
        self.window_table = None
        if self.history is not None:
            self.history.close()
            self.history = None

    def end(self):
        self.release_history()
        self.latents = []

    def _memory_pass(self, chunk, ids, matrices):
        """The keys and values of the memory frames ids (latent indices) chunk sees, written once for its passes: rows that attend text,
        anchor, themselves and the history, clean, at time position -1, with their own cameras."""
        history, rows = self.history, len(ids) * self.rows_per_frame
        bank = torch.cat([self.latents[index // CHUNK][:, :, index % CHUNK:index % CHUNK + 1] for index in ids], dim=2)
        runtime.ensure_loaded(self.transformer)
        hidden = self.transformer.video_patch_proj(patchify_video_latents(bank.to(self.device, torch.float32), self.transformer.patch_size)).to(self.dtype)
        rope = self._rope(self._frame_positions([MEMORY_POSITION] * len(ids)))
        slots = history.history_rows(chunk)
        visible = sum(rows.stop - rows.start for rows in slots)
        index = torch.tensor(ids, dtype=torch.int64, device=matrices[0].device)
        history.prepare([slice(0, history.condition_rows)] + slots, slice(history.memory_start, history.memory_start + rows), rope, rope,
                        slice(history.condition_rows, history.condition_rows + visible), self._window_rope(chunk)[:, :visible],
                        tuple(matrix.index_select(0, index) for matrix in matrices), self.rows_per_frame)
        self._run_blocks(hidden, self._time_rows([CLEAN_TIME]), [(0, rows, MINIMAX_H3_VIDEO_TAG)])
        return rows

    def _chunk_pass(self, chunk, latents, time, cameras, memory_rows, commit):
        """One forward of chunk's rows at time: the velocity (1, 24, 5, h, w) FP32, or with commit their keys and values kept (None)."""
        model, history = self.transformer, self.history
        reads = [slice(0, history.prefix_rows)] + ([slice(history.memory_start, history.memory_start + memory_rows)] if memory_rows else [])
        visible = history.prefix_rows + memory_rows
        window = self._window_rope(chunk)
        history.prepare(reads + history.history_rows(chunk), history.slot_rows(chunk) if commit else None, window[:, -self.chunk_rows:], None,
                        slice(visible, None), window, cameras, self.rows_per_frame)
        runtime.ensure_loaded(model)
        hidden = model.video_patch_proj(patchify_video_latents(latents.to(self.device, torch.float32), model.patch_size)).to(self.dtype)
        temb = self._time_rows([time])
        hidden = self._run_blocks(hidden, temb, [(0, self.chunk_rows, MINIMAX_H3_VIDEO_TAG)])
        if commit:
            history.written = max(history.written, history.slot_rows(chunk).stop)
            self.latents.append(latents.to("cpu", torch.bfloat16))
            return None
        runtime.ensure_loaded(model)
        final = model.final_layer
        shift, scale = final.adaln_proj(temb)
        velocity = final._head([hidden], shift, scale, 0, final.video_out)
        return unpatchify_video_tokens(velocity, CHUNK, self.latent_h, self.latent_w, model.latents_dim, model.patch_size)

    def _setup(self, chunk, latent_c2w):
        """The cameras of chunk's rows and its memory pass: (cameras, memory rows, memory latent indices)."""
        matrices = prope_matrices(latent_c2w, self.device)
        ids = select_memory(latent_c2w, chunk) if self.memory else []
        memory_rows = self._memory_pass(chunk, ids, matrices) if ids else 0
        rows = slice(CHUNK * chunk, CHUNK * chunk + CHUNK)
        return tuple(matrix[rows] for matrix in matrices), memory_rows, ids

    def denoise(self, chunk, latent_c2w, generator, step_callback=None):
        """The clean latents (1, 24, 5, h, w) FP32 of chunk, committed to the history. latent_c2w: the cameras (latents, 4, 4) of every
        latent frame up to the end of chunk. generator: a CPU generator."""
        cameras, memory_rows, ids = self._setup(chunk, latent_c2w)
        times = shifted_times()
        current = torch.randn((1, self.transformer.latents_dim, CHUNK, self.latent_h, self.latent_w), generator=generator, device="cpu")
        for step, time in enumerate(times):
            velocity = self._chunk_pass(chunk, current, time, cameras, memory_rows, False)
            clean = current.to(self.device) + (1.0 - time) * velocity
            if step + 1 < len(times):
                noise = torch.randn(clean.shape, generator=generator, device="cpu").to(self.device)
                current = clean * times[step + 1] + noise * (1.0 - times[step + 1])
            if step_callback is not None:
                step_callback(clean)
        if self.chunks is not None and chunk + 1 == self.chunks:
            # Only latents and poses go into the file. Reopening it reconstructs
            # all K/V, including this chunk. Interactive moves always commit.
            self.latents.append(clean.to("cpu", torch.bfloat16))
        else:
            self._chunk_pass(chunk, clean, CLEAN_TIME, cameras, memory_rows, True)
        return clean.cpu(), ids

    def replay(self, chunk, latents, latent_c2w):
        """Commits a known chunk (a world opened from its file): its memory pass and its commit pass."""
        cameras, memory_rows, _ = self._setup(chunk, latent_c2w)
        self._chunk_pass(chunk, latents, CLEAN_TIME, cameras, memory_rows, True)


# ---- worlds


def _jpeg(frame, thumbnail=False):
    """JPEG bytes of a frame (H, W, 3) uint8."""
    image = Image.fromarray(frame)
    if thumbnail:
        image.thumbnail((320, 320))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue()


def explorer_menus(manifest):
    """The explorer's controls and menus for a SolarWM world (handler query_world_explorer): its history settings offered before Explore,
    initially as the world last used them."""
    seconds = [(count * CHUNK_FRAMES / FPS, f"{count * CHUNK_FRAMES / FPS:.2g} s", count * CHUNK_FRAMES) for count in MOVE_CHUNKS]
    window = WINDOW * CHUNK_FRAMES / FPS
    placement, precision = history_choices(manifest.get("history"))
    return {"controls": WORLD_CONTROLS, "queue_moves": True, "start_setting": HISTORY_SETTINGS, "seconds": seconds, "steps": [(STEPS, f"{STEPS} Steps")],
            "memory": [(WINDOW * CHUNK_FRAMES, f"{window:.2g}", f"plus {MEMORY_FRAMES} older frames seen from nearby, q8 in RAM")],
            "memory_title": f"The last {window:.2g} s are always seen; older places come back through the {MEMORY_FRAMES} frames whose camera best matches the next move",
            "defaults": {"seconds": seconds[0][0], "steps": STEPS, "memory": WINDOW * CHUNK_FRAMES},
            "task": {"image_prompt_type": "", "video_length": CHUNK_FRAMES, "num_inference_steps": STEPS,
                     "custom_settings": {"solarwm_history": placement, "solarwm_history_precision": precision}}}


def move_chunks(seconds):
    return max(1, round(seconds * FPS / CHUNK_FRAMES))


class SolarWorld:
    """The generations and explorations of a SolarWM-H3 model (model def "solarwm"): a world starts from a start image and its
    description; each move adds chunks whose camera follows the move's keys. Its file keeps the conditions, the latents, the cameras and
    the camera's speeds: opening it replays the commit passes into a new history."""

    def __init__(self, pipeline, model_type):
        self.pipeline, self.model_type = pipeline, model_type
        self.engine = SolarWM(pipeline)
        self.silence = None
        self.close_session()

    def close_session(self):
        self.engine.end()
        self.manifest, self.conditions, self.camera, self.poses, self.poster = None, None, None, [], None

    def _silence(self):
        if self.silence is None:
            from safetensors.torch import load_file
            from shared.utils import files_locator as fl
            self.silence = load_file(fl.locate_file(f"minimax_h3/{SILENCE_FILE}"), device="cpu")[SILENCE_KEY]
        return self.silence

    def _latent_c2w(self, chunks):
        return np.stack(self.poses)[latent_frame_indices(CHUNK * chunks)]

    def _history(self, custom_settings):
        """Applies the history choices of custom settings to the next history (and to the world file)."""
        self.engine.placement, self.engine.precision = history_choices(custom_settings)
        return {"solarwm_history": self.engine.placement, "solarwm_history_precision": self.engine.precision}

    def _new(self, image, description, height, width, seed, custom_settings=None, chunks=None):
        self.close_session()
        history = self._history(custom_settings)
        set_phase_status("Preparing the World")
        self.conditions = self.engine.prepare(description, image, height, width, seed, self._silence())
        self.manifest = {"format": "wgpworld", "version": 1, "engine": "solarwm", "world_id": uuid.uuid4().hex, "model_type": self.model_type,
                         "height": height, "width": width, "seed": seed, "fps": FPS, "steps": STEPS, "memory": self.engine.memory,
                         "world": {"description": description, "segments": []}, "segments": [], "chunks": [], "history": history}
        self.camera = KeyboardCamera()
        self.engine.begin(self.conditions, chunks)

    def _move(self, keys, count, event, text, callback, progress):
        """count chunks with the camera moved by keys (explorer key names)."""
        camera_keys = "".join(KEY_NAMES[key] for key in keys if key in KEY_NAMES)
        for _ in range(count):
            chunk = len(self.manifest["chunks"])
            self.poses.extend(chunk_poses(self.camera, camera_keys, chunk == 0))
            generator = torch.Generator("cpu").manual_seed((self.manifest["seed"] + 1 + chunk) % (2 ** 63))

            def step(clean):
                progress.update()
                if callback is not None:
                    callback(progress.n - 1, clean[0], False)
                check_abort()
            _, ids = self.engine.denoise(chunk, self._latent_c2w(chunk + 1), generator, step)
            self.manifest["chunks"].append({"keys": camera_keys, "memory": ids})
        self.manifest["segments"].append({"video_frames": count * CHUNK_FRAMES})
        self.manifest["world"]["segments"].append({"instruction": text, "description_change": event, "camera": {"keys": "+".join(keys)}})

    def _decode(self, first, count):
        """The video frames (frames, H, W, 3) uint8 of count chunks from chunk first, decoded with the chunk before them for context."""
        context = max(0, first - 1)
        latents = torch.cat(self.engine.latents[context:first + count], dim=2)
        vae = self.pipeline.vae
        with torch.inference_mode():
            video = vae.decode(latents.to(self.pipeline.device, vae._model_dtype), "truncate")[0]
        frames = video[:, CHUNK_FRAMES * (first - context):CHUNK_FRAMES * (first - context + count)].permute(1, 2, 3, 0).contiguous().numpy()
        self.poster = frames[-1]
        return frames

    def _file(self):
        tensors = {**{key: value.contiguous() for key, value in self.conditions.items()},
                   "latents": torch.cat(self.engine.latents, dim=2).contiguous(), "poses": torch.as_tensor(np.stack(self.poses), device="cpu")}
        manifest = dict(self.manifest, camera=self.camera.state(), world_id=uuid.uuid4().hex)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("manifest.json", json.dumps(manifest))
            archive.writestr("tensors.safetensors", save(tensors))
            archive.writestr("thumbnail.jpg", _jpeg(self.poster, thumbnail=True))
            archive.writestr("poster.jpg", _jpeg(self.poster))
        return buffer.getvalue()

    def _open(self, path, custom_settings=None, additional=None):
        self.close_session()
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            if (manifest.get("format"), manifest.get("engine")) != ("wgpworld", "solarwm"):
                raise ValueError("Select a world saved by a SolarWM-H3 model.")
            tensors = load(archive.read("tensors.safetensors"))
            self.poster = np.asarray(Image.open(io.BytesIO(archive.read("poster.jpg"))).convert("RGB"))
        latents, poses = tensors.pop("latents"), tensors.pop("poses")
        self.manifest, self.conditions = manifest, tensors
        manifest["history"] = self._history({**(manifest.get("history") or {}), **(custom_settings or {})})
        self.camera, self.poses = KeyboardCamera(manifest["camera"]), list(poses.numpy())
        self.engine.memory = manifest.get("memory", True)
        set_phase_status("Restoring World History")
        chunks = latents.shape[2] // CHUNK
        self.engine.begin(self.conditions, None if additional is None else chunks + additional)
        for chunk in range(chunks):
            self.engine.replay(chunk, latents[:, :, CHUNK * chunk:CHUNK * chunk + CHUNK].float(), self._latent_c2w(chunk + 1))
            check_abort()

    def _stats(self, started, frames, moves):
        from shared.utils.stats import live_stats

        def amount(video_frames):
            return {"seconds": round(video_frames / FPS, 2), "frames": video_frames}

        explored = CHUNK_FRAMES * len(self.manifest["chunks"])
        world = sum(segment["video_frames"] for segment in self.manifest["segments"][:self.manifest.get("world_segments", 0)])
        memory = self.manifest["chunks"][-1]["memory"] if self.manifest["chunks"] else []
        line = (f"Memory   the last {min(WINDOW, len(self.manifest['chunks'])) * CHUNK_FRAMES / FPS:.2g} s, plus {len(memory)} older frames"
                f"{' (' + ', '.join(f'{index * CHUNK_FRAMES / CHUNK / FPS:.1f} s' for index in memory) + ')' if memory else ''} · history q8 in RAM")
        return {"move_seconds": round(time.perf_counter() - started, 2), "video_seconds": round(frames / FPS, 2), "steps": STEPS, "moves": moves,
                "peak_gb": round(torch.cuda.max_memory_allocated(self.pipeline.device) / 2 ** 30, 1), **live_stats(), "world": amount(world),
                "explored_moves": amount(explored - world), "explored": amount(explored), "memory": amount(WINDOW * CHUNK_FRAMES), "memory_line": line}

    def _explore(self, exploration, callback):
        try:
            set_phase_status("Preparing World")
            self._open(exploration.world_path, exploration.custom_settings)
            self.manifest["world_segments"] = len(self.manifest["segments"])
            exploration.publish("ready")
            moves = 0
            while True:
                set_phase_status("Exploring World - Waiting for a Move")
                try:
                    request = exploration.next_request(0.25)
                except queue.Empty:
                    check_abort()
                    continue
                if request is None:
                    break
                if "save" in request:
                    set_phase_status("Exploring World - Saving the World")
                    exploration.publish("saved", data=self._file(), moves=moves)
                    continue
                if "render" in request:
                    set_phase_status("Exploring World - Rendering the Video")
                    exploration.publish("rendered", frames=self._decode(0, len(self.manifest["chunks"])), fps=FPS, record=request["render"], moves=moves)
                    continue
                set_phase_status(f"Exploring World - Move {moves + 1}")
                keys = [key for key in ((request["keys"] or {}).get("keys", "")).split("+") if key]
                count = move_chunks(request["seconds"])
                started = time.perf_counter()
                torch.cuda.reset_peak_memory_stats(self.pipeline.device)
                if callback is not None:
                    callback(-1, None, True, override_num_inference_steps=count * STEPS)
                first = len(self.manifest["chunks"])
                with tqdm(total=count * STEPS, desc="Exploring World") as progress:
                    self._move(keys, count, "", "", callback, progress)
                frames = self._decode(first, count)
                moves += 1
                exploration.publish("clip", frames=frames, fps=FPS, stats=self._stats(started, len(frames), moves), seq=request.get("seq"))
        finally:
            exploration.publish("ended")
            self.close_session()
        return None

    def explore(self, world_path):
        """Serves the exploration of a world outside the queue."""
        exploration = exploration_for(world_path)
        if exploration is not None:
            with torch.inference_mode():
                self._explore(exploration, None)

    def generate(self, input_prompt, input_custom, world_output, image_start, frame_num, height, width, seed, callback, settings):
        if input_custom is not None and input_prompt.strip() == EXPLORE_PROMPT:
            exploration = exploration_for(input_custom)
            return None if exploration is None else self._explore(exploration, callback)
        description, instructions = split_instructions(input_prompt, WORLD_CONTROLS)
        moves = [(item["keys"], max(1, round((item["seconds"] or CHUNK_FRAMES / FPS) * FPS / CHUNK_FRAMES)), item["event"], item["text"]) for item in instructions]
        if not moves:  # the description alone: a still camera for the requested length
            moves = [([], max(1, round(int(frame_num) / CHUNK_FRAMES)), "", "")]
        try:
            custom_settings = settings.get("custom_settings")
            chunks = sum(count for _, count, _, _ in moves)
            if input_custom is not None:
                self._open(input_custom, custom_settings, chunks)
                description = description or self.manifest["world"]["description"]
            else:
                self._new(image_start, description, height, width, seed, custom_settings, chunks)
            first = len(self.manifest["chunks"])
            total = STEPS * chunks
            if callback is not None:
                callback(-1, None, True, override_num_inference_steps=total)
            with tqdm(total=total, desc="Generating World") as progress:
                for keys, count, event, text in moves:
                    set_phase_status(f"Generating World - Chunk {len(self.manifest['chunks']) + 1}")
                    self._move(keys, count, event, text, callback, progress)
            runtime.finish_pass(self.engine.transformer)
            self.engine.release_history()
            set_phase_status("Decoding the World")
            frames = self._decode(first, len(self.manifest["chunks"]) - first)
            samples = {"x": torch.from_numpy(frames).permute(3, 0, 1, 2)}  # uint8 frames, as the other world models
            if (world_output or "world") != "video":
                samples["side_files"] = {EXTENSION: self._file()}
            return samples
        finally:
            self.close_session()


__all__ = ["EXTENSION", "KeyboardCamera", "SolarHistory", "SolarWM", "SolarWorld", "WORLD_CONTROLS", "explorer_menus"]
