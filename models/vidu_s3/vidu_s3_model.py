# Adapted from Vidu S3 (https://github.com/shengshu-ai/Vidu-S3), Copyright (c) 2026 Shengshu Vidu S team, Vidu S3 Community Model License Agreement (see models/vidu_s3/LICENSE)
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Vidu S3 Editing: the source video is edited one latent frame (4 frames) at a time, as it is read, and each edited chunk is shown live
and recorded (shared.utils.live_stream). Per chunk: the source frames are encoded by the Wan2.2 encoder (a stream), the backbone denoises
the edited latent at the backbone size (2 Euler steps, KV cache of the previous edited frames), the refiner upscales it 2x and refines it
in one step with the previous output frame as prefix, and the LightVAE decoder (a stream) gives the output frames, whose last one is
encoded again as the next chunk's prefix."""
import hashlib
import json
import math
import os
import time
from functools import partial

import numpy as np
import torch
from accelerate import init_empty_weights
from mmgp import cuda_graphs, offload, runtime, transfer
from PIL import Image
from transformers import AutoTokenizer
from transformers.models.t5gemma import T5GemmaEncoderModel

from models.wan.modules.vae2_2 import Wan2_2_VAE
from shared.utils import files_locator as fl
from shared.kernels import row_statistics
from postprocessing.model_upsampling import ModelUpsampling
from shared.utils import live_stream
from shared.utils.layerwise_encoding import encode_together
from shared.utils.phase_progress import generation_progress, set_phase_status
from shared.utils.text_encoder_cache import TextEncoderCache
from .captions import build_caption
from .editing_backbone import TIMESTEPS, WINDOW_FRAMES, Chunk, ViduS3EditingBackbone
from .editing_refiner import ViduS3EditingRefiner
from .editing_backbone import segment_table, video_tables
from .rotary import RotaryPhases, split_half_table, temporal_rotary, video_rotary

FPS = 24
# a camera edit's chunks run unshown before its stream starts: the first one (one frame), the KV window filling (one graph per length) and
# one more at full length
WARMUP_CHUNKS = WINDOW_FRAMES + 2
PROGRESS_SECONDS = 0.33  # the progress bar's updates during an edit: at most three a second
MAX_PRESET = 512  # backbone area (MAX_PRESET ** 2 pixels) the checkpoints were trained at
LIGHT_DECODER_FILE = "vidu_s3/vidu_s3_lightvae_decoder_bf16.safetensors"


def model_resolution(width, height, preset):
    """The backbone size (height, width) of a width x height source: preset ** 2 pixels, its aspect ratio, multiples of 16."""
    ratio = math.sqrt(preset * preset / float(width * height))
    return max(1, round(height * ratio / 16)) * 16, max(1, round(width * ratio / 16)) * 16


def backbone_preset(width, height):
    """The backbone area of an output size chosen in WanGP's resolution list: the output is twice the backbone size."""
    return max(128, min(MAX_PRESET, round(math.sqrt(width * height) / 2 / 16) * 16))


class ViduS3TextEncoder:
    def __init__(self, checkpoint_path, tokenizer_path, dtype):
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        self.model = offload.fast_load_transformers_model(checkpoint_path, writable_tensors=False, modelClass=T5GemmaEncoderModel, defaultConfigPath=os.path.join(tokenizer_path, "config.json"),
                                                          modelPrefix="encoder" if "quanto" in os.path.basename(checkpoint_path).lower() else "model.encoder",
                                                          configKwargs={"is_encoder_decoder": False}, default_dtype=dtype)
        self.model.eval().requires_grad_(False)
        runtime.lookup_on_cpu(self.model.get_input_embeddings())  # the 1.8 GB token table stays in RAM: mmgp looks up the prompt's rows on the CPU

    @torch.inference_mode()
    def encode(self, prompts):
        inputs = [self.tokenizer([prompt], truncation=True, max_length=4096, return_tensors="pt") for prompt in prompts]
        outputs = encode_together([partial(self.model, **values) for values in inputs], self.model.encoder.layers)
        return [output.last_hidden_state[0].to(self.dtype) for output in outputs]


class ViduS3EditingModel:
    def __init__(self, model_filename, model_def, text_encoder_filename, dtype=torch.bfloat16, VAE_dtype=torch.bfloat16, save_quantized=False, model_type=None):
        self.device = torch.device("cuda")
        self.dtype, self.VAE_dtype, self.model_def = dtype, VAE_dtype, model_def
        self._interrupt = self._early_stop = False  # Early Stop (WanGP sets _early_stop): the edit ends and keeps what was made
        self._vae_scale, self._tables = None, {}
        files = list(model_filename)
        config = json.loads(open(model_def["config_file"], encoding="utf-8").read())  # (a file of WanGP, as the other models' configs: never in the checkpoint folders)
        with init_empty_weights():
            self.backbone = ViduS3EditingBackbone(config["backbone"])
            self.refiner = ViduS3EditingRefiner(config["refiner"])
        offload.load_model_data(self.backbone, files[0], writable_tensors=False, default_dtype=torch.bfloat16)
        offload.load_model_data(self.refiner, files[1], writable_tensors=False, default_dtype=torch.bfloat16)
        self.model, self.model2 = self.backbone, self.refiner  # WanGP's names of the first and second transformer
        for model in (self.backbone, self.refiner):
            model.eval().requires_grad_(False)
            model._interrupt_check = lambda: self._interrupt
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(self.backbone, model_type, files[0], torch.bfloat16, None)
            save_quantized_model(self.refiner, model_type, files[1], torch.bfloat16, None, submodel_no=2)
        folder = model_def["text_encoder_folder"]
        self.text_encoder = ViduS3TextEncoder(text_encoder_filename, fl.locate_folder(folder), torch.bfloat16)
        self.text_encoder_cache = TextEncoderCache()
        # the Wan2.2 encoder (source frames, references, the output frames fed back to the refiner) with the LightVAE decoder (pruned to 64
        # channels, real time), or the VAE's own full decoder (model def video_decoder "full": higher quality, ~13x slower)
        self.full_decoder = model_def["video_decoder"] == "full"
        light = {} if self.full_decoder else {"decoder_path": fl.locate_file(LIGHT_DECODER_FILE), "dec_dim": 64}
        self.vae = Wan2_2_VAE(vae_pth=fl.locate_file("Wan2.2_VAE.safetensors"), dtype=VAE_dtype, device="cpu", **light)
        self.vae.device = self.device

    # ---------------------------------------------------------------------------------------------------------------- generation

    def _encode_image(self, pixels):
        """pixels (3, height, width) in [-1, 1] -> latent (1, channels, 1, height / 16, width / 16), FP32 (a single frame through the encoder)."""
        if self._vae_scale is None:  # once: a copy at each call would wait for the GPU
            self._vae_scale = [u.to(self.device) for u in self.vae.scale]
        return self.vae.model.encode(pixels.to(self.device, self.VAE_dtype)[None, :, None], self._vae_scale).float()

    def _reference_latent(self, image, preset):
        """A reference image fitted to the backbone area with its own aspect ratio (bilinear, as released)."""
        image = image.convert("RGB")
        height, width = model_resolution(image.width, image.height, preset)
        pixels = torch.from_numpy(np.asarray(image.resize((width, height), Image.Resampling.BILINEAR))).permute(2, 0, 1).float().div_(127.5).sub_(1)
        return self._encode_image(pixels)

    def _refine(self, latent, state):
        """The refined output latent (1, channels, 1, 2h, 2w) of the backbone latent (1, channels, 1, h, w)."""
        window = latent if state["previous_lr"] is None else torch.cat((state["previous_lr"], latent), dim=2)
        upscaled = self.refiner.upscale(window)
        prefix = 0 if state["previous_lr"] is None else 1
        if prefix:
            upscaled[:, :, :1] = state["reference"]
        new = upscaled[:, :, prefix:]
        # the noise of each output frame comes from its own seed (upstream's per-frame convention)
        key = f"astra-windowed-refiner-v1:{state['seed']}:{state['latent_start']}".encode("ascii")
        generator = torch.Generator(device=self.device).manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63)
        frame = new[0, :, 0]
        frame.copy_(0.5 * frame + 0.5 * torch.randn(frame.shape, generator=generator, device=self.device, dtype=torch.float32))
        _, _, frames, height, width = upscaled.shape
        rope = split_half_table(video_rotary([(frames, height, width)], 0, self.refiner.head_dim, self.device, mode="exp"))
        with cuda_graphs.scope():
            velocity = self.refiner(upscaled, prefix * height * width, rope)
        if velocity is None:
            return None
        new.sub_(0.5 * velocity[:, :, prefix:])
        state["previous_lr"], state["latent_start"] = latent, state["latent_start"] + 1
        return new

    def _frame_tables(self, height, width, position):
        """video_tables of one frame at a time position, made once per edit (window frames take the same positions at every chunk)."""
        key = (height, width, position)
        if key not in self._tables:
            self._tables[key] = video_tables([(1, height, width)], position, self.backbone.head_dim, self.device)
        return self._tables[key]

    def _chunk(self, index, height, width, parity=0):
        """The Chunk of the index-th latent frame: the cache holds the sink frame (frame 0) and the window frames (frame j >= 1 in slot
        (j - 1) % WINDOW_FRAMES), numbered 0 (sink), 1.. (the window's frames in order), the frame edited next; as released."""
        head_dim, frame = self.backbone.head_dim, height * width
        frames = min(index, 1 + WINDOW_FRAMES)
        first = max(1, index - WINDOW_FRAMES)  # the oldest window frame
        window = None
        if index > 1:
            positions = tuple(position for _, position in sorted(((j - 1) % WINDOW_FRAMES, 1 + j - first) for j in range(first, index)))
            key = (height, width, positions)
            if key not in self._tables:  # the window's slots cycle through WINDOW_FRAMES orders of positions
                self._tables[key] = torch.cat([self._frame_tables(height, width, position)[1] for position in positions], dim=1)
            window = self._tables[key]
        write = "sink"
        if index > 0:
            prefix = self.backbone.cache_layout[0]
            rows = torch.arange(frame, device=self.device) + (index - 1) % WINDOW_FRAMES * frame
            write = (rows, rows + prefix + 3 * frame)
        if "segment" not in self._tables:
            self._tables["segment"] = segment_table(temporal_rotary(1, 1, head_dim, self.device, mode="pow", dtype=torch.bfloat16))
        stale = None
        if frames == 1 + WINDOW_FRAMES:  # a full cache: the rows each attention call sees changed (row_statistics), made once per edit
            prefix = self.backbone.cache_layout[0]
            rows, sink_rows, window_rows = prefix + (3 + WINDOW_FRAMES) * frame, prefix + 2 * frame, prefix + 3 * frame
            if "stale" not in self._tables:  # every variant at once (a copy to the GPU later would wait for it)
                last = row_statistics.ranges([(prefix, prefix + frame)], self.device)
                variants = {"first": (row_statistics.ranges([(0, rows)], self.device),) * 2 + (last,)}  # the first full chunk: every row
                for slot in range(WINDOW_FRAMES):  # the window slot written by the previous chunk's last step
                    start = window_rows + slot * frame
                    variants[slot] = (row_statistics.ranges([(prefix, sink_rows), (window_rows, rows)], self.device),
                                      row_statistics.ranges([(prefix, sink_rows), (start, start + frame)], self.device), last)
                self._tables["stale"] = variants
            stale = self._tables["stale"]["first" if index == 1 + WINDOW_FRAMES else (index - 2) % WINDOW_FRAMES]
            return self._full_chunk(self._frame_tables(height, width, frames)[1], window, write, stale, parity)
        return Chunk(self._frame_tables(height, width, frames)[1], window, self._tables["segment"],
                     frames, len(TIMESTEPS) - 1, write, stale)

    def _full_chunk(self, video, window, write, stale, parity):
        """The Chunk of a full cache, whose blocks run as CUDA graphs: its tensors in buffers registered as their state, filled here once
        per chunk, which the graphs read in place (as arguments, every block call would copy them into the graphs' static buffers). Two sets
        (parity): a joint pass runs two chunks, the second one in the other set (the chunks run alone keep the first: one graph per step)."""
        if "full" not in self._tables:  # graph state kept from one edit to the next (cuda_graphs.state_tensors): the graphs reading it replay
            segment = self._tables["segment"]
            constants, items = (video, segment.cos, segment.sin, segment.phases.cos, segment.phases.sin), (window, *write, *stale)
            kept = cuda_graphs.state_tensors(self.backbone, "chunk tables", [(t.shape, t.dtype) for t in constants] + [(t.shape, t.dtype) for t in items] * 2, self.device)
            for target, values in zip(kept, constants):
                target.copy_(values)
            video, cos, sin, phase_cos, phase_sin = kept[:5]
            self._tables["segment"] = segment._replace(cos=cos, sin=sin, phases=segment.phases._replace(cos=phase_cos, sin=phase_sin))
            count = len(items)
            self._tables["full"] = tuple((video, *kept[5 + count * parity:5 + count * (parity + 1)]) for parity in range(2))
        fixed = self._tables["full"][parity]
        for target, values in zip(fixed[1:], (window, *write, *stale)):
            target.copy_(values)
        return Chunk(fixed[0], fixed[1], self._tables["segment"], 1 + WINDOW_FRAMES, len(TIMESTEPS) - 1, fixed[2:4], fixed[4:7])

    def _start(self, index, source, generator, parity=0):
        """A chunk's noise (drawn in chunk order from the edit's generator), Chunk and cache write, its source latent as the blocks take it."""
        _, _, height, width = source.shape
        chunk = self._chunk(index, height, width, parity)
        video = torch.randn((height * width, self.backbone.channels), generator=generator, device="cpu", dtype=torch.float32).pin_memory().to(self.device, non_blocking=True)
        return {"video": video, "chunk": chunk, "parity": parity, "write": "sink" if index == 0 else (index - 1) % WINDOW_FRAMES,
                "source": source[:, 0].flatten(1).T.to(self.device, torch.bfloat16), "shape": (height, width)}

    def _edit_latent(self, source, state, next_source=None):
        """The backbone's edited latent (1, channels, 1, h, w) of a source latent (channels, 1, h, w). With the next chunk's source latent,
        when a joint pass saves the transfers of the blocks MMGP streams (mmgp.runtime.joint_pass_useful): the chunk's last step and the
        next chunk's first step in one pass over the blocks, the next chunk then started (its other step done with the following chunk);
        the same steps in the same order as one after the other (identical outputs). The blocks are CUDA graphed (when the mode is on)
        once the cache is full: their shapes then repeat at every chunk."""
        LAST, FIRST = 1, len(TIMESTEPS) - 1
        dt = lambda step: TIMESTEPS[step - 1] - TIMESTEPS[step]
        current = state.pop("started", None)
        if current is None:  # the chunk's first step alone (the first chunk, or after a chunk run alone)
            current = self._start(state["chunk"], source, state["generator"])
            chunk = current["chunk"]
            with cuda_graphs.scope(enabled=chunk.frames == 1 + WINDOW_FRAMES):
                velocity = self.backbone(current["video"], current["source"], FIRST, chunk)
            if velocity is None:
                return None
            current["video"] = current["video"] + velocity * dt(FIRST)
        items = [(current["video"], None, LAST, current["chunk"], current["write"])]
        following = None
        if next_source is not None and runtime.joint_pass_useful(self.backbone, current["video"].shape[0], self.backbone.num_heads * self.backbone.head_dim):
            following = self._start(state["chunk"] + 1, next_source, state["generator"], 1 - current["parity"])
            items.append((following["video"], following["source"], FIRST, following["chunk"], following["write"]))
        with cuda_graphs.scope(enabled=all(item[3].frames == 1 + WINDOW_FRAMES for item in items)):
            velocities = self.backbone.forward_items(items)
        if velocities is None:
            return None
        video = current["video"] + velocities[0] * dt(LAST)
        if following is not None:
            following["video"] = following["video"] + velocities[1] * dt(FIRST)
            state["started"] = following
        state["chunk"] += 1
        height, width = current["shape"]
        return video.T.reshape(1, self.backbone.channels, 1, height, width)

    @generation_progress
    def generate(self, input_prompt, video_guide=None, input_ref_images=None, height=None, width=None, frame_num=None, seed=None, callback=None, set_progress_status=None,
                 VAE_tile_size=None, custom_settings=None, model_upsampling=None, **kwargs):
        self._interrupt = self._early_stop = False
        if video_guide is None:
            raise ValueError("Vidu S3 Editing needs a Control Video to edit")
        seed = 0 if seed is None or seed < 0 else int(seed)
        preset = backbone_preset(width, height)
        # a camera address or a video file; with frame skipping a file is read on its own clock (frames skipped while the edit is slower)
        pace = (custom_settings or {}).get("frame_skipping", "off")  # off (every frame), on (real time, up to 24 fps), unlock (up to the source's rate)
        source = live_stream.open_source(video_guide, FPS, max_frames=frame_num, pace=pace)
        try:
            # the VAE Tiling setting applies to the full decoder (Wan2_2_VAE's measured costs); LightVAE frames always fit untiled
            return self._edit(source, input_prompt, input_ref_images or [], preset, seed, callback, (VAE_tile_size or 0) if self.full_decoder else 0,
                              (custom_settings or {}).get("live_stats", "off") == "on", (custom_settings or {}).get("kv_cache", "bf16") == "int8", model_upsampling)
        finally:
            source.close()

    def _edit(self, source, prompt, ref_images, preset, seed, callback, decode_tile, live_stats=False, q8=False, upsampling=None):
        lr_height, lr_width = model_resolution(*source.source_size, preset)
        source.set_size(lr_width, lr_height)
        set_phase_status("Encoding Text Prompt")
        caption = self.text_encoder_cache.encode(self.text_encoder.encode, [build_caption(prompt, len(ref_images[:2]))], device=self.device, parallel=True)[0].to(self.device, torch.bfloat16)
        if self._interrupt:
            return None
        total_chunks = 1 + max(0, ((source.frame_count or 1) - 1) // 4)
        # DLSS chosen in Post Processing: the edited frames go through it a chunk at a time, on a thread of its own, before they are shown
        upsampler = None if upsampling is None else ModelUpsampling(upsampling, 2 * lr_width, 2 * lr_height, source.rate, None)
        stream = live_stream.LiveStream(source.rate if upsampler is None else upsampler.fps_out, audio_source=source.soundtrack, timed=source.live, stats=live_stats,
                                        duration=None if source.live or not source.frame_count else source.frame_count / source.rate)  # a file's length: the live view waits as long as the edit's pace needs
        publish = stream.publish if upsampler is None else upsampler.publish
        if upsampler is not None:
            upsampler.sink = stream.publish
        keep, reader, writer, self._tables = False, None, None, {}
        try:
            set_phase_status("Encoding References")
            references = [self._reference_latent(image, preset) for image in ref_images[:2]]
            encode_stream, decode_stream = self.vae.encode_stream((lr_height, lr_width)), self.vae.decode_stream((2 * lr_height, 2 * lr_width), decode_tile)
            state = {"chunk": 0, "prefilled": False, "generator": torch.Generator(device="cpu").manual_seed(seed), "previous_lr": None, "reference": None,
                     "latent_start": 0, "seed": seed}
            if callback is not None:
                callback(-1, None, True, override_num_inference_steps=total_chunks, progress_unit="chunks")
            # the host runs ahead of the GPU: source frames read and resized on a thread, uploaded from locked RAM, the edited frames landed
            # in RAM by a helper thread (which publishes them) without waiting for the GPU
            reader, writer, previewed, progressed = live_stream.ReadAhead(source, 1, 4), transfer.RamWriter("live stream", depth=4), False, 0.0
            # a camera's first chunks warm the edit up unshown and unrecorded: they load the blocks, compile the kernels, record the CUDA graphs
            # of every KV window length and fill the window (seconds of chunks far slower than the next ones, and late); the stream starts
            # once its pace and latency are those of the rest of the edit. A file's beginning is always kept.
            warmup = WARMUP_CHUNKS if source.camera else 0
            chunk, read, ahead = 0, reader.read(), None
            encode = lambda frames: self.vae.stream_encode(torch.from_numpy(frames).pin_memory().to(self.device, non_blocking=True).permute(3, 0, 1, 2).float().div_(127.5).sub_(1), encode_stream)
            while read is not None and len(read[0]) == (1 if chunk == 0 else 4) and not self._early_stop:
                frames, times = read  # times: on the source's clock (a camera's or a skipping file's frames are not 1 / FPS apart)
                captures = source.last_captures if source.live else None  # when a camera's frames were captured: the live view's latency
                source_latent = encode(frames) if ahead is None else ahead
                ahead = following = None
                if not source.live:  # a file: the next chunk's frames read now, for a joint pass with this chunk's last step (_edit_latent)
                    following = reader.read()
                    ahead = encode(following[0]) if following is not None and len(following[0]) == 4 else None
                if not state["prefilled"]:
                    refs = references or [source_latent[None]]
                    reference = torch.cat([latent[0, :, 0].flatten(1).T for latent in refs]).to(self.device, torch.bfloat16)
                    grids = [tuple(latent.shape[2:]) for latent in refs]
                    head_dim = self.backbone.head_dim
                    state["prefilled"] = True
                    self.backbone.prefill(reference, caption, video_tables(grids, 0, head_dim, self.device, pinned=len(refs) > 1)[1],
                                          segment_table(temporal_rotary(2, 1, head_dim, self.device, mode="pow", dtype=torch.bfloat16)), source_latent.shape[-2] * source_latent.shape[-1], q8)
                latent = self._edit_latent(source_latent, state, ahead)
                refined = None if latent is None else self._refine(latent, state)
                if refined is None or self._interrupt:  # an abort: nothing kept (WanGP removes the live item)
                    break
                if source.live:  # the GPU's end of this chunk's edit, before its decode: when the next camera frames are read (below)
                    edited = torch.cuda.Event()
                    edited.record()
                output = self.vae.stream_decode(refined[0], decode_stream)  # (3, T, H, W) in [-1, 1]
                state["reference"] = self._encode_image(output[:, -1])
                if chunk >= warmup:
                    pixels = output.float().add_(1).mul_(127.5).add_(0.5).clamp_(0, 255).to(torch.uint8).permute(1, 2, 3, 0).contiguous()
                    ram = torch.empty(pixels.shape, dtype=torch.uint8, device="cpu")
                    writer.write(ram, pixels, lambda ram=ram, times=times, captures=captures: publish(ram.numpy(), times, captures))
                output = pixels = None
                chunk += 1
                if callback is not None and (not previewed or time.perf_counter() - progressed >= PROGRESS_SECONDS):
                    preview = stream.preview() if not previewed and stream.first_image is not None else None
                    previewed, progressed = previewed or preview is not None, time.perf_counter()
                    # the progress follows the source's time (chunks are skipped when the edit is slower than a live source); a few updates a
                    # second: each one is work for the page's threads beside the one that queues the GPU's (480p: 9 chunks a second)
                    callback(min(round(times[-1] * FPS) // 4, total_chunks - 1), preview, False, override_num_inference_steps=total_chunks, progress_unit="chunks")
                if source.live:  # a camera's newest frames, read once the GPU is about to need them (its decode still to run) instead of
                    edited.synchronize()  # chunks ahead of it: the frames would wait in its queue (capture to screen 1.6 s instead of ~0.5)
                read = following if not source.live else reader.read()
            keep = chunk > warmup and not self._interrupt  # Early Stop keeps what was edited (the recording replaces the live item), Abort nothing
            if upsampler is not None and keep:
                writer.close()  # (the last chunks handed to the upsampler)
                reader.close()
                writer = None
                upsampler.close()  # (its last chunks published)
        finally:
            if writer is not None:
                writer.close()
                reader.close()
            if upsampler is not None:
                upsampler.close(abort=True)
            self.backbone.close_cache()  # (parks the chunk tables too)
            self._tables = {}
            path = stream.close(keep=keep)
        # the recording is the output (saved by WanGP instead of "x"); x only gives WanGP the number of frames edited
        return None if path is None else {"x": torch.zeros((3, stream.frames_published, 1, 1)), "video_file": path}

