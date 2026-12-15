# Adapted from Vidu S3 (https://github.com/shengshu-ai/Vidu-S3), Copyright (c) 2026 Shengshu Vidu S team, Vidu S3 Community Model License Agreement (see models/vidu_s3/LICENSE)
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Vidu S3 Avatar Mini: animates a portrait (the first frame) from a driving audio, 0.5 s at a time, following a caption or a timeline of
captions, with up to three reference images. The backbone works at half the output size, the refiner upscales and refines each chunk, LightVAE
decodes it; the frames are streamed live and recorded with the driving audio."""
import hashlib
import json
import os
import tempfile
import time

import numpy as np
import torch
from accelerate import init_empty_weights
from mmgp import cuda_graphs, offload, runtime
from PIL import Image
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from models.wan.modules.vae2_2 import Wan2_2_VAE
from shared.utils import files_locator as fl
from postprocessing.model_upsampling import ModelUpsampling
from shared.utils import live_stream
from shared.utils.phase_progress import generation_progress, set_phase_status
from shared.utils.text_encoder_cache import TextEncoderCache
from .avatar_audio import AUDIO_RATE, CHUNK_SAMPLES, CHUNK_TOKENS, HEAD_SAMPLES, HEAD_TOKENS, AvatarAudio, DacEncoder, chunk_audio, live_audio_features, load_audio
from .avatar_backbone import BODY_FRAMES, CAPTION_BUCKET, SINK_CHUNKS, SINK_FRAMES, TIMESTEPS, WINDOW_CHUNKS, Rows, ViduS3AvatarBackbone, audio_table, video_table
from .avatar_refiner import ViduS3AvatarRefiner
from .captions import build_avatar_caption, parse_timeline
from .vidu_s3_model import FPS, LIGHT_DECODER_FILE, PROGRESS_SECONDS, ViduS3EditingModel, ViduS3TextEncoder, backbone_preset, model_resolution

DAC_ENCODER_FILE = "vidu_s3/vidu_s3_dac_encoder_fp32.safetensors"  # FP32: its latents drift in BF16
MAX_REFERENCES = 3
# the refiner's blocks run as CUDA graphs up to this many tokens per output frame (480p: 1620, 25 % faster refiner; 1080p class: 4128, where
# their graph pool, 2 GB, stays reserved while the backbone runs and pushes refiner blocks out of VRAM: 1.6x slower overall on 32 GB)
REFINER_GRAPH_FRAME_TOKENS = 2048


class _ChunkTiming:
    """One requested speaking chunk. Stream intervals include waits for weights, state and CPU work.
    Read the events only after the existing pixel download. No per-stage synchronization or graph changes."""
    def __init__(self, report):
        self.report, self.events = report, []
        report["ready"] = time.perf_counter()
        self.mark(None)

    def mark(self, stage):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((stage, event))

    def finish(self):
        if self.events[-1][1].query():
            self.report["stages"] = {name: before.elapsed_time(after) / 1000
                                     for (_, before), (name, after) in zip(self.events, self.events[1:])}
        self.report["pixels"] = time.perf_counter()


class ViduS3AvatarModel(ViduS3EditingModel):
    def __init__(self, model_filename, model_def, text_encoder_filename, dtype=torch.bfloat16, VAE_dtype=torch.bfloat16, save_quantized=False, model_type=None, avatar_options=None):
        self.device = torch.device("cuda")
        self.dtype, self.VAE_dtype, self.model_def = dtype, VAE_dtype, model_def
        self._interrupt = self._early_stop = False
        self._vae_scale, self._tables = None, {}
        files = list(model_filename)
        options = {} if save_quantized else (avatar_options or {})
        self.refinement = options.get("refinement", "full")
        if self.refinement not in ("full", "direct"):
            raise ValueError("Invalid Avatar refinement")
        config = json.loads(open(model_def["config_file"], encoding="utf-8").read())  # (a file of WanGP, as the other models' configs: never in the checkpoint folders)
        with init_empty_weights():
            self.backbone = ViduS3AvatarBackbone(config["backbone"])
            self.refiner = None if self.refinement == "direct" else ViduS3AvatarRefiner(config["refiner"])
            self.dac = DacEncoder(**config["dac_encoder"])
        offload.load_model_data(self.backbone, files[0], writable_tensors=False, default_dtype=torch.bfloat16)
        if self.refiner is not None:
            offload.load_model_data(self.refiner, files[1], writable_tensors=False, default_dtype=torch.bfloat16)
        offload.load_model_data(self.dac, fl.locate_file(DAC_ENCODER_FILE), writable_tensors=False, default_dtype=None)
        self.model, self.model2 = self.backbone, self.refiner
        for model in (self.backbone, self.refiner, self.dac):
            if model is None:
                continue
            model.eval().requires_grad_(False)
        self.dac._convertWeightsFloatTo = None  # kept FP32 by MMGP
        for model in (self.backbone, self.refiner):
            if model is not None:
                model._interrupt_check = lambda: self._interrupt
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(self.backbone, model_type, files[0], torch.bfloat16, None)
            save_quantized_model(self.refiner, model_type, files[1], torch.bfloat16, None, submodel_no=2)
        self.backbone.split_streams()
        runtime.restore_towers(self.backbone, "caption_blocks", "audio_blocks", "vidu_blocks")
        if self.refinement == "full":
            runtime.restore_towers(self.refiner, "vidu_blocks")
        folder = fl.locate_folder("wav2vec")
        # (no SpecAugment masking: its training-only masked_spec_embed, absent from the checkpoint, is not created nor reported as missing)
        self.wav2vec = Wav2Vec2Model.from_pretrained(folder, torch_dtype=torch.bfloat16, device_map="cpu", mask_time_prob=0.0, apply_spec_augment=False).eval().requires_grad_(False)
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(folder)
        self.text_encoder = ViduS3TextEncoder(text_encoder_filename, fl.locate_folder(model_def["text_encoder_folder"]), torch.bfloat16)
        self.text_encoder_cache = TextEncoderCache()
        self.full_decoder = model_def["video_decoder"] == "full"
        light = {} if self.full_decoder else {"decoder_path": fl.locate_file(LIGHT_DECODER_FILE), "dec_dim": 64}
        self.vae = Wan2_2_VAE(vae_pth=fl.locate_file("Wan2.2_VAE.safetensors"), dtype=VAE_dtype, device="cpu", **light)
        self.vae.device = self.device

    # ---------------------------------------------------------------------------------------------------------------- generation

    def _portrait_latent(self, image, height, width):
        """The portrait resized to height x width (bicubic, as released) -> its latent (1, channels, 1, height / 16, width / 16)."""
        pixels = torch.from_numpy(np.array(image.resize((width, height), Image.Resampling.BICUBIC))).to(self.device).permute(2, 0, 1).float().div_(127.5).sub_(1)  # (on the GPU: CPU tensor work wakes PyTorch's CPU threads)
        return self._encode_image(pixels)

    def _refine(self, video, audio, state, timing=None):
        """The refined output latents of backbone latents video (1, channels, frames, h, w): the first call takes the head and the first chunk
        (the head replaced by the portrait's latent at the output size), the next ones a chunk after the previous call's last frame."""
        if self.refiner is None:
            return video
        first = state["previous_lr"] is None
        window = video if first else torch.cat((state["previous_lr"], video), dim=2)
        upscaled = self.refiner.upscale(window, timing=timing) if timing is not None else self.refiner.upscale(window)
        upscaled[:, :, :1] = state["reference"]
        new = upscaled[:, :, 1:]
        first_new = state["latent_start"] + int(first)
        for offset in range(new.shape[2]):  # the noise of each output frame comes from its own seed (upstream's per-frame convention)
            key = f"astra-windowed-refiner-v1:{state['seed']}:{first_new + offset}".encode("ascii")
            generator = torch.Generator(device=self.device).manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63)
            frame = new[0, :, offset]
            frame.copy_(0.5 * frame + 0.5 * torch.randn(frame.shape, generator=generator, device=self.device, dtype=torch.float32))
        _, _, frames, height, width = upscaled.shape
        dac = audio if state["dac_tail"] is None else torch.cat((state["dac_tail"], audio))
        head_dim = self.refiner.head_dim
        rope = video_table([(frames, height, width)], 0, head_dim, self.device, mode="exp")
        audio_rope = audio_table(0, len(dac), head_dim, self.refiner.audio_interpolation, self.device, mode="exp")
        # Only the first window has no DAC tail. Capturing its unique shape adds a warmup and a pool for one call.
        with cuda_graphs.scope(enabled=not first and height * width <= REFINER_GRAPH_FRAME_TOKENS):
            velocity = self.refiner(upscaled, height * width, rope, dac, audio_rope)
        if velocity is None:
            return None
        new.sub_(0.5 * velocity[:, :, 1:])
        state["previous_lr"], state["dac_tail"] = video[:, :, -1:], audio[-2:]
        state["latent_start"] += video.shape[2]
        return upscaled if first else new

    def _prepare(self, chunk_index, state, parity=0):
        """Fills the backbone's shared buffers for a chunk (index 0: the head frame) and returns its Rows and cache entry. The caches keep the
        head and the first chunk (the sink: video positions 0-3) and a ring of the last WINDOW_CHUNKS chunks, numbered after the sink in order
        of age (as released), for the frames and for their audio tokens alike."""
        height, width = state["grid"]
        frame, head_dim, shared = height * width, self.backbone.head_dim, self.backbone.shared.sets[parity]
        frames, tokens = (1, HEAD_TOKENS) if chunk_index == 0 else (BODY_FRAMES, CHUNK_TOKENS)
        video_positions, audio_positions = {}, {}
        for part in state["cache"]:  # each cached frame's and audio token's position, by its row in the caches
            for offset in range(part["frames"]):
                video_positions[part["row"] // frame + offset] = len(video_positions)
            for offset in range(part["tokens"]):
                audio_positions[part["audio_row"] + offset] = len(audio_positions)
        history, audio_history = len(video_positions), len(audio_positions)

        def table(position):  # one frame's table, made once per video
            if position not in self._tables:
                self._tables[position] = video_table([(1, height, width)], position, head_dim, self.device)
            return self._tables[position]
        if history:
            shared.history_table[:, :history * frame] = torch.cat([table(video_positions[slot]) for slot in range(history)], dim=1)
        shared.video_table[:, :frames * frame] = torch.cat([table(history + offset) for offset in range(frames)], dim=1)
        interpolation = self.backbone.audio_interpolation
        if audio_history:
            shared.audio_history_table[:, :audio_history] = audio_table(0, 0, head_dim, interpolation, self.device, positions=[audio_positions[row] for row in range(audio_history)])
        shared.audio_table[:, :tokens] = audio_table(audio_history, tokens, head_dim, interpolation, self.device)
        slot = None if chunk_index < SINK_CHUNKS else (chunk_index - SINK_CHUNKS) % WINDOW_CHUNKS
        row = (0 if chunk_index == 0 else frame) if slot is None else (SINK_FRAMES + slot * BODY_FRAMES) * frame
        audio_row = (0 if chunk_index == 0 else HEAD_TOKENS) if slot is None else HEAD_TOKENS + CHUNK_TOKENS * (SINK_CHUNKS - 1 + slot)
        rows = Rows(state["reference_rows"], history * frame, tokens, audio_history, self.backbone.attended_captions(state["caption_rows"]))
        return rows, {"frames": frames, "row": row, "tokens": tokens, "audio_row": audio_row}

    def _batch_towers(self, state):
        """Only towers with exposed transfer time benefit from sharing a block load."""
        height, width = state["grid"]
        hidden = self.backbone.hidden
        return (runtime.joint_pass_useful(self.backbone, CHUNK_TOKENS, hidden, tower="audio_blocks"),
                runtime.joint_pass_useful(self.backbone, BODY_FRAMES * height * width, hidden, tower="vidu_blocks"))

    def _burst_audio(self, start, features, state):
        """Preview only the audio positions in a private history. _denoise owns the real history and both video StepSets."""
        preview = state.copy()
        active = self.backbone.shared.sets[0]
        chunks = []
        for index, audio in enumerate(features, start):
            rows, entry = self._prepare(index, preview)
            self.backbone.prepare_step(0, audio_row=entry["audio_row"])
            tables = tuple(x.clone() for x in (active.audio_table, active.audio_history_table, active.audio_write))
            chunks.append((audio, rows, tables))
            self._remember(preview, entry)
        with cuda_graphs.scope(enabled=len(state["cache"]) == SINK_CHUNKS + WINDOW_CHUNKS):
            return self.backbone.project_audio(chunks)

    def _denoise(self, chunk_index, features, state, next_features=None, timing=None):
        """The backbone latents (frames tokens, channels, BF16) of a chunk after the head; its keys and values go to the cache, its audio
        stream runs with its first step. The blocks run as CUDA graphs once the cache is full (its shapes then repeat). With the next chunk's
        audio features, when a joint pass saves the transfers of the blocks MMGP streams (mmgp.runtime.joint_pass_useful): the chunk's last
        step and the next chunk's first step in one pass over the blocks (the next chunk then started, its other steps run with the following
        chunk), the same steps in the same order as one after the other (identical outputs)."""
        height, width = state["grid"]
        first_step = len(TIMESTEPS) - 1
        schedule = range(first_step, 0, -1)
        def dt(step):
            return TIMESTEPS[step - 1] - TIMESTEPS[step]
        full = lambda: len(state["cache"]) == SINK_CHUNKS + WINDOW_CHUNKS
        # the noise rounded to BF16, then the Euler steps in FP32, the latent rounded to BF16 (as released); drawn in chunk order
        noise = lambda: torch.randn((BODY_FRAMES * height * width, self.backbone.channels), generator=state["generator"], device="cpu", dtype=torch.float32).to(self.device).to(torch.bfloat16).float()  # (rounded on the GPU: a CPU cast wakes PyTorch's CPU threads, which then spin)
        current = state.pop("started", None)
        # each chunk reads a StepSet: the first, but for a chunk started with the previous chunk's last step (the other set, as it ran)
        if current is None:
            parity = 0
            rows, entry = self._prepare(chunk_index, state)
            video, steps = noise(), schedule
        else:  # its first step ran with the previous chunk's last
            rows, entry, video, parity, steps = current["rows"], current["entry"], current["video"], current["parity"], schedule[1:]
        clean_sink = chunk_index < SINK_CHUNKS
        # the video cache rows are written by the chunk's last pass (the earlier ones still read an evicted chunk's rows): the last step, or
        # the clean pass of a sink chunk; the audio rows by the first step, the only one running the audio stream
        with cuda_graphs.scope(enabled=full()):
            for step in steps:
                if step == 1 and not clean_sink:
                    break
                first = step == first_step
                self.backbone.prepare_step(step, None, entry["audio_row"] if first else None, parity=parity)
                velocity = self.backbone(video, step, rows, audio=features if first else None, parity=parity)
                if velocity is None:
                    return None
                video = video + velocity * dt(step)
                if timing is not None:
                    timing.mark(f"step{step}")
        if not clean_sink:  # the last step, alone or with the next chunk's first step
            self.backbone.prepare_step(1, entry["row"], parity=parity)
            items, following, enabled = [(video, 1, rows, None, parity)], None, full()
            if next_features is not None:
                self._remember(state, entry)  # its rows, written by this pass in each block before the next chunk's step reads them there
                next_rows, next_entry = self._prepare(chunk_index + 1, state, 1 - parity)
                following = {"rows": next_rows, "entry": next_entry, "video": noise(), "parity": 1 - parity}
                self.backbone.prepare_step(first_step, None, next_entry["audio_row"], parity=1 - parity)
                items.append((following["video"], first_step, next_rows, next_features, 1 - parity))
                enabled = enabled and full()
            with cuda_graphs.scope(enabled=enabled):
                velocities = self.backbone.forward_items(items)
            if velocities is None:
                return None
            video = video + velocities[0] * dt(1)
            if timing is not None:
                timing.mark("step1")
            if following is not None:
                following["video"] = following["video"] + velocities[1] * dt(first_step)
                state["started"] = following
            else:
                self._remember(state, entry)
            return video.to(torch.bfloat16)
        video = video.to(torch.bfloat16)
        # a sink chunk's keys and values are those of its clean frames
        self.backbone.prepare_step(0, entry["row"], parity=parity)
        if self.backbone(video, 0, rows, parity=parity) is None:
            return None
        self._remember(state, entry)
        return video

    def _remember(self, state, entry):
        cache = state["cache"] + [entry]
        state["cache"] = cache[:SINK_CHUNKS] + cache[SINK_CHUNKS:][-WINDOW_CHUNKS:] if len(cache) > SINK_CHUNKS + WINDOW_CHUNKS else cache

    def _instructed_plan(self, instructions, now, duration, plan, embeddings, latents, stream, preset):
        """The plan (segments, their reference positions, their captions) after live instructions received at time now: the earlier segments
        end there, the instructions follow one another from it, the last one until the end. Their captions are encoded together (one text
        encoder load) into embeddings, the reference images they add encoded into latents. None when interrupted."""
        segments, segment_refs, captions = plan
        kept = [index for index, (start, _, _, _) in enumerate(segments) if start < now]
        new_segments, new_refs, new_captions = [], [], []
        for index in kept:
            start, end, text, refs = segments[index]
            new_segments.append((start, min(end, now), text, refs))
            new_refs.append(segment_refs[index])
            new_captions.append(captions[index])
        start = now
        # an instruction without reference images keeps the ones in use (as the released reference timeline: a change lasts until the next):
        # without them, the caption no longer describes what they brought (a new background) and the video drifts back to its first frames
        current = next((segment_refs[index] for index, (begin, end, _, _) in enumerate(segments) if begin <= now < end), ())
        for position, instruction in enumerate(instructions):
            end = duration if position == len(instructions) - 1 else min(duration, start + instruction["seconds"])
            if start >= duration:
                break
            # A live character can explicitly end a scene. Ordinary timeline instructions still inherit their references.
            refs = current = tuple(instruction["refs"]) or (() if instruction.get("clear_refs") else current)
            new_segments.append((start, end, instruction["text"], list(refs)))
            new_refs.append(refs)
            new_captions.append(build_avatar_caption(instruction["text"], len(refs), min(instruction["seconds"], end - start), continuing=True, listening=instruction.get("listening", False)))
            start = end
        for ref in {ref for refs in new_refs for ref in refs}:
            while len(latents) < ref:  # an image a viewer added
                latents.append(self._reference_latent(stream.reference_images[len(latents)], preset))
        missing = [caption for caption in dict.fromkeys(new_captions) if caption not in embeddings]
        if missing:
            set_phase_status("Encoding Text Prompts")
            embeddings.update(zip(missing, self.text_encoder_cache.encode(self.text_encoder.encode, missing, device=self.device, parallel=True)))
        return None if self._interrupt else (new_segments, new_refs, new_captions)

    def _wait_stream(self, stream, waiting, cache_key):
        """A live video waiting for speech (a feed idle between lines): the causal state of its VAE decoder stream goes to RAM meanwhile (other
        videos made in turns, a language model, use the VRAM), and comes back for its next chunk."""
        device = torch.device("cpu") if waiting else self.device
        stream.cache = [entry.to(device) if torch.is_tensor(entry) else entry for entry in stream.cache]
        if waiting:
            self.backbone.idle(cache_key)

    @generation_progress
    def generate(self, input_prompt, image_start=None, audio_guide=None, input_ref_images=None, height=None, width=None, frame_num=None, seed=None, callback=None,
                 VAE_tile_size=None, custom_settings=None, model_upsampling=None, **kwargs):
        self._interrupt = self._early_stop = False
        if image_start is None or audio_guide is None:
            raise ValueError("Vidu S3 Avatar needs a portrait (Start Image) and a driving audio")
        seed = 0 if seed is None or seed < 0 else int(seed)
        preset = backbone_preset(width, height)
        portrait = Image.fromarray(image_start.float().add(1).mul(127.5).clamp(0, 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()) if torch.is_tensor(image_start) else image_start.convert("RGB")
        max_chunks = max(1, ((frame_num or 13) - 1) // 12)
        microphone = live_stream.microphone_address(audio_guide)
        if microphone is not None:  # a live microphone: the avatar speaks as it is heard, until Early Stop or the video length
            audio, chunks = live_stream.open_microphone(microphone, AUDIO_RATE), max_chunks  # (or a program's audio feed: live_stream.create_feed)
        else:
            audio = load_audio(audio_guide)
            chunks = min(max_chunks, max(1, -(-audio.shape[-1] // (AUDIO_RATE // 2))))
        listen = (custom_settings or {}).get("live_audio", "off") == "on"
        precision = (custom_settings or {}).get("kv_cache", "bf16")
        idle_modes = (custom_settings or {}).get("idle_kv")
        return self._animate(portrait, audio, chunks, input_prompt, input_ref_images or [], preset, seed, callback, (VAE_tile_size or 0) if self.full_decoder else 0,
                             listen, precision, model_upsampling, idle_modes)

    def _animate(self, portrait, audio, chunks, prompt, ref_images, preset, seed, callback, decode_tile, listen=False, precision="bf16", model_upsampling=None, idle_modes=None):
        lr_height, lr_width = model_resolution(portrait.width, portrait.height, preset)
        duration = chunks / 2
        segments = parse_timeline(prompt, duration)
        # each segment's reference images (1-based positions; all of them when it names none): its caption numbers them <Image1>... in that order
        segment_refs = [tuple(range(1, len(ref_images) + 1)) if refs is None else tuple(refs) for _, _, _, refs in segments]
        for refs in segment_refs:
            if len(refs) > MAX_REFERENCES or any(ref > len(ref_images) for ref in refs):
                raise ValueError(f"Vidu S3 Avatar takes up to {MAX_REFERENCES} reference images at a time, among the {len(ref_images)} given: use [/refs=...] to "
                                 f"choose them for each part of the video ({', '.join(map(str, refs))} asked)")
        captions = [build_avatar_caption(text, len(refs), end - start) for (start, end, text, _), refs in zip(segments, segment_refs)]
        set_phase_status("Encoding Text Prompt" if len(set(captions)) == 1 else "Encoding Text Prompts")
        encoded = self.text_encoder_cache.encode(self.text_encoder.encode, list(dict.fromkeys(captions)), device=self.device, parallel=True)
        embeddings = dict(zip(dict.fromkeys(captions), encoded))
        if self._interrupt:
            return None
        encoder = AvatarAudio(self.dac, self.wav2vec, self.extractor, self.device)
        live = isinstance(audio, live_stream.LiveMicrophone)
        soundtracks, timing = [], None
        if live:  # each chunk's 0.5 s read and encoded when the model gets to it (the released live path), the soundtrack what was read
            previous = {"wave": None}

            def chunk_features(chunk, start, count, following=False):
                nonlocal timing
                if following:
                    wave = audio.read_following(CHUNK_SAMPLES)
                else:
                    wave = torch.zeros((1, 2, HEAD_SAMPLES), device=self.device) if chunk == 0 else audio.read(CHUNK_SAMPLES)
                if wave is None:  # a simulated microphone (a file) played to its end
                    return None
                if not following and isinstance(audio, live_stream.LiveFeed) and audio.chunk_timing is not None:
                    timing, audio.chunk_timing = _ChunkTiming(audio.chunk_timing), None
                wave = (wave if torch.is_tensor(wave) else torch.from_numpy(wave)[None]).to(self.device)  # features on the GPU, as file_features: CPU tensor work wakes PyTorch's CPU threads, which then spin
                features, previous["wave"] = live_audio_features(encoder, wave, previous["wave"]), wave
                return features

            def soundtrack():
                recorded = audio.soundtrack()
                if recorded is not None:
                    soundtracks.append(recorded[0])
                return None if recorded is None else (recorded[0], 1 / FPS)
        else:
            set_phase_status("Encoding Audio")
            file_features = encoder.file_features(audio, chunks)[0].T.contiguous()  # (tokens, 832) FP32
            chunk_features = lambda chunk, start, count: file_features[start:start + count]
            wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            wav.close()
            _write_wav(wav.name, chunk_audio(audio, chunks)[0])
            soundtracks.append(wav.name)
            soundtrack = lambda: (wav.name, 1 / FPS)
        # the head frame is shown before the audio starts: the audio follows it by one frame (as released)
        # DLSS chosen in Post Processing: the frames go through it a chunk at a time, on a thread of its own, before they are shown
        scale = 1 if self.refiner is None else 2
        upsampler = None if model_upsampling is None else ModelUpsampling(model_upsampling, scale * lr_width, scale * lr_height, FPS, None)
        # a program feeding the audio (the Avatar plugin's conversations) shows the frames itself and keeps no recording
        stream = live_stream.LiveStream(FPS if upsampler is None else upsampler.fps_out, record=not isinstance(audio, live_stream.LiveFeed), audio_source=soundtrack,
                                        controls=self.model_def.get("live_controls"), references=ref_images, listen=(wav.name, 1 / FPS) if listen and not live else None,
                                        duration=None if live else duration)  # a file's length: the live view waits as long as the model's pace needs
        publish = stream.publish if upsampler is None else upsampler.publish
        if upsampler is not None:
            upsampler.sink = stream.publish
        if isinstance(audio, live_stream.LiveFeed):  # the program feeding the audio shows the frames itself
            audio.attach(stream)
        keep, total = False, chunks + 1
        cache_key = object()  # the key of its state in the caches: live videos sharing a GPU turn (a conversation's characters) are made in turns
        state = {"cache": [], "generator": torch.Generator(device="cpu").manual_seed(seed), "grid": (lr_height // 16, lr_width // 16),
                 "previous_lr": None, "dac_tail": None, "latent_start": 0, "seed": seed}
        try:
            set_phase_status("Encoding References")
            latents = [self._reference_latent(image, preset) for image in ref_images]
            tokens = [latent.shape[-2] * latent.shape[-1] for latent in latents]
            head = self._portrait_latent(portrait, lr_height, lr_width)
            frame = (lr_height // 16) * (lr_width // 16)
            # live: room for two caption buckets from the start, so that a longer caption given later (an avatar's lines run 250-300 tokens)
            # does not make new caption buffers, which drops the blocks' CUDA graphs (reserve)
            caption_rows = max(max(len(embedding) for embedding in embeddings.values()), 2 * CAPTION_BUCKET if live else 0)
            self.backbone.open_cache(frame, caption_rows, max(sum(tokens[ref - 1] for ref in refs) for refs in segment_refs), self.device, precision, cache_key, idle_modes)
            state["reference_rows"] = 0
            if self.refiner is not None:
                state["reference"] = self._portrait_latent(portrait, 2 * lr_height, 2 * lr_width)
            decode_stream = self.vae.decode_stream((scale * lr_height, scale * lr_width), decode_tile)
            if isinstance(audio, live_stream.LiveFeed):  # waiting for speech: its decoder's causal state leaves the VRAM meanwhile
                audio.model_waits = lambda waiting: self._wait_stream(decode_stream, waiting, cache_key)
            if callback is not None:
                callback(-1, None, True, override_num_inference_steps=total, progress_unit="chunks")
            segment, active_refs, previewed, progressed, pending = None, (), False, 0.0, None
            indices = iter(range(chunks + 1))
            for chunk in indices:
                if self._early_stop or self._interrupt:
                    break
                prompt_time = max(0, chunk - 1) * 0.5
                start = 0 if chunk == 0 else HEAD_TOKENS + (chunk - 1) * CHUNK_TOKENS
                count = HEAD_TOKENS if chunk == 0 else CHUNK_TOKENS
                # live: the audio first (a feed may wait in its read for the next words), then the instructions given meanwhile, for this chunk
                chunk_audio_features = chunk_features(chunk, start, count) if live else None
                if live and chunk_audio_features is None:
                    break
                if timing is not None:
                    timing.mark("audio")
                missing = self.backbone.use(cache_key)
                if timing is not None:
                    timing.mark("speaker")
                if missing:
                    segment = None
                    if "caption" in missing:
                        state["caption_text"] = None
                    if "reference" in missing:
                        active_refs, state["reference_rows"] = (), 0
                batches = stream.take_instructions()
                if batches:  # live instructions: the newest batch replaces the plan from this chunk on
                    plan = self._instructed_plan(batches[-1], prompt_time, duration, (segments, segment_refs, captions), embeddings, latents, stream, preset)
                    if plan is None:
                        break
                    segments, segment_refs, captions = plan
                    if self.backbone.reserve(max(len(embeddings[caption]) for caption in captions), max(sum(latents[ref - 1].shape[-2] * latents[ref - 1].shape[-1] for ref in refs) for refs in segment_refs)):
                        active_refs, state["reference_rows"], state["caption_text"] = (), 0, None  # new buffers: the caption and references encoded again
                    segment = None
                    if timing is not None:
                        timing.mark("directions")
                index = [index for index, (begin, _, _, _) in enumerate(segments) if begin <= prompt_time][-1]  # the segment started last
                if index != segment:  # a new segment: its caption stream in every block, its reference images when they change
                    text = captions[index]
                    if state.get("caption_text") != text:
                        state["caption_text"] = text
                        state["caption_rows"] = len(embeddings[text])
                        caption = embeddings[text].to(self.device, torch.bfloat16)
                        encoded = self.backbone.encode_caption(caption, timing=timing) if timing is not None else self.backbone.encode_caption(caption)
                        if not encoded:
                            break
                        if timing is not None:
                            timing.mark("caption")
                    if segment_refs[index] != active_refs:
                        active_refs = segment_refs[index]
                        state["reference_rows"] = self.backbone.encode_references([latents[ref - 1] for ref in active_refs]) if active_refs else 0
                        if state["reference_rows"] is None:
                            break
                        if timing is not None:
                            timing.mark("references")
                    segment = index
                if not live:
                    chunk_audio_features = chunk_features(chunk, start, count)
                    if chunk_audio_features is None:
                        break
                audio_features = chunk_audio_features.to(self.device)
                if chunk == 0:  # the head: the portrait's keys and values at t = 0
                    rows, entry = self._prepare(0, state)
                    self.backbone.prepare_step(0, entry["row"], entry["audio_row"], entry["frames"])
                    if self.backbone(head[0, :, 0].flatten(1).T, 0, rows, audio=audio_features) is None:
                        break
                    self._remember(state, entry)
                    pending = head
                    continue
                # The first speaking chunk always goes straight to refinement. For later chunks borrow only
                # complete audio already in the queue, preserving the acoustic windows and direction boundaries.
                features, following = [audio_features], None
                joint_audio = joint_video = False
                last = chunk
                if (SINK_CHUNKS <= chunk < chunks and not stream.instructions_waiting
                        and (not live or isinstance(audio, live_stream.LiveFeed) and audio.can_read_following(CHUNK_SAMPLES))):
                    joint_audio, joint_video = self._batch_towers(state)
                while (joint_audio or joint_video) and last < chunks and not stream.instructions_waiting and not (self._interrupt or self._early_stop):
                    if [i for i, (begin, _, _, _) in enumerate(segments) if begin <= last * 0.5][-1] != segment:
                        break
                    if not live and self.refinement == "full":
                        if joint_video:
                            following = chunk_features(last + 1, HEAD_TOKENS + last * CHUNK_TOKENS, CHUNK_TOKENS).to(self.device)
                        break
                    if len(features) >= 4:
                        break
                    if not live:
                        more = chunk_features(last + 1, HEAD_TOKENS + last * CHUNK_TOKENS, CHUNK_TOKENS).to(self.device)
                    elif isinstance(audio, live_stream.LiveFeed):
                        more = chunk_features(last + 1, None, None, following=True)
                    else:
                        break
                    if more is None:
                        break
                    features.append(more)
                    last = next(indices)
                projected = self._burst_audio(chunk, features, state) if joint_audio and len(features) > 1 else features
                if projected is None or self._interrupt:
                    break
                batch = []
                for offset, feature in enumerate(projected):
                    next_features = projected[offset + 1] if joint_video and offset + 1 < len(projected) else following
                    if timing is not None and len(projected) == 1:
                        video = self._denoise(chunk + offset, feature, state, next_features, timing=timing)
                    else:
                        video = self._denoise(chunk + offset, feature, state, next_features)
                    if video is None:
                        break
                    height, width = state["grid"]
                    latent = video.T.reshape(1, self.backbone.channels, BODY_FRAMES, height, width)
                    if pending is not None:  # the first chunk is refined with the head
                        latent, pending = torch.cat((pending, latent), dim=2), None
                    batch.append((chunk + offset, latent, features[offset][:, :64]))
                    if self._early_stop or self._interrupt:
                        break
                projected = feature = next_features = None
                if video is None or self._interrupt:
                    break
                if timing is not None and len(batch) > 1:
                    timing.mark("batch")
                for chunk, latent, dac_features in batch:
                    refined = self._refine(latent, dac_features, state, timing=timing) if timing is not None else self._refine(latent, dac_features, state)
                    if refined is None or self._interrupt:
                        break
                    if timing is not None and self.refiner is not None:
                        timing.mark("refine")
                    with cuda_graphs.scratch(self.backbone, self.refiner):
                        frames = torch.cat([self.vae.stream_decode(refined[0, :, index:index + 1], decode_stream) for index in range(refined.shape[2])], dim=1)
                        if timing is not None:
                            timing.mark("decode")
                        if self.refinement == "full":
                            state["reference"] = self._encode_image(frames[:, -1])
                            if timing is not None:
                                timing.mark("referenceFrame")
                    pixels = frames.float().add_(1).mul_(127.5).add_(0.5).clamp_(0, 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
                    if timing is not None:
                        timing.finish()
                        timing = None
                    publish(pixels)
                    frames = None
                    if callback is not None and (not previewed or time.perf_counter() - progressed >= PROGRESS_SECONDS):
                        preview = stream.preview() if not previewed and stream.first_image is not None else None
                        previewed, progressed = previewed or preview is not None, time.perf_counter()
                        callback(chunk, preview, False, override_num_inference_steps=total, progress_unit="chunks")
                if refined is None or self._interrupt:
                    break
            if upsampler is not None and not self._interrupt:
                upsampler.close()  # (its last chunks published)
            keep = stream.frames_published > 0 and not self._interrupt
        finally:
            if upsampler is not None:
                upsampler.close(abort=True)
            state = features = None
            self.backbone.close_cache(cache_key)
            self._tables = {}
            if live:
                audio.close()
            path = stream.close(keep=keep)
            for soundtrack_file in soundtracks:
                if os.path.exists(soundtrack_file):
                    os.remove(soundtrack_file)
        return None if path is None else {"x": torch.zeros((3, stream.frames_published, 1, 1)), "video_file": path}


def _write_wav(path, audio):
    """audio (2, samples) FP32 in [-1, 1] -> a 16-bit 48 kHz stereo WAV."""
    import wave
    pcm = (audio.clamp(-1, 1).mul(32767).round().to(torch.int16).T.contiguous().numpy()).tobytes()
    with wave.open(path, "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(AUDIO_RATE)
        handle.writeframes(pcm)
