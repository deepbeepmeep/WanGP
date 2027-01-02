# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Staged ACE Music generation with a fixed 768-code synthesis window."""
import json
from pathlib import Path

import torch
from tqdm import tqdm
from mmgp import offload, runtime
from shared.llm_engines.lmgp.token_generation import TokenGenerationEngine
from shared.utils import files_locator as fl
from shared.utils.download import process_files_def_if_needed
from shared.utils.loras_mutipliers import update_loras_slists
from shared.utils.phase_progress import (GenerationAborted, PhaseProgress, check_abort, generation_progress,
                                         set_phase_status, text_encoding_progress, text_encoding_prompts)
from shared.utils.text_encoder_cache import TextEncoderCache

from .acoustic import Acoustic
from .conditions import dit_language, format_condition
from .decoder import Decoder, SAMPLES, tiles
from .lm import FlashLM
from .noise import seeded_noise
from .protocol import Composer, Tokens
from .solver import FLOW_SAMPLERS, flow_sample
from .sources import completed_abc_prefix, plan_fields, resolve_source, read_score, score_assets, validate_request

WINDOW, OVERLAP, REDO = 768, 256, 16


def windows(length):
    start = 0
    while start < length:
        stop = min(start + WINDOW, length)
        yield start, stop
        if stop == length:
            return
        start += WINDOW - OVERLAP


def join_pcm(output, pcm, start):
    offset = start * SAMPLES
    if offset:
        width = OVERLAP * SAMPLES
        fade = torch.linspace(0, 1, width, device="cpu", dtype=torch.float32)
        pcm[:, :width] = (1 - fade) * output[:, offset:offset + width] + fade * pcm[:, :width]
    output[:, offset:offset + pcm.size(1)] = pcm


def composition_files(choice, condition, score, midi, seconds):
    files = {}
    if choice in (2, 3):
        plan = dict(caption=condition.caption, bpm=condition.bpm, keyscale=condition.keyscale,
                    timesignature=condition.timesignature, language=dit_language(condition.vocal_language, condition.lyrics),
                    duration=condition.duration_seconds, actual_duration=seconds)
        files["_plan.json"] = json.dumps(plan, ensure_ascii=False, indent=2, default=str).encode("utf-8")
    if score and choice in (1, 2):
        abc = score.rstrip() + "\n"
        files[".abc"] = abc.encode("utf-8")
        if choice == 2:
            from ..yue2.score_export import score_side_files
            try:
                files.update(score_side_files(abc, midi))
            except (ValueError, RuntimeError, OSError) as exc:
                tqdm.write(f"[ACE Music] MIDI conversion failed. Keeping the original ABC score. {exc}")
    return files


class Pipeline:
    sample_rate = 48000
    frame_rate = 25

    def __init__(self, lm_path, dit_path, vae_path, lm_tokens, dit_tokens, features):
        self._interrupt = self._early_stop = False
        config = json.loads(Path(__file__).with_name("ace_music_v1_flash.json").read_text())
        self.text_encoder = FlashLM.load(config, lm_path, features, self.abort)
        with torch.device("meta"):
            self.transformer = Acoustic(config)
            self.vae = Decoder()
        for module, path in ((self.transformer, dit_path), (self.vae, vae_path)):
            # Quantized projections need the same compute dtype as the convolutions.
            # MMGP keeps the FP32 silence, refiner buffers and quantization scales intact.
            offload.load_model_data(module, path, default_dtype=torch.bfloat16, writable_tensors=False)
            module.eval().requires_grad_(False)
        self.transformer.prepare()
        self.vae.get_VAE_tile_size = self.get_vae_tile_size
        self.cache = TextEncoderCache()
        self.tokenizer = Tokens(dit_tokens)
        tokens = Tokens(lm_tokens)
        self.engine = TokenGenerationEngine(self.text_encoder, lm_path, tokens, enforce_eager=not features.graphs)
        self.composer = Composer(self.engine, tokens, self.abort, lambda: self._early_stop)

    @staticmethod
    def get_vae_tile_size(vae_config, device_mem_capacity, mixed_precision):
        if vae_config == 1:
            return 0
        if vae_config == 3 or (vae_config == 0 and device_mem_capacity < 8000):
            return 64
        return 128

    def abort(self):
        return self._interrupt

    def request_early_stop(self):
        self._early_stop = True

    def condition(self, condition, device, has_loras):
        runtime.ensure_loaded(self.transformer)
        texts = format_condition(condition)
        encoders = (self.transformer.prompt_encoder, self.transformer.lyrics_encoder)
        cache = TextEncoderCache() if has_loras else self.cache
        keys = [(i, text) for i, text in enumerate(texts)]
        result = []
        with text_encoding_prompts(sum(key not in cache for key in keys)):
            for encoder, limit, key in zip(encoders, (512, 2048), keys):
                def encode(prompts):
                    ids = torch.tensor([self.tokenizer.encode(prompts[0])[:limit]], device=device, dtype=torch.long)
                    with text_encoding_progress(encoder.transformer.layers):
                        value = encoder(ids, self.abort)
                    check_abort()
                    if not torch.isfinite(value).all():
                        raise FloatingPointError("ACE Music produced non-finite text conditioning.")
                    return [value]
                result.extend(cache.encode(encode, [key[1]], device=device, cache_keys=[key]))
        return result

    def synthesize(self, codes, condition, seed, steps, callback, loras_slists, sampler):
        device = runtime.execution_device(self.transformer)
        if loras_slists is not None:
            update_loras_slists(self.transformer, loras_slists, steps)
            offload.set_step_no_for_lora(self.transformer, 0)
        prompt, lyrics = self.condition(condition, device, bool(loras_slists))
        spans = list(windows(len(codes)))
        total = steps * len(spans)
        noise = seeded_noise(WINDOW, seed).to(device)
        parts = []
        with tqdm(total=total, desc="Denoising", unit="step") as bar:
            for start, end in spans:
                check_abort()
                tokens = torch.tensor(codes[start:end], dtype=torch.long, device=device)
                initial = noise[:len(tokens)]
                reference = parts[-1][-OVERLAP:].to(device) if parts else None
                locked = OVERLAP - REDO if parts else 0

                def velocity(x0, eps, time):
                    check_abort()
                    value = (1 - time) * x0 + time * eps
                    if locked:
                        value[:locked] = (1 - time) * reference[:locked] + time * initial[:locked]
                    if loras_slists is not None:
                        offload.set_step_no_for_lora(self.transformer, bar.n % steps)
                    if bar.n == 0 and callback is not None:
                        callback(-1, None, True, override_num_inference_steps=total)
                    result = self.transformer(value, tokens, time, prompt, lyrics, self.abort)
                    if callback is not None:
                        callback(bar.n, None, override_num_inference_steps=total)
                    bar.update()
                    return result.float()

                latent = flow_sample(sampler, velocity, initial, steps, 1.0)
                if locked:
                    latent[:locked] = reference[:locked]
                    fade = torch.linspace(0, 1, REDO, device=device)[:, None]
                    latent[locked:OVERLAP] = torch.lerp(reference[locked:], latent[locked:OVERLAP], fade)
                parts.append(latent.cpu())
                del latent, reference
        return parts

    def decode(self, parts, length, tile_size):
        device = runtime.execution_device(self.vae)
        output = torch.empty(2, length * SAMPLES, dtype=torch.float32, device="cpu")
        chunks = [list(tiles(len(part), tile_size or len(part))) for part in parts]
        total = sum(map(len, chunks))
        with PhaseProgress(total) as progress, tqdm(total=total, desc="VAE Decoding", unit="tile") as bar:
            for (start, _), latent, plan in zip(windows(length), parts, chunks, strict=True):
                pieces = []
                for lo, hi, first, stop in plan:
                    check_abort()
                    pcm = self.vae(latent[lo:hi].to(device), self.abort)
                    pieces.append(pcm[:, first * SAMPLES:stop * SAMPLES].cpu())
                    del pcm
                    bar.update()
                    progress.advance()
                joined = torch.cat(pieces, dim=1)
                if not torch.isfinite(joined).all():
                    raise FloatingPointError("ACE Music decoded non-finite audio.")
                join_pcm(output, joined, start)
        return output.clamp_(-1, 1)

    @torch.inference_mode()
    @generation_progress
    def generate(self, input_prompt, alt_prompt, seed, duration_seconds, sampling_steps=16, temperature=1.0,
                 top_k=100, top_p=.95, audio_prompt_type="0", audio_guide=None, input_custom=None, custom_settings=None, model_mode=0,
                 VAE_tile_size=128, loras_slists=None, offloadobj=None, callback=None, set_progress_status=None,
                 sample_solver="ab3", **kwargs):
        self._early_stop = False
        sample_solver = sample_solver or "ab3"
        if sample_solver not in FLOW_SAMPLERS:
            raise ValueError("Choose the AB3 or Euler sampler for ACE Music.")
        source = resolve_source(audio_prompt_type)
        lyrics = (input_prompt or "").strip() or "[Instrumental]"
        style = (alt_prompt or "").strip()
        validate_request(source, lyrics, style, duration_seconds, sampling_steps, input_custom, audio_guide)
        fields = plan_fields(style, model_mode, custom_settings, duration_seconds)
        score = read_score(input_custom) if source == "1" else ""
        midi = None
        if source == "A":
            from ..yue2.sheetsage2.scoring import score_audio
            assets = score_assets()
            set_phase_status("Preparing SheetSage2 Transcription")
            process_files_def_if_needed(assets, gen=kwargs.get("gen"))
            checkpoint = fl.locate_file("sheetsage2/" + assets["fileList"][0][0])
            self.engine.suspend()
            if offloadobj is not None:
                offloadobj.unload_all()
            try:
                score, midi = score_audio(audio_guide, checkpoint, False, callback, self.abort)
            except InterruptedError:
                if self.abort():
                    raise GenerationAborted
                raise
            score = completed_abc_prefix(score)
            if not score:
                raise ValueError("The transcription contains no complete ABC measures.")
        try:
            codes, condition, score = self.composer.compose(style, lyrics, score, source != "2", duration_seconds,
                                                            seed, temperature, top_k, top_p, fields)
        finally:
            # release the state pool's addresses too (suspend keeps them reserved, and the acoustic's VMM
            # allocations can land on one: its weights then read unmapped memory, CUBLAS_STATUS_EXECUTION_FAILED)
            self.engine.release_runtime_allocations()
        check_abort()
        parts = self.synthesize(codes, condition, seed, sampling_steps, callback, loras_slists, sample_solver)
        audio = self.decode(parts, len(codes), VAE_tile_size)
        side_files = composition_files((custom_settings or {}).get("save_score"), condition, score, midi, len(codes) / self.frame_rate)
        return {"x": audio, "audio_sampling_rate": self.sample_rate, "side_files": side_files}

    def release(self):
        self.engine.close()
        self.cache = TextEncoderCache()
