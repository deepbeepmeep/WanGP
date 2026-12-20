# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""One generation path for source-conditioned editing and continuation / speaker-only synthesis."""
import hashlib
import math
from time import monotonic

import soundfile as sf
import torch
from torch.nn import functional as F
from torchaudio.functional import resample
from tokenizers import Tokenizer
from tqdm import tqdm

from mmgp import cuda_graphs, offload, runtime
from shared.utils.phase_progress import GenerationAborted, PhaseProgress, generation_progress, set_phase_status
from shared.utils.text_encoder_cache import TextEncoderCache
from .audio import AudioVAE, Speaker, RATE, PATCH
from .decoder import DTYPE, SpeechLM, rope_table
from .dots_tts_handler import recording_mode
from .edit_instruction import parse_edit
from .flow import Flow


def load(module, file):
    offload.load_model_data(module, str(file), writable_tensors=False, default_dtype=DTYPE)
    module._convertWeightsFloatTo = None
    module._model_dtype = DTYPE
    return module.eval()


class DotsPipeline:
    def __init__(self, weights, lm, codec, speaker, stats, tokenizer, meanflow, features):
        self._interrupt = self._early_stop = False
        self.meanflow = meanflow
        with torch.device("meta"):
            self.transformer = Flow(meanflow, self.check)
            self.text_encoder = SpeechLM(features, self.check)
            self.vae = AudioVAE()
            self.speaker_encoder = Speaker()
        load(self.transformer, weights)
        load(self.text_encoder, lm)
        load(self.vae, codec)
        load(self.speaker_encoder, speaker)
        self.tokenizer = Tokenizer.from_file(tokenizer)
        moments, _, _ = offload.load_sd(stats)
        self.mean, self.std = moments["mean"], moments["var"].sqrt()
        self.references = TextEncoderCache()

    def check(self):
        if self._interrupt:
            raise GenerationAborted

    def request_early_stop(self):
        self._early_stop = True

    def get_trans_lora(self):
        return self.transformer, None

    def _recording(self, path, edit, continuation, use_voice, device, generator):
        set_phase_status("Preparing Reference Audio")
        samples, sr = sf.read(path, dtype="float32", always_2d=True)
        wave = torch.from_numpy(samples.mean(1))[None]
        if wave.numel() < sr * .16 or not torch.isfinite(wave).all() or wave.abs().max() < 1e-6:
            raise ValueError("Provide a non-silent voice recording of at least 160 ms.")
        if (edit or continuation) and wave.shape[-1] > 80 * sr:
            raise ValueError("Use a source shorter than 80 seconds, or split it at a natural pause.")
        wave = resample(wave, sr, RATE, lowpass_filter_width=128 if edit else 64,
                        rolloff=.95, resampling_method="sinc_interp_kaiser")
        if edit:
            # Normalize each edge to 250 ms, retaining the original silence nearest the speech.
            amplitude = wave[0].abs()
            voiced = (amplitude > amplitude.max() * 10 ** (-30 / 20)).nonzero().flatten()
            first, last = int(voiced[0]) - RATE // 4, int(voiced[-1]) + 1 + RATE // 4
            wave = F.pad(wave[:, max(0, first):last], (max(0, -first), max(0, last - wave.size(1))))
        wave = F.pad(wave, (0, -wave.shape[1] % PATCH))
        self.check()
        if use_voice:
            # As upstream, draw a contiguous ten-second excerpt for longer recordings.
            extra = max(0, wave.shape[-1] - RATE * 10)
            start = int(torch.randint(extra + 1, (1,), device=device, generator=generator)) if extra else 0
            clip = wave[:, start:start + RATE * 10]
            key = ("speaker", hashlib.sha256(clip.numpy()).digest())
            def speaker(_):
                result = self.speaker_encoder(clip.to(device), self.check)
                self.check()
                return [result]
            voice = self.references.encode(speaker, path, device=device, cache_keys=key)[0]
        else:
            voice = None
        if not (edit or continuation):
            return voice, None
        key = ("vae", hashlib.sha256(wave.numpy()).digest())
        def encode(_):
            result = self.vae(wave[None].to(device), self.check, encode=True)
            self.check()
            return [result]
        dist = self.references.encode(encode, path, device=device, cache_keys=key)[0]
        mean, log_std = dist.chunk(2, 1)
        latent = mean + torch.randn(mean.shape, device=device, dtype=mean.dtype, generator=generator) * log_std.exp()
        if continuation:
            if latent.size(-1) <= 4:
                raise ValueError("Use a longer reference recording for continuation.")
            latent = latent[..., :-4]
        return voice, latent.transpose(1, 2)

    def _tokens(self, text, transcript, instruction, count, device):
        def tokens(part):
            return self.tokenizer.encode(part, add_special_tokens=False).ids

        start = self.tokenizer.token_to_id("<|audio_gen_start|>")
        end = self.tokenizer.token_to_id("<|audio_gen_end|>")
        if instruction:
            source, target, _ = instruction
            before = tokens("[原文本]") + tokens(source) + tokens("[原语音]") + [start]
            after = [end] + tokens("[编辑指令]") + tokens(text) + tokens("[编辑文本]") + tokens(target) + tokens("[编辑后语音]") + [start]
        else:
            script = (transcript + "\n" if transcript else "") + text
            before = tokens("[文本]") + tokens(script) + tokens("[文本对应语音]") + [start]
            after = []
        ids = before + [0] * count + after
        if len(ids) > 4096:
            raise ValueError("The script is too long. Split it at a natural pause.")
        return torch.tensor([ids], device=device), len(before)

    @torch.inference_mode()
    @generation_progress
    def generate(self, input_prompt, audio_guide=None, audio_prompt_type="A", custom_settings=None, seed=42,
                 duration_seconds=20, sampling_steps=10, guide_scale=1.2, VAE_tile_size=0, callback=None,
                 set_progress_status=None, **kwargs):
        self._early_stop = False
        audio_prompt_type = recording_mode(audio_prompt_type)
        edit = audio_prompt_type == "A1"
        if not audio_guide or audio_prompt_type not in ("A", "A1") or (edit and self.meanflow):
            raise ValueError("Select an available mode and provide a voice recording.")
        text = input_prompt.strip()
        transcript = "" if edit else ((custom_settings or {}).get("reference_transcript") or "").strip()
        if not text:
            raise ValueError("Supply the words to speak or a tagged transcript.")
        instruction = parse_edit(text) if edit else None
        steps, guidance = (4, 0.) if self.meanflow else (int(sampling_steps), float(guide_scale))
        if not 1 <= steps <= 32:
            raise ValueError("Choose between 1 and 32 flow steps.")
        if not 1 <= duration_seconds <= 80:
            raise ValueError("Maximum Speech Duration must be between 1 and 80 seconds.")
        lm, flow = self.text_encoder, self.transformer
        device = runtime.execution_device(lm)
        generator = torch.Generator(device=device).manual_seed(int(seed))
        try:
            parts = self._generate_patches(text, transcript, instruction, str(audio_guide), steps, guidance,
                                           duration_seconds, device, generator, callback)
        finally:
            cuda_graphs.park_state(flow, "speech")
            cuda_graphs.park_state(lm, "speech")
        if not parts:
            return None
        self.check()
        with cuda_graphs.scope(enabled=False):
            audio = self.vae(torch.cat(parts, 1), self.check, tile=VAE_tile_size)
        audio = audio[:, :int(duration_seconds * RATE)]
        peak = float(audio.abs().amax())
        if not math.isfinite(peak):
            raise FloatingPointError("dots.tts decoded non-finite speech.")
        # Adjust loud recordings once across all tiles, preserving the relative dynamics of the edit.
        if peak >= 1:
            audio.mul_(.99 / peak)
        return {"x": audio, "audio_sampling_rate": RATE}

    def _generate_patches(self, text, transcript, instruction, path, steps, guidance, duration_seconds, device,
                          generator, callback):
        lm, flow = self.text_encoder, self.transformer
        edit = instruction is not None
        use_voice = not edit or instruction[2]
        with cuda_graphs.scope(enabled=False):
            speaker, source = self._recording(path, edit, bool(transcript), use_voice, device, generator)
            count = source.shape[1] // 4 if source is not None else 0
            ids, offset = self._tokens(text, transcript, instruction, count, device)
            # The last reference patch in continuation is regenerated, then discarded.
            skip = int(bool(transcript))
            limit = math.ceil(duration_seconds * RATE / PATCH) + skip
            history = count if not edit else 0
            patches = count + limit
            length = ids.shape[1]
            mean, std = self.mean.to(device), self.std.to(device)
            runtime.ensure_loaded(lm)
            audio_kv, lm_kv = lm.allocate(patches, length + limit, device)
            pos = torch.arange(max(2 * patches, length + limit), device=device)
            freqs = rope_table(length + limit, 128, 1e6, device)
            tail = torch.zeros((1, 128, 1), dtype=DTYPE, device=device)
            embeddings = lm.llm.model.embed_tokens(ids)
            layers = 28 + (24 if count else 0)
            title = "Encoding Text Prompt"
            with PhaseProgress(layers, title, "layers", next_status="Preparing Speech") as progress, \
                    tqdm(total=layers, desc=title, unit="layer", mininterval=1 / 3, leave=False) as bar:
                def completed():
                    bar.update()
                    progress.advance()
                if count:
                    context, tail = lm.encode_audio(source, tail, audio_kv, pos[:count * 2], completed)
                    embeddings[:, offset:offset + count] = context
                hidden, stop = lm(embeddings, lm_kv, pos[:length], freqs[None, :length], completed)
            runtime.ensure_loaded(flow)
            columns = torch.arange(5 * (history + limit), device=device)
            table = rope_table(len(columns), 64, 1e4, device)
            schedule = flow.prepare(steps, guidance, speaker, history + limit, device)
            old = (source - mean) / std if history else None
            context = flow.context(hidden[:, -history - 1:], old, bool(guidance))
            del embeddings, hidden, old, source
            self.check()
            if history:
                flow.solve(context[:, :-1], None, columns[:5 * history], table, columns, schedule, guidance, True)
            context = context[:, -1:]
        total = limit - skip
        action = "Editing Speech" if edit else "Generating Speech"
        parts = []
        self.check()
        if callback is not None:
            callback(step_idx=-1, override_num_inference_steps=total, denoising_extra=action, progress_unit="patches")
        updated = monotonic()
        with cuda_graphs.scope(), tqdm(total=total, desc=action, unit="patch", mininterval=1 / 3) as bar:
            for i in range(limit):
                self.check()
                if self._early_stop:
                    break
                noise = torch.randn((1, 4, 128), generator=generator, device=device, dtype=DTYPE)
                end = 5 * (history + i + 1)
                positions = columns[end - context.shape[1] - 4:end]
                patch = flow.solve(context, noise, positions, table, columns, schedule, guidance)
                self.check()
                physical = patch.float() * std + mean
                if i >= skip:
                    parts.append(physical)
                    bar.update()
                    now = monotonic()
                    if callback is not None and now - updated >= 1 / 3:
                        callback(step_idx=len(parts) - 1, override_num_inference_steps=total, progress_unit="patches",
                                 denoising_extra=f"{action} - {len(parts) * PATCH / RATE:.1f}s")
                        updated = now
                    if bool(stop):
                        break
                self.check()
                if i + 1 >= limit:
                    tqdm.write(f"{action} reached the duration limit. Increase Maximum Speech Duration if the ending is missing.")
                    break
                # Re-evaluate the previous unit causally as history before denoising its successor.
                prev = context[:, -1:]
                index = 2 * (count + i)
                feedback, tail = lm.encode_audio(physical, tail, audio_kv, pos[index:index + 2])
                row = length + i
                hidden, stop = lm(feedback, lm_kv, pos[row:row + 1], freqs[None, row:row + 1])
                next_hidden = flow.context(hidden, None, bool(guidance))
                context = torch.cat((prev, flow.latent_proj(patch).expand(prev.shape[0], -1, -1), next_hidden), 1)
        if callback is not None and parts:
            self.check()
            callback(step_idx=len(parts) - 1, override_num_inference_steps=len(parts), progress_unit="patches",
                     denoising_extra=f"{action} - {min(duration_seconds, len(parts) * PATCH / RATE):.1f}s")
        return parts
