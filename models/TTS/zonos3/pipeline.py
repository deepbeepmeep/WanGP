# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import json
import math
import os
import re
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file
from tqdm import tqdm

from mmgp import cuda_graphs, runtime
from shared.utils.cancellation import weak_callback
from shared.utils.phase_progress import generation_progress, PhaseProgress, set_phase_status
from shared.utils.text_encoder_cache import TextEncoderCache
from shared.utils.speech_dialogue import SPEAKER_LINE_PATTERN, parse_dialogue
from .codec import DecoderStream
from .loading import CONFIG, load_decoder, load_lm, load_speaker_encoder
from .lm import GenerationCancelled, PREFILL_ROWS
from .prompt import CUE_MARKER, PAUSE_MARKER_RE, TextEncoder, condition_bucket, prompt_rows, speech_parts, split_cues, undelay
from .sampler import FrameSampler, Sampling, TextCompletion
from .steering import Steering, cue_values, doses, is_raw, parse_controls
from .voices import DEFAULT_VOICE, VOICES

_FILTER_STREAM_ROWS = "sampler" not in os.getenv("WGP_ZONOS_DISABLE", "").split(",")
_OVERLAP_CODEC = "overlap" not in os.getenv("WGP_ZONOS_DISABLE", "").split(",")
RAMP_FRAMES = 3  # an inline cue fades in over 0.2 s, as released
READ_LEAD, READ_SMOOTH = 1, 3  # a cue starts one token before its words; the reading is the median of the last 3 readouts (released)
# The alignment heads of each language: [layer, head] pairs whose attention follows the text being read (released with the code).
READING_HEADS = json.loads(Path(__file__).with_name("reading_heads.json").read_text(encoding="utf-8"))
SPEAKING_RATES = {"very_slow": 9.0, "slow": 12.0, "normal": 15.0, "fast": 18.0, "very_fast": 22.0}  # UTF-8 bytes per second of speech
DECODE_CONTEXT_FRAMES = 450  # left context of a decoding tile (30 s, about the decoder's attention reach)


class Zonos3Pipeline:
    def __init__(self, lm_path, decoder_path, speaker_path, voices_path, tokenizer_path, steering_path, features):
        self.features = features
        lm, codec = CONFIG["lm"], CONFIG["codec"]
        self.n_codebooks, self.codebook_size, self.pad, self.eoa, self.text_vocab = lm["n_codebooks"], lm["codebook_size"], lm["audio_pad_id"], lm["eoa_id"], lm["text_vocab"]
        self.sample_rate, self.hop = codec["sample_rate"], codec["hop"]
        self.gain = 10.0 ** (-codec["headroom_db"] / 20.0)
        self.limit = 10.0 ** (codec["output_limit_dbfs"] / 20.0)
        self.transformer = load_lm(lm_path, features)
        self.vae = load_decoder(decoder_path)
        self.speaker_encoder = load_speaker_encoder(speaker_path)
        self.voices = load_file(str(voices_path))
        self.text = TextEncoder(tokenizer_path, CONFIG["text"], CONFIG["languages"])
        self.steering = Steering(steering_path)
        self.transformer.steered_sources = tuple(self.steering.sources)
        self.transformer.abort_requested = weak_callback(self._abort_requested)
        self.vae.get_VAE_tile_size = self.get_vae_tile_size
        self.reference_cache = TextEncoderCache()  # speaker embeddings of voice references, by file
        self._interrupt = self._early_stop = False
        self.stream_graphs = False  # opted into by the suspendable Avatar voice

    @staticmethod
    def get_vae_tile_size(vae_config, device_mem_capacity, mixed_precision, output_height=None, output_width=None):
        """Codec frames per decoding tile (15 per second of speech), 0 for one pass; preset mapping, not yet calibrated."""
        return {0: 0 if device_mem_capacity >= 12000 else 2400, 1: 0, 2: 2400, 3: 1200}[vae_config]

    def _abort_requested(self):
        return self._interrupt

    def _check_abort(self, *args):
        if self._interrupt:
            raise GenerationCancelled()

    def request_early_stop(self):
        self._early_stop = True

    def release_caches(self):
        if self.transformer.kv is None:
            return
        if torch.cuda.is_initialized():
            torch.cuda.current_stream().synchronize()
        self.transformer.release_cache()

    def close_stream(self):
        """Permanent unload, including the address reservations retained through voice suspension."""
        self.release_caches()
        cuda_graphs.forget_state(self.transformer, "zonos3_caches")
        cuda_graphs.forget_state(self.vae, "zonos3_decoder")

    # -- voices -------------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _file_key(path):
        stat = os.stat(path)
        return os.path.abspath(path), stat.st_size, stat.st_mtime_ns

    def _reference_embedding(self, path, label):
        def encode(paths):
            set_phase_status(f"Encoding Voice Reference{label}")
            audio, sample_rate = sf.read(paths[0], dtype="float32", always_2d=True)
            return [self.speaker_encoder.embed(torch.from_numpy(audio.mean(axis=1).copy()), sample_rate)]
        return self.reference_cache.encode(encode, [path], cache_keys=[("embedding", *self._file_key(path))])[0]

    def _voice(self, name, conditioning):
        """A built-in voice: its reference codes (cut to the model's 60 s) or its speaker embedding."""
        if conditioning == "prefix":
            return {"codes": self.voices[name + ".codes"][:CONFIG["generation"]["reference_max_frames"]]}
        return {"embedding": self.voices[name + ".embedding"]}

    # -- generation ---------------------------------------------------------------------------------------------------------------------

    def _prompt(self, spoken, voice, rate, immediate=False, repeat_speaker=False):
        # ZONOS3's start-immediately token goes after BOS and replaces the silence prefill.
        silence = 0 if immediate else CONFIG["generation"]["silence_prefill_frames"]
        ids = self.text.spoken_ids(spoken, start=immediate)
        rows, speaker_row, condition_start = prompt_rows(ids, n_codebooks=self.n_codebooks, audio_pad_id=self.pad, text_vocab=self.text_vocab,
            condition_count=len(CONFIG["lm"]["condition_names"]), speaker_row="embedding" in voice, reference_codes=voice.get("codes"),
            silence_frame=CONFIG["codec"]["silence_frame"], silence_frames=silence, repeat_speaker=repeat_speaker)
        names, counts = CONFIG["lm"]["condition_names"], CONFIG["lm"]["condition_bucket_counts"]
        buckets = [count for count in counts]  # unknown loudness and bandwidth
        if rate is not None:
            buckets[names.index("speaking_rate")] = condition_bucket(rate, CONFIG["lm"]["condition_edges"]["speaking_rate"])
        conditions = [(condition_start + table, table, bucket) for table, bucket in enumerate(buckets)]
        return rows, voice.get("embedding"), speaker_row, conditions, silence

    def _stretches(self, spoken, cues, values, leads=()):
        """The steered stretches of a take: [(its first text token, (constant, released) deltas kept from the Voice Controls, those of
        its cue)]: the Voice Controls from the start, then each inline cue from its first token minus its optional lead (0 is BOS).
        None when nothing steers the hidden states."""
        parts = spoken.split(CUE_MARKER)
        stretches = [(0, self.steering.hidden(doses(values)), (None, None))]
        for index, cue in enumerate(cues):
            anchor = len(self.text.spoken_ids(CUE_MARKER.join(parts[:index + 1]))) - 1
            # A style immediately followed by a combined cue has no words of its own. Otherwise preserve
            # at least one token of the preceding stretch, even for an emphasized word at the start.
            if leads and leads[index]:
                if index and not parts[index].strip():
                    stretches.pop()
                anchor = min(anchor, max(stretches[-1][0] + 1, anchor - leads[index]))
            stretches.append((anchor, *(self.steering.hidden(doses(controls)) for controls in cue_values(values, cue))))
        if all(delta is None for _, kept, cue in stretches for delta in (*kept, *cue)):
            return None
        return stretches

    def _generate_codes(self, rows, speaker, speaker_row, conditions, max_frames, sampling, seed, callback, offset, total, part, stretches=None, text=None, stream=None, alignment=None, immediate=False, repeat_speaker=False):
        """Generated delayed rows [n, n_codebooks] (CPU) and the end-of-speech frame among them (None: the budget ran out). stretches:
        the steering of the take (see _stretches), added on the generated frames (the prompt is not steered). text =
        (first text row, text rows, language) for stopping and inline cues. stream: a _TakeStream given each row."""
        lm, n_codebooks = self.transformer, self.n_codebooks
        prompt_length = len(rows)
        budget = max_frames + n_codebooks  # the last frames complete n_codebooks - 1 rows later
        lm.setup_caches(prompt_length + budget + 1, reuse=stream is not None and self.stream_graphs)
        device = runtime.execution_device(lm)
        positions = torch.arange(prompt_length + budget + 1, device=device)
        chunks = math.ceil(prompt_length / PREFILL_ROWS)
        encoding = "Encoding Text Prompt" + part.replace(" - Turn", "")
        set_phase_status(encoding)
        with cuda_graphs.scope(enabled=False), ExitStack() as stack:
            if stream is not None and stream.overlap:
                runtime.ensure_loaded(lm)
                stream.restore.enter_context(runtime.load_alongside(self.vae, lm))
            progress = stack.enter_context(PhaseProgress(chunks * len(lm.layers), encoding, "layers", next_status="Generating Speech" + part))
            bar = stack.enter_context(tqdm(total=chunks * len(lm.layers), desc=encoding, unit="layer", mininterval=1 / 3, leave=False))

            def completed():
                self._check_abort()
                bar.update()
                progress.advance()
            for start in range(0, prompt_length, PREFILL_ROWS):
                end = min(start + PREFILL_ROWS, prompt_length)
                prediction = lm.prefill(rows[start:end], positions[start:end], start, speaker, speaker_row, conditions, completed=completed, repeat_speaker=repeat_speaker)
        sampler = FrameSampler(sampling, n_codebooks=n_codebooks, codebook_size=self.codebook_size, audio_pad_id=self.pad, eoa_id=self.eoa, device=device, seed=seed)
        # The decoder can filter the next row in the same graph. Left padding keeps the history shape
        # fixed from the first row and never counts as a repetition. Draws stay outside the graph.
        filtered = _FILTER_STREAM_ROWS and stream is not None and self.stream_graphs
        window = min(budget, sampler.s.repetition_window) if filtered else 0
        history = torch.empty(window + budget, n_codebooks, dtype=torch.long, device=device)
        if window:
            history[:window].fill_(self.pad)
        generated = history[window:]
        text_column = torch.full((1, 1), self.text_vocab, dtype=torch.long, device=device)
        audio_prefix = bool((rows[-1, :n_codebooks] != self.pad).any())
        cued = stretches is not None and len(stretches) > 1
        completion = None
        if text is not None:
            start, length, language = text
            lm.set_probe(start, length, READING_HEADS[language])
            completion = TextCompletion(length)
        host = torch.empty(n_codebooks + int(completion is not None), dtype=torch.long, device="cpu", pin_memory=device.type == "cuda")
        done = torch.cuda.Event(blocking=True) if device.type == "cuda" else None
        eos, countdown, produced, updated = None, -1, 0, 0.0
        steer = [tuple(None if delta is None else delta.to(device) for delta in (*kept, *cue)) for _, kept, cue in stretches or ()]
        # Prefill sees the complete speaker embedding, but hidden-state steering starts at decode.
        # Only anchor the onset when that first distribution already includes the full voice.
        anchor_start = immediate and not steer
        frame_rate = CONFIG["codec"]["frame_rate"]
        if cued:
            # The alignment heads of the language give the text token read at each step (smoothed: median of the last readouts, never
            # back, at most one token further per step); a cue fades in over RAMP_FRAMES once the reading reaches its first token
            # minus READ_LEAD, from the next frame decided. A cue at the start of the text steers from the first frame.
            anchors = [anchor for anchor, *_ in stretches[1:]]
            onsets = [1 if anchor <= READ_LEAD else None for anchor in anchors]  # the first fully steered frame of each cue
            readings, reading = [], 0
            # zeros where nothing steers: one decoding graph, the same results as no delta
            zero = torch.zeros_like(next(delta for pair in steer for delta in pair if delta is not None))

        def stretch_delta(frame, onset, constant, released, cue_constant, cue_released):
            """The deltas of a stretch: its constant ones and its released ones at their weight, the cue's counted from its onset."""
            delta = None if released is None else released * self.steering.release_weight(frame, frame_rate)
            delta = constant if delta is None else delta if constant is None else constant + delta
            for extra in (None if cue_released is None else cue_released * self.steering.release_weight(frame - onset + 1, frame_rate), cue_constant):
                delta = extra if delta is None else delta if extra is None else delta + extra
            return delta

        def deltas(frame):
            """The steering deltas of generated frame `frame` (from 1): the Voice Controls, then each cue reached, faded in."""
            if not cued:
                return None if not steer else stretch_delta(frame, 1, *steer[0])
            reached = [1.0] + [0.0 if onset is None else min(max((frame - onset + RAMP_FRAMES) / RAMP_FRAMES, 0.0), 1.0) for onset in onsets] + [0.0]
            summed = None
            for index, pairs in enumerate(steer):
                weight = reached[index] - reached[index + 1]
                delta = stretch_delta(frame, ([1] + onsets)[index], *pairs) if weight > 0 else None
                if delta is not None:
                    delta = delta if weight == 1.0 else delta * weight
                    summed = delta if summed is None else summed + delta
            return zero if summed is None else summed
        if callback is not None:
            callback(step_idx=offset - 1, override_num_inference_steps=total, denoising_extra="Generating Speech" + part, progress_unit="frames")
        started = time.perf_counter()
        with tqdm(total=max_frames, desc="Generating Speech" + part, unit="frame", mininterval=1 / 3) as bar:
            for step in range(budget):
                self._check_abort()
                if self._early_stop:
                    break
                token = sampler.draw(prediction) if filtered and step else sampler(prediction, generated[:step], anchor_start=anchor_start)
                if not audio_prefix and step < n_codebooks - 1:
                    token[step + 1:] = self.pad  # codebooks whose delayed stream has not started yet
                generated[step] = token
                prediction = None  # release the previous graph output before queuing the next row
                host[:n_codebooks].copy_(token, non_blocking=True)
                if completion is not None:
                    host[n_codebooks:].copy_(lm.reading, non_blocking=True)  # the text token read by the step that gave these logits
                if done is not None:
                    done.record()
                if step + 1 < budget:
                    # queued before this frame is read: the GPU goes on with the next step meanwhile
                    position = prompt_length + step
                    # The graph filters the NEXT row here. Eager sampling reads the same bias on the next iteration.
                    if completion is not None and eos is None:
                        completion.prepare(step, token, sampler)
                    filters = sampler.filters(history[step + 1:step + 1 + window]) if filtered else None
                    # Do not keep a graph scope open across the codec's variable tail or a GPU handoff to Vidu.
                    with cuda_graphs.scope(enabled=self.features.graphs):
                        prediction = lm.decode(torch.cat((token[None], text_column), 1), positions[position:position + 1], position, deltas(step + 1), filters)
                if done is not None:
                    done.synchronize()
                codes = host.tolist()
                if completion is not None:
                    position_read = codes.pop()
                    completion.observe(step, position_read)
                if cued:
                    previous_reading = reading
                    # Cue anchors and character offsets refer to the spoken text without the start token.
                    readings.append(max(0, position_read - int(immediate)))
                    reading = max(reading, min(sorted(readings[-READ_SMOOTH:])[len(readings[-READ_SMOOTH:]) // 2], reading + 1))
                    if alignment is not None and reading > previous_reading:
                        alignment(step, reading)
                    onsets = [step + 1 + RAMP_FRAMES if onset is None and reading >= anchor - READ_LEAD else onset for onset, anchor in zip(onsets, anchors)]
                produced = step + 1
                if eos is None and self.eoa in codes:
                    # every codebook stops in turn: the frame ends where the stop entered its own (delayed) codebook
                    eos = max(0, step - max(index for index, code in enumerate(codes) if code == self.eoa))
                    countdown = n_codebooks + 1
                if stream is not None:  # the rows after the end of speech complete its last frames, decoded at the end
                    stream.row(codes, decode=eos is None)
                if countdown > 0:
                    countdown -= 1
                    if countdown == 0:
                        break
                if eos is None:
                    bar.update()
                    now = time.monotonic()
                    if callback is not None and now - updated >= 1 / 3:
                        frames = min(offset + step + 1, total)
                        callback(step_idx=frames - 1, override_num_inference_steps=total, progress_unit="frames",
                                 denoising_extra=f"Generating Speech{part} - {frames / CONFIG['codec']['frame_rate']:.1f}s")
                        updated = now
        elapsed = time.perf_counter() - started
        finish = "eos" if eos is not None else "early stop" if self._early_stop else "length"
        cue_frames = f"; cues fully in at frames {onsets}" if cued else ""
        print(f"[ZONOS3] {produced} rows in {elapsed:.2f}s ({produced / max(elapsed, 1e-6):.1f} rows/s); finish: {finish}{cue_frames}")
        return generated[:produced].cpu(), eos

    def _decode(self, prefill_rows, generated, eos, tile_frames):
        """The audio of the silence prefill and generated frames up to the end of speech: frame f takes codebook c from row f + c."""
        buffer = torch.cat((prefill_rows[:, :self.n_codebooks], generated))
        target = len(buffer) - (self.n_codebooks - 1)
        if eos is not None:
            target = min(target, len(prefill_rows) + eos)
        if target <= 0:
            return torch.zeros(0, device="cpu")
        frames = undelay(buffer[:target + self.n_codebooks - 1], self.pad).T.contiguous()  # [n_codebooks, frames]
        if bool((frames >= self.codebook_size).any()):
            raise RuntimeError("ZONOS3 produced special tokens inside the speech frames")
        device = runtime.execution_device(self.vae)
        tile = tile_frames or target
        parts = []
        total = math.ceil(target / tile)
        with PhaseProgress(total, "Decoding Speech", "tiles") as progress, tqdm(total=total, desc="Decoding Speech", unit="tile", mininterval=1 / 3) as bar:
            for start in range(0, target, tile):
                self._check_abort()
                end = min(start + tile, target)
                left = max(0, start - DECODE_CONTEXT_FRAMES)
                audio = self.vae(frames[None, :, left:end].to(device))
                parts.append(audio[0, (start - left) * self.hop:].float().cpu())
                del audio
                bar.update()
                progress.advance()
        return self._level(torch.cat(parts))

    def _level(self, audio):
        """The output gain, then a soft limiter above -1 dBFS: slope 1 at the knee, bounded by full scale (sample by sample). In NumPy, on this
        thread: PyTorch's masked indexing wakes its CPU threads (which then spin) at every streamed piece."""
        gain, limit, span = np.float32(self.gain), np.float32(self.limit), np.float32(1 - self.limit)
        audio = audio.numpy() * gain
        over = np.abs(audio) > limit
        audio[over] = np.sign(audio[over]) * (limit + span * np.tanh((np.abs(audio[over]) - limit) / span))
        return torch.from_numpy(audio)

    @torch.inference_mode()
    @generation_progress
    def generate(self, input_prompt, *, alt_prompt="", audio_guide=None, audio_guide2=None, audio_guide3=None, audio_prompt_type="",
                 duration_seconds=60, pause_seconds=0.3, temperature=0.75, top_k=80, top_p=0.69, seed=-1, VAE_tile_size=0, custom_settings=None,
                 callback=None, audio_stream=None, on_reading=None, on_audio_step=None, on_seed=None, single_voice=False, stream_release=False, **kwargs):
        """audio_stream: a callable given the audio as it is decoded (float32 CPU tensors at sample_rate, STREAM_FRAMES frames at a
        time, the pauses between turns included), whose concatenation is the returned audio. on_reading, for
        a cued take, receives (audio time in seconds, normalized text, character offset) as the existing cue
        probe advances. These are attention estimates, not forced alignment. on_audio_step is a cooperative
        scheduling point between streamed rows, including rows without a full decoder batch.
        on_seed receives the actual first take's seed, including when a random seed was requested.
        single_voice reinforces an embedding voice through an internal question in a solo line.
        stream_release lets the codec finish the final sound after a natural stop, within the remaining frame budget."""
        self._interrupt = self._early_stop = False
        settings = custom_settings or {}
        language = settings.get("language", "en_us")
        rate = SPEAKING_RATES.get(settings.get("speaking_rate", "auto"))
        values, conditioning, normalize = voice_controls(alt_prompt)
        dose_map = doses(values)
        sampling = Sampling(temperature=temperature, top_k=top_k, top_p=top_p)
        seed = int(seed) if seed is not None and seed >= 0 else int(torch.randint(0, 2**31 - 1, (1,), device="cpu"))
        if on_seed is not None:
            on_seed(seed)
        try:
            with ExitStack() as stack:
                stack.enter_context(runtime.execution_scope(self._check_abort))
                text = input_prompt.strip()
                speakers = len({int(match.group(2)) for match in SPEAKER_LINE_PATTERN.finditer(text)})
                turns = parse_dialogue(text, speakers, line_labels=True, canonical_ids=True) if speakers else [(0, text)]
                guides = [guide for letter, guide in zip("ABD", (audio_guide, audio_guide2, audio_guide3)) if letter in audio_prompt_type]
                if guides:
                    voices = [{"embedding": self._reference_embedding(guide, f" {index}/{len(guides)}" if len(guides) > 1 else "")} for index, guide in enumerate(guides, 1)]
                else:
                    names = speaker_voices(settings.get("voice", DEFAULT_VOICE), settings.get("dialogue_voices", ""), speakers)
                    if speakers > 1:
                        tqdm.write(f"[ZONOS3] Speaker voices: {', '.join(VOICES[name][0] for name in names)}")
                    voices = [self._voice(name, conditioning) for name in names]
                voices = [{"embedding": self.steering.move_embedding(voice["embedding"], dose_map)} if "embedding" in voice else voice for voice in voices]
                max_frames = max(1, math.floor(duration_seconds * CONFIG["codec"]["frame_rate"]))
                tile = VAE_tile_size if isinstance(VAE_tile_size, int) else 0
                audio, produced, previous_text = [], 0, ""
                parts = ((index, speaker, gap, segment) for index, (speaker, words) in enumerate(turns, 1)
                         for gap, segment in (speech_parts(words) if "embedding" in voices[speaker] else [(0, words)]))
                for take, (index, speaker, gap, words) in enumerate(parts):
                    part = f" - Turn {index}/{len(turns)}" if len(turns) > 1 else ""
                    if not gap:
                        previous_text = ""
                    if audio:
                        seconds = min(gap, (max_frames - produced) * self.hop / self.sample_rate) if gap else pause_seconds
                        pause = torch.zeros(round(seconds * self.sample_rate), device="cpu")
                        audio.append(pause)
                        if audio_stream is not None:
                            audio_stream(pause)
                        if gap:
                            produced += round(len(pause) / self.hop)
                            if self._early_stop or produced >= max_frames:
                                break
                            self._check_abort()
                    spoken, cues = self.text.spoken(words, language, normalize)
                    immediate = start_immediately(spoken, voices[speaker])
                    # A question followed by more speech can make the model invent a second
                    # speaker. Reinforce the same identity in the prefix, keeping one take,
                    # the original text, cue timing, and all condition rows.
                    repeat_speaker = single_voice and speakers <= 1 and "embedding" in voices[speaker] and _internal_question(spoken)
                    rows, embedding, speaker_row, conditions, silence = self._prompt(spoken, voices[speaker], rate, immediate, repeat_speaker)
                    parsed = [parse_controls(cue, cue=True) for cue in cues]
                    stretches = self._stretches(spoken, [controls for controls, _ in parsed], values, [options.get("lead", 0) for _, options in parsed])
                    length = len(self.text.spoken_ids(spoken))
                    stream = None if audio_stream is None else _TakeStream(
                        self, rows[len(rows) - silence:], audio_stream, on_audio_step,
                        release_limit=max_frames - produced if stream_release else 0)
                    alignment = None
                    if on_reading is not None and stretches and len(stretches) > 1:
                        # Reuse the cue probe. No extra GPU operations, synchronization or graph variants.
                        plain = spoken.replace(CUE_MARKER, "")
                        starts, pos = [0], 0  # BOS, BPE tokens with one token for each pause, EOS
                        for pause_marker in PAUSE_MARKER_RE.finditer(plain):
                            starts.extend(pos + a for a, _ in self.text.tokenizer.encode(plain[pos:pause_marker.start()], add_special_tokens=False).offsets)
                            starts.append(pause_marker.start())
                            pos = pause_marker.end()
                        starts.extend(pos + a for a, _ in self.text.tokenizer.encode(plain[pos:], add_special_tokens=False).offsets)
                        starts.append(len(plain))
                        plain = PAUSE_MARKER_RE.sub(" ", plain)
                        if len(starts) == length:
                            base = sum(len(chunk) for chunk in audio) / self.sample_rate
                            def alignment(step, token):
                                on_reading(base + (silence + step) * self.hop / self.sample_rate, previous_text + plain, len(previous_text) + starts[token])

                    span = length + int(immediate)
                    with stream.restore if stream is not None else ExitStack():
                        generated, eos = self._generate_codes(rows, embedding, speaker_row, conditions, max_frames - produced, sampling, seed + take,
                                                              callback, produced, max_frames, part, stretches, (len(rows) - silence - span, span, language),
                                                              stream, alignment, immediate=immediate, repeat_speaker=repeat_speaker)
                    self.release_caches()
                    if on_reading is not None:
                        previous_text += PAUSE_MARKER_RE.sub(" ", spoken.replace(CUE_MARKER, "")) + " "
                    audio.append(self._decode(rows[len(rows) - silence:], generated, eos, tile) if stream is None else stream.finish(eos))
                    produced += len(audio[-1]) // self.hop
                    if self._early_stop or produced >= max_frames:
                        break
                audio = torch.from_numpy(np.concatenate([part.numpy() for part in audio]))  # (NumPy, one thread: PyTorch's CPU threads spin after a large CPU operation)
                if audio.numel() == 0:
                    return None
                if not np.isfinite(audio.numpy()).all():
                    raise FloatingPointError("ZONOS3 decoded non-finite audio")
                return {"x": audio[None], "audio_sampling_rate": self.sample_rate}
        except GenerationCancelled:
            return None
        finally:
            self.release_caches()
            if self.stream_graphs:
                cuda_graphs.park_state(self.vae, "zonos3_decoder")


STREAM_FRAMES = 8  # frames decoded at a time by generate(audio_stream=...): about 0.53 s of speech


class _TakeStream:
    """A take decoded while it is generated: frame f takes codebook c from row f + c, so it is decoded once row f + codebooks - 1 is,
    STREAM_FRAMES frames at a time; finish() decodes the rest up to the end of speech. The silence prefill comes first, as in _decode."""

    def __init__(self, pipeline, prefill_rows, sink, on_step=None, *, release_limit=0):
        self.pipeline, self.sink = pipeline, sink
        self.on_step = on_step
        self.codebooks = pipeline.n_codebooks
        self.rows = [row[:self.codebooks] for row in prefill_rows.tolist()]
        self.prefill = len(self.rows)
        self.release_limit = release_limit
        self.restore = ExitStack()
        self.overlap = _OVERLAP_CODEC and pipeline.stream_graphs
        if not self.overlap:
            runtime.ensure_loaded(pipeline.vae)  # its layers are called below its root, whose hook would load it
        self.device = runtime.execution_device(pipeline.vae)
        self.decoder = DecoderStream(pipeline.vae, STREAM_FRAMES if pipeline.stream_graphs else None)
        self.pushed, self.parts = 0, []

    def row(self, codes, decode=True):
        self.rows.append(codes[:self.codebooks])
        ready = len(self.rows) - (self.codebooks - 1)
        if decode and ready - self.pushed >= STREAM_FRAMES:
            self._push(ready)
        elif self.on_step is not None:
            self.on_step()

    def _push(self, upto, release=False):
        # A restore can outlast prefill. The first waveform is the first consumer of the decoder.
        self.restore.close()
        frames = undelay(torch.tensor(self.rows[self.pushed:upto + self.codebooks - 1], dtype=torch.long, device="cpu"), self.pipeline.pad).T.contiguous()
        if bool((frames >= self.pipeline.codebook_size).any()):
            raise RuntimeError("ZONOS3 produced special tokens inside the speech frames")
        if release:
            # ZAC1 is causal. An EOA immediately after a voiced frame can leave a
            # vowel at full amplitude. Let the decoder ring out into its native
            # silence code, without sampling more words or feeding EOA to ZAC1.
            silence = frames.new_tensor(CONFIG["codec"]["silence_frame"])[:, None]
            frames = torch.cat((frames, silence), dim=1)
        self._emit(self.decoder.push(frames.to(self.device, non_blocking=True)))
        self.pushed = upto

    def _emit(self, audio):
        audio = self.pipeline._level(audio.float().cpu())
        self.parts.append(audio)
        if audio.numel():
            self.sink(audio)

    def finish(self, eos):
        target = len(self.rows) - (self.codebooks - 1)
        if eos is not None:
            target = min(target, self.prefill + eos)
        release = bool(eos and target == self.prefill + eos and self.pushed <= target < self.release_limit)
        if target > self.pushed or release:
            self._push(target, release=release)
        self._emit(self.decoder.finish())
        return torch.from_numpy(np.concatenate([part.numpy() for part in self.parts]))


DEFAULT_CONDITIONING = "prefix"


def _internal_question(spoken):
    # A one-word opening such as "Tonight? ..." is a short pickup. Keep its
    # usual delivery. Ignore non-spoken markers when checking the continuation.
    plain = PAUSE_MARKER_RE.sub(" ", spoken.replace(CUE_MARKER, ""))
    for match in re.finditer(r"[?？؟]", plain):
        if match[0] == "?" and not re.search(r"\w\W+\w", plain[:match.start()]):
            continue
        if re.search(r"\w", plain[match.end():]):
            return True
    return False


def start_immediately(spoken, voice):
    """Embedding voices can improvise before the first word. Preserve explicit leading pauses
    and the normal continuation of a built-in voice's audio prefix.
    """
    return "embedding" in voice and not PAUSE_MARKER_RE.match(spoken.replace(CUE_MARKER, "").lstrip())


def voice_controls(text):
    """Voice Controls -> (control values, conditioning of built-in voices, text normalization). Voice-design controls move the speaker
    embedding: built-in voices then use speaker-embedding conditioning."""
    values, options = parse_controls(text)
    raw = sorted(name for name, value in values.items() if any(is_raw(direction) for direction in doses({name: value})))
    conditioning = options.get("conditioning") or ("embedding" if raw else DEFAULT_CONDITIONING)
    if raw and conditioning == "prefix":
        raise ValueError(f"Voice Controls that change the voice itself ({', '.join(raw)}) need conditioning=embedding")
    return values, conditioning, options.get("normalize", "on") == "on"


def speaker_voices(voice, others, speakers):
    """Built-in voice ids of Speakers 1..speakers: the selected voice, the voices named in Other Speakers' Voices (comma-separated),
    then for the speakers left the voices of the Voice list not used yet, in its order, those of Speaker 1's language first."""
    chosen = [voice_id(name) for name in [voice, *(name.strip() for name in others.split(",") if name.strip())]]
    language = VOICES[chosen[0]][1]
    spare = [key for key in VOICES if VOICES[key][1] == language and key not in chosen] + [key for key in VOICES if VOICES[key][1] != language and key not in chosen]
    return (chosen + spare)[:max(speakers, len(chosen))]


def check_cues(text):
    """Raises ValueError for an unmatched bracket or a cue that is not a style or a control that can change within a take."""
    for cue in split_cues(text)[1]:
        parse_controls(cue, cue=True)


def voice_id(name):
    """A voice id from its id or its name (case-insensitive), e.g. "Imogen"."""
    if name in VOICES:
        return name
    for key, (label, _, _) in VOICES.items():
        if label.lower() == name.lower():
            return key
    raise ValueError(f"Unknown ZONOS3 voice '{name}': use one of {', '.join(label for label, _, _ in VOICES.values())}")
