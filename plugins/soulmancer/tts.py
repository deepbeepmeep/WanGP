# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The avatar's voice: ZONOS3 Mini loaded beside the avatar model as an extension (its own MMGP offload object, registered for WanGP's unload
tool), speaking in chunks of about half a second (generate(audio_stream=...)) resampled to the avatar's 48 kHz; and the transcriber."""
import math
import re
import secrets
import threading
import time
from collections import deque

import numpy as np
import torch
from tqdm import tqdm

MODEL_TYPE = "zonos3_mini"
REGISTRY_NAME = "soulmancer_voice"
AVATAR_RATE = 48000
AHEAD_SECONDS = 1.5  # after the first handoff, only if Vidu can use joint reads
# The characters' voices at one level. ZONOS3 makes each voice at the level of its reference (its loudness condition moves it by 1 to 5 dB
# only, measured from its quietest to its loudest bucket), 13 dB apart between the built-in voices and 3 dB from line to line with their
# emotions; a voice cloned from a sample varies far more (one 18 dB apart from line to line). Each voice gets a gain bringing its usual level
# (the median of its last lines) to REFERENCE_DB, the active level of shared.utils.audio_video's Normalize Audio Volumes: the emotions of its
# lines keep their differences within LINE_SPREAD_DB of it; a line further away (a sample's line made 20 dB quieter than its others) is
# brought to that limit, raised by at most MAX_BOOST_DB; a line's level counts once its speech starts (SILENT_DB: its first second can be
# silence, which a full boost would carry to its first word). Measure a line's first LEVEL_HOLD seconds before sending speech. Hold at least one full read
# of the avatar (CHUNK_SECONDS) because its first read takes what was pushed, and a first push
# shorter than a read (ZONOS3's first 0.46 s) left 39 ms of silence in the first word of 3 lines in 10.
# Two decoder pushes deliver 994 ms after the resampler margin. Waiting for exactly 1 s costs a third 533 ms push.
REFERENCE_DB, LINE_SPREAD_DB, MAX_BOOST_DB, SILENT_DB, LEVEL_HOLD = -22.0, 3.0, 24.0, -50.0, .95
MINIMUM_DB = REFERENCE_DB - 10  # (below it, a line made almost silent: not a voice's usual level)
VOICE_LEVELS = {"warm": -23.9, "bright": -30.6, "easy": -21.1, "robot": -17.8, "alien": -23.0, "mellow": -26.0}  # their lines' active levels (ZONOS3, 12 lines each)
LEVEL_HISTORY = 8
LEAD_SECONDS = .16  # breathing room for soft initial consonants and the transition from listening



def active_db(audio):
    """The active level (dB) of audio, as Normalize Audio Volumes measures it; None for silence."""
    from shared.utils.audio_video import _compute_active_abs_amplitude
    level = _compute_active_abs_amplitude(audio)[1]
    return 20 * math.log10(level) if level > 1e-6 else None


class _Leveler:
    """One line's gain: its voice's (REFERENCE_DB less the voice's usual level; for a voice not heard yet, the line's own level), kept within
    LINE_SPREAD_DB of REFERENCE_DB by the level of the line so far. Its first LEVEL_HOLD seconds are held back until measured (last: the
    line's end gives what is held); later changes ramp over a chunk; a soft limit keeps the peaks under full scale."""

    def __init__(self, usual, keep_lead=False):
        self.usual, self.parts, self.size, self.gain, self.onset = usual, [], 0, None, None
        self.keep_lead = keep_lead
        self.trimmed = None  # seconds, decided once before the first samples reach either Vidu or playback

    def __call__(self, part, last=False):
        self.parts.append(part)
        self.size += len(part)
        if self.trimmed is None:
            if self.size < LEVEL_HOLD * AVATAR_RATE and not last:
                return part[:0]
            audio = np.concatenate(self.parts)
            cut = 0
            if not self.keep_lead:
                # The codec can emit over a second of low background noise before the first word.
                # Detect sound over 20 ms, ignoring individual clicks. Leave intentional pauses alone.
                window = AVATAR_RATE // 50
                blocks = audio[:len(audio) // window * window].reshape(-1, window)
                active = np.flatnonzero(np.mean(blocks * blocks, axis=1) > 10 ** (SILENT_DB / 10))
                if active.size:
                    cut = max(0, int(active[0]) * window - round(LEAD_SECONDS * AVATAR_RATE))
                elif not last and self.size < 4 * AVATAR_RATE:
                    return part[:0]
                # Always give the first video read a full half second unless the line itself is shorter.
                if not last and len(audio) - cut < AVATAR_RATE // 2:
                    return part[:0]
            self.trimmed = cut / AVATAR_RATE
            part = audio = audio[cut:]
            self.parts = [part]
        else:
            audio = np.concatenate(self.parts)
        if self.onset is None:  # (its level from its first sound: the silence before it lowered it)
            loud = np.flatnonzero(np.abs(audio) > 10 ** (SILENT_DB / 20))
            self.onset = int(loud[0]) if loud.size else None
        level = None if self.onset is None else active_db(audio[self.onset:])
        usual = level if self.usual is None else self.usual
        target = 0.0 if usual is None else REFERENCE_DB - usual
        if level is not None:
            target = min(MAX_BOOST_DB, min(max(level + target, REFERENCE_DB - LINE_SPREAD_DB), REFERENCE_DB + LINE_SPREAD_DB) - level)
        gains = 10 ** (np.linspace(target if self.gain is None else self.gain, target, len(part), dtype=np.float32) / 20)
        self.gain = None if level is None else target  # (the first chunk of speech takes its gain at once: no fade in of its first word)
        out = part * gains
        loud = np.abs(out) > 0.8  # (a soft knee from 0.8 to full scale)
        if loud.any():
            out[loud] = np.sign(out[loud]) * (0.8 + 0.2 * np.tanh((np.abs(out[loud]) - 0.8) / 0.2))
        return out

    def level(self):
        return active_db(np.concatenate(self.parts)) if self.parts else None


class _Resampler:
    """Chunks of a stream at rate_in -> rate_out, the samples of torchaudio's resample() of the whole stream (windowed sinc, Hann window, 6
    zero crossings, rolloff 0.99), in NumPy on the calling thread: PyTorch CPU work wakes its CPU threads, which then keep spinning. Each
    call computes only the blocks of output it can give, from the input a filter width around them; MARGIN input samples are held back
    until the last call (the filter reads `width` samples past each block)."""
    MARGIN = 256

    def __init__(self, rate_in, rate_out):
        gcd = math.gcd(rate_in, rate_out)
        self.rate_in, self.rate_out, self.step, self.phases = rate_in, rate_out, rate_in // gcd, rate_out // gcd  # each block: step samples in, phases out
        base = min(self.step, self.phases) * 0.99
        self.width = math.ceil(6 * self.step / base)
        t = np.clip((np.arange(0, -self.phases, -1)[:, None] / self.phases + np.arange(-self.width, self.width + self.step)[None] / self.step) * base, -6, 6)
        window, t = np.cos(t * np.pi / 12) ** 2, t * np.pi
        self.kernels = np.where(t == 0, 1.0, np.sin(t) / np.where(t == 0, 1.0, t)) * window * (base / self.step)  # (phases, 2 * width + step)
        self.audio, self.start, self.total, self.emitted = np.zeros(0, np.float32), 0, 0, 0  # self.audio: the input from sample self.start on

    def __call__(self, audio, last=False):
        if self.step == self.phases:  # the same rate: the audio as it is, as torchaudio
            return np.asarray(audio, np.float32)
        self.audio, self.total = np.concatenate([self.audio, audio]), self.total + len(audio)
        ready = -(-self.total * self.phases // self.step) if last else int(max(0, self.total - self.MARGIN) * self.rate_out / self.rate_in)
        if ready <= self.emitted:
            return np.zeros(0, np.float32)
        first, blocks = self.emitted // self.phases, -(-ready // self.phases) - self.emitted // self.phases
        low = first * self.step - self.width  # the input the blocks read, zeros outside the stream (torchaudio's padding)
        segment = np.zeros(blocks * self.step + 2 * self.width, np.float32)
        begin, end = max(low, self.start), min(low + len(segment), self.total)
        segment[begin - low:end - low] = self.audio[begin - self.start:end - self.start]
        windows = np.lib.stride_tricks.sliding_window_view(segment, self.kernels.shape[1])[::self.step]
        out = np.einsum("bk,pk->bp", windows, self.kernels).reshape(-1)[self.emitted - first * self.phases:ready - first * self.phases]
        keep = max(0, ready // self.phases * self.step - self.width)  # the input of the next block onwards
        self.audio, self.start, self.emitted = self.audio[keep - self.start:], keep, ready
        return out.astype(np.float32)


# Words Deepy may put in brackets that are not ZONOS3 cues -> the nearest cue (as ZONOS3's own enhancer maps them); others are dropped
CUE_WORDS = {"laughs": "happy", "laughing": "happy", "giggles": "happy", "chuckles": "happy", "cheerful": "happy", "amused": "happy",
             "surprised": "excited", "amazed": "excited", "enthusiastic": "excited", "eager": "excited, fast", "impatient": "excited, fast",
             "curious": "excited 0.5", "nervous": "scared, hesitant", "worried": "scared 0.5", "afraid": "scared", "shy": "hesitant",
             "unsure": "hesitant", "annoyed": "angry 0.5", "irritated": "angry", "defensive": "angry", "gentle": "calm", "tender": "calm, whisper",
             "bored": "flat", "sarcastic": "flat", "tired": "gloomy, slow", "sighs": "gloomy", "sigh": "gloomy", "mysterious": "whisper",
             "whispers": "whisper", "proud": "loud", "shouts": "loud", "dramatic": "loud, slow", "thoughtful": "reading, slow",
             "quiet": "whisper 0.5", "softly": "whisper 0.5", "hushed": "whisper", "reluctant": "hesitant", "mocking": "flat",
             "embarrassed": "hesitant", "furious": "angry", "heartbroken": "sad", "relieved": "calm"}


def _spoken_signs(text):
    """The voice reads ~ and * as "tilde" and "asterisk": they say what they mean beside a number and go elsewhere (cute~, *really*)."""
    text = re.sub(r"(?<=\d)\s*~\s*(?=\d)", " to ", re.sub(r"(?<=\d)\s*\*+\s*(?=\d)", " times ", text))
    return " ".join(re.sub(r"[~*]", "", re.sub(r"~\s*(?=[$€£]?\d)", "about ", text)).split())


# Match whole words or phrases, leaving 2*3*4 and 2 * 3 * 4 to _spoken_signs. Keep punctuation before the next cue.
_STARRED_WORDS = re.compile(r"(?<![\w*])(\*{1,3})(\w[^*]*?)(?<!\s)\1(?:\s*([.,!?;:…]+))?(?=\s|$)")
_SHORT_WORD = re.compile(r"[^\W\d_]{1,4}[.,!?;:…]*")


def voice_cues(text, *, emphasize=False):
    """Deepy's speech with ZONOS3 emotion cues -> (what the voice reads, what the transcript shows). Each part of a bracket that is a cue
    the voice takes stays (it refuses any other: the whole line would fail), a common emotion word becomes its nearest cue, anything else
    goes; [pause] tags stay. For generated dialogue, emphasize turns starred words into voice cues. The transcript omits cues and
    keeps other signs as written. It is empty with nothing to say."""
    from models.TTS.zonos3.prompt import BRACKET_RE, PAUSE_TAG_RE
    from models.TTS.zonos3.steering import parse_controls

    def valid(cue):
        try:
            parse_controls(cue, cue=True)
            return True
        except ValueError:
            return False

    def cue(match):
        if PAUSE_TAG_RE.fullmatch(match.group().strip()):
            return match.group()
        parts = [part.strip() for part in match.group(1).split(",") if part.strip()]
        kept = [part if valid(part) else CUE_WORDS.get(part.lower()) for part in parts]
        kept = ", ".join(part for part in kept if part)
        return f"[{kept}] " if kept and valid(kept) else " "

    def emphasize_words(match):
        words = match[2] + (match[3] or "")
        if "emphasis" in style.lower():
            return words
        # Move both boundaries one token earlier so the ramp reaches a short word without stressing the next one.
        lead = ", lead=1" if _SHORT_WORD.fullmatch(words) else ""
        strong = "emphasis=2" if style == "neutral" else f"{style}, emphasis=2"
        return f"[{strong}{lead}] {words} [{style}{lead}]"

    if r"\*" in text:
        text = re.sub(r"\\+\*", "*", text)  # Deepy may escape either or both stars in **word**.
    pieces = re.split(r"(\[[^\[\]]*\])", BRACKET_RE.sub(cue, text))
    style = "neutral"
    for i, piece in enumerate(pieces):
        if i % 2:  # Valid cues and pauses alternate with plain text.
            if not PAUSE_TAG_RE.fullmatch(piece):
                style = piece[1:-1]
            continue
        piece = piece.replace("[", " ").replace("]", " ")  # ZONOS refuses unmatched brackets.
        if emphasize and "*" in piece:
            piece = _STARRED_WORDS.sub(emphasize_words, piece)
        pieces[i] = piece
    voiced = " ".join("".join(pieces).split())
    said, shown = _spoken_signs(voiced), " ".join(re.sub(r"\[[^\[\]]*\]", " ", voiced).split())
    return said, shown if re.sub(r"\[[^\[\]]*\]", "", said).strip() else ""


class SpeechDraft:
    """One private first line. Keep the same PCM chunks, reading offsets and gain as normal streaming."""

    def __init__(self, avatar, text, timing):
        self.key = self._key(avatar, text)
        self.timing = timing
        self.chunks, self.readings = [], []
        self.video = None
        self.seed = self.level = None

    @staticmethod
    def _key(avatar, text):
        voice = avatar.get("voice")
        return avatar["id"], text, voice, avatar.get("voice_sample") if voice == "sample" else None

    def synthesize(self, voice, turn, cancelled):
        _, text, preset, sample = self.key
        started = time.perf_counter()
        try:
            self.seconds = voice.speak(text, preset, self.chunks.append, turn=turn, sample=sample, cancelled=cancelled,
                                       on_reading=lambda *args: self.readings.append(args), preview=self)
        finally:
            self.timing["audio_seconds"] = time.perf_counter() - started
        if self.seconds and self.chunks:
            return self

    def matches(self, avatar, text):
        return self.timing.get("accepted") and self.key == self._key(avatar, text)

    def play(self, voice, run, sink, on_reading, cancelled):
        if cancelled():
            return 0
        self.timing["audio_reused"] = True
        run.voice_seed = self.seed
        for point in self.readings:
            on_reading(*point)
        for chunk in self.chunks:
            if cancelled():
                return 0
            sink(chunk)
        if self.level is not None:
            key, history = self.level
            voice.levels[key] = history
        return self.seconds


class Voice:
    stays = False  # a voice-only session: between its lines the voice keeps the VRAM that no other model needs, where it otherwise rests in RAM

    def __init__(self, plugin, before_resume=None):
        self.plugin = plugin
        self.before_resume = before_resume  # Called with the GPU held. False defers video until this line is complete.
        self.pipeline = self.offloadobj = self.checkpoint = None
        self.awake = self.parked = False  # parking allows eviction, only rest guarantees the weights are out
        self.lock = threading.Lock()
        self.speaking = threading.Lock()  # one line at a time: a conversation exported during its session voices the user's typed requests with it
        self.levels = {}  # voice (a preset, or a sample's path) -> the active levels of its last lines, for its gain (_Leveler)

    def load(self, progress=lambda text: None, warmup=True, weights="bf16"):
        """Loads ZONOS3 Mini (downloading its files the first time) into an offload object of its own, and captures its graphs on a short line
        (warmup: a session's first line is then quick; an export's first line captures them). A voice that stays comes back to VRAM."""
        from .store import voice_checkpoint
        checkpoint = voice_checkpoint(weights)
        if self.pipeline is not None and self.checkpoint != checkpoint:
            self.release()
        if self._load(checkpoint, weights, progress) and warmup or self.stays and not self.awake:
            progress("Warming up the Voice")
            self.speak("Hello.", "warm", lambda audio: None)

    def _load(self, checkpoint, weights, progress):
        """Whether it was loaded now."""
        with self.lock:
            if self.pipeline is not None:
                return False
            from .store import voice_checkpoint
            from mmgp import offload
            from shared.llm_engines.lmgp.vllm_support import resolve_lm_features
            from shared.utils import offload_registry
            plugin = self.plugin
            model_def = plugin.get_model_def(MODEL_TYPE)
            if checkpoint:
                from shared.utils.hf import build_hf_url
                model_def = {**model_def, "URLs": [build_hf_url("DeepBeepMeep/TTS", checkpoint)]}
            from shared.utils import files_locator as fl
            packed = None
            if checkpoint:
                packed = (fl.locate_file(voice_checkpoint(weights, pruned=True), error_if_none=False)
                          or fl.locate_file(voice_checkpoint(weights, compact=True), error_if_none=False))
            filename = packed or plugin.get_model_filename(MODEL_TYPE, model_def=model_def)
            progress("Loading the Voice")
            plugin.download_models(filename, MODEL_TYPE, 0, 1, model_def=model_def)
            local = fl.get_local_model_filename(filename)  # (as wgp.py's model loading does)
            handler = plugin.get_model_handler(MODEL_TYPE)
            pipeline, offload_def = handler.load_model([local or filename], MODEL_TYPE, MODEL_TYPE, model_def, lm_features=resolve_lm_features())
            kwargs = dict(offload_def)
            pipe = kwargs.pop("pipe")
            if offload.shared_state.get("_attention") is None:  # (wgp.py sets it per generation: without it, no CUDA graphs)
                from shared.attention import get_default_attention_mode
                offload.shared_state["_attention"] = get_default_attention_mode()
            kwargs.setdefault("budgets", {})
            if pipeline.features.graphs:
                # Both stages run repeatedly and resume together. Plan the decoder after the LM
                # in MMGP's shared Reserved RAM budget. Idle pins remain reclaimable by other models.
                streaming = ["transformer", "vae"]
                kwargs["cudaGraphs"] = streaming
                kwargs.setdefault("pinnedMemory", streaming)
            # Use the same shared pinning limit as the video loader, including the command-line override.
            kwargs["perc_reserved_mem_max"] = getattr(plugin.args, "perc_reserved_mem_max", 0) or plugin.server_config.get("perc_reserved_mem_max", 0) / 100
            self.offloadobj = offload.profile(pipe, profile_no=3, quantizeTransformer=False, convertWeightsFloatTo=torch.bfloat16, residencyClass=0, verboseLevel=1, **kwargs)
            if pipeline.features.graphs:
                self.offloadobj.make_suspendable()  # before warmup, so the first suspension keeps the graphs
                pipeline.stream_graphs = True
            offload_registry.register_offloadobj(REGISTRY_NAME, self.offloadobj, self.release)
            self.checkpoint, self.pipeline = checkpoint, pipeline
            return True

    def release(self):
        """Unloads the voice, once the line being made (an export's, the session's) is done: its models never leave in the middle of one."""
        from shared.utils import offload_registry
        with self.speaking, self.lock:
            if self.offloadobj is not None:
                offload_registry.unregister_offloadobj(REGISTRY_NAME, self.offloadobj)
                self.pipeline.close_stream()
                self.offloadobj.release()
            self.pipeline = self.offloadobj = self.checkpoint = None
            self.awake = self.parked = False

    def speak(self, text, voice, sink, turn=None, cancelled=lambda: False, ahead=lambda: None, rest=True, sample=None, on_reading=None, on_seed=None, preview=None):
        """Voices text with one of the presets' voices, or the voice of an audio sample (ZONOS3's voice reference: its speaker embedding,
        computed once per file): sink(audio) gets mono float32 chunks at 48 kHz as they are made (the first after about 0.3 s). turn: a context manager factory giving the GPU to the voice (the avatar's feed), taken around each chunk. Returns the seconds of
        speech."""
        from .presets import USER_VOICES, VOICES
        preset = VOICES.get(voice) or USER_VOICES.get(voice) or VOICES["warm"]
        pipeline = self.pipeline
        resample = _Resampler(pipeline.sample_rate, AVATAR_RATE)
        produced, handle, clock = [0], [None], [time.perf_counter()]
        key = sample or voice
        history = self.levels.get(key) or ([VOICE_LEVELS[voice]] if not sample and voice in VOICE_LEVELS else [])
        keep_lead = bool(re.match(r"^(?:\s*\[[^]]+\])*?\s*\[pause\b", text, re.I))
        leveler = _Leveler(float(np.median(history)) if history else None, keep_lead)
        pending = []

        def reading(seconds, words, chars):
            if leveler.trimmed is None:
                pending.append((seconds, words, chars))
            else:
                on_reading(max(0., seconds - leveler.trimmed), words, chars)

        def emit(part):
            if pending:
                for point in pending:
                    reading(*point)
                pending.clear()
            produced[0] += len(part)
            sink(part)

        first_turn, offering = True, False

        def offer_turn():
            nonlocal first_turn, offering
            if preview is not None:
                if cancelled():
                    pipeline._interrupt = True
                return
            # The face may still be waking up from sink(). Retry at the next row instead of
            # generating another half second of speech. Never block waiting for a reader to appear.
            if offering and handle[0].pause():
                first_turn = offering = False
                if cancelled():
                    pipeline._interrupt = True

        def on_audio(audio):
            nonlocal offering
            if len(clock) == 2:  # timing of the line's first audio: waiting for the GPU, then making it
                clock.append(time.perf_counter())
                tqdm.write(f"[Soulmancer] ZONOS only: first audio in {clock[2] - clock[0]:.2f} s (GPU wait {clock[1] - clock[0]:.2f} s, synthesis {clock[2] - clock[1]:.2f} s)")
            if preview is None and cancelled():
                pipeline._interrupt = True
                return
            part = resample(audio.numpy().astype(np.float32, copy=False))
            if len(part):
                part = leveler(part)
            if len(part):
                emit(part)
                if preview is not None:
                    return
                lead = None if first_turn else ahead()
                offering = handle[0] is not None and (lead is None or lead >= AHEAD_SECONDS)
                offer_turn()

        with self.speaking, (turn.hold() if turn is not None else _NoTurn()) as held, torch.inference_mode():
            if preview is not None and cancelled():
                return 0
            clock.append(time.perf_counter())
            # Private speech never feeds the avatar. Leave its residency and scheduling alone.
            interleave = preview is None and turn is not None and (self.before_resume is None or self.before_resume())
            handle[0] = held if interleave else None
            # Generation can load part of the voice even if the line is interrupted or fails.
            self.awake, self.parked = True, False
            pipeline._interrupt = False  # as WanGP does before each generation: a line cut off left it set, and generate()'s wrapper reads it first
            if preview is not None:
                preview.seed = secrets.randbits(31)  # a discarded draft must not advance the global torch seed
            try:
                result = pipeline.generate(text, alt_prompt="" if sample else preset["controls"], duration_seconds=60, seed=-1 if preview is None else preview.seed,
                                           audio_guide=sample, audio_prompt_type="A" if sample else "",
                                           custom_settings={"language": "en_us", "speaking_rate": "auto", "dialogue_voices": "", "voice": preset["voice"]}, callback=None,
                                           single_voice=bool(sample), stream_release=True, on_seed=on_seed, audio_stream=on_audio,
                                           on_reading=reading if on_reading is not None else None, on_audio_step=offer_turn if interleave or preview is not None else None)
            finally:
                if preview is not None:
                    self.park()
            # Stop private decoding at row boundaries. When confirmation arrives during the
            # final codec flush, keep the already-complete line for the prompt check.
            if preview is not None and (result is None or pipeline._interrupt):
                return 0
            if turn is None:
                if rest:
                    self.rest()
            elif preview is None and (rest or not interleave):
                # A non-interleaved line must give video access to the voice's memory even within a batch.
                self.park()
        tail = leveler(resample(np.zeros(0, np.float32), last=True), last=True)  # (with what the leveler held: a line shorter than LEVEL_HOLD)
        if len(tail) and (preview is not None or not cancelled()):
            emit(tail)
        level = leveler.level()
        if level is not None and level > MINIMUM_DB - 12 and (preview is not None or not cancelled()):  # leave out an almost silent line
            updated = (history + [level])[-LEVEL_HISTORY:]
            if preview is None:
                self.levels[key] = updated
            else:
                preview.level = key, updated
        return produced[0] / AVATAR_RATE

    def park(self):
        """Another GPU user can take the voice's memory. Its next forward reloads only what was reclaimed."""
        with self.lock:
            if self.offloadobj is not None and self.awake and not self.parked:
                self.parked = self.offloadobj.park()
                if not self.parked:  # no MMGP allocator
                    self._suspend()

    def _suspend(self):
        # Speech leaves no cyclic GPU tensors. Avoid walking the whole server's Python heap.
        self.offloadobj.suspend(collect=False)
        self.awake = self.parked = False

    def rest(self):
        """Return the voice's VRAM after warmup, a standalone export or the end of a session."""
        if self.stays:
            return self.park()
        with self.lock:
            if self.offloadobj is not None and self.awake:
                self._suspend()


class _NoTurn:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class VoiceDelivery:
    """Compare a microphone turn with this session's recent speech. Keep only scalar measurements."""

    def __init__(self):
        self.recent = deque(maxlen=8)

    def observe(self, text, samples):
        from scipy.signal import butter, sosfilt
        from shared.deepy.audio_inspection import SPEECH_RATE, median_pitch, speech_spans

        words = len(text.split())
        if words < 3 or len(samples) < SPEECH_RATE:
            return ""
        band = sosfilt(butter(2, (200, 4000), btype="bandpass", fs=SPEECH_RATE, output="sos"), samples)
        spans = speech_spans(band, isolated=True)
        if not spans or sum(b - a for a, b in spans) < .7:
            return ""
        first, last = spans[0][0], spans[-1][1]
        # Ignore the time spent holding the button before and after the words.
        voice = samples[round(first * SPEECH_RATE):round(last * SPEECH_RATE)]
        level = active_db(voice)
        if level is None:
            return ""
        pitch = median_pitch(sosfilt(butter(2, 1200, fs=SPEECH_RATE, output="sos"), voice[:30 * SPEECH_RATE]))
        return self.compare(level, words / (last - first), pitch)

    def compare(self, level, pace, pitch):
        observations = []
        if len(self.recent) >= 3:
            levels, rates, pitches = zip(*self.recent)
            delta = level - np.median(levels)
            ratio = pace / np.median(rates)
            if abs(delta) >= 6:
                observations.append("quieter" if delta < 0 else "louder")
            if ratio < .72 or ratio > 1.4:
                observations.append("slower" if ratio < 1 else "faster")
            voiced = [p for p in pitches if p]
            if pitch and len(voiced) >= 3:
                semitones = 12 * math.log2(pitch / np.median(voiced))
                if 3 <= abs(semitones) <= 9:
                    observations.append("lower pitched" if semitones < 0 else "higher pitched")
        self.recent.append((level, pace, pitch))
        if not observations:
            return ""
        return (" The user's voice sounds " + " and ".join(observations) + " than usual this turn. "
                "Let that subtly guide your delivery and expression. Do not mention the measurement or assume an emotion.")


class Transcriber:
    """The ears: WanGP's shared transcriber of live voice (the model Deepy's voice input uses), in VRAM only while it reads, which is the avatar's
    the rest of the time. In a voice-only session it stays there (stay)."""

    def __init__(self):
        self.name = None
        self.stays = None  # the model it keeps in VRAM between two readings
        self.browser = None  # the language of the user's browser: it picks the model when none is set in the Configuration

    def load(self):
        from shared.deepy.assets import live_voice_model_name, running_config
        from shared.deepy.config import DEEPY_VOICE_LANGUAGE_KEY
        from shared.deepy.transcribers import shared_transcriber
        if self.stays is None:  # (else another choice in the Configuration waits for its end)
            self.name = live_voice_model_name(language=running_config().get(DEEPY_VOICE_LANGUAGE_KEY), browser=self.browser)  # (the language only picks the model: each recording's is detected)
        if torch.cuda.is_available():
            shared_transcriber(self.name)

    @property
    def live(self):
        """Whether it can read a message while the user says it (LiveWords): NVIDIA's model on a GPU, fast enough to read it again and again."""
        from shared.deepy.assets import NEMOTRON_ASR
        return self.name == NEMOTRON_ASR and torch.cuda.is_available()

    def wake(self):
        """Prepare the microphone path and live transcription graphs before the first message."""
        from shared.deepy.audio_inspection import has_voice
        from shared.deepy.transcribers import transcriber
        has_voice(np.zeros(16000, dtype=np.float32))
        if self.live:
            with torch.inference_mode(), transcriber(self.name) as model:
                model.warmup(self._samples(model, np.zeros(48000, dtype=np.int16), 48000))
        elif torch.cuda.is_available():
            with transcriber(self.name) as model:
                model.transcribe(torch.zeros(16000), temperature=0.)

    def utterance(self):
        from shared.deepy.transcribers import shared_transcriber
        return shared_transcriber(self.name).utterance()

    def stay(self):
        from shared.deepy import transcribers
        if self.stays is None:
            self.stays = self.name
            transcribers.stay(self.name)

    def rest(self):
        """The end of stay(): out of VRAM between its readings again."""
        from shared.deepy import transcribers
        if self.stays is not None:
            name, self.stays = self.stays, None
            transcribers.rest(name)

    def transcribe(self, path, language=None, include_audio=False):
        from shared.deepy.transcription import transcribe_media
        result = transcribe_media(str(path), timestamp_type="none", model_name=self.name, language=language, condition_on_previous_text=False,
                                  include_audio=include_audio, skip_silence=True)  # (no voice: an empty text)
        return " ".join(str(result.get("text", "")).split()), result.get("audio_16k")

    @staticmethod
    def _samples(model, sound, rate):
        from torchaudio.functional import resample
        return resample(torch.from_numpy(sound).to(model.device).float() / 32768, rate, 16000)

    @torch.inference_mode()
    def read(self, sound, rate):
        """(the words, the mono 16 kHz samples) of 16-bit samples at `rate`, for a message still being said (live)."""
        from shared.deepy.transcribers import transcriber
        with transcriber(self.name) as model:
            samples = self._samples(model, sound, rate)
            return " ".join(model.transcribe(samples)["text"].split()), samples

    def transcribe_words(self, path, check_cancelled):
        """Only for an explicit voice script: the word timings stay out of live chat. A model that gives none leaves it to the configured Whisper."""
        from shared.deepy.assets import WHISPER_DOWNLOAD_DEFS, whisper_model_name
        from shared.deepy.transcription import transcribe_media
        return transcribe_media(str(path), timestamp_type="word", model_name=self.name if self.name in WHISPER_DOWNLOAD_DEFS else whisper_model_name(),
                                condition_on_previous_text=False, check_cancelled=check_cancelled)
