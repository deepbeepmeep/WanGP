# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The avatar's voice: ZONOS3 Mini loaded beside the avatar model as an extension (its own MMGP offload object, registered for WanGP's unload
tool), speaking in chunks of about half a second (generate(audio_stream=...)) resampled to the avatar's 48 kHz; and the transcriber."""
import math
import threading
import time

import numpy as np
import torch
from tqdm import tqdm

MODEL_TYPE = "zonos3_mini"
REGISTRY_NAME = "avatar_voice"
AVATAR_RATE = 48000
AHEAD_SECONDS = 1.5  # speech the voice makes before the avatar may run a chunk: interleaved, the first frames come 2 s sooner than a whole line first (MMGP keeps the avatar's graphs through the VRAM it lends the voice)
# The characters' voices at one level. ZONOS3 makes each voice at the level of its reference (its loudness condition moves it by 1 to 5 dB
# only, measured from its quietest to its loudest bucket), 13 dB apart between the built-in voices and 3 dB from line to line with their
# emotions. Each voice gets a gain bringing its usual level (the median of its last lines) to REFERENCE_DB, the active level of
# shared.utils.audio_video's Normalize Audio Volumes: the emotions of its lines keep their differences; a line far below MINIMUM_DB (a whisper
# made almost silent) is raised to it, by at most MAX_BOOST_DB.
REFERENCE_DB, MINIMUM_DB, MAX_BOOST_DB = -22.0, -32.0, 15.0
VOICE_LEVELS = {"warm": -23.9, "bright": -30.6, "easy": -21.1, "robot": -17.8, "alien": -23.0, "mellow": -26.0}  # their lines' active levels (ZONOS3, 12 lines each)
LEVEL_HISTORY = 8


def active_db(audio):
    """The active level (dB) of audio, as Normalize Audio Volumes measures it; None for silence."""
    from shared.utils.audio_video import _compute_active_abs_amplitude
    level = _compute_active_abs_amplitude(audio)[1]
    return 20 * math.log10(level) if level > 1e-6 else None


class _Leveler:
    """One line's gain: its voice's (REFERENCE_DB less the voice's usual level), or for a voice not heard yet, the level of the line so far
    (from its first half second); raised when the line stays far below MINIMUM_DB. Gain changes ramp over a chunk; a soft limit keeps the
    peaks under full scale."""

    def __init__(self, usual):
        self.usual, self.parts, self.size = usual, [], 0
        self.base = self.gain = 0.0 if usual is None else REFERENCE_DB - usual  # (base: the voice's gain; gain: the one applied last)

    def __call__(self, part):
        self.parts.append(part)
        self.size += len(part)
        level = active_db(np.concatenate(self.parts)) if self.size >= AVATAR_RATE // 2 else None
        if level is not None and self.usual is None:  # a voice not heard yet: its gain follows the line so far
            self.base = min(MAX_BOOST_DB, max(-12.0, REFERENCE_DB - level))
        target = self.base
        if level is not None and self.size >= 3 * AVATAR_RATE // 2 and level + target < MINIMUM_DB:  # (after 1.5 s: not a quiet start)
            target = min(MAX_BOOST_DB, MINIMUM_DB - level)
        gains = 10 ** (np.linspace(self.gain, target, len(part), dtype=np.float32) / 20)
        self.gain = target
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
             "whispers": "whisper", "proud": "loud", "shouts": "loud", "dramatic": "loud, slow", "thoughtful": "reading, slow"}


def voice_cues(text):
    """Deepy's speech with ZONOS3 emotion cues -> (what the voice reads, what the transcript shows). Each part of a bracket that is a cue
    the voice takes stays (it refuses any other: the whole line would fail), a common emotion word becomes its nearest cue, anything else
    goes; [pause] tags stay. The transcript has no brackets."""
    import re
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
    pieces = re.split(r"(\[[^\[\]]*\])", BRACKET_RE.sub(cue, text))  # a bracket left open or closed alone goes too: the voice refuses it
    voiced = " ".join("".join(piece if piece.startswith("[") else piece.replace("[", " ").replace("]", " ") for piece in pieces).split())
    return voiced, " ".join(re.sub(r"\[[^\[\]]*\]", " ", voiced).split())


class Voice:
    def __init__(self, plugin):
        self.plugin = plugin
        self.pipeline = self.offloadobj = None
        self.awake = False  # its models in VRAM since a line (rest gives them back)
        self.lock = threading.Lock()
        self.speaking = threading.Lock()  # one line at a time: a conversation exported during its session voices the user's typed requests with it
        self.levels = {}  # voice (a preset, or a sample's path) -> the active levels of its last lines, for its gain (_Leveler)

    def load(self, progress=lambda text: None, warmup=True):
        """Loads ZONOS3 Mini (downloading its files the first time) into an offload object of its own, and captures its graphs on a short line
        (warmup: a session's first line is then quick; an export's first line captures them)."""
        with self.lock:
            if self.pipeline is not None:
                return
            from mmgp import offload
            from shared.llm_engines.lmgp.vllm_support import resolve_lm_features
            from shared.utils import offload_registry
            plugin = self.plugin
            model_def = plugin.get_model_def(MODEL_TYPE)
            filename = plugin.get_model_filename(MODEL_TYPE, model_def=model_def)
            progress("Loading the Voice")
            from shared.utils import files_locator as fl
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
            self.offloadobj = offload.profile(pipe, profile_no=3, quantizeTransformer=False, convertWeightsFloatTo=torch.bfloat16, residencyClass=0, verboseLevel=1, **kwargs)
            offload_registry.register_offloadobj(REGISTRY_NAME, self.offloadobj, self.release)
            self.pipeline = pipeline
        if warmup:
            progress("Warming up the Voice")
            self.speak("Hello.", "warm", lambda audio: None)

    def release(self):
        """Unloads the voice, once the line being made (an export's, the session's) is done: its models never leave in the middle of one."""
        from shared.utils import offload_registry
        with self.speaking, self.lock:
            if self.offloadobj is not None:
                offload_registry.unregister_offloadobj(REGISTRY_NAME, self.offloadobj)
                self.offloadobj.release()
            self.pipeline = self.offloadobj = None

    def speak(self, text, voice, sink, turn=None, cancelled=lambda: False, ahead=lambda: 0.0, rest=True, sample=None):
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
        leveler = _Leveler(float(np.median(history)) if history else None)

        def on_audio(audio):
            if len(clock) == 2:  # timing of the line's first audio: waiting for the GPU, then making it
                clock.append(time.perf_counter())
                tqdm.write(f"[Avatar] voice: GPU after {clock[1] - clock[0]:.2f} s, first audio {clock[2] - clock[1]:.2f} s later")
            if cancelled():
                pipeline._interrupt = True
                return
            part = resample(audio.numpy().astype(np.float32, copy=False))
            if len(part):
                part = leveler(part)
            produced[0] += len(part)
            if len(part):
                sink(part)
            if handle[0] is not None and ahead() >= AHEAD_SECONDS:  # once the voice is ahead of the face, the avatar's chunk may run
                handle[0].pause()

        with self.speaking, (turn.hold() if turn is not None else _NoTurn()) as held, torch.inference_mode():
            handle[0] = held if turn is not None else None
            clock.append(time.perf_counter())
            pipeline._interrupt = False  # as WanGP does before each generation: a line cut off left it set, and generate()'s wrapper reads it first
            pipeline.generate(text, alt_prompt="" if sample else preset["controls"], duration_seconds=60, seed=-1, audio_guide=sample, audio_prompt_type="A" if sample else "",
                              custom_settings={"language": "en_us", "speaking_rate": "auto", "dialogue_voices": "", "voice": preset["voice"]}, callback=None, audio_stream=on_audio)
            self.awake = True
            if rest:  # (the last line of an answer: the next line of another character keeps it, see rest)
                self.rest()  # holding the GPU: the avatar's next chunk starts once the voice's VRAM is back, not while it is released
        tail = resample(np.zeros(0, np.float32), last=True)
        if len(tail) and not cancelled():
            sink(leveler(tail))
        level = leveler.level()
        if level is not None and level > MINIMUM_DB - 12 and not cancelled():  # (the voice's usual level: a line made almost silent left out)
            self.levels[key] = (history + [level])[-LEVEL_HISTORY:]
        return produced[0] / AVATAR_RATE

    def rest(self):
        """Gives the voice's VRAM back to the avatar until the next answer (MMGP's suspend: the models come back from reserved RAM at their
        next call, their CUDA graphs kept). Not between the lines of one answer: another character's line would need it back after the
        avatar's next chunks took it (a 24 GB card: the voice's 1.7 GB no longer fitted, its line was lost); the next answer comes after
        Deepy's turn, the avatar out of VRAM."""
        with self.lock:
            if self.offloadobj is not None and self.awake:
                self.offloadobj.suspend()
            self.awake = False


class _NoTurn:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class Transcriber:
    """WanGP's default transcriber (Whisper, the model Deepy's voice input uses), kept loaded in RAM during a session and moved to the GPU
    only while it transcribes: its VRAM is the avatar's the rest of the time."""

    def __init__(self):
        self.model, self.name = None, None
        self.lock = threading.Lock()

    def load(self):
        from shared.deepy.assets import whisper_model_name
        from shared.deepy.transcription import load_whisper
        with self.lock:
            if self.model is None:
                self.name = whisper_model_name()
                self.model = load_whisper(self.name, torch.device("cpu"))

    def transcribe(self, path, language=None):
        from shared.deepy.transcription import transcribe_media
        with self.lock:
            if self.model is None:
                raise RuntimeError("The transcriber is not loaded")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                result = transcribe_media(str(path), device=device, model_name=self.name, language=language, prepared_model=[self.model], condition_on_previous_text=False)
            finally:
                self.model.to("cpu")
        return " ".join(str(result.get("text", "")).split())

    def release(self):
        with self.lock:
            self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
