# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

import contextlib
import gc
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import torch
import whisper
from torch.utils._python_dispatch import TorchDispatchMode
from mmgp import offload

from shared.deepy import video_tools as deepy_video_tools
from shared.deepy.audio_inspection import has_voice, speech_intervals
from shared.utils.audio_video import extract_audio_track_to_wav
from shared.utils.virtual_media import media_source_exists, parse_virtual_media_path
from shared.deepy.assets import (
    NEMOTRON_ASR,
    NEMOTRON_ASR_DOWNLOAD_DEF,
    whisper_download_def,
    whisper_model_name,
)
from shared.deepy.whisper_model import Whisper
from shared.ffmpeg_setup import download_ffmpeg
from shared.qtypes.int8_convrot import float_linears
from shared.utils import files_locator as fl


_TEMP_ROOT = Path(__file__).resolve().parents[2] / "_temp_codex" / "deepy_transcribe"
_TIMESTAMP_TYPE_ALIASES = {
    "none": None,
    "off": None,
    "disabled": None,
    "segment": "segment",
    "segments": "segment",
    "word": "word",
    "words": "word",
}


def normalize_timestamp_type(value: Any) -> str | None:
    normalized = str(value or "").strip().lower()
    if len(normalized) == 0:
        return "segment"
    if normalized not in _TIMESTAMP_TYPE_ALIASES:
        raise ValueError("timestamp_type must be 'segment', 'word', or 'none'.")
    return _TIMESTAMP_TYPE_ALIASES[normalized]


def _model_files(definition: dict[str, Any]) -> list[str]:
    return [f"{definition['sourceFolderList'][0]}/{name}" for name in definition["fileList"][0]]


def model_files_present(definition: dict[str, Any]) -> bool:
    return all(fl.locate_file(name, error_if_none=False) for name in _model_files(definition))


def locate_model_files(definition: dict[str, Any], gen=None) -> list[str]:
    """The files of a transcriber's download declaration, downloaded when one is missing."""
    if not model_files_present(definition):
        from shared.utils.download import process_files_def
        process_files_def(**definition, gen=gen)
    return [fl.locate_file(name) for name in _model_files(definition)]


def load_whisper(model_name: str, device: torch.device, **kwargs) -> whisper.Whisper:
    """A Whisper model by name (whisper_model_name() gives the configured one); kwargs: check_cancelled, gen."""
    return (_load_whisper_medium if model_name == "medium" else _load_whisper_large_v3)(device, **kwargs)


def load_transcriber(model_name: str, device: torch.device, check_cancelled=lambda: None, gen=None):
    """A model of live voice by name (live_voice_model_name() gives the configured one): NVIDIA's, or one of Whisper's."""
    if model_name != NEMOTRON_ASR:
        return load_whisper(model_name, device, check_cancelled=check_cancelled, gen=gen)
    from shared.deepy.nemotron_asr import load_nemotron_asr
    check_cancelled()
    return load_nemotron_asr(locate_model_files(NEMOTRON_ASR_DOWNLOAD_DEF, gen), device, check_cancelled)


def _load_whisper_medium(device: torch.device, *, check_cancelled=lambda: None, gen=None) -> whisper.Whisper:
    check_cancelled()
    config_path, weights_path = locate_model_files(whisper_download_def("medium"), gen)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    alignment_heads = str(config.get("alignment_heads", "") or "").strip()
    return _load_whisper(config["dims"], weights_path, device, alignment_heads.encode("ascii") if alignment_heads else None, check_cancelled=check_cancelled)


class _SkipRandomInitialization(TorchDispatchMode):
    """Skip overwritten random weights in this thread, leaving buffers intact."""
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.uniform_.default, torch.ops.aten.normal_.default):
            return args[0]
        return func(*args, **(kwargs or {}))


def _load_whisper(dims, weights_path, device, alignment_heads, check_cancelled=lambda: None):
    check_cancelled()
    with _SkipRandomInitialization():
        model = Whisper(whisper.model.ModelDimensions(**dims))
    check_cancelled()
    for module in model.modules():
        if isinstance(module, whisper.model.Linear):
            module.to(device="meta", dtype=torch.float16)  # what the INT8 weights compute in: the checkpoint brings the tensors
    # INT8 projections; the rest is stored in the precision it computes in, FP16 and the layer norms in FP32.
    offload.load_model_data(model, str(weights_path), writable_tensors=False, default_dtype=None)
    check_cancelled()
    if alignment_heads:
        model.set_alignment_heads(alignment_heads)
    model.eval()
    return model.to(device=device)


def cpu_ready(model):
    """A transcriber ready to run on the CPU: FP32 weights, made once instead of at every call."""
    return float_linears(model).float()


def _load_whisper_large_v3(device, *, check_cancelled=lambda: None, gen=None):
    check_cancelled()
    config_path, weights_path = locate_model_files(whisper_download_def("large-v3"), gen)
    check_cancelled()
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    dims = dict(
        n_mels=config["num_mel_bins"], n_audio_ctx=config["max_source_positions"], n_audio_state=config["d_model"], n_audio_head=config["encoder_attention_heads"], n_audio_layer=config["encoder_layers"],
        n_vocab=config["vocab_size"], n_text_ctx=config["max_target_positions"], n_text_state=config["d_model"], n_text_head=config["decoder_attention_heads"], n_text_layer=config["decoder_layers"],
    )
    return _load_whisper(dims, weights_path, device, whisper._ALIGNMENT_HEADS["large-v3"], check_cancelled)


def _make_temp_audio_path() -> Path:
    _TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    return (_TEMP_ROOT / f"{uuid.uuid4().hex}.wav").resolve()


def _prepare_audio_input(source_path: str, audio_track_no: int | None = None, duration_seconds: float | None = None) -> tuple[str, list[Path]]:
    download_ffmpeg()
    temp_audio_path = _make_temp_audio_path()
    if parse_virtual_media_path(source_path) is None:
        deepy_video_tools.extract_audio(source_path, str(temp_audio_path), audio_track_no=audio_track_no, audio_codec="wav", duration=duration_seconds)
        return str(temp_audio_path), [temp_audio_path]
    part_path = _make_temp_audio_path()  # a part of a file (a view, or a |start_s=... suffix): its own sound first
    extract_audio_track_to_wav(source_path, str(part_path))
    deepy_video_tools.extract_audio(str(part_path), str(temp_audio_path), audio_codec="wav", duration=duration_seconds)
    return str(temp_audio_path), [temp_audio_path, part_path]


def _round_timestamp(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), 3)
    except Exception:
        return None


def _tighten(start: float | None, end: float | None, speech: list[tuple[float, float]], min_pause: float = 0.15) -> tuple[float | None, float | None]:
    """Whisper attaches a pause to the following word: move each bound past a pause of at least min_pause inside the span."""
    inside = [(max(a, start), min(b, end)) for a, b in speech if start is not None and end is not None and b > start and a < end]
    if not inside:
        return start, end
    return (inside[0][0] if inside[0][0] - start >= min_pause else start), (inside[-1][1] if end - inside[-1][1] >= min_pause else end)


def segments_to_srt(segments: list[dict[str, Any]]) -> str:
    """SubRip subtitles from serialized transcription segments (seconds)."""
    stamp = lambda seconds: (lambda ms: f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}")(round(float(seconds) * 1000))
    cues = [segment for segment in segments if segment["text"] and segment["start"] is not None and segment["end"] is not None]
    return "\n".join(f"{index}\n{stamp(cue['start'])} --> {stamp(cue['end'])}\n{cue['text']}\n" for index, cue in enumerate(cues, 1))


def _serialize_segments(segments: list[dict[str, Any]], timestamp_type: str | None, speech: list[tuple[float, float]]) -> list[dict[str, Any]]:
    serialized = []
    include_words = timestamp_type == "word"
    for segment in segments:
        start, end = _tighten(_round_timestamp(segment.get("start", None)), _round_timestamp(segment.get("end", None)), speech)
        item = {
            "start": start,
            "end": end,
            "text": str(segment.get("text", "") or "").strip(),
        }
        if include_words:
            words = []
            for word in list(segment.get("words", []) or []):
                word_start, word_end = _tighten(_round_timestamp(word.get("start", None)), _round_timestamp(word.get("end", None)), speech)
                words.append(
                    {
                        "word": str(word.get("word", "") or ""),
                        "start": word_start,
                        "end": word_end,
                        "probability": None if word.get("probability", None) is None else round(float(word["probability"]), 4),
                    }
                )
            if len(words) > 0:
                item["words"] = words
        serialized.append(item)
    return serialized


def transcribe_media(source_path: str, *, timestamp_type: str | None = None, audio_track_no: int | None = None, device: str | None = None, model_name: str | None = None, language: str | None = None, prepared_model: list | None = None, check_cancelled=lambda: None, duration_seconds: float | None = None, condition_on_previous_text: bool = True, include_audio: bool = False, skip_silence: bool = False, gen=None) -> dict[str, Any]:
    """`prepared_model`: [a model of load_transcriber() for a run on the CPU], which takes it. On CUDA the shared one reads (shared.deepy.transcribers)."""
    from shared.deepy.transcribers import transcriber
    normalized_timestamp_type = normalize_timestamp_type(timestamp_type)
    source_path = str(source_path or "").strip()
    if len(source_path) == 0 or not media_source_exists(source_path):
        raise FileNotFoundError(f"Media file not found: {source_path}")
    device = torch.device(device if device is not None else "cuda" if torch.cuda.is_available() else "cpu")
    model_name = model_name or whisper_model_name()
    streaming = model_name == NEMOTRON_ASR
    if streaming and normalized_timestamp_type is not None:
        raise ValueError("NVIDIA Unified ASR gives no timestamps: use a Whisper model.")
    label = "NVIDIA Unified ASR" if streaming else f"Whisper {model_name}"
    started = time.perf_counter()
    audio_path, temporary_paths = _prepare_audio_input(source_path, audio_track_no=audio_track_no, duration_seconds=duration_seconds)
    prepared = time.perf_counter()
    cancellation_hooks = []
    try:
        check_cancelled()
        # Whisper writes words for a recording without a voice (large-v3: "Thank you."): skip_silence gives an empty text instead.
        # A caller measuring delivery can reuse the same mono 16 kHz samples Whisper would load.
        audio = whisper.load_audio(audio_path) if include_audio or skip_silence or streaming else audio_path
        if skip_silence and not has_voice(audio):
            print(f"[{label}] No voice in the recording.", flush=True)
            return {"text": "", "language": "", "segment_count": 0, **({"audio_16k": audio} if include_audio else {})}
        on_cpu = prepared_model and device.type != "cuda"
        with contextlib.nullcontext(cpu_ready(prepared_model.pop())) if on_cpu else transcriber(model_name, device, check_cancelled, gen) as model:
            check_cancelled()
            # Check at encoder/decoder boundaries, including each decoded token.
            for module in (model.encoder, model.decoder):
                cancellation_hooks.append(module.register_forward_pre_hook(lambda module, inputs: check_cancelled()))
            loaded = time.perf_counter()
            print(f"[{label}] Loaded on {model.device}; transcribing...", flush=True)
            whisper_options = {} if streaming else dict(verbose=None, fp16=device.type == "cuda", word_timestamps=normalized_timestamp_type == "word", condition_on_previous_text=condition_on_previous_text)
            try:
                raw_result = model.transcribe(audio, language=language, **whisper_options)
            finally:
                for hook in cancellation_hooks:  # (the shared model serves other callers next)
                    hook.remove()
        check_cancelled()
        speech = speech_intervals(audio_path) if normalized_timestamp_type is not None else []
        transcribed = time.perf_counter()
        print(f"[{label}] Audio preparation {prepared - started:.2f}s; model loading {loaded - prepared:.2f}s; transcription {transcribed - loaded:.2f}s.", flush=True)
    finally:
        for temporary_path in temporary_paths:
            try:
                temporary_path.unlink(missing_ok=True)
            except Exception:
                pass
        if device.type != "cuda":
            model = None
            gc.collect()

    segments = list(raw_result.get("segments", []) or [])
    payload = {
        "text": str(raw_result.get("text", "") or "").strip(),
        "language": str(raw_result.get("language", "") or "").strip(),
        "segment_count": int(len(segments)),
    }
    if include_audio:
        payload["audio_16k"] = audio
    if normalized_timestamp_type is not None:
        payload["timestamp_type"] = normalized_timestamp_type
        payload["segments"] = _serialize_segments(segments, normalized_timestamp_type, speech)
        payload["speech_intervals"] = [list(span) for span in speech[:300]]
    return payload
