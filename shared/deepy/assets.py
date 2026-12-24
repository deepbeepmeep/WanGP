# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

import sys
from typing import Any


WHISPER_MEDIUM_FOLDER = "whisper_medium"
WHISPER_MEDIUM_REPO = "DeepBeepMeep/Wan2.1"
WHISPER_MEDIUM_CONFIG_FILENAME = "config.json"
WHISPER_MEDIUM_WEIGHTS_FILENAME = "whisper_medium_int8_convrot.safetensors"
WHISPER_LARGE_V3_FOLDER = "whisper-large-v3"
WHISPER_LARGE_V3_REPO = "DeepBeepMeep/LongCat"
WHISPER_LARGE_V3_WEIGHTS_FILENAME = "whisper_large_v3_int8_convrot.safetensors"
WHISPER_MEDIUM_DOWNLOAD_DEF = {"repoId": WHISPER_MEDIUM_REPO, "sourceFolderList": [WHISPER_MEDIUM_FOLDER], "fileList": [[WHISPER_MEDIUM_CONFIG_FILENAME, WHISPER_MEDIUM_WEIGHTS_FILENAME]]}
WHISPER_LARGE_V3_DOWNLOAD_DEF = {"repoId": WHISPER_LARGE_V3_REPO, "sourceFolderList": [WHISPER_LARGE_V3_FOLDER], "fileList": [["config.json", WHISPER_LARGE_V3_WEIGHTS_FILENAME]]}
WHISPER_DOWNLOAD_DEFS = {"medium": WHISPER_MEDIUM_DOWNLOAD_DEF, "large-v3": WHISPER_LARGE_V3_DOWNLOAD_DEF}
NEMOTRON_ASR = "nemotron-unified"
NEMOTRON_ASR_FOLDER = "nemotron_labs_unified_asr"
NEMOTRON_ASR_DOWNLOAD_DEF = {"repoId": "DeepBeepMeep/TTS", "sourceFolderList": [NEMOTRON_ASR_FOLDER], "fileList": [["config.json", "tokenizer.model", "nemotron_labs_unified_asr_int8_convrot.safetensors"]]}
TRANSCRIBER_REGISTRY_NAMES = {name: f"transcriber_{name}" for name in (*WHISPER_DOWNLOAD_DEFS, NEMOTRON_ASR)}  # the shared models' names in shared.utils.offload_registry
NEMOTRON_ASR_LANGUAGES = frozenset("bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split())  # (the languages of its config.json)
# wgp_config.json (Configuration > Extensions): the Whisper model of every WanGP feature but live voice (transcriptions, prompt enhancer, speech models)
WHISPER_MODEL_KEY = "whisper_model"
WHISPER_MODEL_CHOICES = [("Auto - Medium up to 8 GB of VRAM, Large-v3 Above", "auto"), ("Medium (1 GB of VRAM)", "medium"), ("Large-v3 (1.9 GB of VRAM, More Accurate)", "large-v3")]


def running_config() -> dict:
    """The running WanGP's config; none in standalone tools and tests (auto)."""
    main = next((module for module in (sys.modules.get("__main__"), sys.modules.get("wgp")) if hasattr(module, "server_config")), None)
    return {} if main is None else main.server_config


def whisper_model_name(server_config: dict | None = None) -> str:
    """The configured Whisper model: auto picks medium on GPUs with up to 8 GB of VRAM (or without CUDA), large-v3 otherwise."""
    value = (running_config() if server_config is None else server_config).get(WHISPER_MODEL_KEY, "auto")
    if value in WHISPER_DOWNLOAD_DEFS:
        return value
    import torch
    return "large-v3" if torch.cuda.is_available() and round(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30) > 8 else "medium"


def whisper_download_def(model_name: str | None = None) -> dict[str, Any]:
    """The files of the configured (or given) Whisper model, for the download declarations of the features using it."""
    return dict(WHISPER_DOWNLOAD_DEFS[model_name or whisper_model_name()])


# wgp_config.json (Configuration > Extensions): what turns the microphone into text (Deepy, prompts, Soulmancer)
LIVE_VOICE_MODEL_KEY = "live_voice_model"
LIVE_VOICE_MODEL_CHOICES = [("Auto - NVIDIA Unified ASR for the 25 Languages It Covers, Whisper for the Others", "auto"), ("NVIDIA Unified ASR (Fastest, 25 European Languages)", NEMOTRON_ASR), ("Whisper Medium", "medium"), ("Whisper Large-v3", "large-v3")]


def browser_language(accept_language: str | None) -> str | None:
    """The first language of a browser's Accept-Language header: "zh-CN,zh;q=0.9,en;q=0.8" gives "zh"."""
    tag = str(accept_language or "").replace(";", ",").split(",")[0].split("-")[0].strip().lower()
    return tag if tag.isalpha() else None


def live_voice_model_name(server_config: dict | None = None, language: str | None = None, browser: str | None = None) -> str:
    """The configured model of live voice, for a recording in `language` (None or "auto": detected). NVIDIA's writes nonsense for a language it
    does not cover, without saying so: Whisper reads those. For a detected language, auto goes by the one of the user's browser."""
    config = running_config() if server_config is None else server_config
    value = config.get(LIVE_VOICE_MODEL_KEY, "auto")
    if value in WHISPER_DOWNLOAD_DEFS:
        return value
    if language in (None, "auto"):
        language = None if value == NEMOTRON_ASR else browser
    return NEMOTRON_ASR if language is None or language in NEMOTRON_ASR_LANGUAGES else whisper_model_name(config)


def transcriber_download_def(model_name: str) -> dict[str, Any]:
    return dict(NEMOTRON_ASR_DOWNLOAD_DEF if model_name == NEMOTRON_ASR else WHISPER_DOWNLOAD_DEFS[model_name])


def query_deepy_download_defs() -> list[dict[str, Any]]:
    # Any of them may be configured (WHISPER_MODEL_KEY, LIVE_VOICE_MODEL_KEY).
    return [dict(WHISPER_LARGE_V3_DOWNLOAD_DEF), dict(WHISPER_MEDIUM_DOWNLOAD_DEF), dict(NEMOTRON_ASR_DOWNLOAD_DEF)]
