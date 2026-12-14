# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any


WHISPER_MEDIUM_FOLDER = "whisper_medium"
WHISPER_MEDIUM_REPO = "DeepBeepMeep/Wan2.1"
WHISPER_MEDIUM_CONFIG_FILENAME = "config.json"
WHISPER_MEDIUM_WEIGHTS_FILENAME = "model.safetensors"
WHISPER_MEDIUM_REQUIRED_FILES = (WHISPER_MEDIUM_CONFIG_FILENAME, WHISPER_MEDIUM_WEIGHTS_FILENAME)
WHISPER_LARGE_V3_FOLDER = "whisper-large-v3"
WHISPER_LARGE_V3_REPO = "DeepBeepMeep/LongCat"
WHISPER_MEDIUM_DOWNLOAD_DEF = {"repoId": WHISPER_MEDIUM_REPO, "sourceFolderList": [WHISPER_MEDIUM_FOLDER], "fileList": [list(WHISPER_MEDIUM_REQUIRED_FILES)]}
WHISPER_LARGE_V3_DOWNLOAD_DEF = {"repoId": WHISPER_LARGE_V3_REPO, "sourceFolderList": [WHISPER_LARGE_V3_FOLDER], "fileList": [["config.json", "model.safetensors"]]}
WHISPER_FASTER_MEDIUM_FOLDER = "whisper-faster-medium"
WHISPER_FASTER_MEDIUM_REPO = "Systran/faster-whisper-medium"
WHISPER_FASTER_MEDIUM_REQUIRED_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
WHISPER_FASTER_LARGE_V3_FOLDER = "whisper-faster-large-v3"
WHISPER_FASTER_LARGE_V3_REPO = "Systran/faster-whisper-large-v3"
WHISPER_FASTER_LARGE_V3_REQUIRED_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.json")
WHISPER_FASTER_MEDIUM_DOWNLOAD_DEF = {"repoId": WHISPER_FASTER_MEDIUM_REPO, "sourceFolderList": [WHISPER_FASTER_MEDIUM_FOLDER], "fileList": [list(WHISPER_FASTER_MEDIUM_REQUIRED_FILES)]}
WHISPER_FASTER_LARGE_V3_DOWNLOAD_DEF = {"repoId": WHISPER_FASTER_LARGE_V3_REPO, "sourceFolderList": [WHISPER_FASTER_LARGE_V3_FOLDER], "fileList": [list(WHISPER_FASTER_LARGE_V3_REQUIRED_FILES) + ["preprocessor_config.json"]]}
WHISPER_DOWNLOAD_DEFS = {"medium": WHISPER_MEDIUM_DOWNLOAD_DEF, "large-v3": WHISPER_LARGE_V3_DOWNLOAD_DEF}
WHISPER_FASTER_DOWNLOAD_DEFS = {"medium": WHISPER_FASTER_MEDIUM_DOWNLOAD_DEF, "large-v3": WHISPER_FASTER_LARGE_V3_DOWNLOAD_DEF}
WHISPER_FASTER_FOLDERS = {"medium": WHISPER_FASTER_MEDIUM_FOLDER, "large-v3": WHISPER_FASTER_LARGE_V3_FOLDER}
WHISPER_FASTER_REQUIRED_FILES = {"medium": WHISPER_FASTER_MEDIUM_REQUIRED_FILES, "large-v3": WHISPER_FASTER_LARGE_V3_REQUIRED_FILES}
# wgp_config.json (Configuration > Extensions): the Whisper model of every WanGP feature (Deepy, prompt enhancer, speech models)
WHISPER_MODEL_KEY = "whisper_model"
WHISPER_MODEL_CHOICES = [("Auto - Medium up to 8 GB of VRAM, Large-v3 Above", "auto"), ("Medium (1.6 GB of VRAM)", "medium"), ("Large-v3 (3.1 GB of VRAM, More Accurate)", "large-v3")]
WHISPER_BACKEND_KEY = "whisper_backend"
WHISPER_BACKEND_DEFAULT = "auto"
WHISPER_BACKEND_CHOICES = [
    ("Auto - Faster-Whisper when installed and downloaded, OpenAI Whisper otherwise", "auto"),
    ("OpenAI Whisper (slow Python decoder, current)", "openai"),
    ("Faster-Whisper (CTranslate2, much faster)", "faster-whisper"),
]


def _active_config(server_config: dict | None = None) -> dict:
    if server_config is not None:
        return server_config
    main = next((module for module in (sys.modules.get("__main__"), sys.modules.get("wgp")) if hasattr(module, "server_config")), None)
    return {} if main is None else main.server_config


def whisper_model_name(server_config: dict | None = None) -> str:
    """The configured Whisper model: auto picks medium on GPUs with up to 8 GB of VRAM (or without CUDA), large-v3 otherwise."""
    server_config = _active_config(server_config)
    value = server_config.get(WHISPER_MODEL_KEY, "auto")
    if value in WHISPER_DOWNLOAD_DEFS:
        return value
    import torch
    return "large-v3" if torch.cuda.is_available() and round(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30) > 8 else "medium"


def _faster_whisper_model_files_present(model_name: str) -> bool:
    folder_name = WHISPER_FASTER_FOLDERS.get(model_name)
    if folder_name is None:
        return False
    from shared.utils import files_locator as fl
    folder = fl.locate_folder(folder_name, error_if_none=False)
    if folder is None:
        return False
    return all((Path(folder) / filename).is_file() for filename in WHISPER_FASTER_REQUIRED_FILES[model_name])


def whisper_backend(server_config: dict | None = None) -> str:
    """The configured Whisper runtime; auto uses Faster-Whisper only when its package and model files are present."""
    server_config = _active_config(server_config)
    value = server_config.get(WHISPER_BACKEND_KEY, WHISPER_BACKEND_DEFAULT)
    if value in {"openai", "faster-whisper"}:
        return value
    if importlib.util.find_spec("faster_whisper") is None:
        return "openai"
    return "faster-whisper" if _faster_whisper_model_files_present(whisper_model_name(server_config)) else "openai"


def whisper_download_def(model_name: str | None = None, backend: str | None = None) -> dict[str, Any]:
    """The files of the configured (or given) Whisper model, for the download declarations of the features using it."""
    model_name = model_name or whisper_model_name()
    if (backend or whisper_backend()) == "faster-whisper" and model_name in WHISPER_FASTER_DOWNLOAD_DEFS:
        return dict(WHISPER_FASTER_DOWNLOAD_DEFS[model_name])
    return dict(WHISPER_DOWNLOAD_DEFS[model_name])


def query_deepy_download_defs() -> list[dict[str, Any]]:
    # Either model and either backend may be configured (WHISPER_MODEL_KEY, WHISPER_BACKEND_KEY).
    return [dict(WHISPER_LARGE_V3_DOWNLOAD_DEF), dict(WHISPER_MEDIUM_DOWNLOAD_DEF), dict(WHISPER_FASTER_LARGE_V3_DOWNLOAD_DEF), dict(WHISPER_FASTER_MEDIUM_DOWNLOAD_DEF)]
