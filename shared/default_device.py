# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

import os
import sys

from collections.abc import MutableSequence


def _arg_name_to_option(arg_name: str) -> str:
    arg_name = str(arg_name or "").strip()
    if not arg_name:
        return ""
    return arg_name if arg_name.startswith("--") else f"--{arg_name}"


def _cuda_visible_indices(device: str) -> list[str]:
    """The global CUDA indices in a --gpu/--deepy-gpu value: "1", "cuda:1", or "0,1" / "cuda:0,cuda:1"."""
    text = str(device or "").strip().lower().replace(" ", "")
    if not text:
        return []
    indices = []
    for part in text.split(","):
        if not part:
            continue
        if part.startswith("cuda:"):
            part = part.split(":", 1)[1]
        if not part.isdigit():
            return []
        indices.append(part)
    return indices


def _cuda_visible_device(device: str) -> str:
    return ",".join(_cuda_visible_indices(device))


def _argv_value(argv: MutableSequence[str], option: str) -> str:
    for index, arg in enumerate(argv):
        if arg == option and index + 1 < len(argv):
            return argv[index + 1]
        if str(arg).startswith(f"{option}="):
            return str(arg).split("=", 1)[1]
    return ""


def _rewrite_arg_value(argv: MutableSequence[str], option: str, value: str) -> None:
    for index, arg in enumerate(argv):
        if arg == option and index + 1 < len(argv):
            argv[index + 1] = value
            return
        if str(arg).startswith(f"{option}="):
            argv[index] = f"{option}={value}"
            return


def set_default_cuda_device_from_arg(arg_name: str, default_device: str = "cuda:0") -> bool:
    option = _arg_name_to_option(arg_name)
    if not option:
        return False
    argv = sys.argv
    visible_indices = _cuda_visible_indices(_argv_value(argv, option))
    if not visible_indices:
        return False

    # --deepy-gpu names a global CUDA device, like --gpu. A card used only by Deepy is appended to the visible list, so that
    # "--gpu 4,5 --deepy-gpu 0" keeps media on 4 and 5 while Deepy runs on 0 (visible index 2).
    deepy_indices = _cuda_visible_indices(_argv_value(argv, "--deepy-gpu"))
    if len(deepy_indices) == 1:
        deepy_index = deepy_indices[0]
        if deepy_index in visible_indices:
            position = visible_indices.index(deepy_index)
        else:
            position = len(visible_indices)
            visible_indices.append(deepy_index)
        _rewrite_arg_value(argv, "--deepy-gpu", str(position))

    visible_device = ",".join(visible_indices)
    os.environ["CUDA_VISIBLE_DEVICES"] = visible_device
    if "," in visible_device:  # several cards selected by --gpu: split the Wan transformers over them
        os.environ["WANGP_MULTI_GPU"] = "1"
    _rewrite_arg_value(argv, option, default_device)
    return True
