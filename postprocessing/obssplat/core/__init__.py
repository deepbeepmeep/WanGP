# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Latrix Labs ObsSplat inference, adapted from https://github.com/latrixlabs/obs-splat
at eb1bc39c73d39177757aa9cdcf7fe8dd7cf7e65a. See LICENSE for the upstream Apache 2.0 terms.
The inference subset uses PyTorch and the optional CUDA kernels, with integer constant
division for Triton 3.6, a private operator namespace and WanGP memory and cancellation handling.
"""
from contextvars import ContextVar


class Cancelled(Exception):
    pass


abort = ContextVar("obssplat_abort", default=None)
progress = ContextVar("obssplat_progress", default=None)


def advance(phase, steps=1):
    tracker = progress.get()
    if tracker is not None:
        tracker.advance(phase, steps)


def check_abort():
    requested = abort.get()
    if requested is not None and requested():
        raise Cancelled
