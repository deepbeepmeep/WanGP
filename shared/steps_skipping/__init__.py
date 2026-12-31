# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Reusable step-skipping algorithms."""

from .registry import Method, available, configure, describe, register, uses_multiplier, validate, velocity_predictor

__all__ = [
    "Method", "available", "configure", "describe", "register", "uses_multiplier", "validate", "velocity_predictor",
    "SpectrumConfig", "SpectrumFeatureForecaster", "SpectrumSegment",
]


def __getattr__(name):
    # Metadata and model discovery can use the registry without importing torch.
    if name in ("SpectrumConfig", "SpectrumFeatureForecaster", "SpectrumSegment"):
        from . import spectrum
        return getattr(spectrum, name)
    raise AttributeError(name)
