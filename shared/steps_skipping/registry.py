# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Step-skipping methods shared by model handlers, the generation loop, the UI and saved metadata."""
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional


@dataclass(frozen=True)
class Method:
    """Public startup registration. Put mutable per-run state in the sampler, never in the method."""

    key: str
    label: str
    multiplier: bool = False
    validate: Optional[Callable] = None  # (model_def, inputs) -> error text or None
    configure: Optional[Callable] = None  # (cache, model_def, inputs) -> None
    predictor: Optional[Callable] = None  # (schedules, cache) -> fresh predict/observe object
    summary: Optional[Callable] = None  # (multiplier) -> generation details
    legacy_flag: Optional[str] = None


_methods = {}


def register(method):
    """Register once during startup. Model definitions opt in separately by listing the key in steps_skipping."""
    if not method.key or not method.label or method.key in _methods:
        raise ValueError(f"Invalid or duplicate step-skipping method {method.key!r}")
    _methods[method.key] = method


def available(model_def):
    """Keep the original order of legacy flags. Explicit method IDs are in the model's preferred order."""
    methods = {m.key: m for m in _methods.values() if m.legacy_flag and model_def.get(m.legacy_flag)}
    for key in model_def.get("steps_skipping", ()):
        if key not in _methods:
            raise ValueError(f"Unknown step-skipping method {key!r} in model definition")
        methods[key] = _methods[key]
    return methods


def uses_multiplier(key):
    method = _methods.get(key)
    return method is not None and method.multiplier


def describe(key, multiplier):
    method = _methods.get(key)
    if method is None:
        return key
    return method.summary(multiplier) if method.summary else method.label


def validate(key, model_def, inputs):
    if not key:
        return None
    method = available(model_def).get(key)
    if method is None:
        return f"This model does not support step-skipping type '{key}'."
    return method.validate(model_def, inputs) if method.validate else None


def configure(cache, handler, base_model_type, model_def, inputs):
    """Initialize a generation's cache. Legacy model hooks still own model-specific coefficients and thresholds."""
    method = available(model_def).get(cache.cache_type)
    if method is None:
        raise ValueError(f"Unsupported step-skipping method {cache.cache_type!r}")
    if method.legacy_flag:
        handler.set_cache_parameters(method.key, base_model_type, model_def, inputs, cache)
    if method.configure:
        method.configure(cache, model_def, inputs)


def velocity_predictor(cache, *schedules):
    """Create per-run state for a sampler whose model returns one velocity per schedule."""
    if cache is None:
        return None
    method = _methods.get(cache.cache_type)
    if method is None or method.predictor is None:
        raise ValueError(f"No velocity predictor for {cache.cache_type!r}")
    return method.predictor(schedules, cache)


def _taylor(schedules, cache, *, order):
    from .taylor import TaylorVelocityPredictor
    return TaylorVelocityPredictor(schedules, cache.start_step, order)


def _first_block(model_def, inputs):
    multiplier = inputs["skip_steps_multiplier"]
    if float(multiplier) not in model_def["first_block_cache_thresholds"]:
        return f"Unsupported First Block Cache threshold '{multiplier}'."


def _mag(model_def, inputs):
    if inputs["num_inference_steps"] > 50:
        return "Mag Cache maximum number of steps is 50"


def _override(attribute, key, cache, model_def, inputs):
    if model_def.get(key) is not None:
        setattr(cache, attribute, model_def[key])


register(Method("tea", "Tea Cache", multiplier=True, legacy_flag="tea_cache", summary=lambda value: f"TeaCache x{value}",
                configure=partial(_override, "coefficients", "teacache_coefficients")))
register(Method("mag", "Mag Cache", multiplier=True, legacy_flag="mag_cache", summary=lambda value: f"MagCache x{value}",
                validate=_mag, configure=partial(_override, "def_mag_ratios", "magcache_ratios")))
register(Method("spectrum", "Spectrum Feature Forecasting", legacy_flag="spectrum_cache", summary=lambda value: "Spectrum"))
register(Method("first_block", "First Block Cache", multiplier=True, legacy_flag="first_block_cache", validate=_first_block,
                summary=lambda value: f"First Block Cache (threshold {float(value):g})"))
register(Method("taylor_1", "Taylor Prediction (First Order)", predictor=partial(_taylor, order=1)))
register(Method("taylor_2", "Taylor Prediction (Second Order)", predictor=partial(_taylor, order=2)))
