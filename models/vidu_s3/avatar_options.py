# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Avatar app settings that affect file resolution before the model is constructed."""
from contextlib import contextmanager
from contextvars import ContextVar

_current = ContextVar("vidu_avatar_options", default=None)


@contextmanager
def avatar_loading(options):
    """Scoped to this load, including the handler's resolution of the download list. Never mutate the shared model definition."""
    token = _current.set(options)
    try:
        yield
    finally:
        _current.reset(token)


def resolve_files(model_def):
    options = _current.get()
    if not options or not model_def.get("config_file", "").endswith("vidu_s3_avatar_mini.json"):
        return model_def
    selected = dict(model_def, avatar_options=options)
    if options["refinement"] == "direct":
        selected["video_encoder"] = "wan"  # Direct mode never encodes feedback.
        selected.pop("URLs2", None)
        selected["cuda_graphs"] = ["transformer"]
    return selected
