# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Avatar app settings that affect file resolution before the model is constructed."""
from contextlib import contextmanager
from contextvars import ContextVar
import os

_current = ContextVar("vidu_avatar_options", default=None)
SLIM_ADAPTER = "vidu_s3_avatar_mini_steps_dbm_slim.safetensors"


def slim_files(precision, *, pdd=False):
    """Two-pass profiles reuse the standard transformer and the compact refiner."""
    if precision == "w4a4":
        # Both published v5 adapter files have identical tensors. Reuse an existing file.
        return ("vidu_s3_avatar_mini_w4a4_convrot.safetensors",
                "vidu_s3_avatar_mini_refiner_dbm_slim_w4a4_convrot_mixed.safetensors",
                "vidu_s3_avatar_mini_steps_dbm_pdd_v5_w4a8.safetensors")
    if precision not in ("nvfp4", "w4a8"):
        raise ValueError(f"Unknown Avatar Slim format {precision}")
    adapter = f"vidu_s3_avatar_mini_steps_dbm_pdd_v5_{precision}.safetensors" if pdd or precision == "w4a8" else SLIM_ADAPTER
    return (f"vidu_s3_avatar_mini_{precision}.safetensors",
            f"vidu_s3_avatar_mini_refiner_dbm_slim_{precision}.safetensors", adapter)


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
    if options.get("slim"):
        files = slim_files(options["slim"], pdd=options.get("pdd", False))
        # A local research checkpoint must never reach the HF download list.
        local = os.environ.get("WANGP_AVATAR_PDD", "").strip()
        if local:
            if not os.path.isabs(local) or not local.lower().endswith(".safetensors"):
                raise ValueError("WANGP_AVATAR_PDD requires an absolute .safetensors path")
            selected["avatar_options"] = dict(options, local_pdd=local)
        else:
            selected["avatar_options"] = dict(options, step_adapter=files[2])
        for field, name in zip(("URLs", "URLs2"), files[:2]):
            selected[field] = [f"https://huggingface.co/DeepBeepMeep/Vidu-S3/resolve/main/{name}"]
    if options["refinement"] == "direct":
        selected["video_encoder"] = "wan"  # Direct mode never encodes feedback.
        selected.pop("URLs2", None)
    if "cuda_graphs" in selected and "URLs2" not in selected:
        selected["cuda_graphs"] = [name for name in selected["cuda_graphs"] if name != "transformer2"]
    return selected
