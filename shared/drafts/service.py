# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Job boundary for the local draft cache. No store or tensor work on ordinary jobs."""
from contextvars import ContextVar
from functools import lru_cache, wraps
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import weakref

from .contract import DraftError, Mode, Plan


LTX = {"ltx2_25_22B_distilled", "ltx2_25_22B"}
H3 = {f"minimax_h3_{route}{suffix}" for route in ("fl2va", "ref2va") for suffix in ("", "_pruned")}
QUALIFIED = LTX
RESUME = ("finalize", "preview")
INTENT = {"draft_mode", "draft_id", "draft_style", "delivery_crop", "output_filename", "client_id", "priority", "settings_version"}
_context = ContextVar("draft_execution", default=None)


def capability(model):
    experimental = model in H3 or model in os.getenv("WAN_GP_DRAFT_MODELS", "").split(",")
    return dict(version=1, supported=model in QUALIFIED, experimental=experimental,
                routes=["text_8_2"] if model in QUALIFIED else [],
                enabled=model in LTX | H3 and (experimental or model in QUALIFIED))


def unsupported(message):
    raise DraftError("draft_unsupported", message)


def dimensions(value):
    try:
        w, h = map(int, value.split("x"))
        if min(w, h) > 0 and max(w, h) <= 16384:
            return w, h
    except (TypeError, ValueError, AttributeError):
        pass
    unsupported("Choose a valid WIDTHxHEIGHT resolution.")


def check_crop(target, crop):
    if crop:
        w, h = dimensions(target)
        x, y = dimensions(crop)
        if x > w or y > h or x % 2 or y % 2:
            unsupported("Use an even delivery size within the final canvas.")


def preview_size(width, height):
    return "x".join(str(max(32, round(n / 64) * 32)) for n in (width, height))


def plan(settings):
    model = settings.get("model_type")
    phases = settings.get("guidance_phases", 2)
    mode = settings.get("draft_mode", "off")
    style = settings.get("draft_style", "")
    if style != "" and (mode != "finalize" or model not in H3 or style not in ("precise", "creative")):
        unsupported("Choose Precise or Creative only when finalising an H3 draft.")
    if mode == "off":
        if settings.get("draft_id"):
            unsupported("Select Finalise to use a draft ID.")
        return Plan(Mode.TWO if phases == 2 else Mode.SINGLE, model, settings.get("resolution"), "", 0, 0)
    if mode not in ("create", *RESUME) or (mode in RESUME) != bool(settings.get("draft_id")):
        unsupported("Create without an ID or finalise with an ID.")
    support = capability(model)
    if not support["enabled"]:
        unsupported("This model is not qualified for drafts. Use standard generation.")
    if phases != 2:
        unsupported("Draft requires a two-phase recipe.")
    if not support["experimental"] and (
        any(settings.get(k) for k in ("image_start", "image_end", "image_prompt_type", "video_prompt_type",
                                      "activated_loras", "custom_sigmas"))
        or settings.get("num_inference_steps", 8) != 8 or settings.get("num_inference_steps2", 3) not in (2, 3)
    ):
        unsupported("Use an untiled eight-step text draft without additional LoRAs, or choose standard generation.")
    unsupported_inputs = ("image_mask", "image_guide", "video_mask", "video_source", "custom_guide",
                          "postprocess_audio", "spatial_upsampling", "temporal_upsampling", "film_grain_intensity",
                          "audio_source", "hdr", "image_mode", "mode", "sliding_window_trim_first_frames")
    if "ref2va" not in model:
        unsupported_inputs += ("image_refs", "audio_guide", "audio_guide2", "audio_guide3", "video_guide", "video_guide2", "video_guide3")
    for key in unsupported_inputs:
        if settings.get(key):
            unsupported(f"Disable {key} or use standard generation.")
    if any(settings.get(k, 1) != 1 for k in ("batch_size", "repeat_generation")):
        unsupported("Use one take per draft task.")
    frames = settings.get("video_length")
    if not isinstance(frames, int) or frames < (17 if model in LTX else 5) or settings.get("duration_seconds", 0):
        unsupported("Choose a fixed video frame count.")
    from shared.utils.frame_scheduler import fit_video_length
    frames = fit_video_length(frames, 17, 8) if model in LTX else fit_video_length(frames, 107, 17, 5)
    if model in LTX and frames > (settings.get("sliding_window_size") or frames):
        unsupported("Use one window per draft.")
    w, h = dimensions(settings.get("resolution"))
    unit = 64 if model in LTX else 32
    if w % unit or h % unit:
        unsupported(f"Choose a two-phase canvas aligned to {unit} pixels.")
    check_crop(settings["resolution"], settings.get("delivery_crop"))
    low = preview_size(w, h)
    try:
        fps = float(settings.get("force_fps") or 24)
    except (ValueError, TypeError):
        unsupported("Select a fixed numeric frame rate.")
    if not math.isfinite(fps) or fps <= 0:
        unsupported("Select a positive frame rate.")
    return Plan(Mode(mode), model, settings["resolution"], low, frames, fps)


def cache_root(config):
    return Path(os.getenv("WAN_GP_DRAFT_DIR") or config.get("draft_cache_dir") or Path.home() / ".wangp" / "drafts").expanduser().resolve()


@lru_cache(maxsize=32)
def _store(root, workspace, owner, max_bytes, days):
    from .store import DraftStore
    store = DraftStore(root, workspace, owner, max_bytes=max_bytes, days=days)
    stopped = threading.Event()
    weakref.finalize(store, stopped.set)
    threading.Thread(target=_sweep_daily, args=(weakref.ref(store), stopped), daemon=True).start()
    return store


def _sweep_daily(ref, stopped):
    while not stopped.wait(86400):
        store = ref()
        if store is None:
            return
        try:
            store.sweep()
        except (DraftError, OSError) as exc:
            print(f"Draft cleanup failed: {exc}")
        finally:
            del store


def store_for(state, config, workspace_root, workspace_id=None):
    from shared.utils.workspace_storage import OUTPUT_KEYS, current_binding, output_config
    binding = current_binding(state)
    if binding:
        host, current = binding
        workspace_root = host.workspaces.root
        workspace_id = workspace_id or current
    root = cache_root(config)
    workspace_root = Path(workspace_root).resolve()
    outputs = output_config(config, binding=(host, workspace_id)) if binding else config
    for folder in [workspace_root, *(outputs.get(key) for key in OUTPUT_KEYS)]:
        if folder and (root.is_relative_to(Path(folder).resolve()) or Path(folder).resolve().is_relative_to(root)):
            unsupported("Choose a private draft cache outside output and workspace directories.")
    return _store(root, f"{workspace_root}:{workspace_id or 'standalone'}", getpass.getuser(),
                  int(config.get("draft_cache_bytes", 25_000_000_000)), int(config.get("draft_cache_days", 14)))


def request(draft_id, *, preview=False, draft_style="", output_filename="", delivery_crop="", return_media=False):
    return dict(draft_mode="preview" if preview else "finalize", draft_id=draft_id,
                draft_style=draft_style, output_filename=output_filename, delivery_crop=delivery_crop, _api={"return_media": return_media})


def intent(params):
    return {k: v for k, v in params.items() if k in INTENT}


def reserve(store, params):
    if set(params) - INTENT - {"state"}:
        unsupported("Finalise by ID only. The draft's generation settings are locked.")
    if not params.get("draft_id"):
        unsupported("Select a draft ID.")
    return store.reserve(params["draft_id"], allow_pending=params["draft_mode"] == "preview", manifest_only=True)


def resolve(reservation, params):
    settings = dict(reservation.recipe["settings"])
    settings.update(intent(params))
    plan(settings)
    if settings.get("draft_style"):
        from models.minimax_h3.draft_styles import final_settings
        settings.update(final_settings(settings["model_type"], settings["draft_style"]))
        settings["video_prompt_type"] = (settings.get("video_prompt_type") or "").replace("~", "")
    return settings


class QueuedDraft(dict):
    """Keep the lease outside the serializable queue, including when a task is dropped."""

    def __init__(self, task, reservation):
        super().__init__(task)
        self.release = weakref.finalize(self, reservation.close)


def queued_resume(task, state, get_store, build_task):
    workspace = task.get("workspace_id")
    reservation = reserve(get_store(state, workspace), task["params"])
    try:
        settings = resolve(reservation, task["params"])
        runtime = build_task(task["id"], dict(settings, state=state), task.get("plugin_data"))
        for field in ("workspace_id", "mcp_agent_id"):
            if task.get(field):
                runtime[field] = task[field]
        return QueuedDraft(runtime, reservation)
    except BaseException:
        reservation.close()
        raise


@lru_cache(maxsize=256)
def _digest(path, size, mtime, ctime, inode):
    sha = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def file_identities(files):
    result = {}
    for filename in files:
        path = Path(filename).resolve()
        try:
            stat = path.stat()
            result[str(path)] = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
        except OSError as exc:
            raise DraftError("draft_asset_changed", f"Restore {path.name} and retry.") from exc
    return result


def fingerprint(files):
    identities = file_identities(files)
    if isinstance(files, dict) and identities != files:
        raise DraftError("draft_asset_changed", "A loaded component changed on disk. Reload the model and retry.")
    try:
        return {path: _digest(path, *identity) for path, identity in identities.items()}
    except OSError as exc:
        raise DraftError("draft_asset_changed", "A checkpoint could not be read. Restore it and retry.") from exc


def verify_assets(recipe):
    actual = fingerprint(recipe["assets"].keys())
    for path, digest in actual.items():
        if digest != recipe["assets"][path]:
            raise DraftError("draft_asset_changed", f"Restore the saved version of {Path(path).name} and retry.")


class Execution:
    def __init__(self, store, settings, reservation, attachments):
        self.store, self.reservation = store, reservation
        self.plan = plan(settings)
        self.mode = self.plan.mode.value
        self.style = settings.get("draft_style", "")
        self.id = settings.get("draft_id")
        self.settings = {k: (None if k in attachments else v) for k, v in settings.items()
                         if k not in INTENT | {"state", "plugin_data"}}
        self.settings.update(client_id="", output_filename="")

    def dispatch(self, *, prompt, alt_prompt, seed, fps, frames, size, files, identity, windows):
        if windows != 1:
            unsupported("Drafts require exactly one window.")
        settings = self.settings
        settings.update(prompt=prompt, alt_prompt=alt_prompt, seed=seed, force_fps=str(fps),
                        video_length=frames, prompt_enhancer="", resolution=f"{size[1]}x{size[0]}")
        requested = self.plan.target_resolution
        self.plan = plan(dict(settings, draft_mode=self.mode, draft_id=self.id))
        identity = json.loads(json.dumps(identity))
        assets = fingerprint(files)
        if self.reservation:
            recipe = self.reservation.recipe
            if self.style:
                from models.minimax_h3.draft_styles import compatible
                valid = compatible(recipe, self.style, identity, assets)
            else:
                valid = identity == recipe["identity"] and assets == recipe["assets"]
            if not valid or self.plan.target_resolution != recipe["target_resolution"]:
                raise DraftError("draft_incompatible", "Restore the original model, LoRAs and runtime settings.")
        else:
            self.recipe = dict(model_type=self.plan.model_type, settings=settings, identity=identity, assets=assets,
                               requested_resolution=requested, target_resolution=self.plan.target_resolution,
                               preview_resolution=self.plan.preview_resolution)

    def stage(self, tensors, metadata):
        if self.id or self.mode != "create":
            unsupported("Only a single first pass can be saved.")
        self.reservation = self.store.stage(self.recipe, tensors, metadata, hold=True)
        self.id = self.reservation.id

    def restore(self):
        return self.reservation.load()

    def publish(self, path):
        if not self.id or not os.path.isfile(path) or not os.path.getsize(path):
            raise DraftError("draft_corrupt", "The output was not saved. Retry the job.")
        if self.mode == "finalize":
            self.store.link(self.id, path)
            info = None
        else:
            info = self.store.publish(self.id, path)
        return info


def current():
    return _context.get()


def generation(get_store, attachments):
    def decorate(function):
        @wraps(function)
        def run(task, send_cmd, **kwargs):
            mode = kwargs.get("draft_mode", "off")
            if mode == "off":
                if kwargs.get("draft_id") or kwargs.get("draft_style"):
                    unsupported("Specify Finalise with the draft ID.")
                return function(task, send_cmd, **kwargs)
            store = get_store(kwargs["state"])
            reservation = execution = None
            try:
                if mode in RESUME:
                    reservation = store.reserve(kwargs["draft_id"], allow_pending=mode == "preview")
                    kwargs = dict(resolve(reservation, kwargs), state=kwargs["state"], plugin_data=kwargs.get("plugin_data"))
                    verify_assets(reservation.recipe)
                execution = Execution(store, kwargs, reservation, attachments)
                token = _context.set(execution)
                try:
                    return function(task, send_cmd, **kwargs)
                finally:
                    _context.reset(token)
            finally:
                if execution and execution.mode == "create" and execution.id:
                    execution.reservation.close()
                if reservation:
                    reservation.close()
                if isinstance(task, QueuedDraft):
                    task.release()
        return run
    return decorate
