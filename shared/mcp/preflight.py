# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Read-only preflight using the same request preparation as submission."""

import copy
import difflib
import json
import math
import re
import subprocess
import time
from pathlib import Path

from shared import extra_settings, media_process, resolutions
from shared.api import apply_media_flag_defaults, apply_video_length_duration
from shared.utils.frame_scheduler import fit_video_length, frames_from_seconds, has_slash_commands, normalize_frame_count
from shared.utils.virtual_media import strip_virtual_media_suffix
from shared.utils.svg_files import open_image


def task_settings(source):
    tasks = source.get("tasks", [source]) if isinstance(source, dict) else source
    return [task.get("params", task.get("settings", task)) for task in tasks]


def effective_settings(session, supplied):
    supplied = copy.deepcopy(supplied)
    model_type = supplied.get("model_type", supplied.get("base_model_type"))
    if session.get_model_def(model_type) is None:  # a model type merged into others (3D stage models + post-processors)
        model_type = session._ensure_runtime().module.convert_retired_model_type(supplied)
    model_def = session.get_model_def(model_type)
    from shared.deepy.model_downloads import for_session
    access = for_session(session)
    if access is not None:
        access.require(model_type)
    normalized = copy.deepcopy(supplied)
    apply_media_flag_defaults(normalized, model_def)
    apply_video_length_duration(normalized, model_def)
    effective = session.get_default_settings(model_type)
    effective.update(normalized)
    if "guidance_phases" in effective:
        effective["guidance_phases"], effective["video_prompt_type"] = resolutions.normalize_phase_2_tiling_selection(model_def, effective["guidance_phases"], effective.get("video_prompt_type", ""))
    return model_def, effective


def given_media(settings, explicit):
    """(role, resolved value, the reference the caller gave) for every media input of a task: a media id, a path, a part of either."""
    from .server import _MCP_MEDIA_SETTING_KEYS

    for role in sorted(_MCP_MEDIA_SETTING_KEYS & settings.keys()):
        value, given = settings[role], explicit.get(role)
        items, given = (value if isinstance(value, list) else [value]), (given if isinstance(given, list) else [given])
        for index, item in enumerate(items):
            if item:
                yield role, item, given[index] if index < len(given) and isinstance(given[index], str) else str(item)


def input_metadata(session, settings, explicit):
    """Each media input named by the reference the caller gave, with what a plan needs: size, rate, channels, the duration of its part."""
    from .server import _mcp_media_type
    from PIL import Image
    from shared.deepy.image_channels import upright_size
    from shared.utils.audio_video import _resolve_virtual_audio_segment
    from shared.utils.video_decode import resolve_media_binary

    result = []
    probe = resolve_media_binary("ffprobe")
    for role, item, given in given_media(settings, explicit):
        path = Path(strip_virtual_media_suffix(item))
        record = {"role": role, "ref": given, "media_type": _mcp_media_type(str(path))}
        if record["media_type"] == "image":
            with open_image(str(path)) as image:
                record.update(zip(("width", "height"), upright_size(image)))
        elif record["media_type"] in {"audio", "video"}:
            if probe:
                process = media_process.run([str(probe), "-v", "error", "-show_entries", "stream=codec_type,width,height,sample_rate,channels,avg_frame_rate:format=duration", "-of", "json", str(path)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
                if process.returncode:
                    record["metadata_unavailable"] = process.stderr[-500:]
                else:
                    probed = json.loads(process.stdout)
                    for stream in probed.get("streams", []):
                        if stream.get("codec_type") == "video" and "width" not in record:
                            numerator, _, denominator = str(stream.get("avg_frame_rate") or "0/1").partition("/")
                            record.update(width=stream.get("width"), height=stream.get("height"), **({"fps": round(float(numerator) / float(denominator), 3)} if float(denominator or 0) and float(numerator) else {}))
                        elif stream.get("codec_type") == "audio" and "sample_rate" not in record:
                            record.update(sample_rate=int(stream.get("sample_rate") or 0), channels=stream.get("channels"))
                    if (duration := (probed.get("format") or {}).get("duration")) not in (None, "N/A"):
                        _, part, _ = _resolve_virtual_audio_segment(str(item))  # a part (a view, |start_s=...) lasts from its start to its end
                        record["duration_s"] = round(part.get("to", float(duration)) - part.get("ss", 0.0), 3)
            else:
                record["metadata_unavailable"] = "ffprobe is not installed in this runtime; preflight will not download it."
        result.append(record)
    return result


def _planning_fps(effective, default):
    # Source-dependent selectors such as "auto" are not numerical frame rates.
    try:
        fps = float(effective.get("force_fps") or 0)
    except (TypeError, ValueError):
        return default
    return fps if math.isfinite(fps) and fps > 0 else default


def window_report(model_def, effective, fps, diagnostics, index, frames_maximum=None, names=None, *, validate_only=False):
    """Sliding windows of one video generation as WanGP plans them: frames, the pictures each window receives (named by the caller's
    references, names: resolved path -> reference) and, when there are several windows, the head of each one's prompt."""
    from shared.prompt_enhancer.images import window_contexts, window_plan
    from shared.utils import prompt_parser

    mode = effective.get("multi_prompts_gen_type", "")
    prompts = prompt_parser.split_prompt_units(effective["prompt"], mode)
    if "W" not in mode:
        prompts = prompts[:1]  # other modes start a new generation per prompt, each with this plan
    if validate_only and len(prompts) <= 1 and not has_slash_commands(prompts):
        return

    def media(key, flag, flags_key):
        value = effective.get(key) if flag in effective.get(flags_key, "") else None
        return [item for item in (value if isinstance(value, list) else [value]) if item]

    start, ends, refs = (media("image_start", "S", "image_prompt_type") or [None])[0], media("image_end", "E", "image_prompt_type"), media("image_refs", "I", "video_prompt_type")
    boundary_error = prompt_parser.validate_sliding_window_prompt_boundaries(prompts, mode, ends)
    if boundary_error:
        raise ValueError(f"{boundary_error} Nothing was submitted.")
    windows, expanded, window_size, default_overlap, discard = window_plan(prompts, effective, model_def, fps=fps, source_frames=0, has_start=start is not None)
    if "W" in mode and len(prompts) > len(windows):
        separator = "Blank lines" if mode == "PW" else "Line breaks"
        correction = ("Use single newlines within each window and a blank line only between complete windows." if mode == "PW" else
                      "In W mode each nonempty line starts a window. Use PW for multiline windows.")
        raise ValueError(f"{separator} created {len(prompts)} prompts but the video uses only {len(windows)}. "
                         f"The first unused prompt is number {len(windows) + 1}. {correction} "
                         "For one prompt use multi_prompts_gen_type='FG'. For more windows, specify their durations or increase video_length. Nothing was submitted.")
    if validate_only:
        return
    warning = ""
    if "W" in mode and len(prompts) < len(windows):
        warning = f"The prompt has {len(prompts)} window prompts for {len(windows)} planned windows. Extra windows reuse the last prompt."
    video_prompt_type = effective.get("video_prompt_type", "")
    contexts = window_contexts(windows, start, ends, refs, fps=fps, window_size=window_size, positions=effective.get("frames_positions", "") if "F" in video_prompt_type else "", reset_alignment="T" in video_prompt_type,
                               extract_from_window_start=model_def.get("extract_guide_from_window_start", False), discard_frames=discard, reuse_frames=default_overlap, main_reference="K" in video_prompt_type, picture_labels=model_def.get("prompt_enhancer_picture_labels", False))
    plan = [{"window": number, "generated_frames": window["frame_num"], "generated_seconds": round(window["frame_num"] / fps, 3), "new_frames": window["output_frames"], "seconds": round(window["output_frames"] / fps, 3), "overlap_frames": window["overlap_frames"],
             **({"new_shot": True} if window.get("new_shot") else {}), "pictures": [f"{label} ({(names or {}).get(str(image), Path(str(image)).name)})" for image, label in zip(context.images, context.labels)],
             **({"prompt": prompt[:100]} if len(windows) > 1 else {})}  # one window's prompt is the caller's own
            for number, (window, context, prompt) in enumerate(zip(windows, contexts, expanded), 1)]
    unused = len(ends) - sum(label.endswith("end image") for context in contexts for label in context.labels)
    if unused > 0:
        warning += f" {unused} of the {len(ends)} end images are assigned to no window."
    frames = sum(window["new_frames"] for window in plan)
    if frames_maximum and frames_maximum > default_overlap and len(plan) > (needed := 1 + math.ceil(max(0, frames - frames_maximum) / (frames_maximum - default_overlap))):
        warning += (f" {len(plan)} windows are planned where {needed} would cover {frames} frames at the model's {frames_maximum}-frame maximum: every window boundary is a transition."
                    " Fewer, longer windows usually flow better; where the model supports injected frames (frames_positions), they anchor intermediate moments without a new window.")
    if len(plan) > 1 and plan[-1]["new_frames"] < window_size // 4 and ("W" not in mode or len(prompts) < len(windows)):  # a window made by the length alone, for a few frames
        warning += (f" The last window generates {plan[-1]['generated_frames']} frames to add only {plan[-1]['new_frames']} new ones: video_length {frames - plan[-1]['new_frames']}"
                    f" ({round((frames - plan[-1]['new_frames']) / fps, 2)} s) needs one window fewer.")
    if warning.strip():
        diagnostics.append({"severity": "warning", "task": index, "message": warning.strip()})
    report = {"windows": plan, "total_frames": frames, "total_seconds": round(frames / fps, 3)}
    if frames != int(effective["video_length"]):
        report["note"] = f"The output follows this plan: each window is rounded to the model's frame steps, so the total differs from the requested {int(effective['video_length'])} frames."
    return report


def check_speech_length(model_def, effective, resolve_media):
    """A video driven by speech stops shortly after it, but WanGP first fits video_length to the model's frame steps: unless
    that rounding is ceil, a length set to the speech's own frame count can lose its last words."""
    audio_prompt_type = effective.get("audio_prompt_type", "")
    if not (effective.get("audio_guide") and effective.get("video_length")) or "A" not in audio_prompt_type or "F" in audio_prompt_type or model_def.get("video_length_not_limited_by_audio"):
        return
    from shared.utils.audio_video import _resolve_virtual_audio_segment, get_media_duration_and_audio_layouts

    source, part, _ = _resolve_virtual_audio_segment(resolve_media(effective["audio_guide"], "audio_guide"))  # a part of a file (|start_s=...) lasts from its start to its end
    duration = part.get("to", get_media_duration_and_audio_layouts(source)[0]) - part.get("ss", 0.0)
    force = str(effective.get("force_fps") or "")
    fps = float(force) if force.isdigit() else float(model_def.get("fps", 16))
    minimum, step, offset = model_def.get("frames_minimum", 5), model_def.get("latent_size", model_def.get("frames_steps", 4)), model_def.get("frames_offset", 1)
    frames, needed = fit_video_length(int(effective["video_length"]), minimum, step, offset), math.ceil(duration * fps)
    if frames < needed:
        raise ValueError(f"video_length {int(effective['video_length'])} makes {frames} frames ({frames / fps:.2f} s at {fps:g} fps), shorter than the {duration:.2f} s audio_guide: its last words would be cut."
                         f" Use video_length {normalize_frame_count(needed, minimum, step, offset)} or more (longer values stop shortly after the speech). Nothing was submitted.")


def validate_declared_settings(session, supplied, resolve_media=None):
    """Settings checks before submission; resolve_media(value, key) -> path enables the checks that read media inputs."""
    model_def, effective = effective_settings(session, supplied)
    # Direct generation can skip wangp_validate. The window count of a continuation depends on retained source frames.
    if (model_def.get("sliding_window") and not model_def.get("audio_only") and not effective.get("image_mode") and effective.get("video_length")
            and effective.get("multi_prompts_gen_type") in ("PW", "W") and not any(flag in (effective.get("image_prompt_type") or "") for flag in "VL")):
        fps = _planning_fps(effective, model_def.get("fps", 16))
        window_report(model_def, effective, fps, None, 0, validate_only=True)
    if resolve_media is not None:
        check_speech_length(model_def, effective, resolve_media)
    resolution = effective.get("resolution")
    if resolution and (not isinstance(resolution, str) or not re.fullmatch(r"[1-9]\d*x[1-9]\d*", resolution)):
        raise ValueError('resolution must be a positive "WIDTHxHEIGHT" string.')
    if resolution and not (model_def.get("audio_only") or model_def.get("mesh_outputs")):
        resolutions.validate_agent_resolution(model_def, resolution, effective.get("guidance_phases", 1), effective.get("video_prompt_type", ""))
    custom = effective.get("custom_settings") or {}
    definitions = []
    if model_def.get("custom_settings") or model_def.get("custom_guide"):
        module = session._ensure_runtime().module
        definitions = module.get_model_custom_settings(model_def)
        if model_def.get("custom_guide"):
            definitions = [*definitions, {**model_def["custom_guide"], "id": "custom_guide", "type": "file"}]
        definitions = [definition for definition in definitions if module.custom_setting_visible(definition, effective.get("video_prompt_type", ""), effective.get("audio_prompt_type", ""), effective.get("model_mode"))]
    error = extra_settings.validate_inputs(effective, {**model_def, "custom_settings": definitions})
    if error:
        raise ValueError(error)
    for definition in definitions:
        key = definition["id"]
        value = effective.get(key) if definition["type"] == "file" else custom.get(key, definition.get("default"))
        if definition.get("required") and value in (None, "", []):
            raise ValueError(f"{key} is required for the selected input mode.")
        if definition["type"] in {"int", "integer", "float", "number", "slider"}:
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"custom_settings.{key} must be finite.")
            error = extra_settings.validate_setting_value(key, value, definition["type"], definition.get("min"), definition.get("max"))
            if error:
                raise ValueError(error)
        choices = definition.get("choices")
        if choices and value is not None and value not in [choice[1] if isinstance(choice, (list, tuple)) else choice for choice in choices]:
            raise ValueError(f"custom_settings.{key} must be one of the model's declared choices.")
    refs = effective.get("image_refs") or []
    if isinstance(refs, str):
        raise ValueError(f'image_refs is a list of media ids or paths: ["{refs}"].')
    if model_def.get("one_image_ref_needed") and len(refs) != 1:
        raise ValueError("This model requires exactly one image_refs input.")
    if (model_def.get("at_least_one_image_ref_needed") or "I" in effective.get("video_prompt_type", "")) and not refs:
        raise ValueError("The selected model/input mode requires image_refs.")


def preflight(session, prepare_generation, prepare_postprocess, settings=None, media=None, process=None, parameters=None, detail="summary"):
    if detail not in {"summary", "full"}:
        raise ValueError("detail must be summary or full.")
    report = {"valid": False, "submitted": False, "checked_at": time.time(), "diagnostics": [], "tasks": [],
              "limitations": ["Snapshot only; submission validates again. No downloads, model loading, inference, GPU reservation or VRAM/runtime prediction.", "Queue state covers this WanGP instance, not GPU use by other processes.", "Requested dimensions/video describe normalized settings, not predicted output. Reference sizing, window scheduling, continuation and trimming can change the saved dimensions or duration; inspect completed media for actual values."]}
    config = session._ensure_runtime().module.server_config
    try:
        if settings is not None:
            if media is not None or process is not None or parameters is not None:
                raise ValueError("Supply settings for generation, or media + process + parameters for post-processing, not both.")
            prepared = prepare_generation(copy.deepcopy(settings))
            for index, (explicit, supplied) in enumerate(zip(task_settings(settings), task_settings(prepared))):
                if str(supplied.get("mode", "")).startswith("edit_"):
                    report["tasks"].append({"index": index, "mode": supplied["mode"], **({"settings": supplied} if detail == "full" else {}), "checks_unavailable": ["Use media + process preflight for processor-specific contracts."]})
                    continue
                model_def, effective = effective_settings(session, supplied)
                model_type = effective.get("model_type", effective.get("base_model_type"))
                declared = extra_settings.iter_defs(model_def, settings=effective)
                inactive = [key for key in explicit if key in declared and not declared[key].visible]
                if model_def.get("custom_settings"):
                    module = session._ensure_runtime().module
                    inactive += [f"custom_settings.{definition['id']}" for definition in module.get_model_custom_settings(model_def) if definition["id"] in (explicit.get("custom_settings") or {}) and not module.custom_setting_visible(definition, effective.get("video_prompt_type", ""), effective.get("audio_prompt_type", ""), effective.get("model_mode"))]
                schema = session.get_model_schema(model_type)["metadata"]
                task = {"index": index, "model_type": model_type, "settings": effective,
                        "sources": {key: "explicit" if explicit.get(key) is not None else "standing_default_or_inferred" if key in supplied else "model_default" for key in effective},
                        "inactive_settings": inactive, "media_inputs": schema.get("media_inputs", {}),
                        "availability": session.get_model_availability(model_type),
                        "checks_unavailable": ["Ancillary/optional processor downloads and model-specific inference checks are not covered by checkpoint availability.", "Settings copied from profiles/templates are explicit inputs; their original source cannot be inferred."]}
                task["inputs"] = input_metadata(session, supplied, explicit)
                names = {str(item): given for _, item, given in given_media(supplied, explicit)}
                given_roles = {role for role, _, _ in given_media(supplied, explicit) if explicit.get(role) is not None}  # their only change is the reference resolved to a file
                task["active_modes"] = {key: effective.get(key, "") for key in ("image_prompt_type", "video_prompt_type", "audio_prompt_type")}
                task["declared_limits"] = {key: schema[key] for key in ("frames_minimum", "frames_maximum", "frames_steps", "max_duration_seconds", "sliding_window") if schema.get(key) is not None}
                resolution = effective.get("resolution")
                if resolution and not (model_def.get("audio_only") or model_def.get("mesh_outputs")):
                    task["requested_dimensions"] = dict(zip(("width", "height"), map(int, resolution.split("x"))))
                    block = model_def.get("vae_block_size", 16)
                    assessment = resolutions.assess_resolution(model_def, resolution, effective.get("guidance_phases", 1), effective.get("video_prompt_type", ""))
                    task["resolution_assessment"] = assessment
                    if resolutions.parse_resolution(assessment["aligned"]) != resolutions.parse_resolution(resolution):
                        report["diagnostics"].append({"severity": "warning", "task": index, "message": f"resolution {resolution} is generated at {assessment['aligned']} (multiples of {block} pixels); start/end images and references are fitted to that size."})
                    canvas = dict(zip(("width", "height"), resolutions.parse_resolution(assessment["aligned"])))
                    fit = config.get("fit_canvas", 0)
                    task["sizing"] = {"multiple": block, "mode": {0: "pixel_budget", 1: "outer_box", 2: "crop"}[fit], "canvas_dimensions": canvas}
                    visuals = [item for item in task["inputs"] if item["media_type"] in {"image", "video"}]
                    if has_slash_commands([effective["prompt"]]) or effective.get("video_guide_outpainting", "#") not in ("", "#"):
                        task["checks_unavailable"].append("Initial dimensions with prompt scheduling or outpainting are resolved during generation.")
                    elif not visuals:
                        task["sizing"]["initial_dimensions"] = canvas.copy()
                    elif len(visuals) == 1 and visuals[0]["role"] == "image_start" and "S" in effective.get("image_prompt_type", "") or "K" in effective.get("video_prompt_type", "") and all(item["role"] == "image_refs" for item in visuals):
                        from shared.utils.utils import calculate_new_dimensions
                        source = visuals[0]  # the start image, or the first reference that K makes the main subject / landscape
                        limits = {key: model_def[key] for key in ("max_width", "max_height") if "K" in effective.get("video_prompt_type", "") and model_def.get(key) is not None}
                        height, width = calculate_new_dimensions(canvas["height"], canvas["width"], source["height"], source["width"], fit, block_size=block, **limits)
                        task["sizing"]["initial_dimensions"] = {"width": width, "height": height}
                        task["sizing"]["dimensions_from"] = source["role"] if source["role"] == "image_start" else "image_refs[0] (video_prompt_type K: the first reference sets the canvas; use I to keep the requested resolution)"
                    else:
                        task["checks_unavailable"].append("Initial dimensions depend on reference/control inputs and are resolved during generation.")
                    task["sizing"]["scope"] = "Initial canvas/input sizing, before model-specific processing or optional upscaling; later windows may use other inputs."
                fps = _planning_fps(effective, schema.get("fps"))
                if fps and "max_duration_seconds" in schema:
                    task["declared_limits"]["frames_maximum"] = frames_from_seconds(schema["max_duration_seconds"], fps, model_def)
                if effective.get("video_length") and fps and not (model_def.get("audio_only") or model_def.get("image_outputs") or model_def.get("mesh_outputs")):
                    task["requested_video"] = {"frames": int(effective["video_length"]), "fps": float(fps), "duration_seconds": round(int(effective["video_length"]) / float(fps), 3)}
                    if "max_duration_seconds" in schema and task["requested_video"]["frames"] > task["declared_limits"]["frames_maximum"]:
                        report["diagnostics"].append({"severity": "warning", "task": index, "message": f"Requested video exceeds the model's {schema['max_duration_seconds']:g}-second maximum ({task['declared_limits']['frames_maximum']} frames at {fps:g} fps)."})
                    if model_def.get("sliding_window") and effective.get("image_mode", 0) == 0:
                        if any(flag in effective.get("image_prompt_type", "") for flag in "VL"):
                            task["checks_unavailable"].append("The window plan of a continued video depends on its retained source frames and is resolved during generation.")
                        else:
                            task["window_plan"] = window_report(model_def, effective, float(fps), report["diagnostics"], index, schema.get("frames_maximum"), names)
                if model_def.get("audio_only") and effective.get("duration_seconds"):
                    task["target_audio_duration_seconds"] = effective["duration_seconds"]
                selected = effective.get("activated_loras") or []
                if selected:
                    available = session.list_loras(model_type)
                    module = session._ensure_runtime().module
                    local_loras = {Path(name) for name in available["loras"]}
                    missing, downloadable = [], []
                    for name in selected:
                        path = Path(module.get_lora_local_path(None, name))
                        if path in local_loras or (path.is_absolute() and path.is_file()):
                            continue
                        if available["supported"] and name.startswith(("http:", "https:")):
                            downloadable.append(name)
                        else:
                            missing.append(name)
                    task["missing_loras"] = missing
                    if task["missing_loras"]:
                        report["diagnostics"].append({"severity": "error", "task": index, "message": f"LoRAs not found in this model's catalog: {task['missing_loras']}"})
                    if downloadable:
                        task["downloadable_loras"] = downloadable
                        installed = sorted({Path(name).name for name in available["loras"]})
                        close = {Path(name).name: match[0] for name in downloadable if (match := difflib.get_close_matches(Path(name).name, installed, n=1, cutoff=0.85))}
                        hint = f" Close installed names, possibly mistyped: {close}." if close else ""
                        report["diagnostics"].append({"severity": "warning", "task": index, "message": f"LoRAs are not installed locally; execution will attempt to download them. Remote availability was not checked: {downloadable}.{hint}"})
                if detail == "summary":
                    task.pop("settings")
                    task.pop("sources")
                    # Show normalization and injected defaults, not a second copy of the request.
                    task["adjustments"] = {key: value for key, value in effective.items() if (key in supplied or key in task["active_modes"] and value) and explicit.get(key) != value and key not in inactive and key not in given_roles}
                    resolved_text = {key: len(task["adjustments"].pop(key)) for key in ("prompt", "alt_prompt", "negative_prompt") if isinstance(task["adjustments"].get(key), str)}
                    if resolved_text:
                        task["resolved_text_lengths"] = resolved_text
                    if "custom_settings" in task["adjustments"]:
                        task["adjustments"]["custom_settings"] = {key: value for key, value in task["adjustments"]["custom_settings"].items() if f"custom_settings.{key}" not in inactive}
                    task["media_inputs"] = {kind: inputs if kind == "custom_file" else {key: value for key, value in inputs.items() if value} for kind, inputs in task["media_inputs"].items() if any(inputs.values())}
                    task["active_modes"] = {key: value for key, value in task["active_modes"].items() if value}
                    task["availability"] = {key: task["availability"][key] for key in ("status", "available")}
                    if "sizing" in task:  # the report's limitations say what sizing does not predict
                        task["sizing"].pop("scope")
                report["tasks"].append(task)
                if not task["availability"]["available"]:
                    report["diagnostics"].append({"severity": "warning", "task": index, "message": "Model checkpoint availability is partial or missing; execution may require downloads."})
        else:
            if not media or not process:
                raise ValueError("Provide settings, or both media and process with optional parameters.")
            from .server import _is_media_id
            task, details = prepare_postprocess(media_id=media if _is_media_id(media) else None, path=None if _is_media_id(media) else media, process=process, parameters=parameters)
            report["tasks"].append({**details, **({"settings": task} if detail == "full" else {}), "checks_unavailable": ["Processor weight/download availability and runtime memory requirements."]})
        if detail == "summary" and len(report["tasks"]) > 1:  # a batch: what every task shares is said once, not once per task
            first, others = report["tasks"][0], report["tasks"][1:]
            shared = [key for key in first if key != "index" and all(key in task and task[key] == first[key] for task in others)]
            if shared:
                report["every_task"] = {key: first[key] for key in shared}
                for task in report["tasks"]:
                    for key in shared:
                        task.pop(key)
        report["valid"] = not any(item["severity"] == "error" for item in report["diagnostics"])
    except (ValueError, TypeError, KeyError, OSError, subprocess.TimeoutExpired) as exc:
        report["diagnostics"].append({"severity": "error", "message": str(exc)})
    report["queue"] = session.list_queue()
    if detail == "summary":
        report["queue"] = {key: value for key, value in report["queue"].items() if key.endswith("_count")}
    report["runtime_config"] = {key: config[key] for key in ("transformer_quantization", "q4_preference", "text_encoder_quantization", "mixed_precision", "vae_precision", "profile", "attention_mode") if key in config}
    return report
