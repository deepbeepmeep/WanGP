# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Read-only adapter between registered model files and the checkpoint resolver."""
from pathlib import Path
import logging
import os

from shared import checkpoint_selection as selection, model_catalogue

MANIFEST = Path(__file__).with_name("checkpoint_options.json")
# Only these handlers have been audited for read-only configuration and asset queries.
PREVIEW_HANDLERS = {"models.flux3.flux3_handler", "models.ltx2.ltx2_handler", "models.minimax_h3.minimax_h3_handler",
                    "models.vidu_s3.vidu_s3_handler", "models.TTS.fish_audio.fish_audio_handler",
                    "models.TTS.nemotron_transcribe.nemotron_transcribe_handler", "models.wan.wan_handler"}


def validate_groups(manifest, registry, *, strict=True):
    errors = selection.validate_manifest(manifest, registry, strict=strict)
    if errors:
        return errors
    # The manifest selects one primary checkpoint. The handler owns the companion files.
    return tuple(f"{group['group']}/{item['key']}: expected one primary URLs basename"
                 for group in manifest["groups"] for item in group["options"]
                 if set(item["components"]) != {"URLs"} or not isinstance(item["components"]["URLs"], str))


def load_groups(registry, trusted):
    try:
        manifest = model_catalogue.read_policy(MANIFEST)
        errors = validate_groups(manifest, registry)
        if errors:
            raise ValueError(", ".join(errors))
    except (OSError, TypeError, ValueError) as error:
        logging.warning("Cannot use %s (%s). Keeping ordinary model choices.", MANIFEST, error)
        return {}
    return {option["model_type"]: group for group in manifest["groups"] for option in group["options"]
            if option["model_type"] in trusted and registry[option["model_type"]]["architecture"] in trusted}


def available_option(item, capabilities):
    return ((item["encoding"] in selection.ENCODING_PREFERENCES or capabilities.get(item["encoding"]) is True)
            and all(capabilities.get(key) is True for key in item.get("requires", ())))


def handler_files(handler, base, definition):
    from shared.utils.download import _download_relpath

    def names(filename):
        return [] if filename is None else [filename.rsplit("/", 1)[-1]]

    downloads = handler.query_model_files(names, base, definition.copy())
    for download in downloads if isinstance(downloads, list) else [downloads]:
        folders = download["sourceFolderList"]
        targets = download.get("targetFolderList") or [None] * len(folders)
        for folder, files, target in zip(folders, download["fileList"], targets):
            if not files:
                # The downloader checks a directory here. Its individual files are unknown offline.
                raise ValueError("No explicit inventory for " + folder)
            for name in files:
                yield _download_relpath(folder, name, target)


def inspect_assets(model_type, definition, handler, primary, quantization, encoder, dtype, deps, cache):
    """Use the loader's exact lookup rules, including nested encoder and handler directories."""
    from shared.utils import files_locator as fl

    components, installed = {}, set()

    def add(role, value, *, folder=None, path=False, lora=False):
        if not value:
            return
        filename = os.path.basename(value.split("|")[0])
        if path:
            filename = value.replace("\\", "/").replace("/", "|")
        components.setdefault(role, []).append(filename)
        key = (value, str(folder), path, lora)
        if key not in cache:
            if path:
                cache[key] = fl.locate_file(value, error_if_none=False) is not None
            elif lora:
                cache[key] = os.path.isfile(deps.get_lora_local_path(deps.get_lora_dir(model_type), value))
            else:
                lora_dir = deps.get_lora_dir(model_type) if "%lora_dir" in value else None
                cache[key] = fl.get_local_model_filename(value, extra_paths=folder, lora_dir=lora_dir) is not None
        if cache[key]:
            installed.add(filename)

    def prop(name):
        return deps.get_model_recursive_prop(model_type, name, return_list=True, model_def=definition)

    add("URLs", primary)
    if "URLs2" in definition:
        add("URLs2", deps.get_model_filename(model_type, quantization, dtype, submodel_no=2, model_def=definition))
    for module in prop("modules"):
        if isinstance(module, str):
            module = deps.get_model_recursive_prop(module, "modules", sub_prop_name="_list", return_list=True)
        if isinstance(module, dict):
            for name in ("URLs", "URLs2"):
                add("modules", deps.get_model_filename(model_type, quantization, dtype, URLs=module[name]))
        else:
            add("modules", deps.get_model_filename(model_type, quantization, dtype, module_type=module))
    if prop("text_encoder_URLs"):
        add("text_encoder_URLs", deps.get_model_filename(model_type, encoder, dtype, URLs=prop("text_encoder_URLs")),
            folder=definition.get("text_encoder_folder"))
    for value in prop("preload_URLs"):
        add("preload_URLs", value)
    vaes = definition.get("VAE_URLs", [])
    for value in [vaes] if isinstance(vaes, str) else vaes:
        add("VAE_URLs", value)
    for value in prop("loras"):
        add("loras", value, lora=True)
    for value in handler_files(handler, definition["architecture"], definition):
        add("handler", value, path=True)
    return components, installed


def choose(group, model_type, config, overrides, dtype, inspect, *, offline, option=None, record=None,
           config_id="", profile=None, capabilities=None):
    """Only verified options enter the domain. A missing hardware check is never affirmative."""
    preferences = model_catalogue.settings(config)
    capabilities = capabilities or {}
    encoder = overrides.get("text_encoder_quantization") or config.get("text_encoder_quantization", "int8")
    if record is not None:
        if not isinstance(record, dict) or record.get("version") != 1:
            raise ValueError("Unsupported checkpoint replay version. Clear the saved option to re-resolve.")
        if record.get("model_type") != model_type or not isinstance(record.get("config"), dict):
            raise ValueError("The saved checkpoint does not belong to this model.")
        dtype = record.get("dtype")
        encoder = record["config"].get("text_encoder_quantization")
        if encoder not in ("bf16", "int8") or dtype not in ("bf16", "fp16"):
            raise ValueError("Unsupported saved encoder precision or transformer dtype.")
        if overrides.get("text_encoder_quantization") not in (None, "", encoder):
            raise ValueError("The encoder override conflicts with the saved option. Clear the option first.")
    execution = {"text_encoder_quantization": encoder, "config": config_id or ""}
    candidates, installed, cache = [], set(), {}
    for index, item in enumerate(group["options"]):
        if item["model_type"] != model_type or not available_option(item, capabilities):
            continue
        encoding = item["encoding"]
        quantization = selection.ENCODING_PREFERENCES.get(encoding, encoding)
        assets, found = inspect(model_type, item, quantization, encoder, dtype, cache)
        installed.update(found)
        candidates.append(selection.CheckpointCandidate(
            group["group"], item["key"], model_type, encoding, assets,
            component_encodings={role: encoding for role in ("URLs", "URLs2") if role in assets},
            requires=tuple(item.get("requires", ())),
            config=execution, quality_order=item.get("quality_order"), memory_order=item.get("memory_order"),
            fallback_order=item.get("fallback_order"), declaration_index=index, original_default=index == 0))
    snapshot = selection.CapabilitySnapshot({c.encoding: True for c in candidates}, capabilities, frozenset(installed))
    if record is not None:
        saved = selection.replay_checkpoint(record, candidates, snapshot, offline=offline)
        if saved.config != execution:
            raise ValueError("The saved checkpoint configuration changed. Clear the option to re-resolve.")
        if saved.requested_id not in (group["group"], saved.model_type):
            raise ValueError("The saved checkpoint belongs to a different group.")
        if overrides.get("transformer_quantization") not in (None, "", saved.quantization):
            raise ValueError("The transformer override conflicts with the saved option. Clear the option first.")
        return saved, candidates, snapshot
    requested_id = model_type if preferences["model_variant_mode"] == "all" else group["group"]
    request = selection.SelectionRequest(requested_id, (model_type,), exact_option=option or None,
        quantization=config.get("transformer_quantization", "int8"), dtype=dtype,
        quantization_override=overrides.get("transformer_quantization") or None,
        config=execution, mode=preferences["model_variant_mode"], profile=profile,
        prefer_downloaded=preferences["prefer_downloaded_variants"], offline=offline)
    try:
        decision = selection.resolve_checkpoint(request, candidates, snapshot)
    except selection.SelectionError as error:
        if error.missing_files:
            raise ValueError(f"{error}. Missing " + ", ".join(error.missing_files)) from error
        raise
    return decision, candidates, snapshot
