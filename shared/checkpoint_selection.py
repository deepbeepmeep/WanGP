# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Pure checkpoint decisions. Adapters own asset enumeration and capability probes.

Asset identities must be portable basenames or trusted registry keys, never paths or
URLs. A candidate's files include *all* required handler assets, not just weights.
No model, torch, MMGP, filesystem or network imports occur here.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import ntpath
import os
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence


class SelectionError(ValueError):
    def __init__(self, code: str, message: str, missing_files: Sequence[str] = ()):
        super().__init__(message)
        self.code = code
        self.missing_files = tuple(missing_files)


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(_freeze(v) for v in value)
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise ValueError("Snapshots accept JSON values only")


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value


def _asset(value: str) -> bool:
    return (isinstance(value, str) and bool(value) and value not in (".", "..")
            and not any(c in value for c in ("/", "\\", ":", "?", "#")))


@dataclass(frozen=True)
class SelectionRequest:
    requested_id: str
    eligible_member_ids: tuple[str, ...]
    origin: str = "ui"
    mode: str = "auto"  # auto, quality, memory, all
    exact_option: str | None = None
    exact_model_type: str | None = None
    quantization: str = "int8"
    dtype: str = "bf16"
    quantization_override: str | None = None
    config: Mapping[str, Any] = field(default_factory=dict)
    runtime_overrides: Mapping[str, Any] = field(default_factory=dict)
    profile: str | None = None
    prefer_downloaded: bool = False
    offline: bool = False

    def __post_init__(self):
        object.__setattr__(self, "eligible_member_ids", tuple(self.eligible_member_ids))
        for key in ("config", "runtime_overrides"):
            object.__setattr__(self, key, _freeze(getattr(self, key)))
        if self.mode not in ("auto", "quality", "memory", "all"):
            raise ValueError("Unknown selection mode")
        if self.dtype not in ("fp16", "bf16", "fp32"):
            raise ValueError("Supply the effective dtype, not an unresolved dtype policy")


@dataclass(frozen=True)
class CapabilitySnapshot:
    supported_encodings: Mapping[str, bool | None]
    capabilities: Mapping[str, bool | None] = field(default_factory=dict)
    installed_files: frozenset[str] = frozenset()
    file_index_known: bool = True
    revision: str = ""
    file_revision: str = ""
    device: str = ""
    backend: str = ""
    memory_profile: str | None = None
    fallback_paths: tuple[str, ...] = ()
    asset_revisions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        for key in ("supported_encodings", "capabilities", "asset_revisions"):
            object.__setattr__(self, key, _freeze(getattr(self, key)))
        object.__setattr__(self, "installed_files", frozenset(self.installed_files))
        object.__setattr__(self, "fallback_paths", tuple(self.fallback_paths))


@dataclass(frozen=True)
class CheckpointCandidate:
    group: str | None
    key: str
    model_type: str
    encoding: str
    components: Mapping[str, tuple[str, ...]]
    component_encodings: Mapping[str, str] = field(default_factory=dict)
    requires: tuple[str, ...] = ()
    fast_path_requires: tuple[str, ...] = ()
    config: Mapping[str, Any] = field(default_factory=dict)
    compatible_settings: Mapping[str, Any] = field(default_factory=dict)
    dtype: str | None = None
    quality_order: int | None = None
    memory_order: int | None = None
    resident_bytes: int | None = None
    memory_profile: str | None = None
    fallback_order: int | None = None
    declaration_index: int = 0
    original_default: bool = False
    preview_safe: bool = True
    asset_revisions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        for role, files in self.components.items():
            if isinstance(files, str) or not files or not all(_asset(f) for f in files):
                raise ValueError(f"{role}: supply a nonempty sequence of portable asset identities")
        if not self.components:
            raise ValueError("A candidate must include the complete required bundle")
        for key in ("components", "component_encodings", "config", "compatible_settings", "asset_revisions"):
            object.__setattr__(self, key, _freeze(getattr(self, key)))
        for key in ("requires", "fast_path_requires"):
            object.__setattr__(self, key, tuple(getattr(self, key)))

    @property
    def required_files(self) -> tuple[str, ...]:
        return tuple(sorted({f for files in self.components.values() for f in files}))


@dataclass(frozen=True)
class FileInspection:
    state: str
    missing_files: tuple[str, ...]


def inspect_checkpoint_files(candidate: CheckpointCandidate | ResolvedCheckpoint,
                             snapshot: CapabilitySnapshot) -> FileInspection:
    if not snapshot.file_index_known:
        return FileInspection("unknown", candidate.required_files)
    missing = tuple(f for f in candidate.required_files if f not in snapshot.installed_files)
    return FileInspection("complete" if not missing else
                          "missing" if len(missing) == len(candidate.required_files) else "partial", missing)


@dataclass(frozen=True)
class ResolvedCheckpoint:
    requested_id: str
    candidate: CheckpointCandidate
    quantization: str
    dtype: str
    config: Mapping[str, Any]
    profile: str | None
    missing_files: tuple[str, ...]
    reason_code: str
    reason: str
    warning: str | None
    capability_revision: str
    file_revision: str

    def __post_init__(self):
        object.__setattr__(self, "config", _freeze(self.config))
        object.__setattr__(self, "missing_files", tuple(self.missing_files))

    @property
    def model_type(self) -> str:
        return self.candidate.model_type

    @property
    def option_key(self) -> str:
        return self.candidate.key

    @property
    def required_files(self) -> tuple[str, ...]:
        return self.candidate.required_files


# Preference classes, not format detection. Legacy token detection is injected.
ENCODING_PREFERENCES = MappingProxyType({
    "bf16": "bf16", "fp16": "bf16", "int8": "int8",
    "int8_convrot": "int8", "fp8": "fp8", "fp8_e4m3fn": "fp8",
})


def _encoding_label(encoding: str) -> str:
    return {"int8_convrot": "INT8 ConvRot", "bf16": "BF16", "fp16": "FP16",
            "fp8": "FP8", "nvfp4": "NVFP4"}.get(encoding, encoding.upper())


def format_rank(encoding: str, mode: str, quantization: str) -> int:
    """Default format priority, lowest first; apply capability checks separately.

    Memory: supported native 4-bit, GGUF Q4/Q6/Q8, INT8, FP8, 16-bit.
    Quality: transformer preference, its INT8/FP8 substitute, then 16-bit.
    Explicit memory orders and comparable resident estimates take precedence.
    Auto/all retain their existing preference classes and fallback tie.
    Unknown formats sort after known formats; this is policy, not a measurement.
    """
    if mode not in ("auto", "all", "quality", "memory"):
        raise ValueError("Unknown selection mode")
    encoding = encoding.lower().replace("-", "_").replace(" ", "_")
    preference = quantization.lower() or "bf16"
    cls = ENCODING_PREFERENCES.get(encoding, encoding)
    if mode == "memory":
        if encoding in ("nvfp4", "nf4", "int4", "fp4", "w4a8"):
            return 0
        gguf = encoding.removeprefix("gguf_")
        for rank, family in enumerate(("q4", "q6", "q8"), 1):
            if gguf == family or gguf.startswith(family + "_"):
                return rank
        return {"int8": 4, "fp8": 5, "bf16": 6}.get(cls, 7)
    classes = {"int8": ("int8", "fp8"), "fp8": ("fp8", "int8"),
               "bf16": ("bf16",)}.get(preference, ())
    if mode == "quality":
        classes = (*classes, *(c for c in ("bf16", "int8", "fp8") if c not in classes))
    return classes.index(cls) if cls in classes else len(classes)


def _compatible(c: CheckpointCandidate, config: Mapping[str, Any], s: CapabilitySnapshot) -> bool:
    encodings = {c.encoding, *c.component_encodings.values()}
    return (c.preview_safe and all(s.supported_encodings.get(e) is True for e in encodings)
            and all(s.capabilities.get(r) is True for r in c.requires)
            and all(config.get(k) == v for k, v in c.compatible_settings.items()))


def resolve_checkpoint(request: SelectionRequest, candidates: Sequence[CheckpointCandidate],
                       capabilities: CapabilitySnapshot) -> ResolvedCheckpoint:
    """Rank only the caller's approved eligible domain; never discover siblings."""
    config = {**request.config, **request.runtime_overrides}
    domain = [c for c in candidates if c.model_type in request.eligible_member_ids
              and (c.group == request.requested_id or c.model_type == request.requested_id)]
    if request.origin in ("api", "cli", "legacy") or request.mode == "all":
        domain = [c for c in domain if c.model_type == request.requested_id]
    if request.exact_option is not None:
        domain = [c for c in domain if c.key == request.exact_option and
                  (request.exact_model_type is None or c.model_type == request.exact_model_type)]
        if len(domain) != 1:
            raise SelectionError("exact_unavailable", "Exact option is absent or ambiguous within its original ID")
    domain = [c for c in domain if _compatible(c, {**c.config, **config}, capabilities)]
    if not domain:
        raise SelectionError("incompatible", "No verified compatible bundle; retain ordinary entries")
    statuses = {(c.model_type, c.key): inspect_checkpoint_files(c, capabilities) for c in domain}
    if len(statuses) != len(domain):
        raise SelectionError("invalid_candidates", "Duplicate concrete option identity")
    complete = [c for c in domain if statuses[c.model_type, c.key].state == "complete"]
    if request.offline:
        if not complete:
            missing = sorted({f for c in domain for f in statuses[c.model_type, c.key].missing_files})
            raise SelectionError("offline_missing", "Checkpoint unavailable offline; restore required assets", missing)
        domain = complete
    local = (request.mode == "auto" and request.prefer_downloaded and complete
             and request.exact_option is None and request.quantization_override is None)
    if local:
        domain = complete
    preference = request.quantization_override if request.quantization_override is not None else request.quantization
    preference = preference or "bf16"
    classes = {"int8": ("int8", "fp8"), "fp8": ("fp8", "int8"), "bf16": ("bf16",)}.get(preference, ())
    if request.quantization_override is not None:
        domain = [c for c in domain if ENCODING_PREFERENCES.get(c.encoding, c.encoding) == preference]
        if not domain:
            raise SelectionError("override_incompatible", "No bundle supports the explicit quantisation override")
    quality_ranked = all(c.quality_order is not None for c in domain)
    memory_ranked = all(c.memory_order is not None for c in domain)
    memory_estimated = all(c.resident_bytes is not None and c.memory_profile is not None
                           and c.memory_profile == capabilities.memory_profile for c in domain)
    legacy_order = (request.mode == "all" or request.origin in ("api", "cli", "legacy"))
    legacy_quantized = [c for c in domain if ENCODING_PREFERENCES.get(c.encoding) in classes]
    if preference not in ("int8", "fp8"):
        legacy_quantized = []
    # The old algorithm filters dtype across both preferred quantisation classes
    # before taking their first token match. Grouped Auto intentionally ranks class first.
    legacy_dtype_matches = [c for c in legacy_quantized if c.dtype == request.dtype]
    legacy_quantized = legacy_dtype_matches or legacy_quantized

    def rank(c: CheckpointCandidate) -> tuple:
        if legacy_order:
            cls = ENCODING_PREFERENCES.get(c.encoding)
            priority = (classes.index(cls) if c in legacy_quantized else len(classes)) if legacy_quantized else 0
            return (priority, c.declaration_index, c.key, c.model_type)
        fallback = (c.fallback_order if c.fallback_order is not None else 10**9,
                    not c.original_default)
        if request.mode == "quality":
            primary = (format_rank(c.encoding, "quality", preference),
                       c.dtype is not None and c.dtype != request.dtype,
                       c.quality_order if quality_ranked else 0, *fallback)
        elif request.mode == "memory":
            primary = ((c.memory_order,) if memory_ranked else
                       (c.resident_bytes,) if memory_estimated else
                       (format_rank(c.encoding, "memory", preference), *fallback))
        else:
            cls = ENCODING_PREFERENCES.get(c.encoding, c.encoding)
            primary = (classes.index(cls) if cls in classes else len(classes),
                       c.dtype is not None and c.dtype != request.dtype, *fallback)
        fast = bool(c.fast_path_requires) and all(capabilities.capabilities.get(r) is True
                                                for r in c.fast_path_requires)
        return (*primary, not fast, statuses[c.model_type, c.key].state != "complete",
                c.declaration_index, c.key, c.model_type)

    chosen = min(domain, key=rank)
    files = statuses[chosen.model_type, chosen.key]
    preferred = ENCODING_PREFERENCES.get(chosen.encoding, chosen.encoding) == preference
    label, preference_label = _encoding_label(chosen.encoding), _encoding_label(preference)
    code = ("exact_override" if request.exact_option is not None or request.quantization_override is not None
            else "complete_local" if local else "quality_order" if request.mode == "quality"
            else "memory_order" if request.mode == "memory" else
            "preferred_format" if preferred else "compatible_fallback")
    warning = None
    if request.mode == "quality" and not quality_ranked and request.exact_option is None:
        warning = "Within-format quality is unranked; using format preference and supported defaults"
    elif request.mode == "quality" and not preferred and request.exact_option is None:
        warning = f"{preference_label} unavailable in the selected domain; using {label}"
    elif request.mode == "memory" and not (memory_ranked or memory_estimated):
        warning = "Memory estimate unavailable"
    elif not preferred and request.mode in ("auto", "all"):
        warning = f"{preference_label} unavailable in the selected domain; using {label}"
    reasons = {
        "exact_override": f"Manual selection: {label}.",
        "complete_local": f"Using downloaded {label}.",
        "quality_order": (f"{label} selected from Transformer Model Quantization for Highest Quality."
                          if preferred else
                          f"{label} selected for Highest Quality; {preference_label} is unavailable in the selected domain."),
        "memory_order": (f"{label} selected for lower memory using the supplied memory order."
                         if memory_ranked else
                         f"{label} selected for lower memory using comparable resident-memory estimates."
                         if memory_estimated else
                         f"{label} selected by the default memory format order; resident memory is not estimated."),
        "preferred_format": f"{label} selected from Transformer Model Quantization.",
        "compatible_fallback": f"Using compatible {label}; {preference_label} is unavailable.",
    }
    return ResolvedCheckpoint(request.requested_id, chosen,
                              ENCODING_PREFERENCES.get(chosen.encoding, chosen.encoding),
                              chosen.dtype or request.dtype, {**chosen.config, **config}, request.profile,
                              files.missing_files, code, reasons[code] +
                              (" Files required." if files.missing_files else ""), warning,
                              capabilities.revision, capabilities.file_revision)


def select_legacy_filename(choices: Sequence[str], quantization: str = "int8", dtype: str = "bf16",
                           tokens: Mapping[str, Sequence[str]] | None = None) -> str:
    """Frozen legacy token order. Inject MMGP tokens; no export/conversion logic here."""
    if not choices:
        return ""
    if len(choices) == 1:
        return choices[0]
    order = {"int8": ("int8", "fp8"), "fp8": ("fp8", "int8")}.get(quantization, ())
    tokens = tokens or {}
    selected = [name for q in order for token in tokens.get(q, ()) for name in choices
                if token in os.path.basename(name).lower()]
    dtype_str = "fp16" if dtype == "fp16" else "bf16"
    matching = [name for name in selected if dtype_str in os.path.basename(name)
                or dtype_str.upper() in os.path.basename(name)]
    return (matching or selected or choices)[0]


def legacy_model_filename(model_type: str, definitions: Mapping[str, Mapping[str, Any]],
                          quantization: str = "int8", dtype_policy: str = "", module_type=None,
                          submodel_no: int = 1, URLs=None, stack: Sequence[str] = (), model_def=None,
                          *, dtype_resolver: Callable[[str, str], str],
                          tokens: Mapping[str, Sequence[str]], module_resolver=None) -> str:
    """Pure legacy adapter; caller supplies resolved modules, dtype and MMGP tokens.

    Keep save_quantized/auto_quantize handling in the existing execution adapter.
    Unknown IDs and absent components return the legacy empty string.
    """
    if URLs is not None:
        pass
    elif module_type is not None:
        if isinstance(module_type, list):
            URLs = module_type
        else:
            name, sep, prop = module_type.rpartition("#")
            URLs = module_resolver(name if sep else module_type, prop if sep else "_list")
    else:
        key = "URLs" if submodel_no <= 1 else f"URLs{submodel_no}"
        definition = definitions.get(model_type) if model_def is None else model_def
        if definition is None:
            return ""
        URLs = definition.get(key, [])
        if isinstance(URLs, str):
            if len(stack) > 10:
                raise SelectionError("legacy_cycle", f"Circular Reference in Model {key} dependencies: {stack}")
            return legacy_model_filename(URLs, definitions, quantization, dtype_policy,
                                         submodel_no=submodel_no, stack=(*stack, URLs),
                                         dtype_resolver=dtype_resolver, tokens=tokens,
                                         module_resolver=module_resolver)
    choices = URLs if isinstance(URLs, list) else [URLs]
    if not choices:
        return ""
    return select_legacy_filename(choices, quantization, dtype_resolver(model_type, dtype_policy), tokens)


def validate_manifest(manifest: Mapping[str, Any], definitions: Mapping[str, Mapping[str, Any]],
                      *, strict: bool = True,
                      asset_keys: Mapping[str, Mapping[str, Sequence[str]]] | None = None) -> tuple[str, ...]:
    """Validate declarations without importing handlers.

    strict=True requires resolved model dictionaries, including inherited roles.
    strict=False accepts raw defaults (outer ``model`` objects too) and defers
    absent handler roles; it does NOT certify a group as ready to enumerate.
    asset_keys maps concrete ID -> component role -> trusted asset identities.
    The manifest contains selectors only, never new download locations.
    """
    errors: list[str] = []
    if not isinstance(manifest, Mapping) or type(manifest.get("version")) is not int or manifest["version"] != 1:
        return ("Unsupported manifest version",)
    if set(manifest) - {"version", "groups", "copyright"} or not isinstance(manifest.get("groups"), (list, tuple)):
        return ("Manifest requires only version, groups and optional copyright",)
    groups, members = set(), {}
    allowed = {"key", "model_type", "encoding", "components", "requires", "quality_order", "memory_order", "fallback_order"}
    for group in manifest["groups"]:
        if not isinstance(group, Mapping) or set(group) != {"group", "options"}:
            errors.append("Each group requires group and options only")
            continue
        name = group["group"]
        if not _asset(name) or name in groups:
            errors.append(f"Invalid or duplicate group: {name}")
            continue
        groups.add(name)
        if not isinstance(group["options"], (list, tuple)) or not group["options"]:
            errors.append(f"{name}: options must be a nonempty list")
            continue
        keys = set()
        for option in group["options"]:
            if not isinstance(option, Mapping) or set(option) - allowed or not {"key", "model_type", "encoding", "components"} <= set(option):
                errors.append(f"{name}: invalid option fields")
                continue
            key, model = option["key"], option["model_type"]
            if not all(_asset(v) for v in (key, model, option["encoding"])):
                errors.append(f"{name}: invalid option identity")
                continue
            if key in keys:
                errors.append(f"{name}: duplicate key {key}")
            keys.add(key)
            if model in members and members[model] != name:
                errors.append(f"{model}: membership declared in more than one group")
            members[model] = name
            for rank in ("quality_order", "memory_order", "fallback_order"):
                if rank in option and (type(option[rank]) is not int or option[rank] < 0):
                    errors.append(f"{name}/{key}: {rank} must be a nonnegative integer")
            requires = option.get("requires", [])
            if not isinstance(requires, (list, tuple)) or not all(_asset(r) for r in requires):
                errors.append(f"{name}/{key}: invalid capabilities")
            definition = definitions.get(model)
            if definition is None:
                errors.append(f"{name}/{key}: unknown model {model}")
                continue
            if not strict:
                definition = definition.get("model", definition)
            components = option["components"]
            if not isinstance(components, Mapping) or not components:
                errors.append(f"{name}/{key}: components must be nonempty")
                continue
            for role, selector in components.items():
                selectors = [selector] if isinstance(selector, str) else selector
                if not _asset(role) or not isinstance(selectors, (list, tuple)) or not selectors or not all(_asset(v) for v in selectors):
                    errors.append(f"{name}/{key}: invalid component selector")
                    continue
                source = definition.get(role)
                trusted = (asset_keys or {}).get(model, {}).get(role, ())
                if source is None and not trusted and not strict and role != "URLs":
                    continue
                # An unresolved string is an alias, never a download URL.
                seen = {model}
                while isinstance(source, str) and "://" not in source:
                    if source in seen or source not in definitions:
                        errors.append(f"{name}/{key}: unresolved or circular {role} alias")
                        source = []
                        break
                    seen.add(source)
                    target = definitions[source]
                    if not strict:
                        target = target.get("model", target)
                    source = target.get(role, [])
                locations = [source] if isinstance(source, str) else source or []
                if not isinstance(locations, (list, tuple)) or not all(isinstance(v, str) for v in locations):
                    errors.append(f"{name}/{key}: {role} requires resolved assets or trusted keys")
                    continue
                for selected in selectors:
                    count = sum(v.rsplit("/", 1)[-1] == selected for v in locations)
                    if selected in trusted:
                        continue
                    if count != 1:
                        errors.append(f"{name}/{key}: {role}/{selected} is missing or ambiguous")
    return tuple(errors)


def _portable(value: Any) -> None:
    """Reject private locations/secrets instead of silently losing replay settings."""
    if isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str) or any(t in k.lower() for t in ("password", "credential", "api_key", "secret", "access_token")):
                raise SelectionError("unsafe_record", "Replay settings contain a private field")
            _portable(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _portable(v)
    elif isinstance(value, str):
        if ntpath.isabs(value) or ntpath.splitdrive(value)[0] or "://" in value:
            raise SelectionError("unsafe_record", "Replay settings must use portable identities, not private paths or URLs")
    elif value is not None and type(value) not in (int, float, bool):
        raise SelectionError("invalid_record", "Replay settings must be JSON values")


def _recipe(c: CheckpointCandidate) -> dict[str, Any]:
    return {"group": c.group, "model_type": c.model_type, "option_key": c.key,
            "encoding": c.encoding, "components": _plain(c.components),
            "component_encodings": _plain(c.component_encodings),
            "candidate_config": _plain(c.config), "asset_revisions": _plain(c.asset_revisions)}


def serialize_checkpoint(decision: ResolvedCheckpoint) -> dict[str, Any]:
    """Optional metadata envelope; retain legacy model_type/model_filename too.

    No machine/device/file-index identifiers are included. Config must contain
    portable execution settings only; keep input media in the existing envelope.
    """
    record = {"version": 1, **_recipe(decision.candidate), "requested_id": decision.requested_id,
              "quantization": decision.quantization, "dtype": decision.dtype,
              "config": _plain(decision.config), "profile": decision.profile}
    _portable(record)
    # Reject NaN, infinity and non-JSON values even when supplied by an adapter.
    json.dumps(record, allow_nan=False)
    return record


def deserialize_checkpoint(record: Mapping[str, Any], candidates: Sequence[CheckpointCandidate]) -> ResolvedCheckpoint:
    """Match an untrusted record against current registry recipes without ranking."""
    if not isinstance(record, Mapping) or type(record.get("version")) is not int or record["version"] != 1:
        raise SelectionError("unsupported_version", "Exact replay version is unsupported; use the legacy path explicitly")
    required = {"version", "group", "model_type", "option_key", "encoding", "components",
                "component_encodings", "candidate_config", "asset_revisions", "requested_id",
                "quantization", "dtype", "config", "profile"}
    if set(record) != required or not isinstance(record.get("config"), Mapping):
        raise SelectionError("invalid_record", "Malformed exact replay record")
    if (not isinstance(record["requested_id"], str) or not record["requested_id"]
            or (record["profile"] is not None and not isinstance(record["profile"], str))):
        raise SelectionError("invalid_record", "Replay requires a requested identity and optional profile key")
    _portable(record)
    try:
        json.dumps(_plain(record), allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise SelectionError("invalid_record", "Malformed JSON replay record") from exc
    matches = [c for c in candidates if c.model_type == record["model_type"] and c.key == record["option_key"]]
    if len(matches) != 1:
        raise SelectionError("exact_unavailable", "Saved concrete checkpoint is absent or ambiguous")
    c = matches[0]
    if any(record[k] != v for k, v in _recipe(c).items()):
        raise SelectionError("recipe_changed", "Saved checkpoint assets, encodings or configuration changed")
    if record["dtype"] not in ("fp16", "bf16", "fp32") or (c.dtype and c.dtype != record["dtype"]):
        raise SelectionError("invalid_record", "Saved dtype is incompatible with this option")
    if record["quantization"] != ENCODING_PREFERENCES.get(c.encoding, c.encoding):
        raise SelectionError("invalid_record", "Saved quantisation conflicts with the concrete encoding")
    if not all(record["config"].get(k) == v for k, v in c.compatible_settings.items()):
        raise SelectionError("incompatible", "Saved execution settings are incompatible")
    return ResolvedCheckpoint(record["requested_id"], c, record["quantization"], record["dtype"],
                              record["config"], record["profile"], (), "exact_override",
                              f"Saved exact checkpoint: {_encoding_label(c.encoding)}.", None, "", "")


def replay_checkpoint(record: Mapping[str, Any], candidates: Sequence[CheckpointCandidate],
                      snapshot: CapabilitySnapshot, *, offline=True) -> ResolvedCheckpoint:
    """Restore the exact recipe and report missing files for an online download."""
    decision = deserialize_checkpoint(record, candidates)
    errors = []
    if not _compatible(decision.candidate, decision.config, snapshot):
        errors.append("Required backend, encoding or configuration support is unavailable or unknown")
    files = inspect_checkpoint_files(decision, snapshot)
    if offline and files.state != "complete":
        errors.append("Required assets unavailable: " + ", ".join(files.missing_files))
    for asset, revision in decision.candidate.asset_revisions.items():
        if snapshot.asset_revisions.get(asset) != revision:
            errors.append(f"Asset revision unavailable or changed: {asset}")
    if errors:
        raise SelectionError("replay_unavailable", ". ".join(errors), files.missing_files)
    return replace(decision, missing_files=files.missing_files, capability_revision=snapshot.revision,
                   file_revision=snapshot.file_revision)
