# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Editorial catalogue policy. Importing this module has no runtime dependencies."""

import json
import logging
from pathlib import Path
import re

DEFAULTS = dict(model_catalogue_level=0, filter_builtin_profiles=False,
                highlight_recommended=False, model_variant_mode="all",
                prefer_downloaded_variants=False)
FRESH_DEFAULTS = dict(model_catalogue_level=2, filter_builtin_profiles=True,
                      highlight_recommended=True, model_variant_mode="auto",
                      prefer_downloaded_variants=True)
POLICY_PATH = Path(__file__).with_suffix(".json")
_snapshot = None
_warnings = set()


def _warn(message):
    if message not in _warnings:
        _warnings.add(message)
        logging.getLogger(__name__).warning(message)


def settings(config):
    """Return five normalized values without mutating an existing configuration."""
    result = DEFAULTS.copy()
    for key, default in DEFAULTS.items():
        if key not in config:
            continue
        value = config[key]
        valid = type(value) is type(default)
        if key == "model_catalogue_level":
            valid = valid and value in (0, 2, 3)
        elif key == "model_variant_mode":
            valid = valid and value in ("all", "auto", "quality", "memory")
        if valid:
            result[key] = value
        else:
            _warn(f"Invalid catalogue setting {key}; use {default!r} or a supported value in your config.")
    return result


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_policy(path):
    """Read strict JSON, including duplicate-key and non-finite-number rejection."""
    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")
    with open(path, encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=_unique_object, parse_constant=invalid_constant)


def _profile_key(key):
    return (isinstance(key, str) and "\\" not in key and ":" not in key
            and not any(ord(c) < 32 for c in key)
            and not key.startswith("/") and key.endswith(".json")
            and len(key.split("/")) >= 2
            and all(part not in ("", ".", "..") for part in key.split("/")))


def validate_policy(policy, model_ids, profile_keys):
    """Validate against complete trusted inventories; raise ValueError with the bad key."""
    def require(condition, key):
        if not condition:
            raise ValueError(f"Invalid catalogue policy: {key}")
    require(isinstance(policy, dict), "root")
    require(not set(policy) - {"schema_version", "models", "profiles", "tasks", "recommendation_seed"}, "root fields")
    require(type(policy.get("schema_version")) is int and policy["schema_version"] == 1, "schema_version")
    tasks = policy.get("tasks", {})
    require(isinstance(tasks, dict), "tasks")
    for task, label in tasks.items():
        require(isinstance(task, str) and re.fullmatch(r"[a-z][a-z0-9_]*", task)
                and isinstance(label, str) and bool(label.strip()), f"tasks/{task}")
    model_ids = set(model_ids)
    for section, inventory in (("models", model_ids), ("profiles", set(profile_keys))):
        entries = policy.get(section, {})
        require(isinstance(entries, dict), section)
        recommended_tasks = set()
        for key, entry in entries.items():
            require(isinstance(key, str) and key in inventory
                    and (section != "profiles" or _profile_key(key)), f"{section}/{key}")
            require(isinstance(entry, dict) and not set(entry) - {"legacy_level", "superseded_by", "recommended_for"}, key)
            require(type(entry.get("legacy_level", 0)) is int and entry.get("legacy_level", 0) in range(4), key + "/legacy_level")
            target = entry.get("superseded_by")
            if "superseded_by" in entry:
                require(isinstance(target, str) and target in inventory
                        and (section != "profiles" or _profile_key(target)), key + "/superseded_by")
            picks = entry.get("recommended_for", [])
            require(isinstance(picks, list) and all(isinstance(t, str) and t in tasks for t in picks), key + "/recommended_for")
            require(len(set(picks)) == len(picks), key + "/recommended_for duplicates")
            require(not recommended_tasks.intersection(picks), key + "/conflicting recommendations")
            recommended_tasks.update(picks)
        for key in entries:
            seen = set()
            current = key
            while current in entries:
                require(current not in seen, key + "/replacement cycle")
                seen.add(current)
                current = entries[current].get("superseded_by")
    seed = policy.get("recommendation_seed", [])
    require(isinstance(seed, list), "recommendation_seed")
    seen = set()
    for pick in seed:
        require(isinstance(pick, dict) and set(pick) == {"task", "model_id", "status"}, "recommendation_seed entry")
        task, model_id = pick["task"], pick["model_id"]
        require(isinstance(task, str) and task in tasks and task not in seen, "recommendation_seed/task")
        require(isinstance(model_id, str) and model_id in model_ids, f"recommendation_seed/{task}/model_id")
        require(pick["status"] in ("Pilot", "Review"), f"recommendation_seed/{task}/status")
        seen.add(task)


def _inventories():
    root = Path(__file__).resolve().parent.parent
    return ({p.stem for p in (root / "defaults").glob("*.json")},
            {p.relative_to(root / "profiles").as_posix() for p in (root / "profiles").rglob("*.json")})


def reload_policy():
    """Publish a valid snapshot atomically; retain the last good one on failure."""
    global _snapshot
    try:
        candidate = read_policy(POLICY_PATH)
        validate_policy(candidate, *_inventories())
    except (OSError, ValueError, TypeError) as error:
        _warn(f"Cannot load catalogue policy {POLICY_PATH}: {error}. Fix the policy and refresh; retaining previous policy.")
        if _snapshot is None:
            _snapshot = {"schema_version": 1, "models": {}, "profiles": {}}
    else:
        _snapshot = candidate


def _cached_policy():
    """Internal read-only snapshot; presentation helpers must never mutate it."""
    if _snapshot is None:
        reload_policy()
    return _snapshot


def visible_ids(ids, config, builtin_ids):
    level = settings(config)["model_catalogue_level"]
    entries = _cached_policy().get("models", {})
    return [key for key in ids if key not in builtin_ids or level == 0
            or entries.get(key, {}).get("legacy_level", 0) == 0
            or entries[key]["legacy_level"] > level]


def recommended_ids(config, builtin_ids):
    if not settings(config)["highlight_recommended"]:
        return set()
    return {mid for mid, entry in _cached_policy().get("models", {}).items()
            if mid in builtin_ids and entry.get("recommended_for")}


def recommended_tasks(model_id, builtin_ids):
    """Task descriptions are part of the read-only API, independent of UI highlighting."""
    if model_id not in builtin_ids:
        return []
    policy = _cached_policy()
    return [policy["tasks"][task] for task in policy.get("models", {}).get(model_id, {}).get("recommended_for", [])]


def profile_key(path, root="profiles"):
    """Return the exact trusted relative key, or None for an external/unsafe path."""
    path = Path(path)
    if ".." in path.parts:
        return None
    try:
        key = path.resolve().relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return None
    return key if _profile_key(key) else None


def profile_choices(paths, config, trusted=True):
    """Project discovered files to labels and unchanged application values."""
    config = settings(config)
    policy = _cached_policy()
    choices = []
    for path in paths:
        key = profile_key(path) if trusted else None
        entry = policy.get("profiles", {}).get(key, {})
        label = Path(path).stem
        protected = "reset" in label.lower() or "vanilla" in label.lower() or "native" in label.lower()
        level, legacy = config["model_catalogue_level"], entry.get("legacy_level", 0)
        if not protected and config["filter_builtin_profiles"] and level and legacy and legacy <= level:
            continue
        if config["highlight_recommended"] and entry.get("recommended_for"):
            label += " ★"
        choices.append((label, path))
    return choices
