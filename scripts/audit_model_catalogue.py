# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Read-only model catalogue audit and inventory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared import checkpoint_runtime, model_catalogue


def _load_json(path):
    return model_catalogue.read_policy(path)


def _model_data(definition):
    return definition.get("model", definition) if isinstance(definition, dict) else {}


def _filenames(value):
    """Return literal basenames from URL-shaped definition values."""
    values = value if isinstance(value, list) else [value]
    return {str(item).rsplit("/", 1)[-1] for item in values
            if isinstance(item, str) and item and "://" in item}


def _alias_cycles(models):
    graph = {model_id: data.get("URLs") for model_id, definition in models.items()
             if isinstance((data := _model_data(definition)).get("URLs"), str)
             and data.get("URLs") in models}
    cycles, visited = set(), set()
    for start in graph:
        trail, positions, current = [], {}, start
        while current in graph and current not in visited:
            if current in positions:
                cycles.add(tuple(trail[positions[current]:]))
                break
            positions[current] = len(trail)
            trail.append(current)
            current = graph[current]
        visited.update(trail)
    return [list(cycle) for cycle in sorted(cycles)]


def audit():
    # Legacy model definitions can contain duplicate settings; use the runtime's
    # last-value JSON behavior while keeping policy and manifest strict.
    models = {path.stem: json.loads(path.read_text(encoding="utf-8"))
              for path in (ROOT / "defaults").glob("*.json")}
    policy = _load_json(model_catalogue.POLICY_PATH)
    manifest = _load_json(ROOT / "shared" / "checkpoint_options.json")
    model_entries, profile_entries = policy.get("models", {}), policy.get("profiles", {})
    profile_paths = {p.relative_to(ROOT / "profiles").as_posix()
                     for p in (ROOT / "profiles").rglob("*.json")}
    errors = []
    try:
        model_catalogue.validate_policy(policy, models, profile_paths)
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    errors.extend(checkpoint_runtime.validate_groups(manifest, models, strict=False))

    upstream_hidden = sorted(model_id for model_id, definition in models.items()
                              if _model_data(definition).get("visible") is False)
    eligible_ids = set(models) - set(upstream_hidden)
    unclassified = sorted(eligible_ids - set(model_entries))
    all_groups = {g.get("group"): g for g in manifest.get("groups", []) if isinstance(g, dict)}
    group_membership = {}
    for group, declaration in all_groups.items():
        for option in declaration.get("options", []):
            group_membership.setdefault(option.get("model_type"), []).append(group)

    replacement_aliases = []
    for section, entries in (("models", model_entries), ("profiles", profile_entries)):
        for source, record in entries.items():
            target = record.get("superseded_by")
            if target is not None:
                replacement_aliases.append({"section": section, "source": source,
                                            "target": target,
                                            "cycle": _replacement_cycle(source, entries)})

    levels = {str(level): sum(entry.get("legacy_level", 0) == level
                              for entry in model_entries.values()) for level in range(4)}
    effective_visible = {str(level): sum(
        model_id not in model_entries
        or model_entries[model_id].get("legacy_level", 0) == 0
        or model_entries[model_id].get("legacy_level", 0) > level
        for model_id in eligible_ids) for level in (0, 2, 3)}

    seed = policy.get("recommendation_seed", [])
    seeded_tasks = {item.get("task") for item in seed if isinstance(item, dict)}
    task_models = {task: sorted(model_id for model_id, entry in model_entries.items()
                                if task in entry.get("recommended_for", []))
                   for task in policy.get("tasks", {})}
    seed_by_task = {item["task"]: item["model_id"] for item in seed if isinstance(item, dict)
                    and isinstance(item.get("task"), str) and isinstance(item.get("model_id"), str)}
    empty_tasks = sorted(task for task, ids in task_models.items()
                         if not ids and task not in seed_by_task)

    groups = []
    for name, declaration in sorted(all_groups.items()):
        members = [option.get("model_type") for option in declaration.get("options", [])]
        groups.append({"group": name, "members": members,
                       "levels": {member: model_entries.get(member, {}).get("legacy_level", 0)
                                  for member in members}})

    stale_profile_targets = sorted({entry["superseded_by"] for entry in profile_entries.values()
                                    if entry.get("superseded_by") is not None
                                    and entry["superseded_by"] not in profile_paths})
    baseline_path = ROOT / "tests" / "catalogue" / "baseline.json"
    baseline = _load_json(baseline_path) if baseline_path.exists() else {}
    baseline_eligible = set(baseline.get("eligible_model_ids", []))
    filenames = {}
    url_counts = {"URLs": 0, "URLs2": 0}
    module_refs = []
    for model_id, definition in models.items():
        data = _model_data(definition)
        for field in ("URLs", "URLs2"):
            value = data.get(field)
            if isinstance(value, list) and len(value) > 1:
                url_counts[field] += 1
            for name in _filenames(value):
                filenames.setdefault(name, []).append(model_id)
        for key, value in data.items():
            if "module" in key.lower() and value:
                module_refs.append({"model_id": model_id, "field": key, "value": value})
    filename_siblings = [{"filename": filename, "model_ids": sorted(ids)}
                         for filename, ids in sorted(filenames.items()) if len(set(ids)) > 1]
    alias_count = sum(isinstance(_model_data(value).get("URLs"), str) for value in models.values())
    cycles = _alias_cycles(models)
    cycle_members = {member for cycle in cycles for member in cycle}
    definition_aliases = [{"model_id": model_id, "target": _model_data(definition).get("URLs"),
                           "cycle": model_id in cycle_members}
                          for model_id, definition in sorted(models.items())
                          if isinstance(_model_data(definition).get("URLs"), str)]
    tier_groups = {}
    for tier in range(4):
        tier_groups[str(tier)] = sum(entry.get("legacy_level", 0) == tier
                                     for entry in model_entries.values())

    profile_directories = {}
    for key, entry in profile_entries.items():
        directory = key.rsplit("/", 1)[0]
        counts = profile_directories.setdefault(directory, {"all": 0, "recommended": 0,
                                                             "essentials": 0})
        counts["all"] += 1
        level = entry.get("legacy_level", 0)
        counts["recommended"] += level == 0 or level > 2
        counts["essentials"] += level == 0 or level > 3
    seed_valid = sum(item.get("task") in policy.get("tasks", {})
                     and item.get("model_id") in eligible_ids for item in seed
                     if isinstance(item, dict))

    return {"valid": not errors, "errors": errors,
            "inventory": {"model_definitions": len(models), "eligible_definitions": len(eligible_ids),
                          "upstream_hidden": upstream_hidden, "upstream_hidden_count": len(upstream_hidden),
                          "classified": len(eligible_ids) - len(unclassified),
                          "unclassified": unclassified, "unclassified_count": len(unclassified),
                          "added_since_baseline": sorted(eligible_ids - baseline_eligible) if baseline else [],
                          "removed_since_baseline": sorted(baseline_eligible - eligible_ids) if baseline else [],
                          "profile_definitions": len(profile_paths), "profile_entries": len(profile_entries),
                          "profile_level_counts": {str(level): sum(
                              entry.get("legacy_level", 0) == level for entry in profile_entries.values())
                              for level in range(4)},
                          "profile_directories": profile_directories,
                          "stale_profile_targets": stale_profile_targets,
                          "multi_url_definitions": url_counts, "urls2_definitions": sum(
                              isinstance(_model_data(value).get("URLs2"), (str, list))
                              and bool(_model_data(value).get("URLs2")) for value in models.values()),
                          "module_references": module_refs, "module_reference_count": len(module_refs),
                          "alias_count": alias_count, "definition_aliases": definition_aliases,
                          "alias_cycles": cycles,
                          "filename_siblings": filename_siblings},
            "coverage": {"legacy_level_counts": levels, "effective_visible_counts": effective_visible,
                         "task_model_ids": task_models, "seed_task_model_ids": seed_by_task,
                         "covered_seed_tasks": len(seeded_tasks), "seed_task_count": len(seed),
                         "valid_seed_entries": seed_valid,
                         "seed_primary_model_count": len({item.get("model_id") for item in seed
                                                           if isinstance(item, dict)}),
                         "empty_tasks": empty_tasks},
            "groups": groups, "group_membership": group_membership,
            "replacement_aliases": replacement_aliases}


def _replacement_cycle(source, entries):
    seen, current = set(), source
    while current in entries:
        if current in seen:
            return True
        seen.add(current)
        current = entries[current].get("superseded_by")
        if current is None:
            break
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="exit nonzero on invalid policy or manifest")
    parser.add_argument("--inventory", action="store_true", help="include inventory and coverage details")
    parser.add_argument("--format", choices=("human", "json"), default="human")
    args = parser.parse_args(argv)
    result = audit()
    if args.format == "json":
        print(json.dumps(result if args.inventory else {"valid": result["valid"], "errors": result["errors"]},
                         indent=2, sort_keys=True))
    else:
        print(f"Catalogue audit: {'PASS' if result['valid'] else 'FAIL'}")
        print("Errors: " + ("; ".join(result["errors"]) if result["errors"] else "none"))
        if args.inventory:
            inv, cov = result["inventory"], result["coverage"]
            print(f"Definitions: {inv['model_definitions']} total; {inv['eligible_definitions']} eligible; "
                  f"{inv['upstream_hidden_count']} upstream hidden; {inv['unclassified_count']} unclassified")
            print(f"Profiles: {inv['profile_definitions']} files; {inv['profile_entries']} classified; "
                  f"stale targets: {len(inv['stale_profile_targets'])}")
            for directory, counts in sorted(inv["profile_directories"].items()):
                print(f"  {directory}: {counts['all']}/{counts['recommended']}/{counts['essentials']}")
            print("Effective visible counts: " + ", ".join(
                f"level {key}: {value}" for key, value in cov["effective_visible_counts"].items()))
            print(f"Recommendation seed coverage: {cov['covered_seed_tasks']}/{cov['seed_task_count']} tasks; "
                  f"{cov['seed_primary_model_count']} primary models")
            print(f"Option groups: {len(result['groups'])}; aliases: {inv['alias_count']}; "
                  f"alias cycles: {len(inv['alias_cycles'])}; filename sibling sets: {len(inv['filename_siblings'])}")
    return 1 if args.strict and not result["valid"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
