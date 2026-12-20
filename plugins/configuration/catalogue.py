# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Pure configuration projection and selection edits; never publish a draft."""
from dataclasses import replace

from shared import model_catalogue, model_dropdowns


KEYS = ("model_catalogue_level", "filter_builtin_profiles", "highlight_recommended", "model_variant_mode", "prefer_downloaded_variants")
CUSTOM_KEY = "model_catalogue_custom"
VARIANT_CUSTOM_KEY = "model_variant_custom"


def visibility_state(config, hidden, preset_hidden):
    """Restore Custom by exact ID membership, including older saved selections."""
    state = {"model_catalogue_level": model_catalogue.settings(config)["model_catalogue_level"],
             CUSTOM_KEY: config.get(CUSTOM_KEY) is True or set(hidden) != set(preset_hidden)}
    if config.get(VARIANT_CUSTOM_KEY) is True or config.get(model_dropdowns.VARIANT_CHECKS):
        state[VARIANT_CUSTOM_KEY] = True
    if config.get(model_dropdowns.VARIANT_CHECKS):
        state[model_dropdowns.VARIANT_CHECKS] = config[model_dropdowns.VARIANT_CHECKS]
    return state


def visibility_choice(state):
    return "custom" if state.get(CUSTOM_KEY) is True else state["model_catalogue_level"]


def variant_choice(state, mode):
    return "custom" if state.get(VARIANT_CUSTOM_KEY) is True else mode


def draft_config(config, values):
    fields = dict(zip(KEYS, values))
    state = fields["model_catalogue_level"]
    fields["model_catalogue_level"] = state["model_catalogue_level"]
    return {**config, **model_catalogue.settings(fields), CUSTOM_KEY: state.get(CUSTOM_KEY) is True,
            VARIANT_CUSTOM_KEY: state.get(VARIANT_CUSTOM_KEY) is True,
            model_dropdowns.VARIANT_CHECKS: state.get(model_dropdowns.VARIANT_CHECKS, {})}


def merge_selection(hidden, checked, rendered):
    """Keep preset omissions separate from explicit unchecks so switching modes is reversible."""
    rows = rendered["ids"]
    omitted = rendered["omitted"]
    selected = set(checked).intersection(rows)
    excluded = set(hidden).difference(selected).union(set(rows).difference(selected, omitted))
    if excluded == set(hidden):
        return list(hidden)
    return sorted(excluded)


def variant_edits(deps, hidden, checked, rendered):
    """Preserve the exact checks, including when unchecking a winner would promote a sibling."""
    config = {**deps.server_config, **rendered["preferences"], model_dropdowns.HIDDEN_MODEL_TYPES: hidden,
              model_dropdowns.VARIANT_CHECKS: {}}
    suggested = set(model_dropdowns.get_dropdown_model_types(replace(deps, server_config=config)))
    selected = set(checked)
    return {mid: mid in selected for mid in rendered["ids"] if (mid in suggested) != (mid in selected)}


def edit_selection(deps, hidden, selected, rendered, current):
    updated = merge_selection(hidden, selected, rendered)
    previous = set(hidden)
    changed = previous.symmetric_difference(updated)
    # An individual format can be restored by choosing a variant preset. Keep
    # whole-model exclusions from bulk edits such as Clear in the visibility list.
    if changed and changed <= deps.variant_ids:
        updated = [mid for mid in updated if mid in previous]
    checks = variant_edits(deps, updated, selected, rendered)
    state = {"model_catalogue_level": current["model_catalogue_level"], CUSTOM_KEY: True}
    if checks:
        state[model_dropdowns.VARIANT_CHECKS] = checks
    if checks or current.get(VARIANT_CUSTOM_KEY) or not deps.variant_ids.isdisjoint(changed):
        state[VARIANT_CUSTOM_KEY] = True
    return updated, state


def preview(deps, config, hidden):
    deps = replace(deps, server_config={**config, model_dropdowns.HIDDEN_MODEL_TYPES: hidden})
    rows = model_dropdowns.get_catalogue_model_types(deps)
    visible = model_dropdowns.get_dropdown_model_types(deps)
    tree = model_dropdowns.create_models_selector_hierarchy(deps, rows)
    tree["compact_selection"] = True
    counts = f"{len(visible)} of {len(rows)} models visible"
    if not visible:
        counts += " · No models selected. Check a model or choose Select all."
    rendered = {"ids": rows, "omitted": sorted(set(rows).difference(hidden, visible)),
                "preferences": {key: config[key] for key in ("model_variant_mode", "transformer_quantization") if key in config}}
    return tree, visible, counts, rendered
