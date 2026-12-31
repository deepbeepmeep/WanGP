# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
SYSTEM_CONFIG_KEYS = ("system_configs", "system_configs2", "system_configs3", "system_configs4")
USER_CONFIG_KEY = "configs"
CONFIG_KEYS = SYSTEM_CONFIG_KEYS + (USER_CONFIG_KEY,)
_POSITIONAL_KEYS = ("system_configs", "system_configs2", "system_configs3", USER_CONFIG_KEY)
CONFIG_ID_KEY = "_id"
CONFIG_NAME_KEY = "_name"
CONFIG_DEFAULT_LABEL_KEY = "_default_label"
CONFIG_INFOS_KEY = "_infos"
CONFIG_DERIVED_KEY = "_derived"
CONFIG_METADATA_KEYS = {CONFIG_ID_KEY, CONFIG_NAME_KEY, CONFIG_DEFAULT_LABEL_KEY, CONFIG_INFOS_KEY, CONFIG_DERIVED_KEY}


def get_config_items(configs, *, include_derived=False):
    # A handler can derive a loading choice from an existing control during validation.
    # It still participates in the model cache key, without a second editable dropdown.
    if not include_derived and configs.get(CONFIG_DERIVED_KEY):
        return []
    return [(config_id, config_def) for config_id, config_def in configs.items() if config_id not in CONFIG_METADATA_KEYS]


def _group_keys(config_groups):
    return _POSITIONAL_KEYS if len(config_groups) == len(_POSITIONAL_KEYS) else CONFIG_KEYS


def get_config_ids(config_groups):
    """IDs belong to the dropdowns. Older definitions without IDs keep a stable fallback for their slot."""
    ids = []
    for key, configs in zip(_group_keys(config_groups), config_groups):
        group_id = configs.get(CONFIG_ID_KEY, "finetune" if key == USER_CONFIG_KEY else key)
        if not isinstance(group_id, str) or not group_id or group_id.strip() != group_id or "," in group_id or "=" in group_id:
            raise ValueError(f"Invalid config group id {group_id!r} in {key}")
        if group_id in ids:
            raise ValueError(f"Duplicate config group id '{group_id}'")
        ids.append(group_id)
    return ids


def is_legacy_selection(selection):
    return bool(selection) and "=" not in str(selection).partition(",")[0]


def _split_config_selection(config_groups, selection):
    """Resolve choices in dropdown order, including old settings, media and direct API calls."""
    fields = str(selection or "").split(",")
    if is_legacy_selection(selection):
        # Older positional saves put the user's finetune fourth. New system
        # dropdowns only ever appear in named selections.
        if len(config_groups) == len(CONFIG_KEYS):
            saved = dict(zip(_POSITIONAL_KEYS, fields))
            return [saved.get(key, "") for key in CONFIG_KEYS]
        return (fields + [""] * len(config_groups))[:len(config_groups)]
    choices = {}
    for field in fields:
        key, sep, value = field.partition("=")
        if sep:
            choices[key.strip()] = value.strip()
    return [choices.get(group_id, "") for group_id in get_config_ids(config_groups)]


def split_config_selection(config_groups, selection):
    """Return editable values. Hidden groups have only the empty dropdown choice."""
    values = _split_config_selection(config_groups, selection)
    return ["" if configs.get(CONFIG_DERIVED_KEY) else value for configs, value in zip(config_groups, values)]


def serialize_config_selection(config_groups, *values):
    """Write non-default choices in definition order so permutations have one model cache key."""
    return ", ".join(f"{group_id}={value}" for group_id, value, configs in zip(get_config_ids(config_groups), values, config_groups)
                     if value and value in configs and value not in CONFIG_METADATA_KEYS)


def normalize_config_selection(config_groups, selection):
    return serialize_config_selection(config_groups, *_split_config_selection(config_groups, selection))


def selected_model_configs(config_groups, selection):
    for group, (configs, config_id) in enumerate(zip(config_groups, _split_config_selection(config_groups, selection)), 1):
        if not config_id:
            continue
        config_def = None if config_id in CONFIG_METADATA_KEYS else configs.get(config_id)
        if config_def is None:
            raise ValueError(f"Config '{config_id}' is not defined in Model Definition file")
        yield group, config_id, config_def


def format_config_selection(config_groups, selection):
    if not any(config_groups) and "=" in str(selection or ""):
        return selection  # The model may no longer be installed. Keep its saved IDs visible.
    summaries = []
    for config_key, configs, config_id in zip(_group_keys(config_groups), config_groups, split_config_selection(config_groups, selection)):
        if not config_id:
            continue
        config_def = None if config_id in CONFIG_METADATA_KEYS else configs.get(config_id)
        config_label = configs.get(CONFIG_NAME_KEY) or config_key
        choice_label = (config_def.get("name") or config_id) if config_def is not None else config_id
        summaries.append(f"{config_label}={choice_label}")
    return ", ".join(summaries)


def get_config_name(configs):
    return configs.get(CONFIG_NAME_KEY) or "config"


def get_default_label(configs):
    return configs.get(CONFIG_DEFAULT_LABEL_KEY, "Default")


def get_config_infos(configs):
    return configs.get(CONFIG_INFOS_KEY) or ""
