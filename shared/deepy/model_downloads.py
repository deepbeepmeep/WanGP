# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Deepy's generation model choices. Ordinary WanGP and external API sessions have no policy."""
from shared import model_dropdowns
from shared.deepy.ui_settings import effective_model_downloads, normalize_assistant_tool_ui_settings


def template_models(*templates):
    """Resolve Deepy task defaults or task/name choices without checking or downloading weights."""
    from shared.deepy import tool_settings
    result = set()
    for template in templates:
        task, _, name = template.partition("/")
        if task not in tool_settings.TOOL_UI_KEYS:
            raise ValueError(f"Unknown Deepy task '{task}'.")
        name = name.strip()
        variant = (tool_settings.get_default_tool_variant(task) if not name or name.casefold() == "default"
                   else tool_settings.find_tool_variant(task, name))
        if not variant:
            raise ValueError(f"Unknown Deepy template '{template}'.")
        result.add(tool_settings.load_tool_preset(task, variant)["model_type"])
    return result


def online_required_models(required_models):
    from shared.utils.download import is_offline
    return frozenset() if is_offline() else required_models


def default_models(settings):
    from shared.deepy import tool_settings
    result = set()
    for task, key in tool_settings.TOOL_UI_KEYS.items():
        name = settings.get(key) or tool_settings.get_default_tool_variant(task)
        if name:
            result.add(tool_settings.load_tool_preset(task, name)["model_type"])
    return result


class ModelAccess:
    def __init__(self, settings, deps, module=None, *, required_models=()):
        self.mode = effective_model_downloads(settings)
        self.deps = deps
        self.module = module
        self.selected = set(online_required_models(required_models))
        if self.mode == "selected":
            self.selected.update(model_dropdowns.expand_model_selection(deps.transformer_types, deps.displayed_model_types,
                                                                        deps.get_parent_model_type, deps.get_model_family))
            self.selected.update(default_models(settings))
        self.key = model_dropdowns.presence_key(deps)

    def _assets_available(self, model_type):
        from shared.utils.download import download_def_missing_files
        if not hasattr(self.module, "model_types_handlers"):
            return True
        base = self.module.get_base_model_type(model_type)
        handler = self.module.model_types_handlers[base]
        files = handler.query_model_files(lambda path: [path.rsplit("/", 1)[-1]] if path is not None else [],
                                          base, model_dropdowns.get_model_def_for_status(self.deps, model_type))
        return not download_def_missing_files(files)

    def installed(self, model_type, *, refresh=False):
        return model_dropdowns.model_files_available(
            self.deps, model_type, None if refresh else self.key, check_assets=self._assets_available)

    def visible(self, model_type):
        return model_type in self.selected or self.installed(model_type)

    def require(self, model_type, *, template=None):
        """Return whether the task can download, including dependencies it requests later."""
        if model_type in self.selected:
            return True
        if model_type and not self.installed(model_type, refresh=True):
            from shared.utils.download import is_offline
            subject = f"Template '{template}' needs '{model_type}'" if template else f"Model '{model_type}'"
            reason = "WanGP is offline." if is_offline() else "Allow Model Downloads prevents fetching it."
            raise ValueError(f"{subject}, which is not installed for the current settings. {reason} "
                             "Use wangp_models to choose a compatible installed model or tell the user which model is required.")
        return False


def for_session(session, *, include_all=False):
    get_settings = getattr(session, "_deepy_download_settings", None)
    settings = {"model_downloads": "all"}
    if get_settings is not None:
        settings = get_settings() or {}
        if "model_downloads" not in settings:
            settings = normalize_assistant_tool_ui_settings(**settings)
    if not include_all and (get_settings is None or effective_model_downloads(settings) == "all"):
        return None
    module = session._ensure_runtime().module
    if get_settings is None and not hasattr(module, "_get_dropdown_deps"):  # metadata-only MCP provider
        return None
    required = getattr(session, "_deepy_required_models", frozenset)()
    return ModelAccess(settings, module._get_dropdown_deps(), module, required_models=required)


def prepare_task(task, access):
    model_type = task["params"].get("model_type")
    if not access.require(model_type):
        # The WebUI serializes plugin_data with each task, including multi-shot and background jobs.
        task.setdefault("plugin_data", {})["deepy_no_model_downloads"] = True
