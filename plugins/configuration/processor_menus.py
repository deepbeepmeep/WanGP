# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Refresh the processor menus of an open generation page when its shared extension settings change."""
import copy

import gradio as gr

from postprocessing import audio_processors as audio, selection, spatial_upsamplers as spatial, temporal_upsamplers as temporal
from shared.gradio import field_help, model_infos
from shared.gradio.hierarchy_selector import HierarchySelector
from shared.utils.gallery_sources import GALLERY_SOURCES


CONFIG_KEYS = (spatial.UPSAMPLER_CONFIG_KEY, temporal.TEMPORAL_UPSAMPLER_CONFIG_KEY, audio.AUDIO_PROCESSOR_CONFIG_KEY, selection.CONFIG_KEY)
GENERATION_VALUES = ("spatial_upsampling", "temporal_upsampling", "spatial_postprocessing_parameters", "temporal_postprocessing_parameters", "postprocess_audio", "replace_voice_method")
FORM_CONTEXT = ("image_mode", "video_prompt_type", "image_prompt_type")
GENERATION_MENUS = ("spatial_upsampling_method", "spatial_upsampling_ratio", "temporal_upsampling_method", "temporal_upsampling_multiplier", "spatial_upsampler_extra", "postprocessing_parameter_media_outputs",
                    "replace_voice_col", "replace_voice_sample_row", "replace_voice_sample2_row", "postprocess_audio_prompt_col", "postprocess_audio_control_col", "postprocess_audio_source_col", "video_info_to_audio_source_btn")
LATE_AUDIO = ("PP_late_audio_method", "PP_remux_method", "PP_late_audio_postprocess", "PP_late_audio_replace_voice_sample_row", "PP_late_audio_replace_voice_sample2_row",
              "PP_postprocess_audio", "PP_postprocess_audio_prompt_row", "PP_audio_source_row", "PP_replace_voice_sample_row", "PP_replace_voice_sample2_row")
GALLERY_VALUES = ("PP_spatial_upsampling", "PP_spatial_postprocessing_parameters", "PP_temporal_postprocessing_parameters", "PP_spatial_upsampler_help_target", "PP_temporal_upsampling", "video_info_tab")


def processor_description(info):
    description = (info.get("description") or "").strip()
    if description:
        return description
    # Some processors describe each method separately (e.g. one and two speakers).
    details = info.get("method_descriptions") or {}
    return "\n\n".join(dict.fromkeys(details.values()))


def create_selectors(config, locked):
    gr.Markdown("**Selectable Postprocessors**  \nLeave a category empty to show all its processors. Saved settings can still use a hidden processor.")
    choices = selection.choices()
    selectors = []
    for category, label in selection.LABELS.items():
        items, sections, popups = [], [], []
        for key, info in sorted(choices[category].items(), key=lambda pair: (pair[1].get("name") or pair[0]).casefold()):
            name = info.get("name") or key
            item = {"name": name, "value": key}
            description = processor_description(info)
            if description:
                item["help_id"] = f"wangp-processor-{category}-{len(items)}"
                popups.append(model_infos.render_info_popup(item["help_id"], name, description, lazy=True))
                sections.append(f"### {name}\n\n{description}")
            items.append(item)
        selector = HierarchySelector(
            hierarchy={"folders": [], "items": items}, label=label, height=0,
            value=selection.preferences(config).get(category, []), display_mode="breadcrumb",
            interactive=not locked, search_empty_label="No matching processors", elem_classes=["block"], sort_hierarchy=False,
        )
        selectors.append(selector)
        if sections:
            field_help.bind(selector, category, title=label, markdown="\n\n".join(sections), item_popups=popups)
    return selectors


def bind_extensions(plugin, audio_group, temporal_group, spatial_group):
    # Keep every handler and its controls alive. Visibility follows local edits and saved changes from other pages.
    groups = []
    outputs = []
    for slot, group, bindings in (
        (selection.AUDIO, audio_group, plugin.audio_processor_config_bindings),
        (selection.TEMPORAL, temporal_group, plugin.temporal_upsampler_config_bindings),
        (selection.SPATIAL, spatial_group, plugin.upsampler_config_bindings),
    ):
        if not bindings:
            group.visible = False
            continue
        groups.append([(binding.config_key, selection.categories(slot, selection.definition(slot, binding.handler))) for binding in bindings])
        outputs.extend([group, bindings[0].tab.parent, *(binding.tab for binding in bindings)])

    def visibility(*values):
        config = {selection.CONFIG_KEY: selection.config_values(*values)}
        updates = []
        for tabs in groups:
            visible = [any(selection.listed(config, category, key) for category in categories) for key, categories in tabs]
            first = next((key for (key, _), show in zip(tabs, visible) if show), None)
            updates.extend([gr.update(visible=any(visible)), gr.update(selected=first),
                            *(gr.update(visible=show) for show in visible)])
        return updates

    if outputs:
        controls = plugin.postprocessor_selectors
        for component, update in zip(outputs, visibility(*(control.value for control in controls))):
            if "visible" in update:
                component.visible = update["visible"]
            if "selected" in update:
                component.selected = update["selected"]
        gr.on(triggers=[control.input for control in controls], fn=visibility, inputs=controls,
              outputs=outputs, show_progress="hidden", queue=False)


def request_components(plugin):
    for name in (*GENERATION_VALUES, *FORM_CONTEXT, *GENERATION_MENUS, *LATE_AUDIO, *GALLERY_VALUES, "postprocessing_reference_images", "current_gallery_tab", "refresh_outputs", "select_media_outputs"):
        plugin.request_component(name)
    for name in ("get_current_model_settings", "generate_media_tab", "select_media"):
        plugin.request_global(name)


def bind(plugin, config_event):
    def snapshot():
        return {key: plugin.server_config.get(key, {}) for key in CONFIG_KEYS}

    previous_config = gr.State(copy.deepcopy(snapshot()))
    components = lambda names: [getattr(plugin, name) for name in names]
    # Use the same form builder as Extract Settings and model switching, sending only processor
    # controls to the browser. Other windows may have a prompt, media or other unsaved edits.
    menu_components = {control for item in components((*GENERATION_VALUES, *GENERATION_MENUS)) for control in (item if isinstance(item, list) else [item])}
    menu_components.discard(plugin.postprocessing_reference_images)
    indices = [i for i, control in enumerate(plugin.refresh_outputs) if control in menu_components]
    outputs = [previous_config, *(plugin.refresh_outputs[i] for i in indices), *components(LATE_AUDIO), *plugin.select_media_outputs]

    def refresh(previous, state, gallery_tab, audio_edit, remux, *values):
        current = snapshot()
        if current == previous:
            return (gr.skip(),) * len(outputs)
        replacements = spatial.method_preference_changes(previous, current)
        live = dict(zip((*GENERATION_VALUES, *FORM_CONTEXT), values))
        live["spatial_upsampling"] = spatial.apply_method_preference(live["spatial_upsampling"], replacements)
        model_settings = plugin.get_current_model_settings(state)
        if live["spatial_upsampling"] != values[0]:
            model_settings["spatial_upsampling"] = live["spatial_upsampling"]
        settings = {**model_settings, **live}
        form = plugin.generate_media_tab(update_form=True, state_dict=state, ui_defaults=settings)

        edit_choices, audio_edit = audio.late_audio_edit_menu(audio_edit)
        remux_choices, remux = audio.late_remux_menu(remux)
        source = GALLERY_SOURCES[int(gallery_tab)]
        late_spatial, *gallery_values = values[len(live):]
        gallery = plugin.select_media(state, gallery_tab, None, state["gen"].get(source.selected_key, -1), -1, source.id,
                                      spatial.apply_method_preference(late_spatial, replacements), *gallery_values, None)
        return (copy.deepcopy(current), *(form[i] for i in indices), audio_edit, remux,
                gr.update(choices=edit_choices, value=audio_edit), *audio.audio_edit_refresh_updates(audio_edit),
                gr.update(choices=remux_choices, value=remux), *audio.late_remux_refresh_updates(remux), *gallery)

    config_event(refresh, inputs=[previous_config, plugin.state, plugin.current_gallery_tab, plugin.PP_late_audio_method, plugin.PP_remux_method,
                                  *components((*GENERATION_VALUES, *FORM_CONTEXT)), *components(GALLERY_VALUES)], outputs=outputs, show_progress="hidden")
