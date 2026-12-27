# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Menu preferences for registered postprocessors. These never govern loading or execution."""

CONFIG_KEY = "postprocessor_selection"
TEMPORAL = "video"
SPATIAL = "image_video"
AUDIO = "audio"
REFINEMENT = "3d_refinement"
TEXTURING = "3d_texturing"
LABELS = {
    TEMPORAL: "Video Postprocessors (Frame Interpolation)",
    SPATIAL: "Image / Video Postprocessors (Upscaling and Refinement)",
    AUDIO: "Audio Postprocessors",
    REFINEMENT: "3D Postprocessors (Refinement)",
    TEXTURING: "3D Postprocessors (Texturing)",
}


def group(slot, media_kind):
    if media_kind == "3d":
        return REFINEMENT if slot == SPATIAL else TEXTURING
    return slot


def preferences(config):
    return (config or {}).get(CONFIG_KEY) or {}


def listed(config, category, key):
    selected = preferences(config).get(category)
    return not selected or key in selected


def config_values(video, image_video, audio, refiners, texturers):
    return {TEMPORAL: video or [], SPATIAL: image_video or [], AUDIO: audio or [],
            REFINEMENT: refiners or [], TEXTURING: texturers or []}


def migrate_config(config):
    saved = preferences(config)
    if "3d" not in saved:
        return False
    combined = saved.pop("3d") or []
    groups = choices() if combined else {}
    for category in (REFINEMENT, TEXTURING):
        saved.setdefault(category, [key for key in combined if key in groups[category]])
    return True


def definition(slot, handler):
    if slot == AUDIO:
        return handler.query_audio_processor_def()
    if slot == SPATIAL:
        return handler.query_upsampler_def()
    return handler.query_temporal_upsampler_def()


def categories(slot, definition):
    return tuple(dict.fromkeys(group(slot, media) for media in definition.get("media", ("video",))))


def choices():
    from postprocessing import audio_processors as audio, spatial_upsamplers as spatial, temporal_upsamplers as temporal

    groups = {category: {} for category in LABELS}
    sources = (
        (TEMPORAL, temporal, temporal.registered_temporal_upsamplers()),
        (SPATIAL, spatial, spatial.upsampler_handlers(spatial.UPSAMPLER_TYPE_POSTPROCESSING)),
        (AUDIO, audio, audio.processor_handlers()),
    )
    for slot, api, handlers in sources:
        for handler in handlers:
            info = definition(slot, handler)
            key = api.config_key_for_handler(handler)
            for category in categories(slot, info):
                groups[category][key] = info
    return groups
