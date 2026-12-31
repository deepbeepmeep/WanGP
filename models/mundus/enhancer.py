# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Opt-in scene description shared by the Iris panorama and subsequent Mundus fills."""

SCENE = """{{world_description}}
Write one continuous English paragraph of 70 to 120 words describing a single place seen from a fixed point at eye level.
Preserve the user's subject, setting, visual style, layout and constraints. Give the main view first. Describe how it continues
to the right, behind the observer and around the left back to the starting view. Use distinct landmarks only once, connected
ground surfaces, plausible distances, consistent materials, light direction and atmosphere. Include what is overhead.
Keep the scene physically coherent in every direction. Only include people if requested. Return the description alone.
Omit titles, lists, lens jargon, panorama instructions, movement commands, camera paths, durations and events."""

PHOTOS = """ Treat the first reference as the view straight ahead. Preserve the visible shapes, colours, proportions and
lighting. Reconcile further views as parts of the same space. For a full panorama use its centre as forward and its edges
as the rear. Infer only missing surroundings. Never mention photos or captions."""
VISION = """Describe this setting for a continuous 360-degree environment. Identify the foreground, ground plane,
landmarks from left to right, relative distances, overhead features, materials, colours, shadows and light sources.
For an equirectangular view describe how the left and right edges connect. Report only what is visible."""


def definition(photos):
    labels = {"T": "Describe a 360° World"}
    if photos:
        labels["TI"] = "Describe a 360° World with {image_inputs}"
    result = {"prompt_enhancer_def": {"selection": list(labels), "labels": labels, "default": ""},
              "prompt_enhancer_video_duration": False}
    for mode in ("text", "image", "video"):
        result[mode + "_prompt_enhancer_instructions"] = SCENE + (PHOTOS if photos and mode != "text" else "")
        result[mode + "_prompt_enhancer_max_tokens"] = 384
    if photos:
        result.update(image_prompt_enhancer_vision_instructions=VISION, image_prompt_enhancer_vision_max_tokens=384)
    return result
