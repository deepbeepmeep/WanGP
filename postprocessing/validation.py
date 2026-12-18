# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Queue-time validation shared by the spatial, temporal and audio processor registries."""
from dataclasses import dataclass

from PIL import Image

from . import audio_processors, spatial_upsamplers, temporal_upsamplers
from shared import resolutions
from shared.deepy.image_channels import upright_size
from shared.utils.utils import calculate_new_dimensions, get_video_info, has_image_file_extension, has_video_file_extension
from shared.utils.virtual_media import get_virtual_media_entry, strip_virtual_media_suffix


def _visual_size(source):
    if isinstance(source, Image.Image):
        return upright_size(source)
    if has_image_file_extension(source):
        entry = get_virtual_media_entry(source)
        if entry and entry["kind"] == "image":
            return upright_size(entry["image"])
        with Image.open(strip_virtual_media_suffix(source)) as image:
            return upright_size(image)
    if has_video_file_extension(source):
        _, width, height, _ = get_video_info(source)
        if min(width, height) <= 0:
            raise ValueError("Could not read the source video dimensions.")
        return width, height
    return None


@dataclass(frozen=True)
class ProcessorRequest:
    slot: str
    mode: str
    settings: dict
    source: object
    model_def: dict
    fit_canvas: int

    def input_size(self):
        """Visual (width, height) before upsampling, or None when resolved only during generation."""
        if self.source is not None:
            return _visual_size(self.source)
        if not self.settings.get("resolution") or self.model_def.get("audio_only") or self.model_def.get("mesh_outputs"):
            return None
        block = self.model_def.get("vae_block_size", 16)
        canvas = resolutions.parse_resolution(resolutions.align_resolution_value(self.settings["resolution"], block))
        if self.settings.get("video_guide_outpainting") not in (None, "", "#"):
            return None
        if self.fit_canvas == 2 or self.model_def.get("lock_resolutions"):
            return canvas
        if (self.settings.get("frame_scheduler") or {}).get("active"):
            return None
        flags = self.settings.get("video_prompt_type") or ""
        source = self.settings.get("image_start") or self.settings.get("video_source")
        if source is None and self.settings.get("image_end"):
            end = self.settings["image_end"]
            source = end[0] if isinstance(end, (list, tuple)) else end
        limits = {}
        if source is None:
            if "V" in flags and "-" not in flags:
                return None  # the control processor can change the canvas
            refs = self.settings.get("image_refs")
            if refs and ("K" in flags or self.settings.get("frames_positions")):
                source = refs[0]
                limits = {name: self.model_def.get(name) for name in ("max_width", "max_height")}
        if source is None:
            return canvas
        size = _visual_size(source)
        if size is None:
            return None
        width, height = size
        height, width = calculate_new_dimensions(canvas[1], canvas[0], height, width, self.fit_canvas, block, **limits)
        return width, height


def validate_request(settings, *, mode=None, source=None, model_def=None, fit_canvas=0):
    """Ask only the selected processors. An empty message accepts the request."""
    mode = mode or settings.get("mode")
    if mode not in ("edit_audio", "edit_remux", "edit_postprocessing"):
        mode = "generation"
    elif source is None:
        source = settings.get("audio_source" if mode == "edit_audio" else "video_source")
    slots = []
    if mode in ("generation", "edit_postprocessing"):
        slots.extend((("temporal_upsampling", temporal_upsamplers.find_temporal_upsampler),
                      ("spatial_upsampling", spatial_upsamplers.find_upsampler)))
    # API video edits can combine upsampling with soundtrack or voice processing.
    if mode != "edit_postprocessing" or (source is not None and not isinstance(source, Image.Image) and has_video_file_extension(source)):
        slots.append(("postprocess_audio", audio_processors.find_processor))
        if mode != "edit_audio":
            slots.append(("replace_voice_method", audio_processors.find_processor))
    for slot, find in slots:
        value = settings.get(slot)
        if not value:
            continue
        validator = getattr(find(value), "validate_request", None)
        if validator is not None:
            context = ProcessorRequest(slot, mode, settings, source, model_def or {}, fit_canvas)
            try:
                error = validator(value, context)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                return str(exc)
            if error:
                return error
    return ""
