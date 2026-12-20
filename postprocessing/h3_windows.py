# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""H3 video postprocessors share window boundaries in Media Flow, Late Post Processing and generation."""
from functools import wraps

from . import chunking
from .system_upsampler_handler import SystemUpsamplerProcessHandler

FRAME_OFFSET = 5
TEMPORAL_STRIDE = 17
MAX_WINDOW_FRAMES = 362


def window_config(config, defaults):
    """Align the H3 input length to 5 + 17n. A join must fit on both ends of a window."""
    values = {}
    for key in ("window_size", "window_overlap"):
        try:
            values[key] = int(config.get(key, defaults[key]))
        except (TypeError, ValueError):
            values[key] = defaults[key]
    size = max(FRAME_OFFSET, min(MAX_WINDOW_FRAMES, values["window_size"]))
    size -= (size - FRAME_OFFSET) % TEMPORAL_STRIDE
    return {"window_size": size, "window_overlap": max(1, min(size // 2, values["window_overlap"]))}


class H3WindowProcess(SystemUpsamplerProcessHandler):
    hide_prompt = False

    @property
    def max_chunk_frames(self):
        return self._api().config_for_method(self.method)["window_size"]

    def get_overlap_frames(self, chunk_frames):
        return min(self._api().config_for_method(self.method)["window_overlap"], chunk_frames // 2)

    def build_queue_settings(self, process_settings, **kwargs):
        settings = super().build_queue_settings(process_settings, **kwargs)
        settings["_api"]["upsampler_frame_offset"] = int(kwargs["start_frame"])
        settings["spatial_postprocessing_parameters"] = {**(settings.get("spatial_postprocessing_parameters") or {}), "prompt": settings["prompt"]}
        return settings


def windowed(upscale):
    """Direct tensor calls also need windows. File-backed jobs already pass one chunk at a time."""
    @wraps(upscale)
    def run(self, sample, spatial_upsampling, *, frame_offset=0, audio_frame_offset=None, progress_callback=None, **kwargs):
        count = sample.shape[1]
        # Media Flow extracts audio from a virtual clip, while file streaming reads the original track.
        audio_start = frame_offset if audio_frame_offset is None else audio_frame_offset
        rules = self.query_chunking(spatial_upsampling)
        config = self.config()
        size = config["window_size"]
        if count <= size:
            return upscale(self, sample, spatial_upsampling, frame_offset=frame_offset, audio_frame_offset=audio_start,
                           progress_callback=progress_callback, **kwargs)

        plans = chunking.build_chunk_plan(0, count, count, size, frame_step=1, minimum_requested_frames=1,
                                          overlap_frames=config["window_overlap"])
        result = tail = None
        written = 0
        abort = kwargs.get("abort_callback")
        for index, plan in enumerate(plans):
            if callable(abort) and abort():
                return None, None
            start = plan.control_start_frame

            def report(phase, *args, **options):
                progress_callback(f"Window {index + 1}/{len(plans)} - {phase}", *args, **options)

            frames, _ = upscale(self, sample[:, start:start + plan.requested_frames], spatial_upsampling,
                                frame_offset=frame_offset + start, audio_frame_offset=audio_start + start,
                                progress_callback=report if progress_callback else None, **kwargs)
            if frames is None:
                return None, None
            if result is None:
                result = frames.new_empty((frames.shape[0], count, *frames.shape[-2:]), device="cpu")
            next_overlap = plans[index + 1].overlap_frames if index + 1 < len(plans) else 0
            pieces, tail, _ = chunking.join_chunk(rules, frames, tail, overlap_frames=plan.overlap_frames,
                                                   source_frames=plan.requested_frames, next_overlap_frames=next_overlap)
            for piece in pieces:
                result[:, written:written + piece.shape[1]].copy_(piece)
                written += piece.shape[1]
            del frames, pieces, piece
        if written != count:
            raise RuntimeError(f"H3 postprocessing returned {written} frames for {count} source frames")
        return result, None

    return run
