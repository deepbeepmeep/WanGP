# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The two selectors share the same video model, checkpoint and rendering path."""
from __future__ import annotations

from postprocessing import spatial_upsamplers as spatial, temporal_upsamplers as temporal
from postprocessing.system_upsampler_handler import SystemUpsamplerProcessHandler

NAME = "ObsSplat"
SPATIAL = "obssplat"
TEMPORAL = "obssplat_t"
FOLDER = "obssplat"
WEIGHTS = "obssplat.safetensors"
SPATIAL_SCALES = (2.0, 4.0)
TEMPORAL_SCALES = (2.0,)


class _ObsSplatChunks(SystemUpsamplerProcessHandler):
    # The recurrent encoder needs context. Share one endpoint between windows.
    max_chunk_frames = 20
    minimum_requested_frames = 1

    def open_chunk_session(self):
        from .core.history import FeatureHistory

        return FeatureHistory()


SPATIAL_CHUNKS = _ObsSplatChunks(SPATIAL, SPATIAL, False, "ObsSplat Spatial Upsampling")
TEMPORAL_CHUNKS = _ObsSplatChunks(TEMPORAL, TEMPORAL, True, "ObsSplat Temporal Upsampling")


class _ObsSplat:
    status = "enabled"

    def __init__(self, server_config=None, files_locator=None):
        self.server_config = server_config or {}
        self.files = files_locator

    def query_download_defs(self, enabled_only=True, **kwargs):
        return [{"repoId": "DeepBeepMeep/Wan2.1", "sourceFolderList": [FOLDER], "fileList": [[WEIGHTS]]}]

    def query_checkpoint_inventory(self):
        return [{"name": NAME, "variant": "Video", "download_defs": self.query_download_defs()}]

    def download(self, process_files, *, send_cmd=None, status_text=None, gen=None, **kwargs):
        from shared.utils.download import process_files_def_if_needed

        return process_files_def_if_needed(self.query_download_defs(), process_files=process_files, send_cmd=send_cmd,
                                          status_text=status_text or "Downloading ObsSplat Model", gen=gen)

    def checkpoint(self):
        return self.files.locate_file(f"{FOLDER}/{WEIGHTS}")

    def persistent_models(self):
        return True

    def release_vram(self):
        from .runtime import release_offline

        release_offline()


class ObsSplatSpatial(_ObsSplat, spatial.SimpleScaleSuffixMixin):
    def query_upsampler_def(self):
        return {
            "name": NAME, "config_key": SPATIAL, "realtime": True, "media": ("video",),
            "upsampler_types": (spatial.UPSAMPLER_TYPE_POSTPROCESSING,),
            "profile": spatial.UPSAMPLER_PROFILE_VIDEO,
            "postprocessing_category": spatial.POSTPROCESSING_CATEGORY_UPSAMPLER,
            "methods": [(NAME, SPATIAL)], "multipliers": {SPATIAL: SPATIAL_SCALES},
            "default_spatial_upsampling": "obssplat*4",
            "description": "Reconstruct video detail using neighboring frames. The model renders at 4× and downsamples for 2×. "
                           "Choose ObsSplat under Temporal Upsampling too to increase resolution and frame rate together in one pass. "
                           "For live video, use a small input resolution.",
        }

    def validate_upsampling(self, spatial_upsampling, image_mode):
        if image_mode:
            return "ObsSplat requires video input."
        split = self.split_value(spatial_upsampling)
        if split is None or split[1] not in SPATIAL_SCALES:
            return f"Unknown ObsSplat spatial scale in '{spatial_upsampling}'"
        return ""

    def query_chunking(self, value):
        return SPATIAL_CHUNKS

    def open_stream(self, value, width, height, fps, parameter_values=None):
        from .runtime import Stream

        if error := self.validate_upsampling(value, 0):
            raise ValueError(error)
        return Stream(self, width, height, int(self.split_value(value)[1]), 1)

    def upscale(self, sample, spatial_upsampling, *, process_files, gen=None, **kwargs):
        from .runtime import offline

        self.download(process_files, gen=gen)
        return offline(self, sample, int(self.split_value(spatial_upsampling)[1]), 1, **kwargs), None


class ObsSplatTemporal(_ObsSplat, temporal.SimpleScaleSuffixMixin):
    joint_spatial_methods = (SPATIAL,)

    def query_temporal_upsampler_def(self):
        return {
            "name": NAME, "config_key": TEMPORAL, "realtime": True, "media": ("video",),
            "methods": [(NAME, TEMPORAL)], "multipliers": {TEMPORAL: TEMPORAL_SCALES},
            "default_temporal_upsampling": "obssplat_t*2",
            "description": "Double the frame rate by reconstructing the midpoint between each pair of frames. "
                           "Used alone, this keeps every original frame. Select ObsSplat under Spatial Upsampling too "
                           "to share motion estimation and reconstruction in one pass.",
        }

    def validate_upsampling(self, temporal_upsampling, *, source_is_image=False):
        if source_is_image:
            return "ObsSplat requires video input."
        split = self.split_value(temporal_upsampling)
        if split is None or split[1] not in TEMPORAL_SCALES:
            return f"Unknown ObsSplat temporal scale in '{temporal_upsampling}'"
        return ""

    def query_chunking(self, value):
        return TEMPORAL_CHUNKS

    def _scales(self, value, joint_spatial):
        if error := self.validate_upsampling(value):
            raise ValueError(error)
        space = 1
        if joint_spatial:
            split = spatial.split_upsampling_value(joint_spatial)
            if split is None or split[0] != SPATIAL or split[1] not in SPATIAL_SCALES:
                raise ValueError(f"Unknown ObsSplat spatial scale in '{joint_spatial}'")
            space = int(split[1])
        return space, int(self.split_value(value)[1])

    def open_stream(self, value, width, height, fps, parameter_values=None, *, joint_spatial="", spatial_parameters=None):
        from .runtime import Stream

        return Stream(self, width, height, *self._scales(value, joint_spatial))

    def temporal_upsample(self, temporal_upsampling, sample, previous_last_frame, fps, *, joint_spatial="", **kwargs):
        from .runtime import offline

        space, time = self._scales(temporal_upsampling, joint_spatial)
        output = offline(self, sample, space, time, previous=previous_last_frame, **kwargs)
        last = sample[:, -1:].detach().to(device="cpu", copy=True) if output is not None else previous_last_frame
        return output, last, fps * time
