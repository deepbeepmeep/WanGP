# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from postprocessing import spatial_upsamplers as api

FOLDER = "FSRCNN"
CHECKPOINT = "FSRCNN_x2_fp16.safetensors"


class FSRCNNUpsampler(api.SimpleScaleSuffixMixin):
    SCALES = (1.5, 2.0)
    batch_image_inputs = True

    def __init__(self, server_config=None, files_locator=None):
        pass

    def enabled(self):
        return True

    def query_upsampler_def(self):
        return {
            "name": "FSRCNN", "config_key": "fsrcnn",
            "realtime": True,
            "upsampler_types": (api.UPSAMPLER_TYPE_POSTPROCESSING,),
            "media": ("video", "image"), "profile": api.UPSAMPLER_PROFILE_VIDEO,
            "pos": 15, "method_pos": {"fsrcnn": 15},
            "methods": [("FSRCNN", "fsrcnn")], "multipliers": {"fsrcnn": self.SCALES},
            "default_spatial_upsampling": "fsrcnn*2",
            "postprocessing_category": api.POSTPROCESSING_CATEGORY_UPSAMPLER,
            "description": "Lightweight neural upscaling for images and live video. Sharpens luminance with a small ×2 network. Each frame is independent.",
        }

    def query_download_def(self):
        return {"repoId": "DeepBeepMeep/Wan2.1", "sourceFolderList": [FOLDER], "fileList": [[CHECKPOINT]]}

    def query_checkpoint_inventory(self):
        return [{"name": "FSRCNN", "variant": "×2 FP16", "download_defs": [self.query_download_def()]}]

    def download(self, process_files, *, send_cmd=None, status_text=None, gen=None, **kwargs):
        from shared.utils.download import process_files_def_if_needed
        return process_files_def_if_needed(self.query_download_def(), process_files=process_files, send_cmd=send_cmd,
                                          status_text=status_text, gen=gen)

    def query_chunking(self, spatial_upsampling):
        from postprocessing.chunking import FRAME_BY_FRAME
        return FRAME_BY_FRAME

    def validate_upsampling(self, spatial_upsampling, image_mode):
        split = self.split_value(spatial_upsampling)
        return "" if split and split[1] in self.SCALES else "FSRCNN supports ×1.5 and ×2."

    def open_stream(self, spatial_upsampling, width, height, fps, parameter_values=None):
        from .runtime import Stream
        if error := self.validate_upsampling(spatial_upsampling, 0):
            raise ValueError(error)
        return Stream(width, height, self.split_value(spatial_upsampling)[1], f"{FOLDER}/{CHECKPOINT}")

    def upscale(self, sample, spatial_upsampling, *, abort_callback=None, progress_callback=None, **kwargs):
        stream = self.open_stream(spatial_upsampling, sample.shape[-1], sample.shape[-2], None)
        try:
            return stream.upscale(sample, abort_callback, progress_callback), None
        finally:
            stream.release()
