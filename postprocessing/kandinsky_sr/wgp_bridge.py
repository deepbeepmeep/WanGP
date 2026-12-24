# Copyright (c) 2026 DeepBeepMeep - WanGP Community License 2.0.
import os
import sys

from postprocessing.spatial_upsamplers import SimpleScaleSuffixMixin
from shared.utils.download import process_files_def_if_needed


class ImageSR(SimpleScaleSuffixMixin):
    video = flash = False
    file_prefix = "Kandinsky_ImageSR_2_"
    description = "One-step tiled image super-resolution with adjustable creativity."
    method = "kandinsky_imagesr"
    name = "Kandinsky ImageSR 2.0"
    repo = "DeepBeepMeep/Kandinsky5"
    scales = (2.0, 4.0)

    def __init__(self, server_config, files_locator):
        self.server_config = server_config
        self.locator = files_locator
        self.runner = None

    @classmethod
    def query_upsampler_def(cls):
        media = "video" if cls.video else "image"
        definition = {
            "name": cls.name,
            "media": (media,),
            "profile": media,
            "upsampler_types": ("postprocessing",),
            "methods": [(cls.name, cls.method)],
            "vae_methods": [],
            "default_spatial_upsampling": cls.method + "*2",
            "multipliers": {cls.method: cls.scales},
            "pos": 26,
            "postprocessing_category": "upsampler",
            "description": cls.description,
        }
        if not cls.video:
            definition["method_parameters"] = {
                cls.method: [
                    {
                        "name": "creativity",
                        "setting": "creativity",
                        "label": "Creativity",
                        "type": "integer",
                        "component": "slider",
                        "minimum": 0,
                        "maximum": 8,
                        "step": 1,
                        "default": 4,
                        "tooltip_label": "Creativity levels",
                        "description": (
                            "Controls how strongly ImageSR redraws fine detail in its single refinement step. "
                            "0 has the lightest touch, to preserve small text and fine lines. "
                            "4 is the model's default at every scale. "
                            "8 applies the strongest refinement and can invent texture, such as strands of hair or threads in fabric."
                        ),
                        "ui": ["postprocessing", "late_postprocessing", "media_flow"],
                    }
                ]
            }
        return definition

    def enabled(self):
        return True

    def validate_upsampling(self, value, image_mode):
        split = self.split_value(value)
        if split is None or split[1] not in self.scales:
            return f"Unsupported {self.name} scale"
        return ""

    def _defs(self, scale, precision):
        prefix = self.file_prefix
        files = [prefix + precision + ".safetensors"]
        if self.video:
            native = 4 if scale == 4 else 2
            files.extend([prefix + "KVAE_bf16.safetensors", prefix + f"latent_x{native}_bf16.safetensors"])
        definitions = [{"repoId": self.repo, "sourceFolderList": [""], "fileList": [files]}]
        if not self.video:
            definitions.append(
                {"repoId": "DeepBeepMeep/Flux", "sourceFolderList": [""], "fileList": [["flux_vae.safetensors"]]}
            )
        return definitions

    def query_download_def(self, enabled_only=True, spatial_upsampling=None):
        precision = "int8_convrot" if self.server_config.get("transformer_quantization", "int8") == "int8" else "bf16"
        if getattr(getattr(sys.modules.get("wgp"), "args", None), "save_quantized", False):
            precision = "bf16"
        scale = self.split_value(spatial_upsampling)[1] if spatial_upsampling is not None else 2
        return self._defs(scale, precision)

    def query_checkpoint_inventory(self):
        return [
            {
                "name": self.name + (f" ×{scale}" if self.video else ""),
                "variant": precision,
                "download_defs": self._defs(scale, precision),
            }
            for scale in ((2, 4) if self.video else (2,))
            for precision in ("bf16", "int8_convrot")
        ]

    def download(self, process_files, send_cmd=None, status_text=None, spatial_upsampling=None, gen=None, **kwargs):
        return process_files_def_if_needed(
            self.query_download_def(spatial_upsampling=spatial_upsampling),
            process_files=process_files,
            send_cmd=send_cmd,
            status_text=status_text,
            gen=gen,
        )

    def load_upsampler(self, spatial_upsampling, *, process_files, init_pipe, profile=0, **kwargs):
        from .runtime import SRRuntime

        self.download(process_files, spatial_upsampling=spatial_upsampling, gen=kwargs.get("gen"))
        definitions = self.query_download_def(spatial_upsampling=spatial_upsampling)
        files = tuple(
            self.locator.locate_file(os.path.join(d["sourceFolderList"][0], f))
            for d in definitions
            for f in d["fileList"][0]
        )
        if self.runner is None:
            self.runner = SRRuntime(self.video, self.flash)
        self.runner.load(files, 4 if self.split_value(spatial_upsampling)[1] == 4 else 2, init_pipe)

    def upscale(
        self,
        sample,
        spatial_upsampling,
        *,
        seed=0,
        frame_offset=0,
        creativity=4,
        abort_callback=None,
        progress_callback=None,
        **kwargs,
    ):
        scale = self.split_value(spatial_upsampling)[1]
        return self.runner.upscale(
            sample,
            scale,
            seed=int(seed or 0) + frame_offset,
            creativity=creativity,
            vae_config=kwargs.get("vae_config", 0),
            abort_callback=abort_callback,
            progress_callback=progress_callback,
        ), None

    def release_vram(self):
        if self.runner is not None:
            self.runner.release()
            self.runner = None


class ImageSRFlash(ImageSR):
    flash = True
    file_prefix = "Kandinsky_ImageSR_2_Flash_"
    description = "A lighter Kandinsky ImageSR 2.0: half the weights, and a ×1 choice that enhances a picture at its own size. It refines the whole picture in one step."
    method = "kandinsky_imagesr_flash"
    name = "Kandinsky ImageSR 2.0 Flash"
    scales = (1.0, 2.0, 4.0)


class VideoSR(ImageSR):
    video = True
    file_prefix = "Kandinsky_VideoSR_2_"
    description = "Two-step latent video super-resolution with a learned spatial upscaler."
    method = "kandinsky_videosr"
    name = "Kandinsky Video SR 2.0"
    repo = "DeepBeepMeep/Kandinsky6"
    scales = (2.0, 2.25, 4.0)

    def query_chunking(self, value):
        return self

    chunk_frame_step = 4
    overlap_frames = 9
    crossfade_overlap_outputs = True
    window_frames = 121

    @property
    def max_chunk_frames(self):
        return self.window_frames

    def upscale(self, sample, spatial_upsampling, *, frame_offset=0, progress_callback=None, **kwargs):
        count = sample.shape[1]
        if count <= self.window_frames:
            return super().upscale(
                sample, spatial_upsampling, frame_offset=frame_offset, progress_callback=progress_callback, **kwargs
            )

        from postprocessing.chunking import build_chunk_plan, join_chunk

        plans = build_chunk_plan(
            0,
            count,
            count,
            self.window_frames,
            frame_step=1,
            minimum_requested_frames=1,
            overlap_frames=self.overlap_frames,
        )
        result = tail = None
        written = 0
        for index, plan in enumerate(plans):
            start = plan.control_start_frame

            def report(label, current, total, unit):
                progress_callback(f"Window {index + 1}/{len(plans)} - {label}", current, total, unit)

            frames, _ = super().upscale(
                sample[:, start : start + plan.requested_frames],
                spatial_upsampling,
                frame_offset=frame_offset + start,
                progress_callback=report if progress_callback else None,
                **kwargs,
            )
            if frames is None:
                return None, None
            if result is None:
                result = frames.new_empty((frames.size(0), count, *frames.shape[-2:]))
            next_overlap = plans[index + 1].overlap_frames if index + 1 < len(plans) else 0
            pieces, tail, _ = join_chunk(
                self,
                frames,
                tail,
                overlap_frames=plan.overlap_frames,
                source_frames=plan.requested_frames,
                next_overlap_frames=next_overlap,
            )
            for piece in pieces:
                result[:, written : written + piece.shape[1]].copy_(piece)
                written += piece.shape[1]
        if written != count:
            raise RuntimeError(f"Kandinsky Video SR produced {written} frames for {count} input frames")
        return result, None
