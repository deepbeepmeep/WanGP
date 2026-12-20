# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""TaoMate-RefVSR for existing videos and the Ref2VA draft before decoding."""
from contextlib import contextmanager
import os

from postprocessing.h3_windows import FRAME_OFFSET, H3WindowProcess, MAX_WINDOW_FRAMES, TEMPORAL_STRIDE, window_config, windowed
from postprocessing.spatial_upsamplers import SimpleScaleSuffixMixin, read_config_section
from shared.utils.download import resolve_download_gen, send_download_status
from .constants import LATENT_UPSCALER_FOLDER, REFVSR_LORA_KEY, REFVSR_UPSAMPLER
from .minimax_h3_handler import REF2VA_PRUNED_ARCHITECTURE, REPO_ID

NAME = "TaoMate-RefVSR"
METHOD = "taomaterefvsr"
SCALES = (2.0, 3.0, 4.0)
TEXT_CONFIG = "gguf_q4_k_m"
DEFAULT_PROMPT = ("Restore detail using the supplied pictures. Preserve the subject, lettering, textures, motion, "
                  "framing, lighting and timing of the original video.")
UI = ("postprocessing", "late_postprocessing", "media_flow")
HANDLER = H3WindowProcess("taomate_refvsr", METHOD, False, DEFAULT_PROMPT)


def resizer_files():
    return {"repoId": REPO_ID, "sourceFolderList": [LATENT_UPSCALER_FOLDER], "fileList": [[REFVSR_UPSAMPLER]]}


@contextmanager
def borrowed_resizer(offloadobj, init_pipe=None):
    """The borrowed pipeline keeps its normal upscaler. Only the paired resizer has a temporary MMGP owner."""
    from mmgp import offload
    from postprocessing.face_refiner.bridge import PrivateRuntime
    from shared.attention import attention_shared_state
    from .minimax_h3_main import _load_latent_upscaler

    if init_pipe is None:
        import wgp
        from functools import partial
        from postprocessing import spatial_upsamplers
        init_pipe = partial(wgp.init_pipe, output_type="video", extension=spatial_upsamplers)
    if offloadobj is not None:
        offloadobj.unload_all()
    with attention_shared_state():
        runtime = PrivateRuntime(NAME + " Latent Upscaler")
        try:
            model = _load_latent_upscaler(os.path.join(LATENT_UPSCALER_FOLDER, REFVSR_UPSAMPLER))
            pipe, kwargs = {"latent_upscaler": model}, {}
            profile = init_pipe(pipe, kwargs, 0)
            runtime.adopt(model, offload.profile(pipe, profile_no=profile, quantizeTransformer=False, **kwargs))
            yield model
        finally:
            runtime.release()


class TaoMateRefVSR(SimpleScaleSuffixMixin):
    def __init__(self, server_config, files_locator):
        self.server_config = server_config
        self.runtime = None

    @staticmethod
    def default_config():
        return {"window_size": 73, "window_overlap": 5}

    @classmethod
    def normalize_config_section(cls, config):
        return window_config(config, cls.default_config())

    def config(self):
        return read_config_section(self.server_config, self)

    def create_config_ui(self, gr, config, *, lock_config=False):
        with gr.Row():
            size = gr.Slider(FRAME_OFFSET, MAX_WINDOW_FRAMES, value=config["window_size"], step=TEMPORAL_STRIDE, label="Sliding Window Size",
                             info="Frames restored together. Smaller windows reduce memory use.", interactive=not lock_config)
            overlap = gr.Slider(1, config["window_size"] // 2, value=config["window_overlap"], step=1, label="Sliding Window Overlap",
                                info="Frames crossfaded between adjacent windows.", interactive=not lock_config)

        def limit_overlap(frames, current):
            maximum = int(frames) // 2
            return gr.update(maximum=maximum, value=min(int(current), maximum))

        size.input(limit_overlap, inputs=[size, overlap], outputs=overlap, show_progress="hidden")
        return [("window_size", size), ("window_overlap", overlap)]

    @staticmethod
    def query_chunking(value):
        return HANDLER

    @staticmethod
    def enabled():
        return True

    @staticmethod
    def query_upsampler_def():
        return {
            "name": NAME, "media": ("video",), "profile": "video", "upsampler_types": ("postprocessing",),
            "postprocessing_category": "upsampler", "config_key": "taomate_refvsr",
            "methods": [(NAME, METHOD)],
            "multipliers": {METHOD: SCALES}, "default_spatial_upsampling": METHOD + "*2", "pos": 30,
            "source_audio_conditioning": True, "default_prompt": DEFAULT_PROMPT, "progress_label": NAME,
            "description": "Use matching photos to restore lettering, faces and textures throughout a video. Check fine text in motion. Adjust sliding windows in Extensions and spatial tiling below. Research and demonstration only under the MiniMax H3 terms.",
            "method_parameters": {METHOD: [
                {"name": "prompt", "type": "string", "label": "Restoration Prompt", "ui": ("postprocessing", "late_postprocessing"), "default": "", "required": False,
                 "description": "Describe the shot and which details to take from <Picture 1>, <Picture 2> and so on. Leave empty to use the source prompt."},
                {"name": "reference_images", "type": "array", "media_type": "image", "multiple": True, "ui": UI,
                 "default": [], "label": "Reference Images in Prompt Order", "required": False,
                 "description": "Clear matching photos of the same subject. During generation the original references are used when omitted."},
                {"name": "refvsr_strength", "setting": "strength", "type": "number", "minimum": 0.01, "maximum": 1.0, "step": 0.01,
                 "default": 0.5, "ui": UI, "label": "Denoising Strength", "required": False,
                 "description": "Higher values redraw more detail and can change the subject."},
                {"name": "refvsr_steps", "setting": "steps", "type": "integer", "minimum": 1, "maximum": 2, "step": 1,
                 "default": 2, "ui": UI, "label": "Restoration Steps", "required": False,
                 "description": "Use two Euler steps for detail or one for a quicker preview."},
                {"name": "refvsr_opening", "setting": "opening", "type": "string", "component": "dropdown", "ui": UI,
                 "enum": ["Off", "First Reference"], "default": "Off", "label": "HD Opening Frame", "required": False,
                 "description": "Choose First Reference only when the first photo matches the opening frame, including its composition."},
                {"name": "refvsr_tiling", "setting": "tiling", "type": "string", "component": "dropdown", "ui": UI,
                 "enum": ["Off", "2x2"], "default": "Off", "label": "Spatial Tiling", "required": False,
                 "description": "Use four overlapping tiles per restoration step to reduce peak memory. May change details near joins."},
            ]},
        }

    def validate_upsampling(self, value, image_mode):
        if image_mode or self.split_value(value) not in [(METHOD, scale) for scale in SCALES]:
            return "TaoMate-RefVSR upscales videos by 2×, 3× or 4×"
        return ""

    @staticmethod
    def _adapter_path(wgp):
        base = REF2VA_PRUNED_ARCHITECTURE
        return wgp.get_lora_local_path(wgp.get_lora_dir(base), wgp.get_model_def(base)[REFVSR_LORA_KEY])

    @staticmethod
    def query_download_defs():
        return [resizer_files()]

    def query_checkpoint_inventory(self):
        return [{"model_types": [REF2VA_PRUNED_ARCHITECTURE], "download_defs": self.query_download_defs(),
                 "model_lora_keys": {REF2VA_PRUNED_ARCHITECTURE: [REFVSR_LORA_KEY]}}]

    def download(self, process_files, send_cmd=None, status_text=None, spatial_upsampling=None):
        send_download_status(send_cmd, status_text)
        process_files(**resizer_files())
        import wgp
        from .minimax_h3_handler import family_handler

        base = REF2VA_PRUNED_ARCHITECTURE
        definition = wgp.get_model_def(base)
        gen = resolve_download_gen()
        adapter = self._adapter_path(wgp)
        if not os.path.isfile(adapter):
            os.makedirs(os.path.dirname(adapter), exist_ok=True)
            wgp.download_file(definition[REFVSR_LORA_KEY], adapter, gen=gen)
        context = wgp.get_loaded_model_context()
        if context is not None and self.supports_loaded_model(spatial_upsampling, context):
            return True
        definition = family_handler.resolve_runtime_model_def({**definition, **definition["system_configs"][TEXT_CONFIG]},
                                                              {"transformer_quantization": wgp.transformer_quantization})
        transformer = wgp.get_model_filename(base, wgp.transformer_quantization, wgp.transformer_dtype_policy, model_def=definition)
        wgp.download_models(transformer, base, 0, -1, model_def=definition, gen=gen)
        text = wgp.get_model_filename(base, wgp.text_encoder_quantization, wgp.transformer_dtype_policy, URLs=definition["text_encoder_URLs"])
        wgp.download_models(text, base, 2, -1, force_path=definition["text_encoder_folder"], model_def=definition, gen=gen)
        return True

    @staticmethod
    def supports_loaded_model(value, context, **kwargs):
        return (REFVSR_LORA_KEY in context.model_def and getattr(context.model, "refinement_api", None) == "masked_video_sigma_v1"
                and context.model.transformer.dwd_head is None and not context.model.vae.upsampling)

    def load_upsampler(self, spatial_upsampling, *, process_files, **kwargs):
        import wgp
        from postprocessing.face_refiner.bridge import PrivateRuntime

        if self.runtime is None:
            self.runtime = PrivateRuntime(NAME)
        if self.runtime.model is None:
            self.download(process_files, spatial_upsampling=spatial_upsampling)
            self.runtime.adopt(*wgp.load_models(REF2VA_PRUNED_ARCHITECTURE, override_profile=0, output_type="video", config_id=TEXT_CONFIG,
                                                track_as_main=False, extension=True, disable_pinning=True, refvsr_postprocessing=True,
                                                gen=resolve_download_gen()))

    def release_private_runtime(self):
        if self.runtime is not None:
            self.runtime.release()
            self.runtime = None

    release_vram = release_private_runtime

    @windowed
    def upscale(self, sample, spatial_upsampling, *, loaded_model_context=None, init_pipe=None, prompt="", reference_images=None,
                strength=0.5, steps=2, opening="Off", tiling="Off", frame_offset=0, fps=24.0, seed=0, vae_tile_size=None, audio_waveform=None, audio_sample_rate=0,
                source_audio_path=None, audio_frame_offset=0, progress_callback=None, abort_callback=None, still_image=False, **kwargs):
        import wgp
        from postprocessing.face_refiner.bridge import model_step_callback
        from postprocessing.h3_face_refiner.runtime import slice_audio_for_window, turbo_lora
        from .refvsr import upscale_video

        error = self.validate_upsampling(spatial_upsampling, still_image)
        if error:
            raise ValueError(error)
        if tiling not in ("Off", "2x2"):
            raise ValueError("Choose Off or 2x2 for TaoMate-RefVSR Spatial Tiling")
        tiled = tiling == "2x2"
        images = wgp.clean_image_list(reference_images or [])
        if images is None:
            raise ValueError("TaoMate-RefVSR needs valid reference images in prompt order")
        if opening == "First Reference" and not images:
            raise ValueError("HD Opening Frame requires a matching first reference image")
        if audio_waveform is not None or source_audio_path:
            frames = sample.shape[1]
            audio_waveform, audio_sample_rate = slice_audio_for_window(audio_waveform, audio_sample_rate, source_audio_path,
                                                                      audio_frame_offset, frames, frames, fps)
        context = loaded_model_context
        pipeline = context.model if context else self.runtime.model
        model_type = context.base_model_type if context else REF2VA_PRUNED_ARCHITECTURE
        adapter = self._adapter_path(wgp)
        resizer = borrowed_resizer(context.offloadobj, init_pipe) if context else None
        callback = model_step_callback(pipeline, abort_callback, progress_callback, NAME, int(steps) * (4 if tiled else 1))
        saved_interrupt = pipeline._interrupt
        try:
            pipeline._interrupt = False
            with turbo_lora(pipeline, adapter, model_type, 1.0):
                result = upscale_video(pipeline, sample, audio_waveform, audio_sample_rate, scale=int(self.split_value(spatial_upsampling)[1]),
                                       prompt=str(prompt or "").strip() or DEFAULT_PROMPT, images=images, hd_first=opening == "First Reference" and not frame_offset,
                                       tiled=tiled, seed=int(seed or 0), fps=float(fps), strength=float(strength), steps=int(steps), callback=callback,
                                       set_progress_status=progress_callback, vae_tile_size=vae_tile_size, upscaler_context=resizer)
            return result, None
        finally:
            pipeline._interrupt = saved_interrupt
