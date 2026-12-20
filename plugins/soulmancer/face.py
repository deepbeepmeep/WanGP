# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The avatar's model (Vidu S3 Avatar Mini) in an offload object of the plugin's own, beside the queue's model slot, and WanGP's GPU lock
shared by the session's models."""
import contextlib
import math
import os
import threading

import torch

REGISTRY_NAME = "soulmancer_face"
GUEST_PROFILE = 3.5  # the generations made during a session (Deepy's, the user's): Profile 3+, none of the reserved RAM keeping the session's models


def dlss_intensity(upscale):
    """Fixed for Soulmancer. Other upscalers receive no intensity."""
    return 0.25 if (upscale or "").partition("*")[0] == "dlss5" else None


class GpuHolds:
    """WanGP's GPU lock, held while any of the session's models works (the avatar's chunks, the voice's lines): Deepy and the queue's
    generations wait for it, a running generation pausing at its next step when the avatar needs it. Given back when they are all done, the
    models staying loaded until the next process taking the GPU calls make_room."""
    PROCESS, NAME = "soulmancer", "Soulmancer"

    def __init__(self, deepy, make_room):
        self.deepy, self.make_room = deepy, make_room
        self.users, self.held, self.lock = set(), False, threading.Lock()

    def hold(self, user):
        with self.lock:
            self.users.add(user)
            if not self.held:
                self.deepy.acquire_gpu(self.PROCESS, self.NAME)
                self.held = True

    def free(self, user):
        with self.lock:
            self.users.discard(user)
            if self.held and not self.users:
                self.deepy.release_gpu(self.PROCESS, self.NAME, on_take=self.make_room)
                self.held = False

    @contextlib.contextmanager
    def holding(self, user):
        self.hold(user)
        try:
            yield
        finally:
            self.free(user)

    def close(self):
        with self.lock:
            self.users.clear()
            if self.held:
                self.deepy.release_gpu(self.PROCESS, self.NAME)
                self.held = False
            else:
                self.deepy.forget_gpu(self.PROCESS)


class Face:
    """Vidu S3 Avatar Mini, loaded by WanGP into an offload object of the plugin's own (registered for WanGP's unload tool) and kept from a
    session's first run to its end: the queue's model slot stays free for generations, the runs of every character use it."""

    def __init__(self, plugin):
        self.plugin = plugin
        self.options = None
        self.model = self.offloadobj = self.model_type = self.config = self.profile = None
        self.lock = threading.Lock()
        self._sizes = {}  # size(): (portrait, its date, resolution, model type, fit canvas) -> (height, width)

    def load(self, model_type, config, profile, options=None):
        """model_type: the Weights setting's model (one per format); config: its loading config (the Text Encoder setting's 4-bit encoder).
        Its backbone loads in INT8 whatever WanGP's Model Weights setting (the other models' files are 4-bit), its text encoder in 8-bit
        unless config takes the 4-bit one. Its blocks always run as CUDA graphs, whatever WanGP's Compilation setting: a chunk is a few
        hundred small kernels per pass, eagerly 2 to 8 times slower (a 15 s line made in 60 s on a 24 GB card)."""
        from shared.utils import offload_registry
        with self.lock:
            if self.model is not None and (self.model_type, self.config, self.profile, self.options) == (model_type, config, profile, options):
                return
            self._release()
            self.options = options
            from models.vidu_s3.avatar_options import avatar_loading
            with avatar_loading(options):
                self.model, self.offloadobj = self.plugin.load_models(model_type, override_profile=profile, output_type="video", config_id=config, track_as_main=False,
                                                                      overrides={"transformer_quantization": "int8", "text_encoder_quantization": "int8", "compilation": "cudagraph"})
            self.offloadobj.make_suspendable()  # before its first run: its CUDA graphs are kept when it makes room for Deepy (a first suspend drops those captured before)
            self.model_type, self.config, self.profile = model_type, config, profile
            offload_registry.register_offloadobj(REGISTRY_NAME, self.offloadobj, self.release)

    def _fitted(self, portrait, resolution, model_type, size=None):
        """The portrait fitted to the resolution as WanGP fits a Start Image: (image, height, width). size: (height, width) to crop it to
        instead (a group's characters share one size)."""
        from PIL import Image, ImageOps
        from shared.utils.utils import calculate_dimensions_and_resize_image
        model_def = self.plugin.get_model_def(model_type)
        width, height = (int(value) for value in resolution.split("x")) if size is None else size[::-1]
        fit_canvas = 2 if size is not None or model_def.get("lock_resolutions", False) else self.plugin.server_config.get("fit_canvas", 0)
        image = ImageOps.exif_transpose(Image.open(portrait)).convert("RGB")
        if size is not None and image.width / image.height < width / height:
            # For a tall portrait, take more of the extra height from below the shoulders.
            return ImageOps.fit(image, (width, height), Image.Resampling.LANCZOS, centering=(.5, .25)), height, width
        return calculate_dimensions_and_resize_image(image, height, width, fit_canvas, fit_canvas == 2, block_size=model_def.get("vae_block_size", 16))

    def size(self, portrait, resolution, model_type):
        """The (height, width) of a run of portrait at resolution: runs of one size are made in turns (they share the model's caches); the
        page's card takes its shape. Kept per portrait file and settings."""
        key = (str(portrait), os.path.getmtime(portrait), resolution, model_type, self.plugin.server_config.get("fit_canvas", 0))
        if key not in self._sizes:
            height, width = self._fitted(portrait, resolution, model_type)[1:]
            # One tall portrait used to force every speaker into a phone-shaped crop.
            # Aim for at least 3:4 at the same pixel budget, on the backbone's 16px grid.
            if width / height < .75:
                w, h = map(int, resolution.split("x"))
                side = math.sqrt(w * h)
                height = 32 * round(side / math.sqrt(.75) / 32)
                width = 32 * round(side * math.sqrt(.75) / 32)
            self._sizes[key] = height, width
        return self._sizes[key]

    def frame_aspect(self, portrait, resolution, model_type):
        """The width / height of a run's frames: twice the backbone size the model takes for the fitted portrait (model_resolution)."""
        from models.vidu_s3.vidu_s3_model import backbone_preset, model_resolution
        height, width = self.size(portrait, resolution, model_type)
        backbone_height, backbone_width = model_resolution(width, height, backbone_preset(width, height))
        return backbone_width / backbone_height

    def generate(self, portrait, audio, prompt, resolution, seed, frames, kv_cache, upscale, idle_kv=None, size=None, references=(), spatial_handoff=None,
                 dlss_stabilize=False, identity_portrait=None, prepare_during_opening=False):
        """A run: returns when its audio (a LiveFeed's address) ends. The portrait is fitted to the resolution as WanGP fits a Start Image,
        or cropped to size (height, width); kv_cache: the model's KV Cache setting; upscale: the spatial upsampling value the model applies to
        its frames ("": none), its files downloaded the first time; references: the stream's first reference images (PIL), <Image1>... of
        prompt."""
        from postprocessing import spatial_upsamplers
        from shared.attention import attention_shared_state
        from shared.utils.default_device import call_with_default_device
        from shared.utils.download import process_files_def
        from shared.utils.utils import convert_image_to_tensor
        model_def = self.plugin.get_model_def(self.model_type)
        image, height, width = self._fitted(portrait, resolution, self.model_type, size)
        if identity_portrait is not None:
            identity_portrait = self._fitted(identity_portrait, resolution, self.model_type, size)[0]
        if upscale:
            spatial_upsamplers.download_for_value(upscale, process_files_def)
        upsampling = {"spatial": upscale, "temporal": "", "spatial_parameters": {}, "temporal_parameters": {}} if upscale else None
        intensity = dlss_intensity(upscale)
        if intensity is not None:
            upsampling["spatial_parameters"]["intensity"] = intensity
            if dlss_stabilize:
                upsampling["spatial_parameters"]["stabilize"] = True
            if prepare_during_opening:
                upsampling["spatial_parameters"]["prepare_during_opening"] = True
        if upsampling and spatial_handoff is not None:
            upsampling["spatial_handoff"] = spatial_handoff
        with torch.no_grad(), attention_shared_state():
            call_with_default_device(model_def, self.model_type, self.model.generate, input_prompt=prompt, image_start=convert_image_to_tensor(image), audio_guide=audio, input_ref_images=list(references) or None,
                                     height=height, width=width, frame_num=frames, seed=seed, custom_settings={"live_audio": "off", "kv_cache": kv_cache, "idle_kv": idle_kv},
                                     model_upsampling=upsampling, identity_portrait=identity_portrait)

    def encode_directions(self, captions):
        """Encodes the captions of directions to come into the model's text encoder cache, in one pass: the chunk that takes each one finds
        it there instead of running the text encoder on the voice's way. The caller holds the GPU (the session's turn)."""
        from shared.attention import attention_shared_state
        from shared.utils.default_device import call_with_default_device
        model = self.model
        with torch.no_grad(), attention_shared_state():
            call_with_default_device(self.plugin.get_model_def(self.model_type), self.model_type, model.text_encoder_cache.encode, model.text_encoder.encode,
                                     list(dict.fromkeys(captions)), device=model.device, parallel=True)

    def prepare_voice(self):
        """Offer video blocks to the speech thread and report whether video can run between audio chunks."""
        if self.offloadobj is not None:
            self.offloadobj.park()
        if self.options and self.options["refinement"] == "full":
            # The full-size decoder and a running ZONOS line exceed the 6 GiB budget even with all blocks streamed.
            from mmgp import runtime
            return runtime.vram_capacity() > 6 * 2**30
        return True

    def make_room(self, engine=None):
        """A reduced Avatar can coexist with dense Bonsai under MMGP's allocator, giving VRAM back on demand.
        For MoE Deepy retain immediate suspension so its experts see all the free room when they are placed."""
        if self.offloadobj is not None:
            config = self.plugin.server_config
            if engine is not None:
                config = engine.apply(config)
            reduced = self.options and self.options["refinement"] != "full"
            from mmgp import runtime
            if reduced and runtime.vram_capacity() >= 12 * 2**30 and config.get("prompt_enhancer_quantization") in ("gguf_ptq1", "gguf_ptq1_25"):
                from shared.remote_llm.config import ENGINE_QWEN38_27B, resolve_role_engine
                if resolve_role_engine(config, "deepy") == ENGINE_QWEN38_27B and self.offloadobj.park():
                    return
            self.offloadobj.suspend()

    def release(self):
        with self.lock:
            self._release()

    def _release(self):
        from mmgp import offload
        from shared.utils import offload_registry
        if self.offloadobj is not None:
            offload_registry.unregister_offloadobj(REGISTRY_NAME, self.offloadobj)
            self.offloadobj.release()
            offload.flush_torch_caches()
        self.model = self.offloadobj = self.model_type = self.config = self.profile = None
