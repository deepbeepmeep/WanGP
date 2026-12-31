# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The avatar's model (Vidu S3 Avatar Mini) in an offload object of the plugin's own, beside the queue's model slot, and WanGP's GPU lock
shared by the session's models."""
import contextlib
import math
import os
import threading

import torch

from .store import RESOLUTIONS

REGISTRY_NAME = "soulmancer_face"
GUEST_PROFILE = 0  # Profile 0 for main-queue generations while Soulmancer holds the slot's profile.

# "original" uses the body portrait alone, "focus"
# weights the matched face, "multires" also borrows fine detail from the close-up.
# Previous settings were "focus" for 720p and "original" for 480p.
FULL_BODY_IDENTITY = "focus"  # 720p
FULL_BODY_IDENTITY_480P = "multires"
FULL_BODY_DETAIL = True  # CPU detail recovery for a confidently matched, front-facing head
FULL_BODY_CANVAS = True  # False uses the conversation frame for both views


def _frame_size(height, width):
    """The refined frame is twice Vidu's backbone size on each axis."""
    from models.vidu_s3.vidu_s3_model import backbone_preset, model_resolution
    h, w = model_resolution(width, height, backbone_preset(width, height))
    return 2 * h, 2 * w


def _identity_mode(resolution):
    default = FULL_BODY_IDENTITY_480P if resolution == RESOLUTIONS["480p"] else FULL_BODY_IDENTITY
    override = os.environ.get("WANGP_SOULMANCER_BODY_IDENTITY", "").strip()
    mode = (override or default).strip().lower()
    if mode not in ("original", "focus", "multires"):
        raise ValueError("WANGP_SOULMANCER_BODY_IDENTITY must be original, focus or multires")
    return mode


def _portrait_focus(close, body, *, with_scale=False):
    """Locate a small matching head in the fitted full-length portrait, once on the CPU.

    The upright close-up normally frames the head in its upper middle. Use only a
    confident match there, never infer a head position from the character's name.
    """
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    def thumbnail(image):
        size = 240, max(1, round(240 * image.height / image.width))
        return np.asarray(image.convert("L").resize(size, Image.Resampling.BOX))

    try:
        with Image.open(close) as image:
            if image.height > 4 * image.width or image.width > 2 * image.height:
                return None
            source = ImageOps.exif_transpose(image).convert("L")
            portrait = thumbnail(source)
    except (OSError, ValueError):
        return None
    canvas = thumbnail(body)
    height, width = canvas.shape
    h = len(portrait)
    patch = portrait[round(h * .16):round(h * .59), 54:186]
    if not patch.size or patch.std() < 12:
        return None
    # Larger matches already have room for facial detail. Include them in the
    # search so that a smaller, less accurate match cannot win by default.
    best = .82
    match = None
    search = canvas[:height // 2]
    for size in (17, 20, 23, 26, 29, 33, 38, 44, 50, 58):
        rows = round(size * patch.shape[0] / patch.shape[1])
        if not 1 <= rows <= len(search):
            continue
        pattern = cv2.resize(patch, (size, rows), interpolation=cv2.INTER_AREA)
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(search, pattern, cv2.TM_CCOEFF_NORMED))
        if score > best:
            best = score
            match = ((x + size / 2) / width, (y + rows / 2) / height, size / width) if size <= .16 * height else None
    if best == .82 and .75 <= source.width / source.height <= 1.4:
        # A tilted head in a square close-up can miss the upright search. Compare
        # the face interior at a finer scale. A large head already has enough pixels.
        close_width = round(240 * source.width / source.height)
        gray = cv2.resize(np.asarray(source), (close_width, 240), interpolation=cv2.INTER_AREA)
        patch = gray[38:142, round(close_width * .225):round(close_width * .775)]
        width = round(480 * body.width / body.height)
        canvas = cv2.resize(np.asarray(body.convert("L")), (width, 480), interpolation=cv2.INTER_AREA)
        search = canvas[:192, width // 4:width - width // 4]
        best = .85
        h, w = patch.shape
        # A face of the same height occupies more of a tall frame's width.
        for size in range(32, min(80, search.shape[1] + 1), 4):
            rows, pad = round(size * h / w), int(size * .16)
            for angle in range(-24, 25, 6):
                matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, size / w)
                matrix[:, 2] += ((size - w) / 2, (rows - h) / 2)
                pattern = cv2.warpAffine(patch, matrix, (size, rows), borderMode=cv2.BORDER_REPLICATE)
                pattern = cv2.GaussianBlur(pattern, (3, 3), .65)[pad:-pad, pad:-pad]
                _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(search, pattern, cv2.TM_CCOEFF_NORMED))
                if score > best:
                    best = score
                    match = ((x + width // 4 - pad + size / 2) / width, (y - pad + rows / 2) / 480, size / width, angle)
    return match if with_scale or match is None else match[:2]


def _portrait_detail(close, body, match):
    """Build the conditioning portrait once, using the matched close-up for fine features.

    Sample at the fitted canvas resolution before the backbone halves it. Retain the
    wide shot's low-frequency shading and taper the correction inside the face. The
    original files, clothes, frame borders and generated video are never written to.
    """
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    cx, cy, span = match[:3]
    x, y = round(cx * body.width), round(cy * body.height)
    width = round(span * body.width)
    try:
        with Image.open(close) as image:
            portrait = ImageOps.exif_transpose(image).convert("RGB")
            w, h = portrait.size
            height = round(width * h * .43 / (w * .55))
            left, top = x - width // 2, y - height // 2
            if min(width, height) < 16 or left < 0 or top < 0 or left + width > body.width or top + height > body.height:
                return body
            face = portrait.resize((width, height), Image.Resampling.LANCZOS, box=(.225 * w, .16 * h, .775 * w, .59 * h))
            if len(match) > 3:
                face = face.rotate(match[3], resample=Image.Resampling.BICUBIC)
    except (OSError, ValueError):
        return body
    box = (left, top, left + width, top + height)
    base = np.asarray(body.crop(box), dtype=np.float32)
    delta = np.asarray(face, dtype=np.float32) - base
    coarse = cv2.GaussianBlur(delta, (0, 0), width * .115)
    yy, xx = np.ogrid[:height, :width]
    distance = ((xx + .5 - width / 2) / (.39 * width)) ** 2 + ((yy + .5 - height / 2) / (.412 * height)) ** 2
    mask = np.clip((1. - distance) * 1.6, 0., 1.).astype(np.float32)[..., None]
    patch = np.clip(base + mask * .75 * (delta - coarse), 0, 255).round().astype(np.uint8)
    result = body.copy()
    result.paste(Image.fromarray(patch), box)
    return result


def _soften_previous_setting(image, center):
    """Reduce competing scenery in a conditioning copy when a new background is requested."""
    from PIL import Image, ImageFilter

    width, height = image.size
    # Keep the standing subject sharp. Feather only the sides of the source
    # so the old room's furnishings do not reappear behind a moving subject.
    left = min(.33, center - .15)
    right = max(.67, center + .15)
    sides = Image.new("L", image.size, 255)
    sides.paste(0, (max(0, int(left * width)), 0, min(width, int(right * width)), height))
    return Image.composite(image.filter(ImageFilter.GaussianBlur(round(.03 * width))), image,
                           sides.filter(ImageFilter.GaussianBlur(.06 * width)))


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
        self._sizes = {}  # size(): portrait, settings and framing -> Solo and Group dimensions
        self._portrait_matches = {}

    def _body_focus(self, close, portrait, image, *, with_scale=False):
        """Cache only coordinates. Editing either portrait or changing the canvas invalidates the match."""
        try:
            key = (close, os.stat(close).st_mtime_ns, portrait, os.stat(portrait).st_mtime_ns, image.size)
        except (OSError, TypeError):
            return None
        if key not in self._portrait_matches:
            if len(self._portrait_matches) >= 32:
                self._portrait_matches.clear()
            self._portrait_matches[key] = _portrait_focus(close, image, with_scale=True)
        match = self._portrait_matches[key]
        return match if with_scale or match is None else match[:2]

    def load(self, model_type, config, profile, options=None):
        """Load the selected avatar schedule and precision with the requested text encoder.
        The resolved Q4 format is part of options, so a change in Performance reloads the weights."""
        from shared.utils import offload_registry
        with self.lock:
            if self.model is not None and (self.model_type, self.config, self.profile, self.options) == (model_type, config, profile, options):
                return
            self._release()
            self.options = options
            from models.vidu_s3.avatar_options import avatar_loading
            with avatar_loading(options):
                self.model, self.offloadobj = self.plugin.load_models(model_type, override_profile=profile, output_type="video", config_id=config, track_as_main=False,
                                                                      overrides={"transformer_quantization": (options or {}).get("q4_format", "int8"), "text_encoder_quantization": "int8", "compilation": "cudagraph"})
            self.offloadobj.make_suspendable()  # before its first run: its CUDA graphs are kept when it makes room for Deepy (a first suspend drops those captured before)
            self.model_type, self.config, self.profile = model_type, config, profile
            offload_registry.register_offloadobj(REGISTRY_NAME, self.offloadobj, self.release)

    def _fitted(self, portrait, resolution, model_type, size=None, *, full_body=False, solo=False):
        """Return (image, height, width). Solo keeps the entire portrait, a group shares one crop size."""
        from PIL import Image, ImageOps
        from shared.utils.utils import calculate_dimensions_and_resize_image
        model_def = self.plugin.get_model_def(model_type)
        width, height = (int(value) for value in resolution.split("x")) if size is None else size[::-1]
        fit_canvas = 2 if size is not None or model_def.get("lock_resolutions", False) else self.plugin.server_config.get("fit_canvas", 0)
        image = ImageOps.exif_transpose(Image.open(portrait)).convert("RGB")
        if full_body and size is not None:
            # The shared canvas of a group can be wider than a standing portrait.
            return ImageOps.pad(image, (width, height), Image.Resampling.LANCZOS, color=image.getpixel((0, 0))), height, width
        if solo and size is not None:
            # The model's grid rarely matches the photograph exactly. Extend its
            # edges to the grid without trimming the picture or stretching faces.
            import numpy as np
            scale = min(width / image.width, height / image.height)
            w, h = (max(1, round(side * scale)) for side in image.size)
            image = image.resize((w, h), Image.Resampling.LANCZOS)
            dx, dy = width - w, height - h
            if dx or dy:
                pad = ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2), (0, 0))
                image = Image.fromarray(np.pad(np.asarray(image), pad, mode="edge"))
            return image, height, width
        if size is not None and image.width / image.height < width / height:
            # For a tall portrait, take more of the extra height from below the shoulders.
            return ImageOps.fit(image, (width, height), Image.Resampling.LANCZOS, centering=(.5, .25)), height, width
        return calculate_dimensions_and_resize_image(image, height, width, fit_canvas, fit_canvas == 2, block_size=model_def.get("vae_block_size", 16))

    def size(self, portrait, resolution, model_type, *, full_body=False, solo=False):
        """Return (height, width). The picker needs both shapes, so read the photo once for Solo and Group."""
        from PIL import Image, ImageOps
        from shared.utils.utils import calculate_new_dimensions
        body = full_body and FULL_BODY_CANVAS
        fit_canvas = self.plugin.server_config.get("fit_canvas", 0)
        key = (str(portrait), os.stat(portrait).st_mtime_ns, resolution, model_type, fit_canvas, body)
        if key not in self._sizes:
            with Image.open(portrait) as source:
                w, h = ImageOps.exif_transpose(source).size
            width, height = map(int, resolution.split("x"))
            side = math.sqrt(width * height) / 32

            def canvas(aspect, blocks):
                return 32 * round(blocks / math.sqrt(aspect)), 32 * round(blocks * math.sqrt(aspect))

            if body:
                # Leave room for movement in a standing portrait.
                single = group = canvas(max(.54, min(1., w / h)), round(side))
            else:
                # Use the actual video grid for edge padding. Vidu rounds the pixel
                # budget as well as each side, which can move a side by one block.
                single = _frame_size(*canvas(max(.5, min(2., w / h)), round(side)))
                model_def = self.plugin.get_model_def(model_type)
                if model_def.get("lock_resolutions", False):
                    fit_canvas = 2
                block = model_def.get("vae_block_size", 16)
                gh, gw = calculate_new_dimensions(height, width, h, w, fit_canvas, block_size=block)
                # Fitting an extreme panorama inside the preset can round its height to zero.
                group = max(block, gh), gw
                # A tall photo must not force every other speaker into a narrow crop.
                if group[1] < .75 * group[0]:
                    group = canvas(.75, side)
            self._sizes[key] = single, group
        single, group = self._sizes[key]
        return single if solo else group

    def frame_aspect(self, portrait, resolution, model_type, *, full_body=False, solo=False):
        size = self.size(portrait, resolution, model_type, full_body=full_body, solo=solo)
        height, width = _frame_size(*size)
        return width / height

    def generate(self, portrait, audio, prompt, resolution, seed, frames, kv_cache, upscale, idle_kv=None, size=None, references=(), spatial_handoff=None,
                 dlss_stabilize=False, identity_portrait=None, prepare_during_opening=False, full_body=False, close_portrait=None,
                 replace_background=False, preview_feed=None, solo=False):
        """A run: returns when its audio (a LiveFeed's address) ends. The portrait is fitted to size (height, width);
        kv_cache: the model's KV Cache setting; upscale: the spatial upsampling value the model applies to
        its frames ("": none), its files downloaded the first time; references: the stream's first reference images (PIL), <Image1>... of
        prompt."""
        from postprocessing import spatial_upsamplers
        from shared.attention import attention_shared_state
        from shared.utils.default_device import call_with_default_device
        from shared.utils.download import process_files_def
        from shared.utils.utils import convert_image_to_tensor
        model_def = self.plugin.get_model_def(self.model_type)
        image, height, width = self._fitted(portrait, resolution, self.model_type, size, full_body=full_body, solo=solo)
        body_path = portrait if identity_portrait is None else identity_portrait
        if identity_portrait is not None:
            identity_portrait = self._fitted(identity_portrait, resolution, self.model_type, size, full_body=full_body, solo=solo)[0]
        if upscale:
            spatial_upsamplers.download_for_value(upscale, process_files_def)
        upsampling = {"spatial": upscale, "temporal": "", "spatial_parameters": {}, "temporal_parameters": {}} if upscale else None
        intensity = dlss_intensity(upscale)
        focus = None
        if (full_body and close_portrait and (identity_portrait is None or preview_feed is not None and FULL_BODY_DETAIL)
                and resolution in (RESOLUTIONS["480p"], RESOLUTIONS["720p"])
                and self.options):
            pdd = self.options.get("pdd")
            mode = _identity_mode(resolution)
            if mode != "original":
                # On a restart the rendered frame is never a reference photograph.
                body = image if identity_portrait is None else identity_portrait
                match = self._body_focus(close_portrait, body_path, body, with_scale=True)
                if match is not None and pdd and preview_feed is not None and FULL_BODY_DETAIL:
                    from .portrait_detail import PortraitDetail
                    preview_feed.jpeg_filter = PortraitDetail(body, match)
                if match is not None and identity_portrait is None:
                    focus = match[:2]
                    if pdd and mode == "multires":
                        detailed = _portrait_detail(close_portrait, image, match)
                        if replace_background and detailed is not image:
                            detailed = _soften_previous_setting(detailed, match[0])
                        image = detailed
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
                                     model_upsampling=upsampling, identity_portrait=identity_portrait, portrait_focus=focus)

    def encode_directions(self, captions):
        """Encodes the captions of directions to come into the model's text encoder cache, in one pass: the chunk that takes each one finds
        it there instead of running the text encoder on the voice's way. The caller holds the GPU (the session's turn)."""
        from shared.attention import attention_shared_state
        from shared.utils.default_device import call_with_default_device
        model = self.model
        with torch.no_grad(), attention_shared_state():
            call_with_default_device(self.plugin.get_model_def(self.model_type), self.model_type, model.text_encoder_cache.encode, model.text_encoder.encode,
                                     list(dict.fromkeys(captions)), device=model.device, parallel=True)

    def preview_video(self, prepare, *args):
        """Borrow an idle run on Deepy's worker under the same GPU turn as the voice."""
        from shared.attention import attention_shared_state
        from shared.utils.default_device import call_with_default_device
        with torch.no_grad(), attention_shared_state():
            try:
                return call_with_default_device(self.plugin.get_model_def(self.model_type), self.model_type, prepare, *args)
            finally:
                # The worker may rewind Deepy immediately. Finish provisional writes
                # and return any borrowed blocks before releasing the speaker turn.
                torch.cuda.current_stream(self.model.device).synchronize()
                self.offloadobj.park()

    def prepare_voice(self):
        """Offer video blocks to the speech thread and report whether video can run between audio chunks."""
        if self.offloadobj is not None:
            self.offloadobj.park()
        if self.options and self.options["refinement"] == "full":
            # The full-size decoder and a running ZONOS line exceed the 6 GiB budget even with all blocks streamed.
            from mmgp import runtime
            return runtime.vram_capacity() > 6 * 2**30
        return True

    def make_room(self, residency=None):
        """Only a live conversation with room for its next turn keeps the video stages parked."""
        if self.offloadobj is not None:
            if residency is not None and residency.park_avatar(self.offloadobj):
                return
            if residency is not None and residency.enabled:
                self.offloadobj.suspend(collect=False)
            else:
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
