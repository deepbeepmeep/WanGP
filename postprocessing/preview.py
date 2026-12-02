# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Live previews of post-processors.

A post-processor that can show its work in progress declares ``"preview_interval"`` (seconds between two previews) in its definition
(``query_upsampler_def()``) and receives ``preview_callback`` in ``upscale()``: a PostprocessPreview, or None when previews are off. It asks
``preview_callback.due()`` before building a picture (False while the Preview panel is closed, sooner than the interval after the last
one, or while a picture is being built), then calls ``preview_callback(image)`` with a PIL image or a tensor ([C, H, W] or [C, F, H, W],
uint8 or float in [-1, 1]; the first frame is shown) or an SvgPreview (SVG markup the browser draws), or
``preview_callback.render(make_image)`` to build it on a helper thread while the
processor goes on (make_image() returns such an image, or None for no preview); ``wait()`` before returning the output."""
import base64
import threading
import time

import torch
from PIL import Image


class SvgPreview:
    """A preview drawn by the browser from SVG markup (shown as an <img>: no script of the drawing runs)."""
    def __init__(self, markup):
        self.markup = markup

    def data_uri(self):
        return "data:image/svg+xml;base64," + base64.b64encode(self.markup.encode("utf-8")).decode("ascii")


def _image(image):
    return image if isinstance(image, (Image.Image, SvgPreview)) else tensor_to_image(image)


class PostprocessPreview:
    def __init__(self, send, is_open, interval):
        self.send, self.is_open, self.interval = send, is_open, float(interval)
        self.last = self.worker = None

    def due(self):
        busy = self.worker is not None and self.worker.is_alive()
        return not busy and self.is_open() and (self.last is None or time.monotonic() - self.last >= self.interval)

    def __call__(self, image):
        self.last = time.monotonic()
        self.send(_image(image))

    def render(self, make_image):
        self.last = time.monotonic()

        def work():
            image = make_image()
            if image is not None:
                self.send(_image(image))

        self.worker = threading.Thread(target=work, name="postprocess-preview", daemon=True)
        self.worker.start()

    def wait(self):
        """Call before returning the output: a preview built after it would replace the cleared preview."""
        if self.worker is not None:
            self.worker.join()


def tensor_to_image(tensor):
    frame = tensor[:, 0] if tensor.ndim == 4 else tensor
    if frame.dtype != torch.uint8:
        frame = frame.float().add(1).mul(127.5).round().clamp(0, 255).to(torch.uint8)
    array = frame.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(array[..., 0] if array.shape[2] == 1 else array)


def postprocess_preview(handler_def, send, is_open):
    """The preview_callback of a post-processor, None when it declares no preview."""
    interval = handler_def.get("preview_interval")
    return None if interval is None else PostprocessPreview(send, is_open, interval)
