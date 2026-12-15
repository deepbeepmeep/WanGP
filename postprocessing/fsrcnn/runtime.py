# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""FSRCNN ×2 luminance network from Saafke/FSRCNN_Tensorflow (Apache-2.0).

https://github.com/Saafke/FSRCNN_Tensorflow/blob/master/models/FSRCNN_x2.pb
The converted checkpoint stores OIHW convolutions and the output bias repeated
on all four subpixel channels. It needs no TensorFlow or OpenCV DNN runtime.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from mmgp import offload
from shared.utils import files_locator


class FSRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (1, 56, 12, 12, 12, 12, 12, 56, 4)
        self.layers = nn.ModuleList(nn.Conv2d(channels[i], channels[i+1], k, padding=k//2)
                                    for i, k in enumerate((5, 1, 3, 3, 3, 3, 1, 1)))
        self.activations = nn.ModuleList(nn.PReLU(c) for c in channels[1:-1])

    def forward(self, y):
        for layer, activation in zip(self.layers, self.activations):
            y = activation(layer(y))
        return F.pixel_shuffle(self.layers[-1](y), 2)


def _load(checkpoint, device):
    with torch.device("meta"):
        model = FSRCNN()
    offload.load_model_data(model, files_locator.locate_file(checkpoint), default_dtype=torch.float16, verboseLevel=0)
    # One set of 17 KiB of filters for this stream. No second offload manager
    # alongside the running generator, no persistent GPU model between streams.
    model.load_state_dict(offload.move_tensors(model.state_dict(), device), assign=True)
    return model.eval().requires_grad_(False)


class Stream:
    frame_multiplier = 1

    def __init__(self, width, height, scale, checkpoint):
        self.width, self.height = width, height
        self.output_width, self.output_height = (max(2, 2 * math.floor(s * scale / 2 + 0.5)) for s in (width, height))
        self.device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        self.model = _load(checkpoint, self.device)
        self.closed = False

    def warmup(self):
        # Loading finishes before the producer submits its first frame.
        pass

    def restart(self):
        # No temporal state. A matching stream can reuse the loaded filters.
        pass

    def release(self):
        self.model = None
        self.closed = True

    def _luminance(self, y):
        # The 5x5 and four 3x3 layers need a six-pixel halo. Limit temporary
        # feature maps on large stills without splitting a normal avatar frame.
        h, w = y.shape[-2:]
        tile = 768
        if max(h, w) <= tile:
            return self.model(y)
        result = y.new_empty((1, 1, h*2, w*2))
        for top in range(0, h, tile):
            for left in range(0, w, tile):
                bottom, right = min(h, top+tile), min(w, left+tile)
                y0, x0 = max(0, top-6), max(0, left-6)
                part = self.model(y[..., y0:bottom+6, x0:right+6])
                result[..., 2*top:2*bottom, 2*left:2*right] = part[..., 2*(top-y0):2*(bottom-y0), 2*(left-x0):2*(right-x0)]
        return result

    def _frame(self, frame):
        # One [C,H,W] frame. Scale chroma and optional alpha once at output
        # size. Only the learned brightness channel visits ×2 on the ×1.5 path.
        size = (self.output_height, self.output_width)
        x = frame.unsqueeze(0).to(device=self.device, dtype=torch.float16)
        x = x / 255 if frame.dtype == torch.uint8 else (x + 1) * 0.5
        rgb = x[:, :3]
        y = rgb[:, :1] if x.size(1) == 1 else rgb[:, :1]*0.299 + rgb[:, 1:2]*0.587 + rgb[:, 2:3]*0.114
        enlarged = self._luminance(y)
        if enlarged.shape[-2:] != size:
            enlarged = F.interpolate(enlarged, size=size, mode="bilinear", align_corners=False)
        if x.size(1) > 1:
            rgb.sub_(y)
            out = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
            out[:, :3].add_(enlarged)
        else:
            out = enlarged
        out = out[0].clamp_(0, 1)
        return out.mul_(255).round_().byte() if frame.dtype == torch.uint8 else out.mul_(2).sub_(1).to(frame.dtype)

    @torch.inference_mode()
    def process_frames(self, frames, emit=None):
        """Publish RGB frames as soon as each is ready. Never wait for the rest of the chunk."""
        if self.closed:
            raise RuntimeError("FSRCNN stream is closed")
        output = None if emit else np.empty((len(frames), self.output_height, self.output_width, 3), dtype=np.uint8)
        for i, frame in enumerate(torch.from_numpy(frames).permute(0, 3, 1, 2)):
            pixels = self._frame(frame).permute(1, 2, 0).contiguous().cpu().numpy()
            if emit:
                emit(pixels[None])
            else:
                output[i] = pixels
        return len(frames) if emit else output

    @torch.inference_mode()
    def upscale(self, sample, abort_callback, progress_callback):
        if sample.ndim != 4 or sample.shape[0] not in (1, 3, 4) or not sample.shape[1]:
            raise ValueError("FSRCNN expects [1|3|4, frames, height, width].")
        count = sample.shape[1]
        output = sample.new_empty((sample.shape[0], count, self.output_height, self.output_width))
        phase = "FSRCNN - Upscaling Frames"
        with tqdm(total=count, desc=phase, unit="frame") as bar:
            for index in range(count):
                if abort_callback and abort_callback():
                    return None
                output[:, index].copy_(self._frame(sample[:, index]))
                bar.update()
                if progress_callback:
                    progress_callback(phase, index+1, count, "frames")
        return output
