# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Streaming TAEHV video encoding. One history per video, independent of model residency."""
import torch
from torch import nn
from torch.nn import functional as F
from shared import streaming_graphs
from shared.kernels import vae_ops

from .taehv import MemBlock, TAEHV, TPool


class EncoderStream:
    exact = None

    def __init__(self, tile_size=0, provisional=False, graphs=False, *, independent=False):
        self.previous = {}
        self.pending = None
        self.tile_size = tile_size
        self.independent = independent
        self.provisional = provisional or independent
        self.graphs = graphs

    def graph_state(self):
        if self.tile_size:
            return None
        if self.independent:
            return ()
        if self.previous:
            return self.provisional, self.pending, tuple(self.previous.items())

    def bands(self, height, width):
        # The two 3x3 convolutions before the first memory block see four input
        # pixels on either side. Keep all starts on the stride-four grid.
        if not self.tile_size or height * width <= self.tile_size ** 2:
            return [(0, height)]
        rows = max(4, (self.tile_size ** 2 // width // 4 - 2) * 4)
        return [(start, min(height, start + rows)) for start in range(0, height, rows)]

    def tile_count(self, shape):
        t, height, width = shape[:3]
        count = len(self.bands(height, width))
        if count == 1:
            return 1
        if self.provisional:
            t += 3 + int(self.pending is not None)
        return count * (t // 4)


class TinyVideoEncoder(nn.Module):
    def __init__(self, patch, channels):
        super().__init__()
        net = TAEHV(encoder=True, patch_size=patch, latent_channels=channels)
        self.encoder = net.encoder
        self.patch_size = patch
        self.stride = net.t_downscale
        if self.stride != 4 or self.patch_size not in (1, 2):
            raise ValueError("This streaming encoder requires the Wan 2.1 or 2.2 temporal and spatial strides.")

    def _stem(self, frames, repeat):
        x = frames.to(dtype=self.encoder[0].weight.dtype, copy=True).div_(255)
        if self.patch_size > 1:
            x = F.pixel_unshuffle(x, self.patch_size)
        x = x.contiguous(memory_format=torch.channels_last)
        # Fuse encoder[1] (ReLU) with the first temporal pool's frame packing.
        x = vae_ops.relu_pairs([self.encoder[0](x)])
        x = self.encoder[3](self.encoder[2].conv(x))
        return torch.cat((x, x[-1:])) if repeat else x

    def _spatial(self, frames, repeat, bands):
        if len(bands) == 1:
            return self._stem(frames, repeat)
        # Pixel unshuffle followed by the first stride-two convolution.
        stride = self.patch_size * 2
        out = None
        for start, end in bands:
            top = max(0, start - 4)
            part = self._stem(frames[:, :, top:end + 4], repeat)
            if out is None:
                out = torch.empty((len(part), part.shape[1], frames.shape[2] // stride, part.shape[3]),
                                  device=part.device, dtype=part.dtype, memory_format=torch.channels_last)
            out[:, :, start // stride:end // stride].copy_(part[:, :, (start - top) // stride:(end - top) // stride])
            del part
        return out

    def _group(self, frames, stream, repeat, bands):
        x = self._spatial(frames, repeat, bands)
        groups = (len(frames) + self.stride - 1) // self.stride
        for index in range(4, len(self.encoder)):
            block = self.encoder[index]
            if isinstance(block, MemBlock):
                past = stream.previous.get(index)
                if past is None:
                    past = torch.zeros_like(x[:1])
                previous = torch.cat((past, x[:-1])) if len(x) > 1 else past
                # A provisional group must never become part of the causal history.
                valid = len(x) - len(x) // groups if repeat else len(x)
                if valid:
                    stream.previous[index] = x[valid - 1:valid].clone()
                x = block(x, previous)
            elif isinstance(block, TPool):
                if block.stride == 2:
                    x = torch.cat((x[::2], x[1::2]), dim=1)
                x = block.conv(x)
            else:
                x = block(x)
        return x

    def _encode(self, frames, stream):
        repeat = stream.provisional
        refresh = repeat and stream.pending is not None
        if refresh:
            frames = torch.cat((stream.pending, frames))
        if (len(frames) - int(repeat)) % self.stride or not len(frames):
            raise ValueError("Incomplete Tiny VAE temporal group.")
        bands = stream.bands(*frames.shape[2:])
        if len(bands) == 1:
            result = self._group(frames, stream, repeat, bands)
        else:
            parts = frames.split(self.stride)
            result = torch.cat([self._group(part, stream, repeat and i == len(parts) - 1, bands)
                                for i, part in enumerate(parts)])
        if repeat and not stream.independent:
            stream.pending = frames[-1:].clone()
        return result[1:] if refresh else result

    def _stage(self, frames, provisional=None, pending=None, history=()):
        if provisional is None:
            # A single feedback image starts from zero history on every replay.
            return self._encode(frames, EncoderStream(independent=True))
        # Replay can't update a Python dict. Commit to the original buffers so
        # the same graph can run again without retaining its previous outputs.
        local = EncoderStream(provisional=provisional)
        local.pending = pending
        local.previous = dict(history)
        result = self._encode(frames, local)
        if provisional:
            pending.copy_(local.pending)
        streaming_graphs.commit_history((state for _, state in history), (local.previous[i] for i, _ in history))
        return result

    def progress_layer(self, count):
        # Graph replay skips inner Python hooks. Tiled calls always run eagerly.
        return self if count == 1 else self.encoder[3]

    def forward(self, frames, stream):
        """TCHW RGB bytes to TCHW latents. Camera calls consume only captured frames."""
        if stream.independent and len(frames) != 1:
            raise ValueError("An independent Tiny VAE input must be a single image.")
        return streaming_graphs.run_codec(self, frames, stream, self._encode)


def load_video_encoder(name):
    from mmgp import offload
    from .decoder import REGISTRY, prepare_decoder

    config = REGISTRY["decoders"][name]
    path = prepare_decoder(name)  # same file and checksum as the preview decoder
    with torch.device("meta"):
        model = TinyVideoEncoder(config["patch"], config["channels"])
    offload.load_model_data(model, path, preprocess_sd=lambda sd: {k: v for k, v in sd.items() if k.startswith("encoder.")},
                            default_dtype=torch.float16, writable_tensors=False)
    return model.eval().requires_grad_(False)
