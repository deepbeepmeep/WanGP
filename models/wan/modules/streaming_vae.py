# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Wan 2.1 and 2.2 streaming video with independent encoder and decoder choices."""
from contextlib import nullcontext

import torch
from mmgp import cuda_graphs, runtime, transfer
from torch import nn

from shared import streaming_graphs
from shared.tinyvae.decoder import load_decoder, prepare_decoder
from shared.tinyvae.encoder import EncoderStream, load_video_encoder
from shared.utils import files_locator as fl
from shared.utils.conv_bands import BAND_BYTES
from shared.utils.live_edit import LIGHT_DECODER, TINY_VIDEO_VAE, stream_tiles, video_tensor
from shared.utils.phase_progress import check_abort
from .vae import WanVAE, ExactStream, _exact_segments, _use_fast, count_conv3d
from .vae2_2 import Wan2_2_VAE


def encode_chunk(vae, encoder, pixels, device, action):
    """Encode the first update or one or two subsequent groups of four."""
    if isinstance(encoder, EncoderStream):
        net = vae.model.tiny_encoder
        count = encoder.tile_count(pixels.shape)
        with stream_tiles(net.progress_layer(count), encoder, count, "VAE Encoding", action):
            latent = vae.encode_input(pixels, encoder)
        check_abort()
        return latent[None].to(device, torch.bfloat16)
    frames = video_tensor(pixels, vae.device)
    parts = (frames,) if len(pixels) <= 4 else (frames[:, :-4], frames[:, -4:])
    with stream_tiles(vae.model.encoder, encoder, len(parts), "VAE Encoding", action):
        latents = [vae.stream_encode(part, encoder) for part in parts]
    check_abort()
    latent = torch.cat(latents, 1) if len(parts) > 1 else latents[0]
    return latent[None].to(device, torch.bfloat16)


def decode_chunk(vae, decoder, clean, count, factor, action):
    """Decode CTHW latents to the real RGB frames of this update, dropping tail padding."""
    pixels = torch.empty((count, clean.shape[-2] * factor, clean.shape[-1] * factor, 3),
                         dtype=torch.uint8, device=vae.device)
    offset = 0
    # Both editors compute clean outside the transformer graphs. When loading
    # a separate VAE evicts them, MMGP may suspend their borrowed KV buffers.
    # No transformer state may be read until this scope has restored them.
    pause = nullcontext() if vae.stream_graphs else cuda_graphs.pause()
    with pause, stream_tiles(vae.model.decoder, decoder, clean.shape[1], "VAE Decoding", action):
        for latent in clean.split(1, dim=1):
            decoded = vae.stream_decode(latent, decoder)[:, :count - offset]
            check_abort()
            rgb = decoded.float().add_(1).mul_(127.5).round_().clamp_(0, 255)
            pixels[offset:offset + rgb.shape[1]].copy_(rgb.permute(1, 2, 3, 0))
            offset += rgb.shape[1]
            del rgb, decoded
    if offset != count:
        raise RuntimeError(f"VAE decoded {offset} of {count} requested frames.")
    return pixels


class TinyDecodeStream:
    exact = None
    graphs = False

    def __init__(self, layers, frame_size, tile_size):
        self.first = True
        self.cache = [None] * layers
        # The final stage expands four frames to 64 channels at half resolution.
        tiled = tile_size and frame_size[0] * frame_size[1] > tile_size ** 2
        self.band_bytes = min(BAND_BYTES, tile_size ** 2 * 128) if tiled else 0

    def graph_state(self):
        if not self.first and not self.band_bytes:
            return (tuple(self.cache),)


class TinyVideoDecoder(nn.Module):
    def __init__(self, name=TINY_VIDEO_VAE):
        super().__init__()
        self.net = load_decoder(name, prepare_decoder(name)).net

    def forward(self, latent, stream):
        return streaming_graphs.run_codec(self, latent, stream, self._decode)

    def _stage(self, latent, history):
        # A replay only changes tensor contents. Keep the stream's previous
        # frame at each temporal layer in its original buffer.
        local = TinyDecodeStream(len(history), None, 0)
        local.first = False
        local.cache[:] = history
        output = self._decode(latent, local)
        streaming_graphs.commit_history(history, local.cache)
        return output

    def _decode(self, latent, stream):
        z = latent.transpose(0, 1).to(dtype=next(self.net.parameters()).dtype)
        with torch.autocast(latent.device.type, enabled=False):
            output = self.net.decode_video(z[None], parallel=False, stream=stream)
        stream.first = False
        return output[0].transpose(0, 1).mul_(2).sub_(1)


class Wan21Stream:
    def __init__(self, net, size, tile, scale, decode):
        self.scale, self.first, self.exact = scale, True, None
        latents = tuple(s // 8 for s in size)
        input_size, self.size = (latents, size) if decode else (size, latents)
        self.tiles = []
        if tile and _use_fast(scale[0]):
            self.exact = ExactStream(net, _exact_segments(net, input_size, tile, decode), input_size)
        elif tile:
            # Match WanVAE's overlapping PyTorch tiles. A tile has its own causal history.
            side = tile // 8 if decode else tile
            stride = side * 3 // 4
            self.blend = (tile if decode else tile // 8) // 4
            self.tiles = [[(slice(y, y + side), slice(x, x + side), [None] * count_conv3d(net))
                           for x in range(0, input_size[1], stride)] for y in range(0, input_size[0], stride)]
        else:
            self.cache = [None] * count_conv3d(net)

        self.tiles_per_chunk = sum(map(len, self.tiles)) or 1


class TinyInput:
    stream_graphs = False

    def tiny_encode_stream(self, tile_size, *, provisional):
        return EncoderStream(tile_size, provisional=provisional, graphs=self.stream_graphs)

    def tiny_decode_stream(self, size, tile_size):
        stream = TinyDecodeStream(len(self.model.decoder.net.decoder), size, tile_size)
        stream.graphs = self.stream_graphs
        return stream

    def encode_input(self, frames, stream):
        """One or more THWC byte frames to normalized CTHW source latents."""
        runtime.ensure_loaded(self.model)
        pixels = transfer.move(torch.from_numpy(frames), self.device, non_blocking=True)
        return self.model.tiny_encoder(pixels.permute(0, 3, 1, 2), stream).transpose(0, 1)


class StreamingWan21(TinyInput, WanVAE):
    """One encoder state for the driving video and one independent decoder state."""
    def __init__(self, filename, tiny=None, tiny_encoder=None):
        super().__init__(vae_pth=filename, dtype=torch.bfloat16, device="cpu")
        self.tiny_decoder = tiny is not None
        fixed = []
        if tiny_encoder:
            self.model.tiny_encoder = load_video_encoder(tiny_encoder)
            fixed.append("tiny_encoder")
        if self.tiny_decoder:
            self.model.conv2 = nn.Identity()
            self.model.decoder = TinyVideoDecoder(tiny).eval()
            fixed.append("decoder")
        # Preserve Tiny's FP16 weights alongside the BF16 reference encoder.
        for component in fixed:
            for layer in getattr(self.model, component).modules():
                layer._lock_dtype = True
        if fixed:
            self.model._offload_base_modules = tuple(fixed)

    def stream(self, size, tile, decode=False):
        if decode and self.tiny_decoder:
            return self.tiny_decode_stream(size, tile)
        net = self.model.decoder if decode else self.model.encoder
        scale = [v.to(device=self.device, dtype=self.dtype).view(1, 16, 1, 1, 1) for v in self.scale]
        return Wan21Stream(net, size, tile, scale, decode)

    def _run(self, net, x, stream):
        if stream.tiles:
            limit = stream.blend * 3
            rows, previous = [], None
            for tiles in stream.tiles:
                row = []
                for j, (ys, xs, cache) in enumerate(tiles):
                    tile = net(x[..., ys, xs], feat_cache=cache, feat_idx=[0])
                    if previous:
                        self.model.blend_v(previous[j], tile, stream.blend)
                    if row:
                        self.model.blend_h(row[-1], tile, stream.blend)
                    row.append(tile)
                rows.append(torch.cat([v[..., :limit, :limit] for v in row], dim=-1))
                previous = row
            return torch.cat(rows, dim=-2)
        if stream.exact is None:
            return net(x, feat_cache=stream.cache, feat_idx=[0])
        output = None

        def receive(region, tile):
            nonlocal output
            if output is None:
                output = tile.new_empty((*tile.shape[:3], *stream.size))
            (a, b), (c, d) = region
            output[..., a:b, c:d].copy_(tile)

        stream.exact.run(x, stream.first, receive)
        stream.first = False
        return output

    def stream_encode(self, frames, stream):
        runtime.ensure_loaded(self.model)
        mean, inv = stream.scale
        encoded = self._run(self.model.encoder, frames[None].to(self.dtype), stream)
        return ((self.model.conv1(encoded).chunk(2, dim=1)[0] - mean) * inv)[0]

    def stream_decode(self, latent, stream):
        runtime.ensure_loaded(self.model)
        if self.tiny_decoder:
            return self.model.decoder(latent, stream)
        mean, inv = stream.scale
        x = self.model.conv2(latent[None].to(self.dtype) / inv + mean)
        return self._run(self.model.decoder, x, stream)[0].clamp_(-1, 1)


class StreamingVAE(TinyInput, Wan2_2_VAE):
    def __init__(self, model_def, dtype):
        encoder = model_def.get("video_encoder", "wan")
        decoder = model_def.get("video_decoder", "light")
        self.tiny_source = encoder in ("tiny", "tiny_source")
        self.tiny_feedback = encoder in ("tiny", "tiny_feedback")
        self.tiny_decoder = decoder == "tiny"
        options = {}
        if decoder == "light":
            options.update(decoder_path=fl.locate_file("vidu_s3/" + model_def.get("light_decoder_file", LIGHT_DECODER)), dec_dim=64)
        super().__init__(vae_pth=fl.locate_file("Wan2.2_VAE.safetensors"), dtype=dtype, device="cpu",
                         encoder_only=self.tiny_decoder, **options)
        if self.tiny_source or self.tiny_feedback:
            self.model.tiny_encoder = load_video_encoder(TINY_VIDEO_VAE)
        if self.tiny_decoder:
            self.model.decoder = TinyVideoDecoder().eval()
            # Fused convolutions read weights outside the layers' forwards.
            # Keep the 19 MB Tiny decoder with the VAE base while it is loaded.
            self.model._offload_base_modules = ("decoder",)

    def encode_feedback(self, frame, tile_size):
        """An independent image, with no source history. The caller still needs the decoded pixels."""
        runtime.ensure_loaded(self.model)
        pixels = frame[None].float().add(1).mul_(127.5).clamp_(0, 255).round_().byte()
        latent = self.model.tiny_encoder(pixels, EncoderStream(tile_size, independent=True, graphs=self.stream_graphs))
        return latent.transpose(0, 1)[None].float()

    def decode_stream(self, frame_size, tile_size=0):
        if self.tiny_decoder:
            return self.tiny_decode_stream(frame_size, tile_size)
        return super().decode_stream(frame_size, tile_size)

    def stream_decode(self, latent, stream):
        if self.tiny_decoder:
            runtime.ensure_loaded(self.model)
            return self.model.decoder(latent, stream)
        return super().stream_decode(latent, stream)
