# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Wan 2.2 streaming video with independent encoder and decoder choices."""
import torch
from mmgp import runtime, transfer
from torch import nn

from shared.tinyvae.decoder import load_decoder, prepare_decoder
from shared.tinyvae.encoder import EncoderStream, load_video_encoder
from shared.utils import files_locator as fl
from shared.utils.conv_bands import BAND_BYTES
from shared.utils.live_edit import LIGHT_DECODER, TINY_VIDEO_VAE
from .vae2_2 import Wan2_2_VAE


class TinyDecodeStream:
    exact = None

    def __init__(self, layers, frame_size, tile_size):
        self.first = True
        self.cache = [None] * layers
        # The final stage expands four frames to 64 channels at half resolution.
        tiled = tile_size and frame_size[0] * frame_size[1] > tile_size ** 2
        self.band_bytes = min(BAND_BYTES, tile_size ** 2 * 128) if tiled else 0


class TinyVideoDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = load_decoder(TINY_VIDEO_VAE, prepare_decoder(TINY_VIDEO_VAE)).net

    def forward(self, latent, stream):
        z = latent.transpose(0, 1).to(dtype=next(self.net.parameters()).dtype)
        with torch.autocast(latent.device.type, enabled=False):
            output = self.net.decode_video(z[None], parallel=False, stream=stream)
        stream.first = False
        return output[0].transpose(0, 1).mul_(2).sub_(1)


class StreamingVAE(Wan2_2_VAE):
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

    def encode_input(self, frames, stream):
        """One or more THWC byte frames to normalized CTHW source latents."""
        runtime.ensure_loaded(self.model)
        pixels = transfer.move(torch.from_numpy(frames), self.device, non_blocking=True)
        return self.model.tiny_encoder(pixels.permute(0, 3, 1, 2), stream).transpose(0, 1)

    def encode_feedback(self, frame, tile_size):
        """An independent image, with no source history. The caller still needs the decoded pixels."""
        runtime.ensure_loaded(self.model)
        pixels = frame[None].float().add(1).mul_(127.5).clamp_(0, 255).round_().byte()
        latent = self.model.tiny_encoder(pixels, EncoderStream(tile_size, provisional=True))
        return latent.transpose(0, 1)[None].float()

    def decode_stream(self, frame_size, tile_size=0):
        if self.tiny_decoder:
            return TinyDecodeStream(len(self.model.decoder.net.decoder), frame_size, tile_size)
        return super().decode_stream(frame_size, tile_size)

    def stream_decode(self, latent, stream):
        if self.tiny_decoder:
            runtime.ensure_loaded(self.model)
            return self.model.decoder(latent, stream)
        return super().stream_decode(latent, stream)
