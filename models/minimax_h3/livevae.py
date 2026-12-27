# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""H3's 17-frame groups contain an anchor followed by four groups of four."""
import os
from types import SimpleNamespace
import torch

from shared.image_vae import livevae
from shared.utils import files_locator as fl
from .video_vae import IMAGENET_MEAN


def _spans(count):
    return [1 if i % 5 == 0 else 4 for i in range(count)]


class H3LiveVAE:
    config = SimpleNamespace(clip_length=17)
    _model_dtype = torch.bfloat16
    spatial_compression_ratio = vae_ratio = 16
    temporal_compression_ratio = vae_ratio_t = 4
    upsampling, upsampling_set = False, None

    def __init__(self, encoder_file, decoder_file):
        encoder, decoder = fl.locate_file(encoder_file), fl.locate_file(decoder_file)
        self.encoder = livevae.load_stage(encoder, h3=True, encoding=True)
        self.decoder = livevae.load_stage(decoder, h3=True, encoding=False)
        self.weights = max(os.path.getsize(encoder), os.path.getsize(decoder)) / 2**30
        self.pixel_mean = torch.tensor(IMAGENET_MEAN, device="cpu").view(1, 3, 1, 1, 1)
        self.tile = 0

    def get_VAE_tile_size(self, vae_config, device_mem_capacity, mixed_precision, output_height=None, output_width=None):
        self.tile = livevae.tile_budget(vae_config, device_mem_capacity, output_height, output_width, self.weights)
        return self.tile

    def encode(self, video, device):
        return self.encode_condition(video, device)

    def encode_condition(self, video, device, keep_all_latents=False, *, seed=42):
        # The released LiveVAE encoder uses the posterior mean for all conditioning.
        length = video.size(2)
        if length == 1 or keep_all_latents:
            full, tail = divmod(length, 17)
            count = 5 * full + (1 + (tail + 2) // 4 if tail else 0)
        else:
            count = 5 * ((length + 16) // 17) - 3
        return livevae.encode(self.encoder, video, _spans(count), self.tile).to(device)

    def decode(self, latents, uint8_rounding=None):
        return livevae.decode(self.decoder, latents, _spans(latents.size(2)), self.tile, uint8_rounding)
