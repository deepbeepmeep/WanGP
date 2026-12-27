# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""LiveVAE adapter for the 48-channel Wan 2.2 latent space."""
import os
import torch

from shared.image_vae import livevae
from shared.utils import files_locator as fl
from .vae2_2 import Wan2_2_VAE


def _spans(count, end):
    return [1 if i == 0 or end and i == count - 1 else 4 for i in range(count)]


class WanLiveVAE:
    def __init__(self, filenames, dtype):
        encoder, decoder = [fl.locate_file(name) for name in filenames]
        self.standard = None
        if filenames[0] == "Wan2.2_VAE.safetensors":
            self.standard = Wan2_2_VAE(vae_pth=encoder, dtype=dtype, device="cpu", encoder_only=True)
            self.encoder = self.standard.model
            self.encoder._convertWeightsFloatTo = None
        else:
            self.encoder = livevae.load_stage(encoder, h3=False, encoding=True)
        self.model = livevae.load_stage(decoder, h3=False, encoding=False)
        self.weights = max(os.path.getsize(encoder) if self.standard is None else 0, os.path.getsize(decoder)) / 2**30
        self.dtype = torch.bfloat16
        self.device = torch.device("cpu")

    def get_VAE_tile_size(self, vae_config, device_mem_capacity, mixed_precision, output_height=None, output_width=None):
        tile = livevae.tile_budget(vae_config, device_mem_capacity, output_height, output_width, self.weights)
        if self.standard is not None:
            self.standard_tile = self.standard.get_VAE_tile_size(vae_config, device_mem_capacity, mixed_precision, output_height, output_width)
        return tile

    def encode(self, videos, tile_size=0, any_end_frame=False):
        if self.standard is not None:
            self.standard.device = self.device
            return self.standard.encode(videos, getattr(self, "standard_tile", tile_size), any_end_frame)
        out = []
        for video in videos:
            end = any_end_frame and video.size(1) > 1
            count = 1 + end + (video.size(1) - 1 - end) // 4
            out.append(livevae.encode(self.encoder, video.unsqueeze(0), _spans(count, end), tile_size, end)[0])
        return out

    def decode(self, zs, tile_size=0, any_end_frame=False):
        return [livevae.decode(self.model, z.unsqueeze(0), _spans(z.size(1), any_end_frame), tile_size, None,
                               separate_end=any_end_frame, to_cpu=False)[0] for z in zs]

    def decode_to_cpu_uint8(self, zs, tile_size=0, target_frames=None, target_height=None, target_width=None, any_end_frame=False):
        return [livevae.decode(self.model, z.unsqueeze(0), _spans(z.size(1), any_end_frame), tile_size, "round",
                               separate_end=any_end_frame, frames=target_frames, height=target_height, width=target_width)[0] for z in zs]
