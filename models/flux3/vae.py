# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import torch
from mmgp import transfer
from models.flux.modules.autoencoder_flux2 import AutoencoderKLFlux2, AutoEncoderParamsFlux2
from shared.image_vae import tiles, tiling
from shared.kernels import vae_ops
from shared.utils.phase_progress import vae_decoding_progress, vae_encoding_progress


class Flux3VAE(AutoencoderKLFlux2):
    def __init__(self):
        super().__init__(AutoEncoderParamsFlux2())

    # measured VRAM (shared.image_vae.tiling): BF16 autocast, the larger of the routes with and without the Triton convolutions, + 10 %
    COSTS = {"weights": 0.16, "decode": [(1.05, 0.75), (4.2, 2.8)], "encode": [(1.05, 0.63), (4.2, 2.3)]}
    PYTORCH_COSTS = None
    decode_batch_size = None

    @classmethod
    def get_VAE_tile_size(cls, vae_config, device_mem_capacity, mixed_precision, output_height=None, output_width=None):
        """(tiling, tile size in pixels): the largest tile within the VAE Tiling setting's share of the VRAM, no tiling when the whole
        picture fits (tiling.choose_tile)."""
        # (tiles of a GroupNorm VAE each take their own statistics: 4 levels off the untiled picture on average at 2048 and 1024, more below)
        costs = cls.PYTORCH_COSTS if cls.PYTORCH_COSTS is not None and not vae_ops.image_norm_conv_kernels('cuda') else cls.COSTS
        tile = tiling.choose_tile(vae_config, device_mem_capacity, costs, output_height, output_width, (2048, 1024, 512))
        return tile > 0, tile

    def forward(self, x, encode=False, tile_size=1024):
        # Sizes are sample pixels; normalized Flux latents are downsampled by 16.
        if encode:
            with vae_encoding_progress(1, self.encoder, enabled=False):
                return tiles.tiled(super().encode, x, tile_size, 1 / 16, ramp_device='cpu').to(x.dtype)
        return self._decode_to_ram(x, tile_size, 16, self._decode_tile, self._pixels)

    def _decode_to_ram(self, x, tile_size, factor, decode, pixels_from_rows):
        height, width = x.shape[-2:]
        size = tile_size // factor
        batch = self.decode_batch_size or len(x)
        images = x.split(batch)
        total = len(images) * tiles.count(height, width, size)
        with vae_decoding_progress(total, self.decoder):
            if total == 1:
                return pixels_from_rows(decode(x)).cpu()

            pixels = torch.empty((len(x), 3, height * factor, width * factor), device='cpu', dtype=torch.uint8)
            with transfer.RamWriter() as writer:
                for image, destination in zip(images, pixels.split(batch)):
                    def write_rows(first, rows):
                        writer.write(destination[..., first:first + rows.shape[-2], :], pixels_from_rows(rows))

                    tiles.tiled(decode, image, size, factor, write_rows=write_rows, ramp_device='cpu')
            return pixels

    def _decode_tile(self, tile):
        return self.decoder(self.pre_decode(tile))

    @staticmethod
    def _pixels(rows):
        # The image pipeline truncates after scaling in FP32, including at blended edges.
        return rows.float().add_(1).mul_(127.5).clamp_(0, 255).to(torch.uint8)
