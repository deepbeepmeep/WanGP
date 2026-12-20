# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import torch
from torch import nn
from accelerate import init_empty_weights
from mmgp import offload
from models.flux3.vae import Flux3VAE
from models.flux.modules.autoencoder import ResnetBlock
from models.flux.modules.autoencoder_flux2 import Decoder, Encoder
from shared.utils.conv_bands import band_convs
from shared.utils import files_locator as fl
from . import mossfet


class MOSSImageVAE(Flux3VAE):
    decoder_channels = 96
    extra_blocks = ()

    def __init__(self, encode=False):
        nn.Module.__init__(self)
        if encode:
            self.encoder = Encoder(ch=128, ch_mult=[1, 2, 4, 4], num_res_blocks=2, in_channels=3, resolution=1024, z_channels=32)
        self.decoder = Decoder(ch=self.decoder_channels, out_ch=3, ch_mult=[1, 2, 4, 4], num_res_blocks=2, in_channels=3, resolution=1024, z_channels=32)
        # FLUX stores the upsampling stages in reverse execution order.
        for stage, count in zip(reversed(self.decoder.up), self.extra_blocks):
            channels = stage.block[-1].out_channels
            stage.block.extend(ResnetBlock(channels, channels) for _ in range(count))
        self.bn_eps, self.ps = 1e-4, [2, 2]
        self.bn = nn.BatchNorm2d(128, eps=self.bn_eps, affine=False)
        self.bn._lock_dtype = torch.float32
        self._convertWeightsFloatTo = None
        band_convs(self)


class MOSSFETVAE(MOSSImageVAE):
    decoder_channels = 128
    extra_blocks = (20, 10, 6, 2)
    decode_batch_size = 1

    # GroupNorm needs statistics across the tile. Convolutions run in bands, including the 38 extra blocks.
    # GiB including the reference encoder. Peak above weights at 512, 1024 and 2048 pixels plus 10%.
    COSTS = {'weights': 0.44, 'decode': [(0.262, 0.25), (1.05, 0.77), (4.2, 2.84)],
             'encode': [(0.262, 0.21), (1.05, 0.63), (4.2, 2.28)]}
    PYTORCH_COSTS = {'weights': 0.44, 'decode': [(0.262, 0.83), (1.05, 1.66), (4.2, 5.52)],
                     'encode': [(0.262, 0.49), (1.05, 1.38), (4.2, 3.86)]}

    @classmethod
    def from_flux2(cls, model_def, encoder_file=mossfet.ENCODER):
        """Only replace the decoder. The original model's statistics also serve references and previews."""
        with init_empty_weights(include_buffers=True):
            vae = cls(encode=True)
        encoder = fl.locate_file(encoder_file)
        decoder = fl.locate_file(f"{mossfet.FOLDER}/{model_def['mossfet']}")
        offload.load_model_data(vae.encoder, encoder, modelPrefix='encoder', default_dtype=None)
        offload.load_model_data(vae.bn, encoder, modelPrefix='bn', default_dtype=None)
        offload.load_model_data(vae.decoder, decoder, modelPrefix='decoder', default_dtype=None)
        return vae.eval().requires_grad_(False)

    def decode_pixels(self, z, tile_size, *, rounded):
        """FLUX.2 and Ideogram already unpacked and denormalized these 32 channels."""
        def rounded_pixels(rows):
            return rows.float().add_(1).mul_(127.5).round_().clamp_(0, 255).to(torch.uint8)

        return self._decode_to_ram(z, tile_size, 8, self.decoder, rounded_pixels if rounded else self._pixels)
