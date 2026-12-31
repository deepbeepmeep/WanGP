# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates. Apache-2.0, see LICENSE-APACHE.txt.
# Adapted from Sperid Labs' OneReward fill pass (mundus-dev@362d9308, see LICENSE_Mundus.md and NOTICE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Directional FLUX Fill inference with the native WanGP FLUX.1 transformer and VAE."""
import math
import os

import torch
from torch import nn
from mmgp import offload, runtime
from tqdm import tqdm
from models.flux.modules.conditioner import HFEmbedder

from models.flux.model import Flux
from models.flux.modules.autoencoder import AutoEncoder
from models.flux.modules.layers import get_linear_split_map
from models.flux.util import configs
from shared.utils import files_locator as fl
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.phase_progress import check_abort, text_encoding_progress
from shared.utils.text_encoder_cache import TextEncoderCache
from .settings import FILL_CLIP, FILL_VAE

NEGATIVE = "objects floating in the sky"


class FillTransformer(Flux):
    pool_denoising_buffers = True

    def preprocess_loras(self, model_type, state_dict):
        # Native and Kohya names must be resolved against actual split modules before
        # the FLUX converter can rewrite underscores inside a module name.
        mapped = state_dict
        if any("transformer_blocks." in key or "transformer_blocks_" in key for key in state_dict):
            mapped = super().preprocess_loras(model_type, state_dict)
        return convert_lora_keys(mapped, dict(self.named_modules()), split_linear_modules_map=self.split_linear_modules_map)


class PromptEncoder(nn.Module):
    def __init__(self, filename):
        super().__init__()
        clip_folder = os.path.dirname(fl.locate_file(os.path.join(FILL_CLIP, "model.safetensors")))
        clip = HFEmbedder(clip_folder, None, 77, is_clip=True)
        t5 = HFEmbedder(None, filename, 512)
        self.clip_tokenizer, self.clip = clip.tokenizer, clip.hf_module
        self.t5_tokenizer, self.t5 = t5.tokenizer, t5.hf_module
        runtime.lookup_on_cpu(self.t5.shared)
        self.eval().requires_grad_(False)

    def forward(self, prompts):
        device = runtime.execution_device(self)

        def ids(tokenizer, length):
            return tokenizer(prompts, max_length=length, padding="max_length", truncation=True, return_tensors="pt").input_ids.to(device)

        layers = [*self.clip.text_model.encoder.layers, *self.t5.encoder.block]
        batch = len(prompts) > 1
        with torch.autocast(device.type, dtype=torch.bfloat16), text_encoding_progress(
            layers, prompt_count=0 if batch else 1, title="Encoding Text Prompts" if batch else "Encoding Text Prompt"
        ):
            pooled = self.clip(input_ids=ids(self.clip_tokenizer, 77)).pooler_output
            check_abort()
            tokens = self.t5(input_ids=ids(self.t5_tokenizer, 512)).last_hidden_state
            check_abort()
        return [(t[None], p[None]) for t, p in zip(tokens, pooled)]


def pack(image):
    b, c, h, w = image.shape
    return image.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * 4)


def unpack(tokens, height, width):
    return tokens.view(1, height // 16, width // 16, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(1, 16, height // 8, width // 8)


def schedule(count, steps, device):
    shift = 0.5 + (count - 256) * (1.15 - 0.5) / (4096 - 256)
    t = torch.linspace(1., 0., steps + 1, dtype=torch.float32, device=device)
    return math.exp(shift) * t / (1 + (math.exp(shift) - 1) * t)


class Fill:
    def __init__(self, filename, encoder_filename, model_type, save_quantized):
        cfg = configs["flux-dev-fill"]
        with torch.device("meta"):
            self.transformer = FillTransformer(cfg.params).bfloat16()
            self.vae = AutoEncoder(cfg.ae_params).bfloat16()
        for block in (*self.transformer.double_blocks, *self.transformer.single_blocks):
            block.replay_local_modulation = True
        split = get_linear_split_map(cfg.params.hidden_size, cfg.params.mlp_ratio)
        self.transformer.split_linear_modules_map = split
        offload.split_linear_modules(self.transformer, split)
        offload.load_model_data(self.transformer, filename, fused_split_map=split, default_dtype=torch.bfloat16)
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(self.transformer, model_type, filename, torch.bfloat16, None)
        self.transformer.eval().requires_grad_(False)
        self.encoder = PromptEncoder(encoder_filename)
        self.cache = TextEncoderCache()
        offload.load_model_data(self.vae, fl.locate_file(os.path.join("mundus", FILL_VAE)), default_dtype=None)
        self.vae._convertWeightsFloatTo = None
        self.vae.eval().requires_grad_(False)

    def prepare_prompt(self, prompt, device):
        embeds = self.cache.encode(self.encoder, [NEGATIVE, prompt], device=device, parallel=True)
        check_abort()
        return tuple(torch.cat(branch).bfloat16() for branch in zip(*embeds))

    def paint(self, owner, image, mask, conditioning, steps, seed, tile, callback, status, redirected=None, cancel_late=False):
        device = image.device
        h, w = image.shape[-2:]
        text, pooled = conditioning
        status("Encoding Visible Surfaces")
        pixels = (2 * image - 1).masked_fill(mask[None], 0.)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            masked = self.vae.encode(pixels[None].bfloat16())
        packed_mask = torch.nn.functional.pixel_unshuffle(mask[None, None].float(), 8)
        condition = torch.cat((pack(masked), pack(packed_mask)), -1).bfloat16()
        gen = torch.Generator(device=device).manual_seed(seed)
        latent = pack(torch.randn((1, 16, h // 8, w // 8), device=device, dtype=torch.bfloat16, generator=gen))
        n = latent.shape[1]
        rows = torch.arange(h // 16, device=device, dtype=torch.float32)
        cols = torch.arange(w // 16, device=device, dtype=torch.float32)
        img_ids = torch.zeros((1, h // 16, w // 16, 3), device=device)
        img_ids[..., 1], img_ids[..., 2] = rows[:, None], cols
        img_ids = img_ids.reshape(1, n, 3).expand(2, -1, -1)
        txt_ids = torch.zeros((2, text.shape[1], 3), device=device)
        guidance = torch.ones(2, device=device, dtype=torch.bfloat16)
        sigmas = schedule(n, steps, device)
        times = sigmas[:-1].bfloat16()[:, None].expand(-1, 2)
        conditioning_cache = {}
        check_abort()
        status("Generating Hidden Surfaces")
        if callback is not None:
            callback(-1, None, True, override_num_inference_steps=steps)
        for i in tqdm(range(steps), desc="Generating Hidden Surfaces"):
            check_abort()
            runtime.next_block(self.transformer.single_blocks[-1], self.transformer.double_blocks[0] if i + 1 < steps else None)
            inputs = torch.cat((latent, condition), dim=-1).expand(2, -1, -1)
            velocity = self.transformer(img=inputs, img_ids=img_ids, txt_list=[text], txt_ids_list=[txt_ids],
                                        timesteps=times[i], y_list=[pooled], guidance=guidance, img_len=n,
                                        conditioning_cache=conditioning_cache, pipeline=owner)[0]
            check_abort()
            negative, positive = velocity.float().chunk(2)
            latent = (latent.float() + (sigmas[i + 1] - sigmas[i]) * (negative + 4 * (positive - negative))).bfloat16()
            del velocity, inputs, negative, positive
            if callback is not None:
                callback(i, None, False)
            status(f"Generating Hidden Surfaces {i + 1}/{steps}", live_only=True)
            if redirected is not None and (cancel_late or i + 1 <= steps // 2) and redirected():
                runtime.finish_pass(self.transformer)
                return None
        runtime.finish_pass(self.transformer)
        del conditioning_cache, condition
        status("Decoding New Surfaces")
        with torch.autocast(device.type, dtype=torch.bfloat16):
            decoded = self.vae.decode(unpack(latent, h, w), tile_size=tile)[0]
        check_abort()
        if not decoded.isfinite().all():
            raise ValueError("Non-finite FLUX Fill output")
        return (decoded.float() * .5 + .5).clamp_(0, 1)
