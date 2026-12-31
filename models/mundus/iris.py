# Adapted from Sperid Labs, iris-360@a0d02bbb7db24f8a5fbde17e1109d93e66c2e85e (see LICENSE_Iris.md and LICENSE-FLUX.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Iris-360 Fast and Dev samplers using the native WanGP Klein implementation."""
import math
import os
import re

import numpy as np
import torch
from mmgp import offload, runtime
from PIL import Image, ImageOps
from tqdm import tqdm

from models.flux.flux2_adapter import batched_prc_img, batched_prc_txt
from models.flux.klein_lora import convert_klein_lora
from models.flux.model import Flux
from models.flux.modules.autoencoder_flux2 import AutoencoderKLFlux2, AutoEncoderParamsFlux2
from models.flux.modules.layers import get_linear_split_map
from models.flux.modules.text_encoder_qwen3 import Qwen3Embedder
from models.flux.util import configs
from shared.utils import files_locator as fl
from shared.utils.phase_progress import check_abort, set_phase_status
from shared.utils.text_encoder_cache import TextEncoderCache

from .settings import iris_components, iris_files

SHAPES = ((1024, 1024), (1440, 720), (720, 1440), (1152, 864), (864, 1152), (1248, 832),
          (832, 1248), (1280, 720), (720, 1280), (1728, 576), (576, 1728))
PREFIX = "A seamless 360-degree equirectangular panorama"
SUFFIX = ", with continuous left-right wrap, a stable horizon, natural lighting, and detailed textures."
EMPTY_SCENE = "No people are present anywhere in the space."


def caption(prompt, empty_scene=True):
    """Iris scene framing, including its default empty-scene sentence."""
    text = " ".join(prompt.split())
    if not text:
        return PREFIX + SUFFIX + (" " + EMPTY_SCENE if empty_scene else "")
    if text.startswith(PREFIX) and text.endswith(SUFFIX):
        return text
    if empty_scene and EMPTY_SCENE.rstrip(".") not in text:
        first, *rest = re.split(r"[ \t]*\n[ \t]*\n\s*", prompt.strip(), maxsplit=1)
        if not re.search(r"""[.!?]["'”’\)\]]*$""", first):
            first += "."
        text = " ".join(" ".join((first, EMPTY_SCENE, *rest)).split())
    for wrapper in (PREFIX + " of ", "A 360-degree panorama of ", "A high-quality 360-degree panorama of ",
                    "A complete equirectangular 360 scene: ", "A panoramic 360-degree environment of "):
        if text.startswith(wrapper):
            text = text[len(wrapper):]
            break
    return PREFIX + " of " + text.rstrip(".!?").rstrip() + SUFFIX


def schedule(references, device, dev=False):
    nodes, mu = ((0, 1, 2, 4, 7, 13, 33, 45), 1.86499306) if references else ((0, 6, 12, 19, 28, 37, 44, 48), 3.)
    grid = np.linspace(1., 0.02, 50)[list(range(50) if dev else nodes)].astype(np.float32)
    sigmas = math.exp(mu) / (math.exp(mu) + (1 / grid - 1))
    return torch.tensor([*sigmas, 0.], dtype=torch.float32, device=device)


def conform(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    aspect = math.log(image.width / image.height)
    w, h = min(SHAPES, key=lambda size: abs(math.log(size[0] / size[1]) - aspect))
    scale = max(w / image.width, h / image.height)
    image = image.resize((max(w, round(image.width * scale)), max(h, round(image.height * scale))), Image.Resampling.LANCZOS)
    x, y = (image.width - w) // 2, (image.height - h) // 2
    return image.crop((x, y, x + w, y + h))


class IrisTransformer(Flux):
    pool_denoising_buffers = True

    def preprocess_loras(self, model_type, state_dict):
        return convert_klein_lora(self, state_dict)


class PanoramaVAE(AutoencoderKLFlux2):
    @staticmethod
    def get_VAE_tile_size(vae_config, device_mem_capacity, mixed_precision, output_height=None, output_width=None):
        # The decoder sees a fixed 3232-pixel canvas with another 256 pixels of context on each side.
        return AutoencoderKLFlux2.get_VAE_tile_size(vae_config, device_mem_capacity, mixed_precision, 1600, 3744)


class Iris:
    def __init__(self, filename, encoder_filename, model_type, save_quantized):
        params = configs["flux2-klein-9b"].params
        with torch.device("meta"):
            self.transformer = IrisTransformer(params).bfloat16()
            self.vae = PanoramaVAE(AutoEncoderParamsFlux2())
        # Split placeholders first so MMGP routes each projection's weights and metadata together.
        split_map = get_linear_split_map(params.hidden_size, params.mlp_ratio, params.single_linear1_mlp_ratio, params.double_linear1_mlp_ratio)
        self.transformer.split_linear_modules_map = split_map
        offload.split_linear_modules(self.transformer, split_map)
        offload.load_model_data(self.transformer, filename, fused_split_map=split_map, default_dtype=torch.bfloat16)
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(self.transformer, model_type, filename, torch.bfloat16, None)
        self.transformer.eval().requires_grad_(False)
        shared = iris_components()
        resources = {f"{folder}/{name}": fl.locate_file(os.path.join(folder, name))
                     for entry in iris_files(None, shared)
                     for folder, names in zip(entry["sourceFolderList"], entry["fileList"])
                     for name in names}
        tokenizer = resources[shared["text_encoder_folder"] + "/tokenizer.json"]
        self.text_encoder = Qwen3Embedder(model_spec=encoder_filename, tokenizer_path=os.path.dirname(tokenizer)).eval()
        self.cache = TextEncoderCache()
        offload.load_model_data(self.vae, resources[shared["vae_filename"]], default_dtype=None)
        self.vae._convertWeightsFloatTo = None
        self.vae.bn._lock_dtype = torch.float32
        self.vae.eval().requires_grad_(False)

    def references(self, photos, device):
        refs, positions = [], []
        for i, photo in enumerate(photos, 1):
            check_abort()
            pixels = torch.from_numpy(np.array(conform(photo))).permute(2, 0, 1)[None].to(device).float().div_(127.5).sub_(1)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                encoded = self.vae.encode(pixels)
            ref, ids = batched_prc_img(encoded.bfloat16(), torch.full((1, 1), i * 10, device=device, dtype=torch.long))
            refs.append(ref)
            positions.append(ids)
        return refs, positions

    def decode(self, tokens, tile_size):
        set_phase_status("Decoding Panorama")
        runtime.ensure_loaded(self.vae)
        raw = self.vae.pre_decode(tokens.transpose(1, 2).reshape(1, 128, 100, 202).float())
        # 400 latent columns per revolution, 4 extra for the seam, 32 for context on each side.
        padded = torch.cat((raw[..., 368:400], raw, raw[..., 4:36]), -1)
        with torch.autocast(tokens.device.type, dtype=torch.bfloat16):
            pixels = self.vae.decode(padded.bfloat16(), tile_size=tile_size)[0, :, :, 256:3488].float()
        alpha = torch.arange(32, device=pixels.device, dtype=torch.float32) / 32
        seam = torch.lerp(pixels[..., -32:], pixels[..., :32], alpha)
        pixels = torch.cat((seam, pixels[..., 32:3200]), -1)
        if pixels.shape != (3, 1600, 3200) or not pixels.isfinite().all():
            raise ValueError("Invalid Iris-360 panorama")
        rgb = pixels.add_(1).mul_(127.5).clamp_(0, 255).round_().byte().permute(1, 2, 0)
        return Image.fromarray(rgb.contiguous().cpu().numpy())

    def generate(self, pipeline, prompt, photos, seed, tile_size, callback, empty_scene):
        device = runtime.execution_device(self.transformer)
        text = self.cache.encode(lambda prompts: self.text_encoder(prompts).bfloat16(), caption(prompt, empty_scene), device=device, parallel=True)[0]
        text, text_ids = batched_prc_txt(text[None])
        refs, positions = self.references(photos, device)
        generator = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn((1, 128, 100, 202), generator=generator, device=device, dtype=torch.bfloat16)
        latent, ids = batched_prc_img(noise)
        ids = torch.cat([ids, *positions], 1)
        from .settings import DEV
        sigmas = schedule(bool(photos), device, pipeline.architecture == DEV)
        steps = len(sigmas) - 1
        times = (sigmas[:-1] * 1000).bfloat16() / 1000
        conditioning_cache = {}
        check_abort()
        if callback is not None:
            callback(-1, None, True, override_num_inference_steps=steps)
        for i in tqdm(range(steps), desc="Denoising Panorama"):
            check_abort()
            runtime.next_block(self.transformer.single_blocks[-1], self.transformer.double_blocks[0] if i + 1 < steps else None)
            velocity = self.transformer(img=torch.cat([latent, *refs], 1) if refs else latent, img_ids=ids, img_len=latent.shape[1],
                                        txt_list=[text], txt_ids_list=[text_ids], y_list=[0], timesteps=times[i:i + 1],
                                        conditioning_cache=conditioning_cache, pipeline=pipeline)[0]
            check_abort()
            latent = (latent.float() + (sigmas[i + 1] - sigmas[i]) * velocity.float()).bfloat16()
            if callback is not None:
                # Average the four subpixels in each packed latent before the Flux2 RGB projection.
                # The gain is for normalized Iris latents. This avoids activating the VAE for previews.
                patches = latent[0].T.reshape(32, 4, 100, 202)[..., :200]
                preview = patches.mean(1).mul_(1.5)
                callback(i, preview[:, None], False)
                del patches, preview
        del velocity, noise, refs, text, conditioning_cache
        runtime.finish_pass(self.transformer)
        return self.decode(latent, tile_size)
