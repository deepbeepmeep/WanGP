# Direct3D-V3 image conditioning, port of DreamTechAI/Direct3D-V3 (direct3d/models/image_encoder.py and direct3d/utils/image.py: MIT
# License, Copyright (c) 2026 Direct3D-V3 contributors; see LICENSE in this folder): the object's cutout composited on grey, padded
# to a square and resized to 1536, then the DINOv3 ViT-H+/16 features of blocks 4, 8, 16 and 32 (each through the model's final
# norm, side by side: 5120 channels) at the stage's image size. The DINOv3 weights are covered by the DINOv3 License.
# Modified by DeepBeepMeep for WanGP: the shared DINOv3 port (models.trellis2.dinov3) instead of Transformers, the image sizes of all
# stages encoded in one pass over the layers.
# Modifications Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models.trellis2.dinov3 import IMAGE_MEAN, IMAGE_STD, DINOv3ViT, rope_cos_sin
from shared.utils.phase_progress import check_abort

FEATURE_LAYERS = (4, 8, 16, 32)
PREPARED_SIZE = 1536
VIT_H_PLUS = {"hidden_size": 1280, "intermediate_size": 5120, "num_hidden_layers": 32, "num_attention_heads": 20, "patch_size": 16,
              "num_register_tokens": 4, "rope_theta": 100.0, "layer_norm_eps": 1e-5, "use_gated_mlp": True}


def prepare_image(image):
    """Upstream prepare_image of an RGBA cutout (PIL): cropped to its foreground, composited on grey (127), its channels reversed as in
    the reference implementation, padded with white to a square and resized to 1536. Returns (1, 3, 1536, 1536) FP32 in [0, 1], CPU."""
    rgba = np.asarray(image.convert("RGBA"))
    foreground = rgba[:, :, 3] > 0
    if foreground.mean() >= 0.001:
        rows, cols = np.where(foreground)
        rgba = rgba[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    alpha = rgba[:, :, 3:] / 255.0
    rgb = (127 * (1 - alpha) + rgba[:, :, :3] * alpha).astype(np.uint8)
    image = Image.fromarray(np.ascontiguousarray(rgb[:, :, ::-1]))
    width, height = image.size
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    transform = transforms.Compose([transforms.Pad((left, top, side - width - left, side - height - top), fill=255),
                                    transforms.Resize((PREPARED_SIZE, PREPARED_SIZE)), transforms.ToTensor()])
    return transform(image).unsqueeze(0)


def encoder_pixels(pixels, size, device):
    """Upstream DINOv3FeatureExtractor input: the prepared image resized (bicubic, antialiased) to size and ImageNet-normalized, FP32."""
    image = pixels.to(device=device, dtype=torch.float32)
    if image.shape[-2:] != (size, size):
        image = F.interpolate(image, size=(size, size), mode="bicubic", align_corners=False, antialias=True)
    mean = torch.tensor(IMAGE_MEAN, dtype=torch.float32, device=device).view(-1, 1, 1)
    std = torch.tensor(IMAGE_STD, dtype=torch.float32, device=device).view(-1, 1, 1)
    return (image - mean) / std


class DINOv3Features(DINOv3ViT):
    """DINOv3 ViT-H+/16 with its final norm, returning the normalized outputs of FEATURE_LAYERS side by side."""

    def __init__(self):
        super().__init__(**VIT_H_PLUS)
        self.norm = nn.LayerNorm(VIT_H_PLUS["hidden_size"], eps=VIT_H_PLUS["layer_norm_eps"])

    def forward(self, pixel_list):
        """pixel_list: normalized images (1, 3, H, W) of any sizes, run layer by layer together (the streamed weights are loaded once),
        each with its own RoPE table. Returns one (1, 5 + patches, 5120) tensor per image, in the weights' dtype."""
        dtype = self.embeddings.patch_embeddings.weight.dtype
        views = [self.embeddings(pixels.to(dtype)) for pixels in pixel_list]
        tables = [rope_cos_sin(pixels.shape[2], pixels.shape[3], self.patch_size, self.head_dim, self.rope_theta, pixels.device) for pixels in pixel_list]
        features = [[] for _ in views]
        for depth, layer in enumerate(self.layer, start=1):
            views = [layer(x, *table) for x, table in zip(views, tables)]
            if depth in FEATURE_LAYERS:
                for kept, x in zip(features, views):
                    kept.append(self.norm(x))
            check_abort()
        return [torch.cat(kept, dim=-1) for kept in features]
