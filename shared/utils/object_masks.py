# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Ordered instance masks shared by the picker and reconstruction models."""
import numpy as np
from PIL import Image


# IDs 1..6 match the picker. Later colors allow many instances with stable, nonconsecutive IDs.
COLORS = [(0, 0, 255), (255, 0, 0), (0, 255, 0), (255, 0, 255), (0, 255, 255), (255, 255, 0)]
INSTANCE_COLORS = COLORS + [(255, 1, n) for n in range(94)]


def split_mask(image, size, palette, *, with_colors=False):
    """Read binary, alpha or palette labels in the order used by the object picker."""
    colors = [tuple(c) for c in palette]
    labels = [None]
    if image.size != size:
        if abs(image.width * size[1] - image.height * size[0]) > max(size):
            raise ValueError("Each mask must have the same aspect ratio as the source photo.")
        image = image.resize(size, Image.Resampling.NEAREST)
    if "A" in image.getbands() and image.getchannel("A").getextrema()[0] < 128:
        mask = np.asarray(image.getchannel("A")) >= 128
        rgb = image.convert("RGB")
        if rgb.getcolors(256) and np.any(np.asarray(rgb)[mask]):
            layer = np.where(mask[..., None], np.asarray(rgb), 0)
            if np.any(layer.max(axis=-1) != layer.min(axis=-1)):
                return split_mask(Image.fromarray(layer), size, colors, with_colors=with_colors)
        masks = [mask]
    else:
        rgb = np.asarray(image.convert("RGB"))
        if np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and np.array_equal(rgb[:, :, 0], rgb[:, :, 2]):
            masks = [rgb[:, :, 0] >= 128]
        else:
            labels = image.convert("RGB").getcolors(maxcolors=256)
            if labels is None:
                # Quantize anti-aliased Magic Mask edges to the editor's primary and secondary colors.
                rgb = (rgb >= 128).astype(np.uint8) * 255
                colors = [c for c in colors if all(v in (0, 255) for v in c)] + [(255, 255, 255)]
            else:
                available = {color for _, color in labels if max(color) >= 128}
                colors = [c for c in colors if c in available] + sorted(available.difference(colors))
            labels, masks = [], []
            for color in colors:
                mask = (rgb == color).all(-1)
                if mask.any():
                    masks.append(mask)
                    labels.append(color)
    if not masks or not all(m.any() for m in masks):
        raise ValueError("Empty selection. Pick at least one object.")
    return (masks, labels) if with_colors else masks
