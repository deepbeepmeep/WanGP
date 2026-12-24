# Copyright (c) Meta Platforms, Inc. and affiliates. SAM License (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Inference port of facebookresearch/sam-3d-body, b5c765a.
"""One source-frame camera, with one body or two handed crops at a time."""
import math

import cv2
import numpy as np
import torch

from models.trellis2.dinov3 import IMAGE_MEAN, IMAGE_STD


MIN_HAND_SIZE = 64


def _size(boxes, hands):
    # TopdownAffine expands to 3:4 before making the crop square, including square hand boxes.
    width, height = ((boxes[:, 2:] - boxes[:, :2]) * (.9 if hands else 1.25)).T
    return np.maximum(width / .75, height)[:, None].clip(min=1)


class Crop:
    def __init__(self, rgb, boxes, device, *, hands=False, mask=None, focal=None):
        height, self.width = rgb.shape[:2]
        self.origin = torch.tensor([self.width / 2, height / 2], device=device)
        self.focal = focal or math.hypot(self.width, height)
        center = (boxes[:, 2:] + boxes[:, :2]) * .5
        size = _size(boxes, hands)
        self.center = torch.as_tensor(center, device=device)
        self.size = torch.as_tensor(size, device=device)
        pixels = []
        for i, ((x, y), (side,)) in enumerate(zip(center, size)):
            scale = 512. / float(side)
            matrix = np.array([[scale, 0, 256 - float(x) * scale], [0, scale, 256 - float(y) * scale]])
            frame = rgb[:, ::-1] if hands and i == 0 else rgb
            pixels.append(cv2.warpAffine(frame, matrix, (512, 512)))
        self.mask = None
        if mask is not None:
            data = cv2.warpAffine(mask, matrix, (512, 512))
            self.mask = torch.as_tensor(data, device=device)[None, None]
        self.pixels = torch.as_tensor(np.stack(pixels), device=device)

    def inputs(self, dino, dtype):
        pixels = self.pixels if dino else self.pixels[:, :, 64:-64]
        x = pixels.float() / 255
        return ((x - x.new_tensor(IMAGE_MEAN)) / x.new_tensor(IMAGE_STD)).permute(0, 3, 1, 2).contiguous().to(dtype)

    def condition(self):
        return torch.cat((self.center - self.origin, self.size), 1) / self.focal

    def normalize(self, points):
        return (points - self.center[:, None]) / self.size[:, None]

    def rays(self, dino):
        axis = torch.arange(512, device=self.center.device, dtype=torch.float32)
        coords = torch.stack(torch.meshgrid(axis if dino else axis[64:-64], axis, indexing="xy"))
        delta = (self.center - self.origin)[:, :, None, None]
        return ((coords - 256) * (self.size[:, :, None, None] / 512) + delta) / self.focal

    def hand_boxes(self, prediction):
        center = (prediction[0, :, :2] - .5) * self.size + self.center
        half = prediction[0, :, 2:].amax(-1, keepdim=True) * self.size / 2
        boxes = torch.cat((center - half, center + half), -1).cpu().numpy()
        boxes[0, [0, 2]] = self.width - boxes[0, [2, 0]] - 1
        # Neither hand could pass the size check. Skip both encoder crops and the hand decoder.
        return boxes if _size(boxes, True).max() > MIN_HAND_SIZE else None
