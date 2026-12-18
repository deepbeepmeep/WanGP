# Adapted from ideogram-oss/ideogram4.6 (src/ideogram4/snapback.py), Apache License 2.0.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Snapback: an edit regenerates every pixel, so the regions its prompt does not mention drift slightly. The pixels the edit did not
change are taken back from the reference image: a feathered mask of where the output differs from the reference, with the output's
shade matched to the reference around the changed regions."""

import cv2
import numpy as np

CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0


def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def snapback(output, reference, change_thr=CHANGE_THRESHOLD, blur=BLUR, feather=FEATHER):
    """output, reference: uint8 RGB arrays (H, W, 3) of the same size. Returns the restored uint8 array."""
    out, ref = output.astype(np.float32), reference.astype(np.float32)
    difference = np.abs(out - ref).mean(-1)
    if blur > 0:
        difference = cv2.GaussianBlur(difference, (0, 0), blur)
    core = (difference >= change_thr).astype(np.uint8)
    if feather > 0:
        alpha = np.clip(1.0 - cv2.distanceTransform(1 - core, cv2.DIST_L2, 5) / feather, 0.0, 1.0)
        alpha = alpha * alpha * (3 - 2 * alpha)
    else:
        alpha = core.astype(np.float32)
    if core.any():
        size = 2 * max(int(round(feather)), 1) + 1
        ring = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))).astype(bool) & ~core.astype(bool)
        if ring.sum() > 50:
            out_lab, ref_lab = _lab(output), _lab(reference)
            for channel in range(3):
                out_lab[..., channel] += float(ref_lab[..., channel][ring].mean() - out_lab[..., channel][ring].mean())
            out = (cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB).clip(0, 1) * 255).round().astype(np.float32)
    alpha = alpha[..., None]
    return (ref * (1 - alpha) + out * alpha).clip(0, 255).astype(np.uint8)
