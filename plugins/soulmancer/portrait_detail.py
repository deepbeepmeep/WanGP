# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Recover fine features of a small, front-facing portrait on the CPU JPEG worker."""
import cv2
import numpy as np


class PortraitDetail:
    """Keep the rendered pose, shading and mouth. No tracking state can outlive a turn
    of the head or carry a previous face across a cut. All coordinates come from the
    close-up's verified match in this character's own full-length photograph.
    """

    def __init__(self, portrait, match):
        x, y, span = match[:3]
        self.span = span
        # A small fixed working size bounds the alignment cost even with upscaling.
        self.size = size = min(80, round(span * portrait.width))
        side = span * portrait.width
        x, y = x * portrait.width, y * portrait.height
        box = (x - side / 2, y - side / 2, x + side / 2, y + side / 2)
        patch = np.asarray(portrait.crop(tuple(round(v) for v in box)).resize((size, size)))
        self.gray = gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        self.patterns = []
        for width in (20, 24, 28):
            small = cv2.resize(gray, (width, width), interpolation=cv2.INTER_AREA)
            edge = width // 6
            self.patterns.append((small[edge:-edge, edge:-edge], width))
        self.pad = pad = size // 6
        self.inner = gray[pad:-pad, pad:-pad]
        self.features = self._features(gray)
        yy, xx = np.ogrid[:size, :size]
        xx, yy = (xx + .5) / size - .5, (yy + .5) / size - .5
        # Taper before the jaw and keep the lips free for speech and expressions.
        mask = np.clip((1 - (xx / .395) ** 2 - (yy / .45) ** 2) * 2.5, 0, 1)
        self.mask = (mask * np.clip((.16 - yy) / .10, 0, 1)).astype(np.float32)

    def _features(self, gray):
        pad = self.pad
        blur = cv2.GaussianBlur(gray, (0, 0), self.size * .06)
        return cv2.subtract(gray, blur, dtype=cv2.CV_32F)[pad:-pad, pad:-pad]

    def __call__(self, frame):
        height, width = frame.shape[:2]
        scale = 24 / (self.span * width)
        gray = cv2.cvtColor(frame[:round(height * .6)], cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        best = .67
        center = None
        for pattern, size in self.patterns:
            scores = cv2.matchTemplate(small, pattern, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score > best:
                best = score
                center = ((x + pattern.shape[1] / 2) / scale, (y + pattern.shape[0] / 2) / scale)
                side = size / scale
        if center is None:
            return frame

        # Fit inside the candidate only. Whole-face correlation alone can respond
        # to a sleeve or the back of a head. Check the fine features independently.
        length = round(side * 1.3)
        left, top = (round(v - (length - 1) / 2) for v in center)
        if left < 0 or top < 0 or left + length > width or top + length > len(gray):
            return frame
        rect = np.s_[top:top + length, left:left + length]
        ratio = side / self.size
        margin = (length - side) / 2 + self.pad * ratio
        matrix = np.float32([[ratio, 0, margin], [0, ratio, margin]])
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 9, .002)
        try:
            fit, matrix = cv2.findTransformECC(self.inner, gray[rect], matrix, cv2.MOTION_AFFINE, criteria, None, 5)
        except cv2.error:  # no convergence on a turn or occlusion
            return frame
        # ECC can squeeze the face to follow a changing expression. Use the affine
        # fit only to measure that error. Project onto rotation and uniform scale
        # about the matched center before checking or sampling any features.
        basis = matrix[:, :2]
        x = (basis[0, 0] + basis[1, 1]) * .5
        y = (basis[1, 0] - basis[0, 1]) * .5
        distortion = np.hypot(basis[0, 0] - x, basis[1, 0] - y) / ratio
        if fit < .78 or not .76 * ratio < x < 1.23 * ratio or abs(y) > x * .37 or distortion >= .17:
            return frame
        position = matrix[:, 2] + basis.sum(axis=1) * (.5 * self.size - self.pad)
        basis[:] = ((x, -y), (y, x))
        matrix[:, 2] = position - basis.sum(axis=1) * (.5 * self.size)
        aligned = cv2.warpAffine(gray[rect], matrix, (self.size, self.size), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        detail = cv2.matchTemplate(self._features(aligned), self.features, cv2.TM_CCOEFF_NORMED)[0, 0]
        strength = min((fit - .78) / .12, (detail - .48) / .2, (best - .67) / .16, (.17 - distortion) / .08, 1.)
        if not strength > 0:
            return frame

        # Borrow only fine luminance texture. Preserve the live cheek shadows,
        # coloring and expression. A blink or a passing hand can disagree locally
        # even when the whole face matches, so fade there before the final cap.
        mask = cv2.warpAffine(self.mask, matrix, (length, length))
        ref = cv2.warpAffine(self.gray, matrix, (length, length), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        change = cv2.subtract(ref, gray[rect], dtype=cv2.CV_32F)
        change -= cv2.GaussianBlur(change, (0, 0), side * .044)
        window = 2 * max(2, round(.045 * side)) + 1
        error = cv2.blur(np.abs(change), (window, window))
        mask *= np.clip(1.7 - error / 14, 0, 1)
        correction = strength * mask * np.clip(.7 * change, -15, 15)
        result = frame.copy()
        result[rect] = np.clip(frame[rect] + correction[..., None], 0, 255).round().astype(np.uint8)
        return result
