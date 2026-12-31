# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Fixed landmark calibration for a performance driven by a single person."""
import numpy as np


def _anchors(points, scores, face_only):
    """Centers and spans in image pixels. DWPose appends the 68 face points at 24."""
    anchors = {}
    if len(points) >= 72:
        # Eye contours give a steadier baseline than two individual keypoints.
        eyes = points[60:72].reshape(2, 6, 2)
        valid = (scores[60:72].reshape(2, 6) > .3) & np.isfinite(eyes).all(axis=2)
        if valid.sum(axis=1).min() >= 4:
            left, right = (eye[mask].mean(axis=0) for eye, mask in zip(eyes, valid))
            span = np.linalg.norm(right - left)
            if span >= 3:
                anchors["eyes"] = (left + right) * .5, span
    for key, i, j in (("eyes", 14, 15), ("shoulders", 2, 5)):
        if key in anchors or (key == "shoulders" and face_only):
            continue
        if scores[i] > .3 and scores[j] > .3:
            anchors[key] = (points[i] + points[j]) * .5, np.linalg.norm(points[j] - points[i])
    return {key: (center, span) for key, (center, span) in anchors.items()
            if np.isfinite(center).all() and np.isfinite(span) and span >= 3}


class PoseFraming:
    """Match the first reliable pose to a portrait, then preserve all subsequent motion.

    The scale is isotropic in pixels. No rotation or per-frame centering is
    applied. One instance belongs to one stream, including its prefetched frames.
    """
    def __init__(self, prediction, reference_shape, output_shape, face_only=False):
        self.face_only = face_only
        self.output_shape = output_shape
        self.transform = None
        self.reference = {}
        self.center = None
        self.method = None
        self.target = np.array(output_shape[::-1], dtype=np.float64)
        ratio = self.target / reference_shape[::-1]
        points, scores, _ = prediction
        # A portrait may contain other people in the background.
        for person, confidence in zip(points, scores):
            candidate = _anchors(person * ratio, confidence, face_only)
            if self._rank(candidate) > self._rank(self.reference):
                self.reference = candidate

    @staticmethod
    def _rank(anchors):
        # Compare sizes in approximate eye spans when only shoulders are visible.
        if "eyes" in anchors:
            return anchors["eyes"][1]
        return anchors["shoulders"][1] / 6 if "shoulders" in anchors else 0

    def _calibrate(self, points, scores):
        best, selected = 0, 0
        for index, (person, confidence) in enumerate(zip(points, scores)):
            anchors = _anchors(person, confidence, self.face_only)
            for key, (target, span) in self.reference.items():
                if key not in anchors:
                    continue
                center, width = anchors[key]
                rank = self._rank(anchors)
                if rank > best:
                    scale = span / width
                    self.transform = scale, target - center * scale
                    self.method, self.center = key, center
                    best, selected = rank, index
                break
        return selected

    def apply(self, prediction, source_shape, render_shape):
        points, scores, boxes = prediction
        if not len(points):
            return prediction
        index = 0
        if self.transform is None:
            index = self._calibrate(points, scores)
        else:
            # Detector ordering can change. Select the person nearest the
            # previous detection without changing the framing transform.
            best = np.inf
            for i, (person, confidence) in enumerate(zip(points, scores)):
                center = self._center(person, confidence)
                if center is None or not np.isfinite(center).all():
                    continue
                distance = np.linalg.norm(center - self.center) if len(points) > 1 else 0
                if distance < best:
                    index, best, selected = i, distance, center
            if best < np.inf:
                self.center = selected
        if self.transform is None:
            # Retry on the next frame, without locking onto an occluded head.
            scale = max(self.target / source_shape[::-1])
            offset = (self.target - np.array(source_shape[::-1]) * scale) * .5
        else:
            scale, offset = self.transform
        factor = np.array(render_shape[::-1]) / self.target
        mapped = points[index:index + 1] * (scale * factor) + offset * factor
        return mapped, scores[index:index + 1], boxes[:0]

    def _center(self, person, scores):
        if self.method == "shoulders" and min(scores[2], scores[5]) > .3:
            return (person[2] + person[5]) * .5
        if min(scores[14], scores[15]) > .3:
            return (person[14] + person[15]) * .5
        if scores[0] > .3:
            return person[0]
        # A cropped head may have only the dense face points. Do not lose
        # the previous location when a frame returns collapsed eye contours.
        eyes = _anchors(person, scores, face_only=True).get("eyes")
        if eyes is not None:
            return eyes[0]
