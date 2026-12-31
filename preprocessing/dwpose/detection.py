# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from functools import lru_cache

import cv2
import numpy as np


def nms(boxes, scores, nms_thr):
    """Single class NMS implemented in Numpy."""
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(ovr <= nms_thr)[0]
        order = order[inds + 1]

    return keep

def multiclass_nms(boxes, scores, nms_thr, score_thr):
    """Multiclass NMS implemented in Numpy. Class-aware version."""
    final_dets = []
    num_classes = scores.shape[1]
    for cls_ind in range(num_classes):
        cls_scores = scores[:, cls_ind]
        valid_score_mask = cls_scores > score_thr
        if valid_score_mask.sum() == 0:
            continue
        else:
            valid_scores = cls_scores[valid_score_mask]
            valid_boxes = boxes[valid_score_mask]
            keep = nms(valid_boxes, valid_scores, nms_thr)
            if len(keep) > 0:
                cls_inds = np.ones((len(keep), 1)) * cls_ind
                dets = np.concatenate(
                    [valid_boxes[keep], valid_scores[keep, None], cls_inds], 1
                )
                final_dets.append(dets)
    if len(final_dets) == 0:
        return None
    return np.concatenate(final_dets, 0)

@lru_cache(maxsize=8)
def _grid(img_size, p6=False):
    grids = []
    expanded_strides = []
    strides = [8, 16, 32] if not p6 else [8, 16, 32, 64]

    hsizes = [img_size[0] // stride for stride in strides]
    wsizes = [img_size[1] // stride for stride in strides]

    for hsize, wsize, stride in zip(hsizes, wsizes, strides):
        xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        shape = grid.shape[:2]
        expanded_strides.append(np.full((*shape, 1), stride))

    grids = np.concatenate(grids, 1)
    expanded_strides = np.concatenate(expanded_strides, 1)
    return grids, expanded_strides


def demo_postprocess(outputs, img_size, p6=False):
    grids, expanded_strides = _grid(tuple(img_size), p6)
    outputs[..., :2] = (outputs[..., :2] + grids) * expanded_strides
    outputs[..., 2:4] = np.exp(outputs[..., 2:4]) * expanded_strides

    return outputs

def preprocess(img, input_size, swap=(2, 0, 1), dtype=np.float32):
    shape = (*input_size, 3) if img.ndim == 3 else input_size
    padded = np.full(shape, 114, dtype=np.uint8)
    ratio = min(input_size[0] / img.shape[0], input_size[1] / img.shape[1])
    width, height = int(img.shape[1] * ratio), int(img.shape[0] * ratio)
    if img.dtype == np.uint8:
        cv2.resize(img, (width, height), dst=padded[:height, :width], interpolation=cv2.INTER_LINEAR)
    else:
        padded[:height, :width] = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(padded.transpose(swap), dtype=dtype), ratio


def inference_detector(models, oriImg):
    input_shape = (640, 640)
    compact = hasattr(models, "detect_people")
    img, ratio = preprocess(oriImg, input_shape, dtype=np.uint8 if compact else np.float32)
    raw = models.detect_people(img[None]) if compact else models.detect(img[None])
    # COCO class zero is the only one read by whole-body pose. Keep the
    # original 0.1 threshold before NMS to preserve ordering on tied scores.
    scores = raw[0, :, 4] * raw[0, :, 5]
    valid = scores > 0.1
    if not valid.any():
        return np.empty((0, 4), dtype=np.float64)
    grids, strides = _grid(input_shape)
    boxes = raw[0, valid, :4]
    stride = strides[0, valid]
    boxes[:, :2] = (boxes[:, :2] + grids[0, valid]) * stride
    boxes[:, 2:] = np.exp(boxes[:, 2:]) * stride
    half = boxes[:, 2:] / 2
    boxes[:, 2:] = boxes[:, :2] + half
    boxes[:, :2] -= half
    boxes /= ratio
    scores = scores[valid]
    keep = nms(boxes, scores, 0.45)
    return boxes[keep][scores[keep].astype(np.float64) > 0.3].astype(np.float64)
