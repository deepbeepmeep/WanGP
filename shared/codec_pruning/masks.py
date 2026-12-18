# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Token decisions of codec pruning (arXiv 2611.31184 and the published description of its settings): what the encoder
spent per macroblock becomes a signal per token, and a token is kept when the signal says the codec could not predict it."""
import math

import numpy as np

from .encoder import KINDS, TOKEN
from .h264_reader import K_INTER, K_SKIP

MINIMAX_H3 = (4, 17)  # 17-frame VAE clips of 1 + 4 x 4 frames: 17n + 5 frames give 5n + 2 token frames
COSMOS3 = (4, None)  # 1 + 4n frames without clip restart
REFERENCE_AREA = 480 * 640  # the motion thresholds are given at this area
TEXT_SCALE = 0.25  # the text encoder reads pictures at a quarter of the thresholds


def frame_groups(num_frames, grid):
    """First frame of every token frame: per VAE clip one frame alone, then `grid[0]` frames per token frame."""
    step, clip = grid
    starts = []
    for first in range(0, num_frames, clip or num_frames):
        last = min(first + clip, num_frames) if clip else num_frames
        starts += [first, *range(first + 1, last, step)]
    return starts


def token_signals(kind, residual, mv2, grid):
    """Per token frame and token [T', H / 32, W / 32]: the largest motion vector (whole pixels) over its macroblocks and frames, and
    the largest per-frame mean |luma residual|. Inputs per frame and macroblock, as the reader gives them; a skipped
    macroblock counts as no motion and no residual, an intra one as no motion."""
    frames, rows, columns = kind.shape
    motion = np.where(kind == K_INTER, mv2, 0).reshape(frames, rows // 2, 2, columns // 2, 2).max((2, 4))
    energy = np.where(kind == K_SKIP, 0, residual).reshape(frames, rows // 2, 2, columns // 2, 2).sum((2, 4))
    starts = frame_groups(frames, grid)
    return np.sqrt(np.maximum.reduceat(motion, starts, 0).astype(np.float64)), np.maximum.reduceat(energy, starts, 0) / float(TOKEN * TOKEN)


def thresholds(kind, height, width, scale=1.0):
    """(motion, residual) thresholds of a reference of this size: the motion one grows with the square root of the area,
    a picture's residual one shrinks with the square root of its short side above the side it is given at."""
    settings = KINDS[kind] if isinstance(kind, str) else kind
    residual = settings.residual
    if settings.residual_short_side:
        residual *= math.sqrt(settings.residual_short_side / max(settings.residual_short_side, min(height, width)))
    return settings.motion_px * math.sqrt(height * width / REFERENCE_AREA) * scale, residual * scale


def threshold_keep(motion, residual, motion_threshold, residual_threshold):
    """Kept when the motion reaches its threshold or the residual exceeds its own; never nothing: the token of largest
    residual then stays."""
    keep = (motion >= motion_threshold) | (residual > residual_threshold)
    if not keep.any():
        keep.flat[int(np.argmax(residual))] = True
    return keep


def _ranks(values):
    """Percentile ranks, ties at their mean rank."""
    flat = values.ravel()
    order = np.argsort(flat, kind="stable")
    ordered = flat[order]
    first = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    counts = np.diff(np.r_[first, len(flat)])
    mean = np.repeat(first + (counts + 1) / 2, counts)  # ranks from 1
    ranks = np.empty(len(flat), np.float64)
    ranks[order] = mean
    return ranks / len(flat)


def priority_keep(motion, residual, share):
    """Keep max(1, round((1 - share) n)) tokens of highest priority r (1 + m), r and m the percentile ranks of residual and
    motion among the video's tokens; among equal priorities the earlier token stays."""
    count = motion.size
    kept = max(1, round((1 - share) * count))
    priority = _ranks(residual) * (1 + _ranks(motion))
    order = np.lexsort((np.arange(count), -priority))
    keep = np.zeros(count, bool)
    keep[order[:kept]] = True
    return keep.reshape(motion.shape)


def decide(motion, residual, kind, height, width, drop=None, select="max"):
    """(keep, text_keep) masks of a reference from its token signals. `drop`: None for the threshold decision, or the share
    of a video's tokens to drop by priority; `select` "max" keeps the threshold decision when it drops more, "exact"
    always drops the share. Pictures always take the threshold decision; the text encoder reads them at a quarter of the
    thresholds, together with the kept tokens, and reads videos through the same mask as the transformer."""
    keep = threshold_keep(motion, residual, *thresholds(kind, height, width))
    if kind == "image":
        return keep, keep | threshold_keep(motion, residual, *thresholds(kind, height, width, TEXT_SCALE))
    if drop is not None:
        chosen = priority_keep(motion, residual, drop)
        if select == "exact" or keep.sum() >= chosen.sum():
            keep = chosen
    return keep, keep
