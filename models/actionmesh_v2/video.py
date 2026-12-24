# ActionMeshV2 video input, port of facebook/ActionMeshV2 (actionmeshv2/video.py).
# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the FAIR Noncommercial Research License (LICENSE in this folder).
# The subject of each frame is cut out and all frames are cropped to one square, so that the subject's motion in the video is kept.
# Modified by DeepBeepMeep for WanGP: frames read through WanGP's video decoder, the shared background removal (BiRefNet) in place of
# RMBG-1.4, whose license is non-commercial.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import cv2
import numpy as np
from PIL import Image

from preprocessing.rembg.assets import OBJECT_MODEL
from shared.utils.phase_progress import PhaseProgress, check_abort
from shared.utils.utils import new_rembg_session
from shared.utils.video_decode import decode_video_frames_ffmpeg, probe_video_stream_metadata
from .settings import WINDOW

READ_AT_ONCE = 16  # source frames decoded together
MAX_SIDE = 2000  # larger frames are scaled down: the models read the subject at 224 pixels
MIN_COMPONENT = 200  # pixels: smaller pieces of a mask are noise
PADDING = 0.1


def read_frames(path, max_frames, step):
    """Up to max_frames frames of a video, one out of step: [(height, width, 3) uint8], and their frame rate."""
    metadata = probe_video_stream_metadata(path)
    if metadata is None:
        raise ValueError("The Control Video cannot be read.")
    frames, count = [], min(max_frames, (metadata["frame_count"] - 1) // step + 1)
    while len(frames) < count:
        wanted = min(max(1, READ_AT_ONCE // step), count - len(frames))
        part = decode_video_frames_ffmpeg(path, len(frames) * step, (wanted - 1) * step + 1, bridge="numpy")[::step]
        scale = min(1.0, MAX_SIDE / max(part.shape[1:3]))
        size = round(part.shape[2] * scale), round(part.shape[1] * scale)
        frames += [frame.copy() if scale == 1 else cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in part]
        check_abort()
        if len(part) < wanted:  # the file holds fewer frames than it announces
            break
    if len(frames) < WINDOW:
        raise ValueError(f"{len(frames)} frames were read from the Control Video (Max Frames {max_frames}, Frame Step {step}): at least {WINDOW} are needed.")
    return frames, float(metadata["fps_float"] or metadata["fps"]) / step


def _clean_mask(mask):
    """The soft mask of a frame binarized (Otsu), without its small components: (height, width) bool."""
    _, binary = cv2.threshold(np.asarray(mask), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= MIN_COMPONENT
    keep[0] = False  # the background
    return keep[labels]


def crop_subject(frames, masks):
    """Square pictures (PIL, RGB) of the masked subject on white, all cut by the box that holds it in every frame, with a margin; and the first
    one with its background transparent (RGBA), as the 3D Refiners and Texturers read it."""
    boxes = []
    for number, mask in enumerate(masks):
        rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        if len(rows) == 0:
            raise ValueError(f"No subject was found in frame {number + 1} of those read from the Control Video: it must stay visible all along.")
        boxes.append((columns[0], rows[0], columns[-1] + 1, rows[-1] + 1))
    (x0, y0), (x1, y1) = np.min(boxes, axis=0)[:2], np.max(boxes, axis=0)[2:]
    side = max(x1 - x0, y1 - y0)
    pad_x, pad_y = int(side * PADDING) + (side - (x1 - x0)) // 2, int(side * PADDING) + (side - (y1 - y0)) // 2
    pictures = []
    for frame, mask in zip(frames, masks):
        subject = np.where(mask[y0:y1, x0:x1, None], frame[y0:y1, x0:x1], np.uint8(255))
        pictures.append(Image.fromarray(np.pad(subject, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), constant_values=255)))
    cutout = np.dstack([frames[0][y0:y1, x0:x1], masks[0][y0:y1, x0:x1].astype(np.uint8) * 255])
    return pictures, Image.fromarray(np.pad(cutout, ((pad_y, pad_y), (pad_x, pad_x), (0, 0))))


def subject_pictures(frames):
    """crop_subject of the frames with the masks of the shared background removal."""
    with PhaseProgress(len(frames), "Removing Background", "frames") as progress:
        masks = new_rembg_session(OBJECT_MODEL).predict(*map(Image.fromarray, frames), on_mask=progress.advance)
    return crop_subject(frames, [_clean_mask(mask) for mask in masks])
