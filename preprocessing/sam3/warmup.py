# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Overlap first-use CUDA kernel loading with SAM3's idle preview setup."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F

_ready_device = None


def _positions(zeros):
    # Sine position frequencies, box offsets and the text token reduction.
    axis = zeros(128)
    torch.pow(10000, axis // 2).log2()
    zeros(33, 1, 1).sum(dim=0)


def _upsample(zeros):
    F.conv_transpose2d(zeros(1, 64, 32, 32, dtype=torch.bfloat16),
                       zeros(64, 32, 2, 2, dtype=torch.bfloat16), stride=2)


def _labels(zeros):
    labels = -zeros(1, 2)
    points = zeros(1, 2, 256, dtype=torch.bfloat16)
    torch.where((labels == -1).unsqueeze(-1), points, points)
    F.gelu(points).sigmoid()
    points.sin().cos()
    zeros(72, 72).cumsum(0)


def _select_mask(zeros):
    scores = zeros(1, 3, dtype=torch.bfloat16)
    best = scores.argmax(dim=1)[:, None, None, None]
    masks = zeros(1, 3, 16, 16)
    masks.gather(1, best.expand_as(masks[:, :1])).sqrt()
    zeros(1, 64, 16, 16, dtype=torch.bfloat16).mean(1, keepdim=True)
    scores.gt(0)


def _normalize(zeros):
    F.layer_norm(zeros(1, 16, 1024), (1024,), zeros(1024), zeros(1024))
    F.group_norm(zeros(1, 256, 32, 32), 8, zeros(256), zeros(256))
    zeros(1, 3, 128, 128, dtype=torch.uint8).half().div_(255)


def _suppress(zeros):
    from .model.sam3_multiplex_detector_utils import generic_nms_mask

    scores = zeros(200)
    overlaps = torch.minimum(scores[:, None], scores[None, :])
    generic_nms_mask(overlaps, scores, scores > 0)


def _blas(zeros):
    tile = zeros(16, 16, dtype=torch.float16)
    torch.addmm(tile[0], tile, tile)


def _projections(zeros):
    # The prompt FFN and the single-token score head use different BF16
    # cuBLAS kernels. Warm both on the stream MMGP uses for recording.
    tile = zeros(16, 16, dtype=torch.bfloat16)
    torch.addmm(tile[0], tile, tile)
    for rows, width in ((8, 2048), (1, 256)):
        F.linear(zeros(rows, width, dtype=torch.bfloat16),
                 zeros(256, width, dtype=torch.bfloat16), zeros(256, dtype=torch.bfloat16))
    F.conv2d(zeros(1, 256, 32, 32, dtype=torch.bfloat16),
             zeros(1, 256, 1, 1, dtype=torch.bfloat16), zeros(1, dtype=torch.bfloat16))


def _startup_projections(zeros):
    _blas(zeros)
    _projections(zeros)


def _on_stream(stream, operation):
    # The CPU model builder can change the default dtype concurrently.
    def zeros(*size, dtype=torch.float32):
        return torch.zeros(size, device=stream.device, dtype=dtype)

    with torch.inference_mode(), torch.cuda.stream(stream):
        try:
            operation(zeros)
        finally:
            stream.synchronize()


def _run(device, operation):
    # Use the default stream for FP16 to avoid retaining another cuBLAS
    # workspace. All other workers have independent streams and scratch.
    with torch.cuda.device(device):
        stream = (torch.cuda.default_stream(device) if operation in (_blas, _startup_projections)
                  else torch.cuda.Stream(device=device))
        _on_stream(stream, operation)


@contextmanager
def _parallel(operations):
    # profile() can record a graph itself. Join every worker, including on
    # exceptions, before either profile() or SAM3's first recording can start.
    device = torch.cuda.current_device()
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="SAM3 CUDA") as pool:
        from mmgp import cuda_graphs

        jobs = []
        for operation in operations:
            job = pool.submit(_run, device, operation)
            cuda_graphs.register_capture_dependency(job)
            jobs.append(job)
        yield
        for job in jobs:
            job.result()


def ready():
    return _ready_device is not None and _ready_device == torch.cuda.current_device()


def startup():
    """Prime the operators and imports used by an installed SAM3 without constructing a model."""
    from . import preprocessor

    global _ready_device
    if ready():
        return
    with _parallel((_startup_projections, _positions, _upsample, _labels, _suppress, _select_mask, _normalize)):
        preprocessor._load_model_builder()
    _ready_device = torch.cuda.current_device()


def during_load():
    if ready():
        return nullcontext()
    return _parallel((_blas, _positions, _upsample, _labels))


def prepare_transfer(stream, *, explicit_preload):
    if ready():
        return
    # An explicit load() owns the GPU only once its background worker starts.
    operations = (_suppress, _select_mask, _normalize)
    if explicit_preload:
        operations += (_positions, _upsample, _labels)
    with _parallel(operations):
        _on_stream(stream, _projections)
