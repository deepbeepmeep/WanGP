# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Concurrent branches of the CUDA graph being captured, for the short passes of an LM (decoding, speculative verification): work that does not depend on the
main chain of a layer (a second projection of the same input, a shared expert beside the routed ones, an indexer beside the attention's projections) runs on a
side stream between a fork and a join, so the graph replays both at once. The small kernels of such passes each leave most of the GPU unused; side by side
they share it. The same kernels compute the same values: outputs do not change.

    branch = branches.fork(owner, x)            # None: not capturing, a long pass, weights not all in VRAM, or switched off
    if branch is None:
        z = gate(x)
    else:
        with branch:                            # launched on the side stream, after what the main stream has launched so far
            z = gate(x)
    y = main_chain(x)
    if branch is not None:
        branch.join(z)                          # the main stream waits for the branch; z is then read on the main stream

Outside a capture (warmups, eager passes) and for blocks of a model that is not all in VRAM (streamed blocks gain nothing and their graphs would hold a side
pool), fork returns None and the caller runs the work in line. Kernels launched on a branch must be safe on a second stream: no per-device scratch shared
with the main stream's kernels (WGPKernels' INT8 split-K counters are not: see qwen3_5._branches). A host job (shared.kernels.host_doorbell) may be asked for
on a branch while the main chain asks for others: each job by one stream at a time. Switch: WGP_FN_DISABLE=branches."""
import os

import torch

from mmgp import runtime as mmgp_runtime

ENABLED = "branches" not in os.environ.get("WGP_FN_DISABLE", "").split(",")
ROWS_MAX = 16  # rows of a decoding or verification pass at most
_STREAMS = {}  # device -> the side streams, made once


class Branch:
    __slots__ = ("main", "stream", "_context")

    def __init__(self, main, stream):
        self.main, self.stream, self._context = main, stream, None

    def __enter__(self):
        self.stream.wait_stream(self.main)
        self._context = torch.cuda.stream(self.stream)
        self._context.__enter__()
        return self

    def __exit__(self, *exception):
        self._context.__exit__(*exception)
        self._context = None
        return False

    def join(self, *tensors):
        """The main stream waits for the branch; tensors made on the branch are read on the main stream from here on."""
        self.main.wait_stream(self.stream)
        for tensor in tensors:
            tensor.record_stream(self.main)


def fork(owner, x, slot=0, rows_max=ROWS_MAX):
    """A branch for work on x beside the main chain, or None when the work must run in line. owner: a weak reference to the managed model (or None); slot: the
    side stream to use, for branches open at the same time."""
    if not (ENABLED and owner is not None and x.is_cuda and x.numel() // x.shape[-1] <= rows_max and torch.cuda.is_current_stream_capturing() and mmgp_runtime.weights_resident(owner())):
        return None
    streams = _STREAMS.setdefault(x.device, [])
    while len(streams) <= slot:
        streams.append(torch.cuda.Stream(x.device))
    return Branch(torch.cuda.current_stream(x.device), streams[slot])
