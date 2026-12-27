# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Stable inputs for sequential blocks and replay of recurrent codec stages."""
from mmgp import cuda_graphs, runtime


class BlockInputs:
    """One overwriteable residual and modulation per simultaneous pass.

    Prepare outside the block graph. The embedding must fill the entire
    returned residual before the first block. No caller may retain it after
    the pass. On an eager path only the original modulation is returned.
    """
    def __init__(self, name):
        self.name = name
        self.buffers = self.layout = None

    def prepare(self, owner, shape, dtype, modulation):
        if not cuda_graphs.is_enabled(owner):
            return None, modulation
        shapes = [(tuple(shape), dtype), (tuple(modulation.shape), modulation.dtype)]
        layout = (shapes, modulation.device)
        if self.layout != layout:
            self.buffers = cuda_graphs.state_tensors(owner, self.name, shapes, modulation.device)
            self.layout = layout
        residual, target = self.buffers
        return residual, target.copy_(modulation)

    def park(self, owner):
        if self.buffers is not None:
            cuda_graphs.park_state(owner, self.name)
            self.layout = self.buffers = None

    def release(self, owner):
        """Discard a parked layout before the first graph of a different layout.

        A later prepare() replacing registered state would also invalidate
        graphs recorded in the meantime, even if they never used these inputs.
        """
        cuda_graphs.forget_state(owner, self.name)
        self.layout = self.buffers = None


def run_codec(module, x, stream, eager):
    """The stream supplies graph_state() after initialization, or None for eager work.

    _stage(x, *state) must write back to the supplied tensors. A replay
    cannot advance a Python cursor or replace a stream's cache entries.
    """
    if stream.graphs:
        state = stream.graph_state()
        if state is not None:
            with cuda_graphs.scope():
                if cuda_graphs.is_enabled(module) and runtime.weights_resident(module):
                    return cuda_graphs.run(module, x, *state, method="_stage")
    return eager(x, stream)


def commit_history(previous, updated):
    """Preserve the addresses, shapes and precision seen by the next replay."""
    for dst, src in zip(previous, updated, strict=True):
        if dst is src:
            continue
        if dst is None or src is None or dst.shape != src.shape or dst.dtype != src.dtype:
            raise ValueError("A recurrent codec changed its cache layout during a steady update.")
        dst.copy_(src)
