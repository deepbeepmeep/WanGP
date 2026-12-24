# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""MMGP stages shared by SAM3 image and video inference."""

# Cover the largest automatic grounding batch and every possible tail.
# Custom larger batches run eagerly without evicting common graph shapes.
MAX_GRAPH_BATCH = 4


def run_stage(module, *args, enabled=True, method="forward", **kwargs):
    if not enabled or module.training:
        return module(*args, **kwargs) if method == "forward" else getattr(module, method)(*args, **kwargs)
    from mmgp import cuda_graphs

    # SAM3 uses its own attention, independent of the generation backend.
    with cuda_graphs.scope(gated=False):
        return cuda_graphs.run(module, *args, method=method, **kwargs)
