# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""DWPose models in PyTorch: the YOLOX-L person detector and the RTMPose-L whole-body keypoints, loaded once and placed by MMGP.

`pose_models()` is the entry point: a context manager that loads the models when needed and returns their weights to RAM when the
outermost user leaves. Threads may share the models: their GPU calls take turns."""
import threading
from contextlib import contextmanager

import numpy as np
import torch
from tqdm import tqdm

from mmgp import cuda_graphs, offload, runtime
from shared.utils import offload_registry
from shared.utils.media_control import controlled_model_loading, inference_checkpoint
from .assets import ensure_assets

_lock = threading.RLock()
# A concurrent generator may have host-side cache writes that MMGP forbids
# during graph recording. Exclude only the model call, never the CPU readback.
graph_dispatch_lock = threading.Lock()
_loaded = None
_users = 0
_owner = "dwpose"


class PoseModels:
    def __init__(self, detector, estimator, manager):
        self.detector, self.estimator, self.manager = detector, estimator, manager
        self.pose_input_size = estimator.input_size

    def _run(self, model, batch, compact=False, **kwargs):
        weight = next(model.parameters())
        inputs = torch.from_numpy(batch) if isinstance(batch, np.ndarray) else batch
        inputs = inputs.to(device=runtime.execution_device(model), dtype=weight.dtype, non_blocking=True)
        # Only the two fixed video shapes reuse graph storage. Crowds and
        # clients retaining raw tensors keep independent eager outputs.
        if compact and len(inputs) == 1:
            runtime.ensure_loaded(model)
            if runtime.weights_resident(model):
                with graph_dispatch_lock:
                    return cuda_graphs.run(model, inputs, **kwargs)
        with graph_dispatch_lock:
            return model(inputs, **kwargs)

    def detect_tensor(self, images):
        """(B, 3, 640, 640) pixels in 0-255 on any device -> (B, 8400, 85) float32 raw YOLOX outputs on the execution device."""
        inference_checkpoint()
        with _lock, torch.inference_mode():
            return self._run(self.detector, images).float()

    def detect(self, images: np.ndarray) -> np.ndarray:
        return self.detect_tensor(images).cpu().numpy()

    def detect_people(self, images):
        """Only six columns are needed for pose. Keep the 85-column API for other detector clients."""
        inference_checkpoint()
        # Consume graph outputs before another caller can replay the graph.
        with _lock, torch.inference_mode():
            return self._run(self.detector, images, True, people_only=True).cpu().numpy().astype(np.float32, copy=False)

    @torch.inference_mode()
    def estimate_points(self, crops):
        """Reduce both SimCC axes before transfer. Ties take the first index, as in numpy.argmax."""
        inference_checkpoint()
        with _lock:
            x, y = self._run(self.estimator, crops, True)
            vx, ix = x.max(-1)
            vy, iy = y.max(-1)
            scores = torch.where(vx > vy, vy, vx)
            result = torch.stack((ix.float(), iy.float(), scores.float()), -1).cpu().numpy()
        points, confidence = result[..., :2], result[..., 2]
        points[confidence <= 0] = -1
        points /= 2
        return points, confidence

    def estimate(self, crops: np.ndarray):
        """(N, 3, 384, 288) normalized crops -> SimCC x / y logits as float32 arrays."""
        inference_checkpoint()
        with _lock, torch.inference_mode():
            simcc_x, simcc_y = self._run(self.estimator, crops)
        return simcc_x.float().cpu().numpy(), simcc_y.float().cpu().numpy()


def release():
    global _loaded
    with _lock:
        entry, _loaded = _loaded, None
        if entry is not None:
            entry.manager.release()
            offload_registry.unregister_offloadobj(_owner, entry.manager)


@controlled_model_loading
def _load(detector_path, estimator_path, loading_callback=None):
    global _loaded
    if _loaded is not None:
        return _loaded
    if not torch.cuda.is_available():
        raise RuntimeError("Pose Estimation Requires a CUDA GPU.")
    tqdm.write("Loading - Pose Estimation Models (DWPose)")
    from accelerate import init_empty_weights
    from .rtmpose import RTMPose
    from .yolox import YOLOX
    with init_empty_weights(include_buffers=True):
        detector, estimator = YOLOX(), RTMPose()
    modules = {"pose_detector": detector, "pose_estimator": estimator}
    # These short stacks fall below MMGP's automatic tower length. Declare
    # them so the whole-network stages share its graph/offload lifecycle.
    detector._cuda_graph_towers = ("head.stems",)
    estimator._cuda_graph_towers = ("backbone.stage",)
    for module, path in ((detector, detector_path), (estimator, estimator_path)):
        offload.load_model_data(module, path, writable_tensors=False, default_dtype=None)
        module._convertWeightsFloatTo = None
        module.eval().requires_grad_(False)
    previous_device = torch.get_default_device()
    try:
        # Detector and estimator alternate on every frame: co-tenants, so that neither unloads the other.
        manager = offload.profile(modules, 0, budgets={name: 0 for name in modules}, coTenantsMap={"pose_detector": ["pose_estimator"], "pose_estimator": ["pose_detector"]},
                                  quantizeTransformer=False, cudaGraphs=True, loading_callback=loading_callback)
    finally:
        torch.set_default_device(None if previous_device.type == "cpu" else previous_device)
    _loaded = PoseModels(detector, estimator, manager)
    offload_registry.register_offloadobj(_owner, manager, release)
    return _loaded


@contextmanager
def pose_models(gen=None):
    global _users
    with _lock:
        models = _loaded or _load(*ensure_assets(gen))
        _users += 1
    try:
        yield models
    finally:
        with _lock:
            _users -= 1
            if _users == 0 and _loaded is models:
                models.manager.unload_all()
