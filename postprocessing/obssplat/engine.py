# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Checkpoint and execution lifetime, shared by spatial, temporal and joint inference."""
from __future__ import annotations

import json
import sys
from functools import partial

import torch
from mmgp import offload, runtime
from safetensors import safe_open

from postprocessing import memory
from shared.utils import offload_registry
from .core.models import fusion
from .core.models.config import ObsSplatConfig
from .core.models.encoders.rvrt import layers, model as rvrt
from .core.models.flow import raft
from .core.models.obssplat import ObsSplat
from .core.models.splat import ops as splat
from .core.utils import triton_compat
from .handlers import NAME


def _configure(model, device):
    # Use the checkpoint's FP32 geometry and the released BF16 convolution/attention recipe.
    # These flags are local to the embedded ObsSplat package. Leave torch backend settings alone.
    cuda = device.type == "cuda"
    if cuda and sys.platform == "win32" and triton_compat.triton_installed() and triton_compat.get_backend() == "auto":
        triton_compat.probe_triton_cuda(device)
    bf16 = cuda and torch.cuda.is_bf16_supported()
    fused = bf16 and triton_compat.triton_enabled()
    model.pad_render_chunks = False
    model.autocast_dtype = torch.bfloat16 if bf16 else None
    rvrt.set_batched_inputs(True)
    rvrt.set_paired_warps(fused)
    raft.set_precision("bf16" if bf16 else "fp32")
    layers.set_attention_impl("triton" if fused else "sdpa")
    layers.set_fused_norm(fused)
    splat.set_impl("triton" if fused else "reference")
    fusion.set_tokens_impl("triton" if fused else "aten")
    if cuda:
        model.render_chunk = 64
        model.render_byte_budget = torch.cuda.get_device_properties(device).total_memory // 4
        model.fusion.out_memory_format = torch.channels_last
    else:
        model.render_chunk = 2


class Engine:
    @torch.inference_mode(False)
    def __init__(self, handler, *, live=False, init_pipe=None, processing_device=None):
        self.manager = None
        self.path = handler.checkpoint()
        device = torch.device(processing_device or ("cuda" if torch.cuda.is_available() else "cpu"))
        with safe_open(self.path, framework="pt", device="cpu") as f:
            metadata = f.metadata()
        if not metadata or metadata.get("format") != "obssplat" or metadata.get("format_version") != "1":
            raise ValueError("Expected an ObsSplat v1 checkpoint")
        cfg = ObsSplatConfig.from_dict(json.loads(metadata["model_config"]))
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            self.model = ObsSplat(cfg).eval().requires_grad_(False)
        offload.load_model_data(self.model, self.path, default_dtype=None)
        _configure(self.model, device)
        if device.type == "cuda":
            # The custom render and fused kernels read parameters directly, outside module forwards.
            # Keep their small shared model together, under the postprocessor's MMGP owner.
            pipe, options = {"obssplat": self.model}, {"budgets": {"obssplat": 0}}
            setup = init_pipe or partial(memory.init_pipe, server_config=handler.server_config)
            profile = setup(pipe, options, 0)
            self.model.encoder.rvrt.stream_history = memory.minimal_vram(options)
            self.manager = offload.profile(pipe, profile_no=profile, quantizeTransformer=False, convertWeightsFloatTo=None, **options)
            self.name = f"{NAME} Live {id(self)}" if live else NAME
            offload_registry.register_offloadobj(self.name, self.manager, self.release)
        self.device = runtime.execution_device(self.model)

    def prepare(self):
        runtime.ensure_loaded(self.model)

    def release(self):
        if self.manager is not None:
            offload_registry.unregister_offloadobj(self.name, self.manager)
            self.manager.release()
            self.manager = None
        self.model = None
        self.clear_scratch()

    @staticmethod
    def clear_scratch():
        layers._shift_regions.cache_clear()
        if splat.kernels is not None:
            splat.kernels._cached_taps.cache_clear()
