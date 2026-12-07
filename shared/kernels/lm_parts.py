# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The LM decoding parts (WGPKernels' lmparts library): kernels of the decoding and verification passes of an LM, one launch per step of a layer where WanGP's own
kernels take several: dense projections of row-scaled FP8 weights with the epilogue their reader needs (store, SwiGLU, the write into the residual streams, the mix
of the streams), and the read side of a hyper-connection (norm of the streams + inject weights + down projection). They take the weights in their own layouts: a
model keeps them beside its checkpoint's (a parts file) and declares which of its steps they serve.

The kernels are written and built per GPU architecture (RTX 50 and RTX 40 so far: the library says which groups of functions it runs on a device, the routed NVFP4
experts on RTX 50 only) and for a registry of weight shapes: available(device) and registered() say whether a step is served; elsewhere the caller keeps its path. Stateless, PDL-aware: safe inside CUDA graphs and on a concurrent branch of one.
A model runs on them when its loader gives its modules the parts' weights: a parts checkpoint (these weights alone, read in place), or with WGP_FN_ENABLE=parts a
parts file beside a checkpoint of another layout (development). WGP_FN_DISABLE=parts leaves the library out."""
import os
from functools import cache

import torch

ENABLED = "parts" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # the library, where it is built: a model runs on it when its loader gives it the parts' weights (model._lm_engine_parts)
SWITCH = "parts" in os.environ.get("WGP_FN_ENABLE", "").split(",")  # development: a loader also takes a parts file beside a checkpoint of another layout (both sets of weights loaded)
PARTS = tuple(part for part in os.environ.get("WGP_FN_PARTS", "hc,moe,out,drafter,ahead,copies,select,side,gdn,head,ple,rows1,fused,attn,ple_ahead,accept,chain_floor,ple_conv,gdnref,prompt,sampled,draft_head").split(",") if part)  # the steps of a model served, for their comparison one by one: hc (hyper-connection read), moe (router + shared expert), out (mixer output projection + write into the streams), gdn (the Gated DeltaNet's q k v | gate projection; needs out; faster from 2 rows, slower at one: more bytes than the checkpoint's Q5_K rows), drafter (the DFlash2 block drafter's context rows and block pass), ahead (these launched before the host reads the acceptance), copies (the routing read in place, the streams written in place, the DeltaNet's output normed in BF16), select (the drafter's block chooses its drafts itself: exact top-16 and candidate-selection kernels), side (the commit of the target's states on a side stream beside the passes launched ahead), head (the target's head), ple (the n-gram layer's key and value projections), rows1 (the routed experts read the BF16 mix as one part), fused (their two kernels read it in BF16, count the routing and write the streams), attn (the attention layers' q | k | v projection), ple_ahead (the n-gram layer's rows and projections beside the layers before it), accept (greedy blocks accepted by two kernels), chain_floor (an automatic count takes the long chain from the acceptance its measured cost asks for), ple_conv (the n-gram layer's convolution and sum in one kernel), gdnref (the Gated DeltaNet layers on the reference's kernels, their states in its layout: replaces gdn), draft_head (a block drafter's head: the first rows of the model's FP8 head, no second head in VRAM), sampled (sampled blocks: the drafter's own pass draws the drafts and the parts' acceptance verifies them against the distributions they were drawn from, engine.device_acceptance), prompt (the passes of more rows than a decoding pass, a prompt's, on the same weights through the kernels' forms for any number of rows: the parts' weights are then the only ones read); not in the default set: measured (an automatic count chooses 0 to all the drafts of each window from the measured passes and acceptance)
MAX_ROWS = 8  # the rows of a decoding or verification pass (the library takes up to 16; its hyper-connection read gives each row the bits of that row alone up to 8)


@cache
def library(device):
    """The lmparts module on this device (a GPU the library holds kernels for: the linears, the hyper-connection read, the DeltaNet, the drafter and the token selection
    go together), or None."""
    if not ENABLED or device.type != "cuda" or torch.version.hip is not None:
        return None
    try:
        from wgpkernels import lmparts
    except ImportError:
        return None
    needed = lmparts.LINEAR | lmparts.GR | lmparts.GDN | lmparts.DFLASH | lmparts.HEAD | lmparts.ROUTE
    return lmparts if lmparts.available() and lmparts.capabilities(device) & needed == needed else None


def available(device):
    return library(torch.device(device)) is not None


def serves(rows):
    """Whether a pass over these rows [tokens, width] (CUDA, contiguous) runs on the parts: a decoding or verification pass, outside training and compilation."""
    return (rows.is_cuda and rows.shape[0] <= MAX_ROWS and rows.is_contiguous() and library(rows.device) is not None and not torch.compiler.is_compiling()
            and (torch.is_inference_mode_enabled() or not torch.is_grad_enabled()))


def serves_rows(rows):
    """Whether a pass over these rows, more than serves() takes (a prompt, a long window), runs on the parts' forms for any number of rows: their weights then have one
    reader whatever the pass."""
    return ("prompt" in PARTS and rows.is_cuda and rows.shape[0] > MAX_ROWS and rows.is_contiguous() and library(rows.device) is not None and not torch.compiler.is_compiling()
            and (torch.is_inference_mode_enabled() or not torch.is_grad_enabled()))


def register(module, names, tensors):
    """The tensors of a module's steps on the parts become its buffers (parts_<name>, not in its state dict): MMGP places and moves them with the module's weights (out of
    VRAM while the model is unloaded or parked, counted in its budgets)."""
    for name, tensor in zip(names, tensors):
        module.register_buffer("parts_" + name, tensor, persistent=False)


def registered(module, names):
    """The tensors register() gave module, where they are now, once they are in VRAM; else None (never given, or the module's weights are in RAM: its own path runs)."""
    first = module._buffers.get("parts_" + names[0])
    if first is None or not first.is_cuda:
        return None
    return tuple(module._buffers.get("parts_" + name) for name in names)


def load_weights(path, names, device):
    """{name: tensor on device} of a parts file (safetensors: the weights as the kernels read them), for the names starting with one of `names`."""
    from safetensors import safe_open
    weights = {}
    with safe_open(path, "pt", device="cpu") as file:
        for key in file.keys():
            if key.startswith(names):
                weights[key] = file.get_tensor(key).to(device)
    return weights
