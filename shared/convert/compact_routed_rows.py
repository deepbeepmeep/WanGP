# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Lossless offline packing of corrected, row-major ZONOS3 expert weights.

Run python -m shared.convert.compact_routed_rows PATH [PATH ...] on the original
experts_plus_residual files. Use --pruned on the resulting compact files to store
the execution order. Leaves the source and all per-expert factors intact.
"""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from shared.qtypes.routed_layout import check_order, live_order


def _save_checked(dest, weights, meta):
    # A partial output must never be selected by a live Avatar session.
    temporary = dest.with_suffix(".partial")
    if temporary.exists() or dest.exists():
        raise FileExistsError(temporary if temporary.exists() else dest)
    save_file(weights, str(temporary), metadata=meta)
    with safe_open(str(temporary), framework="pt", device="cpu") as check:
        if check.metadata() != meta or set(check.keys()) != set(weights):
            raise ValueError("Invalid packed checkpoint header")
        for key, tensor in weights.items():
            actual = check.get_tensor(key)
            if (actual.dtype != tensor.dtype or actual.shape != tensor.shape
                    or not torch.equal(actual.flatten().view(torch.uint8), tensor.flatten().view(torch.uint8))):
                raise ValueError(f"Packed checkpoint failed verification at {key}")
            del actual
    # MMGP's read-only tensors keep their Windows file mapping alive beyond the context.
    del check
    temporary.rename(dest)


def pruned(path):
    """Replace the compact directory with the exact existing tile order and expert offsets."""
    dest = path.with_stem(path.stem.removesuffix("_compact") + "_pruned")
    if dest.exists():
        raise FileExistsError(dest)
    with safe_open(str(path), framework="pt", device="cpu") as source:
        meta = dict(source.metadata() or {})
        if (meta.get("expert_layout") != "gate_up_indexed_v1" or meta.get("expert_correction") != "1"
                or meta.get("expert_format") not in {"nvfp4", "w4a8"}):
            raise ValueError(f"{path} is not a compact corrected row checkpoint")
        weights = {key: source.get_tensor(key) for key in source.keys()}
        for layer in meta["expert_layers"].split(","):
            prefix = f"layers.{int(layer)}.feed_forward.experts.gate_up_proj."
            idx = weights.pop(prefix + "row_index")
            count = len(weights[prefix + "packed"])
            if any(weights[prefix + k][0].view(torch.uint8).any() for k in ("packed", "scales", "extra", "gains")):
                raise ValueError(f"Nonzero shared row at {prefix}")
            order = live_order(idx)
            if order is None:
                raise ValueError(f"Unpaired active gate and up rows at {prefix}")
            offsets = torch.ones(len(order) + 1, dtype=torch.int32)
            offsets[1:] += 2 * (order >= 0).sum(1).cumsum(0)
            check_order(order, offsets, idx.shape, count)
            # Undo the new mapping. Every logical index, including partial tiles, must be identical.
            slot = torch.arange(order.shape[1])
            logical = (order & 32767).long()
            width = (offsets[1:] - offsets[:-1])[:, None] // 2
            for side, original in enumerate(idx.chunk(2, 1)):
                rows = offsets[:-1, None] + side * width + slot
                if not torch.equal(original.gather(1, logical), rows.masked_fill(order < 0, 0)):
                    raise ValueError(f"Cannot represent the existing row order at {prefix}")
            weights[prefix + "live"] = order
            weights[prefix + "row_offsets"] = offsets
        meta["expert_layout"] = "gate_up_pruned_v1"
        _save_checked(dest, weights, meta)
    return dest


def compact(path):
    dest = path.with_stem(path.stem + "_compact")
    if dest.exists():
        raise FileExistsError(dest)
    with safe_open(str(path), framework="pt", device="cpu") as source:
        meta = dict(source.metadata() or {})
        if (meta.get("expert_layout") != "gate_up_rows_v1" or meta.get("expert_correction") != "1"
                or meta.get("expert_format") not in {"nvfp4", "w4a8"}):
            raise ValueError(f"{path} is not a corrected row checkpoint")
        weights = {key: source.get_tensor(key) for key in source.keys()}
        for layer in meta["expert_layers"].split(","):
            prefix = f"layers.{int(layer)}.feed_forward.experts.gate_up_proj."
            keys = [prefix + k for k in ("packed", "scales", "extra", "gains")]
            shape = weights[keys[0]].shape[:2]
            # Only share rows with identical all-zero bytes in both banks and their block scales.
            active = torch.zeros(shape, dtype=torch.bool)
            for key in keys:
                active |= weights[key].view(torch.uint8).any(dim=-1).bool()
            keep = active.flatten().nonzero().flatten()
            index = torch.zeros(shape, dtype=torch.int32)
            index[active] = torch.arange(1, len(keep) + 1, dtype=torch.int32)
            weights[prefix + "row_index"] = index
            for key in keys:
                original = weights[key]
                rows = original.view(torch.uint8).flatten(0, 1)
                data = torch.zeros((len(keep) + 1, rows.shape[-1]), dtype=torch.uint8)
                torch.index_select(rows, 0, keep, out=data[1:])
                if not torch.equal(data.index_select(0, index.flatten()), rows):
                    raise ValueError(f"Unable to reconstruct {key}")
                weights[key] = data.view(original.dtype)
        meta["expert_layout"] = "gate_up_indexed_v1"
        _save_checked(dest, weights, meta)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pruned", action="store_true", help="Bake the existing compact checkpoint's row order into a new file.")
    parser.add_argument("paths", type=Path, nargs="+")
    torch.set_num_threads(4)
    args = parser.parse_args()
    for path in args.paths:
        out = pruned(path) if args.pruned else compact(path)
        print(f"{out.name} saved {(path.stat().st_size - out.stat().st_size) / 2**20:.2f} MiB")
