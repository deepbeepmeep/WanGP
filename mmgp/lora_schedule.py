# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Step-dependent coefficients for CUDA graphs. Only the warmup and recording see the device scalars.
The loader, prefetch threads and decisions about which projections run always see ordinary numbers."""
import threading

import torch


class _Recording(threading.local):
    plan = None


recording = _Recording()


def layout(holders, adapters, scaling):
    """The distinct products in a block. Keep scalar keys for merges, bias/diff adapters and custom paths."""
    groups = {}
    for data in holders:
        joined = []
        for name in adapters:
            item = data.get(name)
            if item is None:
                continue
            if (len(item) != 6 or item[2] is not None or item[3] is not None or item[0] is None
                    or item[5].get("type", "lora") != "lora" or not isinstance(item[4], (float, int))):
                return None
            factor = (name, item[4])
            if item[5].get("joined"):
                joined.append(factor)
            else:
                groups[(factor,)] = None
        if joined:
            groups[tuple(joined)] = None
    # Keep scalar kernels for constant coefficients. Joined on/off schedules also need the
    # mask and packing key so one active adapter can stage just its own factors.
    if groups and not any(isinstance(scaling[n], list) and
                          (len({s for s in scaling[n] if s}) > 1 or len(group) > 1 and 0 in scaling[n])
                          for group in groups for n, _ in group):
        return None
    return tuple(groups)


class Plan:
    """One FP32 row at a fixed address per distinct block layout, shared across layers and all on/off masks.
    Compute products and ratios in the same order and precision as the scalar path, including negative scales
    and a change of largest adapter. Only the current row is captured. The source table can go on suspend."""
    def __init__(self, groups, device, pool):
        from . import allocator
        self.groups = groups
        width = sum(1 + (len(g) if len(g) > 1 else 0) for g in groups)
        with torch.inference_mode(False), allocator.pool_allocations(pool):
            self.row = torch.empty(width, dtype=torch.float32, device=device)
        self.reset()

    def reset(self):
        self.scaling = self.table = self.step = self.masks = None
        self.active = {}
        self.used_host = False

    def _values(self, scaling, step):
        row, mask = [], []
        for group in self.groups:
            values = [(scaling[name][step] if isinstance(scaling[name], list) else float(scaling[name])) * alpha
                      for name, alpha in group]
            scale = max(values, key=abs)
            mask.append(tuple(map(bool, values)))
            row.append(scale)
            if len(group) > 1:
                row.extend(v / scale if scale else 0. for v in values)
        return row, tuple(mask) if any(row) else ()

    def update(self, scaling, step):
        if scaling is not self.scaling:
            length = min(len(scaling[n]) for g in self.groups for n, _ in g if isinstance(scaling[n], list))
            rows, self.masks = zip(*(self._values(scaling, i) for i in range(length)))
            self.table = torch.tensor(rows, device="cpu", dtype=torch.float32).to(self.row.device)
            self.scaling, self.step = scaling, None
        if self.step != step:
            if self.masks[step]:
                self.row.copy_(self.table[step])
            self.step = step
            self.active = {}
        return self.masks[step]

    def bind(self):
        # Called only on a cache miss. The same product can have fewer factors in VRAM when streamed.
        if self.active:
            return
        offset = 0
        for group, mask in zip(self.groups, self.masks[self.step]):
            active = tuple(pair for pair, enabled in zip(group, mask) if enabled)
            ratios = {}
            if len(active) > 1:
                # A zero-dimensional GPU scalar would be demoted to the rank product's dtype
                # by mul_. Keep one dimension so that the multiply, as with a host float, is FP32.
                ratios = {n: self.row[offset + 1 + i:offset + 2 + i] for i, (n, _) in enumerate(group)}
            self.active[active] = self.row[offset], ratios
            offset += 1 + (len(group) if len(group) > 1 else 0)


def output(name, alpha, scale):
    plan = recording.plan
    if plan is None:
        return scale
    value = plan.active[((name, alpha),)][0]
    value._mm_host_scale = scale
    return value


def scalar(scale):
    """An output backend that takes a host alpha specializes this block on the exact values."""
    if not torch.is_tensor(scale):
        return scale
    recording.plan.used_host = True
    return scale._mm_host_scale
