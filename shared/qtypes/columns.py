# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Store attention head ranges in a projection's native activation layout.

The handler specifies complete 2-D buffers and converts one aligned range into
matching strips. The existing column epilogue owns segmented adds and gates.
"""
import torch

COLUMN_ROWS = 16384  # rows per GEMM of a kept input: the kernels' top tuning bucket (one tile configuration from there on) and a bounded scratch output while they tune


class ColumnOutput:
    """Project a kept activation in bounded row ranges, including segmented residuals and gates."""
    projection_rows = COLUMN_ROWS
    split_row = 0

    def _spans(self, start, stop):
        """[start, stop) by equal parts of at most COLUMN_ROWS rows; the rows of a short segment together."""
        if stop <= start:
            return []
        if (start, stop) in self.wide:
            return [(start, stop)]
        if start < self.split_row < stop:
            return self._spans(start, self.split_row) + self._spans(self.split_row, stop)
        rows = -(-(stop - start) // -(-(stop - start) // self.projection_rows) // 128) * 128
        return [(first, min(first + rows, stop)) for first in range(start, stop, rows)]

    def linear(self, start=0, stop=None):
        """The layer's output for the rows [start, stop) (all by default), (stop - start, out_features)."""
        stop = self.rows if stop is None else stop
        out = torch.empty((stop - start, self.module.out_features), dtype=self.dtype, device=self.device)
        for first, last in self._spans(start, stop):
            self._rows(first, last, out[first - start:last - start])
        return out

    def _add(self, start, stop, residual, scale):
        """residual[start:stop] += scale * output (None for 1, a number, or one value per channel in the residual's dtype), a part of
        rows at a time: off the fused path (a LoRA) each part's output is added as soon as it is computed, never the whole output
        beside the residual."""
        for first, last in self._spans(start, stop):
            target = residual[first:last]
            if self.fused:
                self._rows(first, last, target, scale, True)
            elif scale is None:
                target.add_(self._rows(first, last))
            elif isinstance(scale, (int, float)):
                target.add_(self._rows(first, last), alpha=scale)
            else:
                target.addcmul_(self._rows(first, last), scale)

    def linear_residual(self, residual, scale=None):
        """residual += scale * layer(input) (scale: None for 1, a number, or one value per output channel), as ops.linear_residual_."""
        rows = residual.view(-1, residual.shape[-1])
        if isinstance(scale, (int, float)) and self.fused:
            scale = torch.full((self.module.out_features,), scale, dtype=rows.dtype, device=rows.device)
        self._add(0, self.rows, rows, scale if scale is None or isinstance(scale, (int, float)) else scale.reshape(-1).to(rows.dtype))
        if self.fused:
            torch.autograd.graph.increment_version(residual)  # written in place: MMGP CUDA graphs copy a mutated block argument back
        return residual

    def gated_linear(self, residual, gate, segments):
        """residual[start:stop] += gate[row] * layer(input[start:stop]) for each segment (start, stop, row), as ops.gated_linear."""
        rows = residual.view(-1, residual.shape[-1])
        for start, stop, row in segments:
            if stop > start:
                self._add(start, stop, rows, gate[row].reshape(-1).to(rows.dtype))
        if self.fused:
            torch.autograd.graph.increment_version(residual)  # written in place: MMGP CUDA graphs copy a mutated block argument back
        return residual


class PackedColumns(ColumnOutput):
    def __init__(self, module, rows, dtype, loras, unit, layout, pack, project):
        self.module, self.rows, self.dtype, self.loras = module, rows, dtype, loras
        self.fused, self.wide = False, {}
        self.unit, self.layout, self.pack, self.project = unit, layout, pack, project
        self.done, self.carry = 0, None
        self.buffers = [None] * len(layout)
        self.kept_bytes = sum(r * c * t.itemsize for r, c, t in layout)
        self.prefix = None

    def reuse(self, memory):
        if memory is None or memory.data_ptr() % 16 or self.done:
            return False
        # A single, row-major buffer may be wider than the spare area.
        # Keep whole rows there, with an independent allocation for the rest.
        # Project the two parts separately so they never need concatenating.
        if len(self.layout) == 1 and self.kept_bytes > memory.numel():
            r, c, t = self.layout[0]
            fit = memory.numel() // (c * t.itemsize) // 128 * 128
            if not fit or r != self.rows:
                return False
            self.prefix = memory[:fit*c*t.itemsize].view(t).view(fit, c)
            self.split_row = fit
            self.layout = [(r - fit, c, t)]
            return True
        used = 0
        for i, (r, c, t) in enumerate(self.layout):
            size = r * c * t.itemsize
            if used + size <= memory.numel() and used % 16 == 0:
                self.buffers[i] = memory[used:used+size].view(t).view(r, c)
                used += size
        return used != 0

    def allocate(self, device, dtype):
        for i, (r, c, t) in enumerate(self.layout):
            if self.buffers[i] is None:
                self.buffers[i] = torch.empty((r, c), dtype=t, device=device)
        self.device = device

    def loop_columns(self):
        return self if self.loras is None and self.prefix is None else None

    def preload_loop(self, device, group_width):
        from shared.kernels.row_loop_triton import preload_column_store
        k = self.module.in_features
        with torch.cuda.device(device):
            first = max(self.unit, group_width // self.unit * self.unit)
            for width in range(first, group_width + self.unit, self.unit):
                for rows, stride, dtype in self.layout:
                    preload_column_store(dtype, rows, width * stride // k, stride)

    def append(self, x_list, counter=None, step=0):
        x = x_list.pop().reshape(self.rows, -1)
        if self.loras is not None:
            self.loras.append(x)
        if self.carry is not None:
            x, self.carry = torch.cat((self.carry, x), 1), None
        ready = x.shape[1] // self.unit * self.unit
        if ready:
            if self.done == 0:
                self.allocate(x.device, x.dtype)
            k = self.module.in_features
            for target, part in zip(self.buffers, self.pack(x[:, :ready].contiguous())):
                first = self.done * target.shape[1] // k
                if counter is None:
                    if self.prefix is not None:
                        self.prefix[:, first:first + part.shape[1]].copy_(part[:len(self.prefix)])
                        part = part[len(self.prefix):]
                    target[:, first:first + part.shape[1]].copy_(part)
                else:
                    from shared.kernels.row_loop_triton import store_columns_at
                    store_columns_at(target, part, counter, first, step * target.shape[1] // k)
            self.done += ready
        if ready < x.shape[1]:
            self.carry = x[:, ready:].clone()

    def _rows(self, first, last, out=None):
        if self.done != self.module.in_features or self.carry is not None:
            raise ValueError("Incomplete attention projection input")
        if self.prefix is None:
            y = self.project(self.buffers, first, last, out)
        elif last <= len(self.prefix):
            y = self.project([self.prefix], first, last, out)
        else:
            y = self.project(self.buffers, first - len(self.prefix), last - len(self.prefix), out)
        if out is not None and y.data_ptr() != out.data_ptr():
            y = out.copy_(y)
        if self.loras is not None:
            self.loras.add_to(y, first, last)
        return y
