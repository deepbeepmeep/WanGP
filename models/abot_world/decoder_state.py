# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Placement of Wan2.2's causal convolution history between Iris moves."""
import torch
from mmgp import runtime

from shared import attention_kit

# Native convolution history measured at 1440² (6.89 GiB), rounded up.
HISTORY_BYTES_PER_PIXEL = 3600


def auto_mode(room, pixels, tile_pixels, weight_bytes, tile_workspace, transformer_bytes):
    history = pixels * HISTORY_BYTES_PER_PIXEL
    outside_tile = (pixels - tile_pixels) * HISTORY_BYTES_PER_PIXEL
    available = room - max(512 << 20, room // 10)
    decode_room = available - weight_bytes
    denoise_room = available - max(0, transformer_bytes) - max(1 << 30, pixels * 1024)
    native_decode_fits = decode_room >= tile_workspace + outside_tile
    if native_decode_fits and denoise_room >= weight_bytes + history:
        return "vram"
    # Packed history is 32 int8 values per FP16 scale, plus a few native layers.
    if denoise_room >= history * 0.55:
        if native_decode_fits:
            return "q8"
        # Measured workspace above VAE weights at 1440² was 88% of native with per-layer Q8 on the
        # GPU and 67% with streamed Q8. Round up; only GPU caches also hold the other tiles' history.
        if decode_room >= tile_workspace * 0.90 + outside_tile * 0.55:
            return "q8_vram"
    return "q8_ram" if decode_room >= tile_workspace * 0.70 else "ram"


class DecoderState:
    def __init__(self, mode):
        self.mode = mode
        self.write_q8 = False
        self.transfers = None

    def attach(self, stream, vae):
        if self.mode == "vram":
            return
        if self.mode in ("ram", "q8_ram"):
            self.transfers = runtime.state_stream(vae, "Iris VAE History")
        def cache(slots):
            backing = HostCache(slots, self.transfers) if self.transfers is not None else slots
            return backing if self.mode == "ram" else Q8Cache(backing, self)
        if stream.exact is None:
            stream.cache = cache(stream.cache)
        else:
            for _, _, _, tiles in stream.exact.work:
                for i, (region, plan, need, slots) in enumerate(tiles):
                    tiles[i] = region, plan, need, cache(slots)

    def close(self):
        if self.transfers is not None:
            self.transfers.release()
            self.transfers = None


class Q8Cache:
    """Pack one layer's values and scales together so MMGP can transfer them as one record."""
    def __init__(self, backing, state):
        self.backing = backing
        self.state = state
        self.formats = {}
        self.read_slot = self.staged = None

    def __getitem__(self, slot):
        if slot not in self.formats:
            return self.backing[slot]
        if self.read_slot != slot:
            shape, dtype = self.formats[slot]
            packed = self.backing[slot].view(-1)
            size = shape.numel()
            data = packed[:size].view(torch.int8).view(1, -1, 1, 128)
            scales = packed[size:].view(torch.float16).view(1, -1, 1, 4)
            rows = torch.empty_like(data, dtype=dtype)
            attention_kit.dequantize_q8_into(rows, data, scales)
            self.read_slot, self.staged = slot, rows.view(shape).permute(0, 4, 1, 2, 3)
        return self.staged

    def __setitem__(self, slot, feature):
        self.read_slot = self.staged = None
        self.formats.pop(slot, None)
        compress = self.state.mode != "q8" or self.state.write_q8
        if compress and isinstance(feature, torch.Tensor) and feature.ndim == 5 and feature.shape[1] % 128 == 0:
            channels_last = feature.permute(0, 2, 3, 4, 1)
            rows = channels_last.reshape(1, -1, 1, 128)
            size = rows.numel()
            packed = rows.new_empty(size + size // 16, dtype=torch.uint8)
            data = packed[:size].view(torch.int8).view_as(rows)
            scales = packed[size:].view(torch.float16).view(1, -1, 1, 4)
            attention_kit.quantize_q8_into(rows, data, scales)
            self.formats[slot] = channels_last.shape, feature.dtype
            # Preserve the temporal dimension so the RAM record can reserve both history frames on first write.
            feature = packed.view(1, 1, feature.shape[2], 1, -1)
        self.backing[slot] = feature


class HostCache(list):
    """Adapt Wan's indexed convolution history to MMGP's prefetched, bidirectional state records."""
    def __init__(self, slots, transfers):
        super().__init__(slots)
        self.transfers = transfers
        self.records = {}
        self.read_slot = self.staged = None

    def __getitem__(self, slot):
        if self.read_slot != slot:
            record = self.records.get(slot)
            self.staged = super().__getitem__(slot) if record is None else record.read()
            self.read_slot = slot
            following = self.records.get(slot + 1)
            if following is not None:
                following.prefetch()
        return self.staged

    def __setitem__(self, slot, tensor):
        self.read_slot = self.staged = None
        if not isinstance(tensor, torch.Tensor):
            self.records.pop(slot, None)
            super().__setitem__(slot, tensor)
            return
        record = self.records.get(slot)
        if record is None:
            record = self.records[slot] = self.transfers.new_record()
        # Wan's initial state can have one temporal frame; its steady state has two.
        capacity = tensor.numel() * (2 if tensor.ndim == 5 and tensor.shape[2] == 1 else 1)
        record.write(tensor, capacity)
