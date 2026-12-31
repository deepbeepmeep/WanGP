# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Memory and transfer costs of a dense routed-expert pass, independent of the model's residual layout."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Workspace:
    """Bytes for one bank. Input, routing, packed input, slots and output are per
    pass token. Scratch is per internal row. Unpack and fixed are per launch.
    A slot-based kernel releases its scratch before reducing into the output.
    A token accumulator lives through every streamed weight batch."""
    inputs: int
    routing: int
    output: int
    slots: int = 0
    packed: int = 0
    scratch: int = 0
    unpack: int = 0
    fixed: int = 0

    def peak(self, tokens, rows):
        state = tokens * (self.inputs + self.routing + self.packed + self.slots) + self.fixed
        work = self.unpack + min(tokens, rows) * self.scratch
        result = tokens * self.output
        return state + (max(work, result) if self.slots else work + result)


def workspace(bank, topk):
    """Consult the same factory and policy as the actual pass, including its
    deterministic BF16 fallback. The factory can declare its own Workspace."""
    from shared.kernels import expert_dense_triton as dense
    factory = dense.pass_factory(bank)
    describe = getattr(factory, "workspace", None)
    if describe is not None:
        result = describe(bank, topk)
        if result is not None:
            return result
    # RoutedPass holds the original int64 IDs and FP32 probabilities, sorted
    # int32 rows and slots and the probabilities used by the final reduction.
    chunk = min(getattr(factory, "expert_chunk", dense.EXPERT_CHUNK), bank.num_experts)
    buffered = getattr(factory, "buffered_pairs", False)
    return Workspace(inputs=2 * bank.hidden, routing=24 * topk, output=4 * bank.hidden,
                     slots=topk * bank.hidden * getattr(factory, "slot_bytes", 4),
                     unpack=6 * chunk * bank.hidden * bank.intermediate,
                     packed=bank.hidden * getattr(factory, "packed_bytes", 0),
                     scratch=2 * topk * bank.intermediate if buffered else 0)


@dataclass(frozen=True)
class Sample:
    size: int
    copy_ms: float
    compute_ms: float

    def regions(self, batch_bytes, maximum):
        """One region in use plus enough lead for a typical transfer with
        25% slack. More slots cannot increase sustained bus bandwidth."""
        transfer = self.copy_ms * batch_bytes / self.size
        return min(maximum, 1 + max(1, math.ceil(1.25 * transfer / self.compute_ms)))


class RingTiming:
    """Time one representative batch, excluding the two stream waits. Read
    the events only after the stream's normal drain. Never hold a bank or a
    tensor here. A changed pass starts with its own cold estimate."""
    def __init__(self):
        self.key = self.sample = self.events = None
        self.age = 0

    def begin(self, key):
        if self.key != key:
            self.key, self.sample, self.age = key, None, 0
        if self.sample and self.age < 7:
            self.age += 1
            return None
        if self.events is None:
            import torch
            self.events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(4))
        return self.events

    def finish(self, size):
        start, copied, ready, done = self.events
        copy, compute = start.elapsed_time(copied), ready.elapsed_time(done)
        if size > 0 and 0 < copy < math.inf and 0 < compute < math.inf:
            self.sample = Sample(size, copy, compute)
            self.age = 0
