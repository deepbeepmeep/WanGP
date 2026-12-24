# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""MMGP feature records shared by the sequential tiles and chunks of one video."""
from contextlib import closing, contextmanager
from contextvars import ContextVar


_current = ContextVar("obssplat_history", default=None)


class FeatureHistory:
    def __init__(self):
        self.owner = self.stream = None
        self.records = []
        self.largest_pair = 0
        self.pageable = False

    @contextmanager
    def activate(self):
        token = _current.set(self)
        try:
            yield self
        finally:
            _current.reset(token)

    def start_tile(self, owner, pair_bytes, count):
        from mmgp import runtime, state_ring

        if self.owner is not owner:
            self.close()
        # A small tile may need less locked RAM than the transfer rings
        # themselves. Switch once if later tiles or longer chunks outgrow them.
        self.largest_pair = max(self.largest_pair, pair_bytes)
        capacity = self.largest_pair * max(count, len(self.records))
        if not self.pageable and capacity > sum(state_ring.LANE_BYTES):
            self.close()
            self.pageable = True
        if self.stream is None:
            self.stream = runtime.state_stream(owner, "ObsSplat RVRT", pageable=self.pageable)
            self.owner = owner
        # All reads from the preceding tile have been submitted. MMGP orders
        # the next write after them and grows a record only when needed.
        self.used = 0

    def new_record(self):
        if self.used == len(self.records):
            self.records.append(self.stream.new_record())
        self.used += 1
        return self.records[self.used - 1]

    def close(self):
        if self.stream is not None:
            self.stream.release()
            self.records.clear()
            self.owner = self.stream = None
        self.largest_pair = 0
        self.pageable = False


@contextmanager
def video_history():
    history = _current.get()
    if history is not None:
        yield history
    else:
        with closing(FeatureHistory()) as history, history.activate():
            yield history
