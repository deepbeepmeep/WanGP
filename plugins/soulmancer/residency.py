# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""VRAM handoffs between a live video conversation and its local Deepy job."""
from tqdm import tqdm

MiB = 2**20
GiB = 2**30


def _room():
    from mmgp import runtime
    # Both owners must fit at once. free_vram alone would count their parked weights as available a second time.
    return runtime.free_vram() - runtime.reclaimable_vram()


class VideoResidency:
    """Measure what Deepy gives back for the greeting. With the avatar warm, try keeping both for the next turn.
    Small shortages are MMGP's to handle, repeated transfers or a large deficit switch both handoffs back to suspension."""

    initial_margin = 1536 * MiB

    @staticmethod
    def supported(profile):
        from mmgp import allocator
        return profile in (0, 1, 3, 3.5) and allocator.active == "vmm"

    def __init__(self, profile, video_gb):
        from mmgp import runtime
        self.enabled = self.supported(profile)
        # Only the microphone and voice warmup need an estimate before the first turn.
        self.audio = self.enabled and runtime.free_vram() >= (video_gb + 2) * GiB
        self.sharing = False
        self.before = None
        self.deepy = 0
        self.peak = None
        self.margin = self.initial_margin
        self.pressure = None
        self.short = False
        self.cooldown = 0
        self.reported = None

    def _check_pressure(self):
        from mmgp import allocator, memory_pressure
        now = memory_pressure.freed, allocator.stats()["recoveries"]
        room = _room()
        if self.sharing:
            freed = now[0] - self.pressure[0]
            short = freed >= 256 * MiB
            if room < 512 * MiB or freed >= GiB or (short and self.short) or now[1] > self.pressure[1]:
                # Leave two full speech calls to recover before trying the higher entry threshold again.
                self.sharing = False
                self.cooldown = 2
            self.short = short and self.sharing
        self.pressure = now
        return room

    def pause_reason(self):
        """Called on Deepy's worker immediately before it hands the GPU to say()."""
        if self.enabled:
            from mmgp import allocator
            if self.sharing:
                self._check_pressure()
            if self.sharing:
                return "light_job"
            self.before = allocator.stats()["allocated"]
        return "tool"

    def speaking(self):
        if self.before is not None:
            from mmgp import allocator
            # Include context and graph pools. A second say in one tool batch can find Deepy already suspended.
            state = allocator.stats()
            released = self.before - state["allocated"]
            if released > 0:
                self.deepy = max(self.deepy, released)
                self.peak = state["peak_allocated"]
                self.cooldown = max(0, self.cooldown - 1)
            self.before = None

    def park_avatar(self, manager):
        """At GPU release, before Deepy comes back. A parked model can still give blocks to a queued generation."""
        if not self.enabled or not self.deepy:
            return False
        if self.peak is not None:
            from mmgp import allocator
            state = allocator.stats()
            # Only a new high since say() tells us about this line. Never reset a shared allocator's peak.
            if state["peak_allocated"] > self.peak:
                self.margin = max(self.margin, state["peak_allocated"] - state["allocated"] + 512 * MiB)
            self.peak = None
        room = self._check_pressure()
        if self.sharing or (not self.cooldown and room >= self.deepy + self.margin):
            self.sharing = manager.park()
        if self.reported != self.sharing:
            self.reported = self.sharing
            self.audio = self.sharing
            action = "Parking" if self.sharing else "Suspending"
            tqdm.write(f"[Soulmancer] {action} Deepy and the avatar between turns (Deepy {self.deepy / MiB:.0f} MiB, "
                       f"free {room / MiB:.0f} MiB, reserve {self.margin / MiB:.0f} MiB).")
        return self.sharing
