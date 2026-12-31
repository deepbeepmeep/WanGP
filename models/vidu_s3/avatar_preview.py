# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""An optional head start on one idle avatar's next chunk, with no writes to its rolling history."""
from contextlib import contextmanager

import numpy as np

from .avatar_audio import CHUNK_SAMPLES
from .avatar_backbone import AUDIO_CACHE, BODY_AUDIO


class FirstPass:
    """Only the first step of a multi-step chunk. Its video K/V are disposable by construction."""
    def __init__(self, stopping, timing=None):
        self.stopping = stopping
        self.timing = timing
        self.hidden = self.velocity = self.audio = None
        self.blocks = 0

    @contextmanager
    def scratch(self, backbone):
        # The first pass directs raw audio into the spare rows. The only other live
        # input it can replace is the current caption. Restore it even on failure.
        captions, audio, references = backbone.caption_rows, backbone.audio_rows, backbone.reference_rows
        kv = backbone.buffers_kv["caption"]
        saved = kv.clone()
        valid = backbone.shared.caption_valid.clone()
        try:
            yield
        finally:
            kv.copy_(saved)
            backbone.shared.caption_valid.copy_(valid)
            backbone.caption_rows, backbone.audio_rows, backbone.reference_rows = captions, audio, references
            self.stopping = None

    def capture(self, backbone, step, rows, velocity):
        if velocity is None and self.hidden is None:
            return
        self.step, self.rows = step, rows
        if velocity is not None:
            self.blocks = len(backbone.vidu_blocks)
            self.velocity = velocity.clone()
        # Raw history and this chunk's projected audio are adjacent. The last
        # BODY_AUDIO positions are temporary storage for a following chunk.
        self.audio = backbone.buffers_kv["audio"][:, :, AUDIO_CACHE:-BODY_AUDIO].clone()
        # The final audio block only projects the current chunk. It never writes historical rows.
        self.audio[-1, :, :BODY_AUDIO].zero_()

    def install(self, backbone, row):
        pair = backbone.buffers_kv["audio"]
        pair[:-1, :, row:row + BODY_AUDIO].copy_(self.audio[:-1, :, :BODY_AUDIO])
        pair[:, :, -2 * BODY_AUDIO:-BODY_AUDIO].copy_(self.audio[:, :, BODY_AUDIO:])
        backbone.audio_rows = min(AUDIO_CACHE, self.rows.audio_history + self.rows.audio)
        if self.timing is not None:
            self.timing["video_pass_reused"] = True


class AvatarPreview:
    def __init__(self, key, chunk, pieces, caption, changes, timing):
        self.key, self.chunk, self.caption, self.changes = key, chunk, caption, changes
        self.timing = timing
        self.prefix = self.decoder = self.features = None
        self.samples = np.zeros((2, CHUNK_SAMPLES), dtype=np.float32)
        offset = 0
        for piece in pieces:
            count = min(len(piece), CHUNK_SAMPLES - offset)
            self.samples[:, offset:offset + count] = piece[:count]
            offset += count
            if offset == CHUNK_SAMPLES:
                break

    def matches(self, key, chunk, samples):
        return self.key is key and self.chunk == chunk and np.array_equal(self.samples, samples)

    def matches_direction(self, state):
        return (self.prefix is not None and not state["reference_rows"] and self.caption == state.get("caption_text")
                and all(state.get(key, False) == value for key, value in self.changes.items()))
