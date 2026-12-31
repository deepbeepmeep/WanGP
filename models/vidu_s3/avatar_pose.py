# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Live VTuber motion input. Only one future chunk, with CPU RGB maps at the handoff."""
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext

import numpy as np
import torch

from shared.utils import live_edit, live_stream
from shared.utils.phase_progress import set_phase_status
from shared.utils.utils import resize_lanczos_frames
from shared.utils.video_decode import decode_video_frames_ffmpeg, read_frame_count, video_needs_corrected_decode
from shared.utils.virtual_media import parse_virtual_media_path
from .avatar_audio import AUDIO_RATE, CHUNK_SAMPLES, CHUNK_TOKENS, HEAD_TOKENS, TOKEN_SAMPLES
from .vidu_s3_model import FPS


CHUNK = 12


class CameraUpdates:
    """Eight camera frames per update. Keep each boundary on both the 24 Hz video and 50 Hz audio clocks."""
    frames = 8
    # Keep the portrait and the first second, then cycle over the next two seconds.
    # Each complete ring contains exactly 12 video latents and 100 audio tokens.
    sink, window = 4, 6

    def __init__(self, chunks):
        self.length = chunks * CHUNK
        self.count = (self.length + self.frames - 1) // self.frames

    def offset(self, index):
        return min(self.length, index * self.frames)

    def tokens(self, index):
        return round(self.offset(index) * CHUNK_TOKENS / CHUNK)

    def size(self, index):
        # A duration ending on a half second has a final four-frame update.
        return self.offset(index + 1) - self.offset(index), self.tokens(index + 1) - self.tokens(index)

    def position(self, chunk):
        slot = chunk if chunk < self.sink else self.sink + (chunk - self.sink) % self.window
        return 1 + self.offset(slot - 1) // 4, HEAD_TOKENS + self.tokens(slot - 1)


class PoseStream:
    def __init__(self, stack, guide, rendered, width, height, crop, frame_num, device, interrupted, fps=FPS, settings=None,
                 *, portrait=None, face_only=False):
        self.camera = live_stream.camera_address(guide) is not None
        self.source = None
        self.rate = fps or FPS
        self.frame_num = frame_num
        self.size, self.crop = (width, height), crop
        self.microphone = None
        self.updates, self.index = None, 0
        self.started, self.next_time = False, None
        self.portrait = None if rendered else portrait
        self.face_only = face_only
        self.aligned = False
        # A virtual range, an in-memory clip or a file requiring tone mapping or
        # aspect correction must go through WanGP's decoder, in bounded reads.
        if not self.camera and (parse_virtual_media_path(guide) or video_needs_corrected_decode(guide)):
            self.guide = guide
            count = read_frame_count(guide, self.rate)
        else:
            # VTuber opens the microphone itself, on the same clock as its pose windows.
            source = self.source = stack.enter_context(closing(live_edit.open_source(guide, self.rate, frame_num, settings, record_microphone=False)))
            self.rate = source.rate
            count = source.frame_count
        if count is not None:
            self.frame_num = min(frame_num, count)
        if self.frame_num < 2:
            raise ValueError("Live VTuber needs a control video with more than one frame.")
        if self.camera:
            if rendered:
                raise ValueError("Choose Extract Pose from Performance for a live camera.")
            self.audio_samples = round((self.frame_num - 1) * AUDIO_RATE / self.rate)
            self.chunks = max(1, (self.audio_samples + CHUNK_SAMPLES - 1) // CHUNK_SAMPLES)
            # Start draining a physical camera during model warmup. Otherwise
            # its driver can queue stale pictures before the first pose read.
            self._size_camera(full_view=self.portrait is not None)
            self.sample_rate = None if (settings or {}).get("_source_fps") else self.rate
            self.origin = None
        else:
            # A file keeps its own presentation timestamps. Only pose conditioning
            # and the associated speech windows are on the model's 24 Hz clock.
            ticks = int((self.frame_num - 1) * FPS / self.rate + .5)
            self.chunks = max(1, (ticks + CHUNK - 1) // CHUNK)
            self.batches = self._file_batches()
            stack.callback(self.batches.close)
        self.annotator = self.cuda = self.graph_dispatch_lock = None
        if not rendered:
            from preprocessing.dwpose.native import graph_dispatch_lock, pose_models
            from preprocessing.dwpose.pose import OptimizedPoseBodyFaceVideoAnnotator
            set_phase_status("Loading Pose Estimation Models")
            stack.enter_context(pose_models())
            self.annotator = OptimizedPoseBodyFaceVideoAnnotator({"RESIZE_SIZE": 1024, "SINGLE_CROP": True})
            if torch.device(device).type == "cuda":
                self.cuda = torch.cuda.Stream(device=device)
                self.graph_dispatch_lock = graph_dispatch_lock
        self.interrupted, self.stopped = interrupted, threading.Event()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="VTuber Pose")
        self.pending = None
        stack.callback(self.close)

    def camera_microphone(self):
        source = self.source
        if source.device is None:
            if source.has_audio:
                return live_stream.MICROPHONE_PREFIX + live_stream.SIMULATED_CAMERA + source.path
        else:
            name = live_stream.camera_microphone(source.device)
            if name:
                return live_stream.MICROPHONE_PREFIX + name
            if sys.platform != "win32" and "audio=none" not in source.device:
                choices = live_stream.list_microphones()
                if choices:
                    return choices[0][1]
        raise ValueError("No camera microphone is available. Choose Separate Driving Audio.")

    def stopping(self):
        return self.stopped.is_set() or self.interrupted()

    def close(self):
        if not self.stopped.is_set():
            self.stopped.set()
            self.worker.shutdown(wait=True, cancel_futures=True)
            self.pending = None

    def prefetch(self):
        if self.pending is None and not self.stopping():
            self.pending = self.worker.submit(self._extract)

    def take(self):
        self.prefetch()
        if self.pending is None:
            return None
        result = self.pending.result()
        self.pending = None
        return result

    def _size_camera(self, *, full_view):
        w, h = self.source.source_size
        width, height = self.size
        if full_view:
            # Keep the entire sensor view. Bound the RGB capture queue for 4K
            # devices while retaining detail in small faces for the pose crop.
            scale = min(1., 1920 / max(w, h))
        else:
            scale = max(width / w, height / h)
        w, h = round(w * scale), round(h * scale)
        self.capture_size = w, h
        self.left, self.top = (w - width) // 2, (h - height) // 2
        self.source.set_size(w, h)

    def _crop(self, pixels):
        if self.aligned:
            return pixels
        if pixels.shape[:2] != self.capture_size[::-1]:
            # A failed portrait detection can leave a few full-view frames
            # buffered while the camera switches back to the center crop.
            import cv2
            pixels = cv2.resize(pixels, self.capture_size)
        width, height = self.size
        return pixels[self.top:self.top + height, self.left:self.left + width]

    def _file_frames(self):
        offset = 0
        while offset < self.frame_num and not self.stopping():
            count = min(CHUNK, self.frame_num - offset)
            if self.source is None:
                frames = decode_video_frames_ffmpeg(self.guide, offset, count, target_fps=self.rate, bridge="numpy")
                times = [(offset + i) / self.rate for i in range(len(frames))]
            else:
                batch = self.source.read_timed(count)
                if batch is None:
                    return
                frames, times = batch
            if not len(frames):
                return
            yield from zip(times, frames)
            offset += len(frames)

    def _file_batches(self):
        """Pair each half-second of audio with 12 poses and keep the original display times.
        The final window can hold the last pose. Its padding is never published."""
        frames = self._file_frames()
        current = next(frames, None)
        if current is None:
            return
        previous = current
        for start in range(0, self.chunks * CHUNK, CHUNK):
            times, poses = [], []
            for tick in range(start + 1, start + CHUNK + 1):
                t = tick / FPS
                while current is not None and current[0] < t:
                    times.append(current[0])
                    previous, current = current, next(frames, None)
                nearest = previous if current is None or t - previous[0] <= current[0] - t else current
                poses.append(nearest[1])
            # A source frame nearer to this last tick than to the next tick
            # belongs to this update, even at fractional or variable rates.
            while current is not None and int(current[0] * FPS + .5) <= start + CHUNK:
                times.append(current[0])
                previous, current = current, next(frames, None)
            if current is None and not times:
                return
            yield poses, times

    @staticmethod
    def display_frames(pixels, times, chunk):
        first = 0 if chunk == 1 else 1 + (chunk - 1) * CHUNK
        indices = (np.asarray(times) * FPS + .5).astype(np.int64) - first
        if len(pixels) == len(times) and np.array_equal(indices, np.arange(len(pixels))):
            return pixels
        return pixels[indices]

    def _camera_frames(self, captures, count=CHUNK):
        if self.microphone is not None:
            samples = CHUNK_SAMPLES if self.updates is None else self.updates.size(self.index)[1] * TOKEN_SAMPLES
            start = self.microphone.window_start(samples, self.stopping)
            if start is None:
                return
            if self.updates is not None:
                # Rounding a boundary to an audio token shifts it by up to 6.7 ms.
                start += self.updates.offset(self.index) / FPS - self.updates.tokens(self.index) * TOKEN_SAMPLES / AUDIO_RATE
                self.index += 1
        else:
            now = time.perf_counter()
            start = now if self.next_time is None else max(self.next_time, now - CHUNK / FPS)
            self.next_time = start + CHUNK / FPS
        for index in range(count):
            if self.stopping():
                return
            when = start + index / FPS
            if self.sample_rate and self.sample_rate < FPS:
                if self.origin is None:
                    self.origin = start
                when = self.origin + round((when - self.origin) * self.sample_rate) / self.sample_rate
            frame = self.source.sample_at(when, self.stopping)
            if frame is None:
                return
            stamp, pixels = frame
            captures.append(stamp)
            yield self._crop(pixels)

    @torch.inference_mode()
    def _extract(self):
        with torch.cuda.stream(self.cuda) if self.cuda is not None else nullcontext():
            if self.portrait is not None:
                self.aligned = self.annotator.align_to(self.portrait, self.size[::-1], face_only=self.face_only)
                self.portrait = None
                if self.stopping():
                    return None
                if self.camera and not self.aligned:
                    self._size_camera(full_view=False)
            if self.camera and not self.started:
                first = self.source.read_timed(1)
                if first is None or self.stopping():
                    return None
                # Warm the detector before starting the microphone.
                list(self.annotator.stream([self._crop(first[0][0])]))
                self.started = True
            count = CHUNK
            if self.camera:
                times = []
                if self.updates is not None:
                    count = self.updates.size(self.index)[0]
                maps = list(self.annotator.stream(self._camera_frames(times, count)))
            else:
                batch = next(self.batches, None)
                if batch is None or self.stopping():
                    return None
                frames, times = batch
                if not self.aligned and frames[0].shape[:2] != self.size[::-1]:
                    width, height = self.size
                    frames = [frame.numpy() for frame in resize_lanczos_frames(frames, height, width, self.crop)]
                maps = frames if self.annotator is None else self.annotator.forward(frames, stopping=self.stopping)
            if maps is None or len(maps) != count or self.stopping():
                return None
            pixels = maps if isinstance(maps, np.ndarray) else np.stack(maps)
            return torch.from_numpy(pixels).permute(3, 0, 1, 2), times
