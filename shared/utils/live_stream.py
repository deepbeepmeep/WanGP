# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Live video streams for models that edit or generate video chunk after chunk while the generation runs.

- A source gives a model its input frames as it goes (open_source), with the time of each frame on the source's clock:
  - a video file read at the model's pace, frames resampled to the model's frame rate and resized to the size it asks for (FileSource);
  - a camera (`camera://<device>`) or a video file played as a camera (`camera://file:<path>`), or a video file read with frame skipping:
    frames given on a wall clock, the newest ones when the model is slower than real time (ClockedSource).
  A camera reaches the model as a Control Video given as a camera address: the camera picker of the Control Video input (model def
  `camera_guide`) fills that input with a short placeholder video holding the address in its metadata (camera_placeholder), and WanGP
  hands the address to the model instead of reading the video.
- A LiveStream shows the frames a model publishes in the browser while the generation runs and records them in a video file
  (stream.close() returns its path, to be handed to WanGP as samples["video_file"]). It is listed in the video gallery as soon as its
  first frame is published (callback(latent=stream.preview())): the gallery item, a JPEG placeholder, plays the live MJPEG stream (served
  for that file's URL while the stream lives), and WanGP puts the recording in its place at the end (gallery_file()). With stats=True the
  streamed frames (not the recording) carry the stream's figures in their upper left corner (StreamStats).
Models declare `streaming_output: True` in their model def and read their Control Video themselves (`skip_video_guide_preprocess`)."""
import contextlib
import functools
import glob
import hashlib
import io
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import chain, islice
from urllib.parse import parse_qsl

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from shared import media_process
from shared.tinyvae.media import VideoPreview
from shared.utils import camera_controls

ROUTE = "/gradio_api/wangp_stream"
CAMERA_PREFIX = "camera://"
SIMULATED_CAMERA = "file:"  # camera://file:<path>: a video file played as a camera (tests, demos)
PLACEHOLDER_MAX_BYTES = 512 * 1024
MILLISECONDS = Fraction(1, 1000)  # the time base of timed recordings
CAMERA_SILENCE_SECONDS = 10  # a camera that sends nothing for this long ends the edit with an error
_LIVE_NAME = re.compile(r"wangp_live_([0-9a-f]{32})\.jpg$")
_streams = {}
_streams_lock = threading.Lock()
_gallery_files = {}  # recording path -> the gallery placeholder it replaces
# a static "LIVE" mark on the gallery items of live streams (thumbnail and enlarged view)
GALLERY_CSS = """
#gallery .preview > .media-button:has(> img[src*="wangp_live_"], > img[data-wangp-live]) { position: relative; }
#gallery .preview > .media-button:has(> img[src*="wangp_live_"], > img[data-wangp-live])::after {
    content: "LIVE"; position: absolute; top: 6px; left: 6px; z-index: 5; padding: 1px 6px; border-radius: 3px; pointer-events: none;
    background: #d62c2c; color: white; font-size: 11px; font-weight: 700; letter-spacing: 0.05em;
}
"""
_installed = False


# ---------------------------------------------------------------------------------------------------------------- cameras

def camera_address(value):
    """The camera a Control Video stands for: a "camera://<device>" address, or the placeholder video the camera picker made for one (the
    address in its metadata); None for an ordinary video."""
    if not isinstance(value, str):
        return None
    if value.startswith(CAMERA_PREFIX):
        return value
    if not value.lower().endswith(".mp4") or not os.path.isfile(value) or os.path.getsize(value) > PLACEHOLDER_MAX_BYTES:
        return None
    import av
    try:
        with av.open(value) as container:
            address = container.metadata.get("comment", "")
    except av.FFmpegError:  # any small mp4 the user gives
        return None
    return address if address.startswith(CAMERA_PREFIX) else None


def camera_label(address):
    target = address[len(CAMERA_PREFIX):]
    return f"Simulated Camera: {os.path.basename(target[len(SIMULATED_CAMERA):])}" if target.startswith(SIMULATED_CAMERA) else f"Camera: {target.split('?')[0]}"


def list_cameras():
    """(label, address) of the cameras of this machine (DirectShow on Windows, AVFoundation on macOS, Video4Linux elsewhere)."""
    if sys.platform.startswith("linux"):
        return [(f"Camera: {path}", CAMERA_PREFIX + path) for path in sorted(glob.glob("/dev/video*"))]
    if sys.platform != "darwin":
        return [(f"Camera: {name}", CAMERA_PREFIX + name) for name in camera_controls.dshow_cameras()]
    from shared.utils.video_decode import resolve_media_binary
    ffmpeg = resolve_media_binary("ffmpeg") or "ffmpeg"
    output = subprocess.run([ffmpeg, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""], capture_output=True, text=True, errors="replace").stderr
    video = output.split("video devices:")[-1].split("audio devices:")[0]
    return [(f"Camera: {name}", CAMERA_PREFIX + index) for index, name in re.findall(r"\[(\d+)\] (.+)", video)]


def _camera_card(label, address):
    """The picture of a camera placeholder: what the Control Video input shows for a camera."""
    image = Image.new("RGB", (640, 360), (28, 30, 36))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((250, 70, 390, 160), radius=16, outline=(230, 230, 235), width=6)
    draw.ellipse((290, 85, 350, 145), outline=(230, 230, 235), width=6)
    draw.polygon([(390, 100), (430, 80), (430, 150), (390, 130)], outline=(230, 230, 235), fill=(230, 230, 235))
    draw.ellipse((262, 80, 276, 94), fill=(220, 50, 50))
    for y, text, size in ((190, label, 26), (235, address, 16), (275, "Read live when the generation starts", 18)):
        font = ImageFont.load_default(size=size)
        width = draw.textlength(text, font=font)
        if width > 600:  # long addresses: their end, where the device or file name is
            while text and draw.textlength("..." + text, font=font) > 600:
                text = text[1:]
            text, width = "..." + text, draw.textlength("..." + text, font=font)
        draw.text(((640 - width) / 2, y), text, font=font, fill=(230, 230, 235))
    return image


def _capture_rate(stream=None, options=None):
    """Prefer the negotiated rate, then the requested mode, then the camera clock's default."""
    if stream is not None and stream.average_rate:
        return stream.average_rate
    if options and options.get("framerate"):
        with contextlib.suppress(ValueError, ZeroDivisionError):
            rate = Fraction(options["framerate"])
            if rate > 0:
                return rate
    return (stream.guessed_rate if stream is not None else None) or 30


def _camera_card_rate(address):
    """Estimate the duration label from the selected mode without opening the webcam."""
    import av
    target = address[len(CAMERA_PREFIX):]
    try:
        if target.startswith(SIMULATED_CAMERA):
            with av.open(target[len(SIMULATED_CAMERA):]) as container:
                rate = _capture_rate(container.streams.video[0])
        else:
            _, _, options = _device_input(target)
            rate = _capture_rate(options=options)
    except (av.FFmpegError, OSError, subprocess.SubprocessError, IndexError):
        return 30
    # Keep the label short (29.97). The live stream reads the full fraction.
    return Fraction(round(rate * 1000), 1000) if 1 <= rate <= 1000 else 30


def camera_placeholder(address):
    """A one second still video standing for a camera in a Control Video input, its address in the file's metadata (camera_address)."""
    import av
    folder = os.path.join(tempfile.gettempdir(), "wangp_cameras")
    os.makedirs(folder, exist_ok=True)
    rate = _camera_card_rate(address)
    key = hashlib.sha1(f"{address}|{rate}".encode("utf-8")).hexdigest()[:16]
    path = os.path.join(folder, f"camera_{key}.mp4")
    if os.path.isfile(path):
        return path
    card = av.VideoFrame.from_image(_camera_card(camera_label(address), address))
    temporary = path[:-4] + f"_{uuid.uuid4().hex[:8]}.mp4"
    with av.open(temporary, "w") as container:
        container.metadata["comment"] = address
        stream = container.add_stream("libx264", rate=rate, options={"crf": "30"})
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        for index in range(max(1, round(rate))):
            card.pts = index
            container.mux(stream.encode(card))
        container.mux(stream.encode(None))
    os.replace(temporary, path)
    return path


def _device_input(device):
    """av.open arguments of a camera: its name (DirectShow), index (AVFoundation) or path (Video4Linux), with optional demuxer options after
    "?" (camera://Some Camera?video_size=1280x720&framerate=30)."""
    name, _, options = device.partition("?")
    options = dict(parse_qsl(options))
    options.pop("audio", None)  # the microphone recorded with it (camera_microphone)
    if sys.platform == "win32":
        if "video_size" not in options:
            options = {**_capture_mode(name), **options}
        return f"video={name}", "dshow", {"rtbufsize": "64M", **options}
    return name, "avfoundation" if sys.platform == "darwin" else "v4l2", options


@contextlib.contextmanager
def _open_input(path=None, device=None):
    """One camera lifetime for preview, first-frame capture and realtime editing."""
    import av
    if device is None:
        with contextlib.closing(av.open(path)) as container:
            yield container, None
        return
    url, demuxer, options = _device_input(device)
    name = device.partition("?")[0]
    camera_controls.prepare(name)
    with contextlib.closing(av.open(url, format=demuxer, options=options)) as container, camera_controls.capture(name):
        yield container, options


@functools.cache
def camera_microphone(device):
    """The microphone recorded with a camera (DirectShow): the one whose name holds the camera's (a webcam's own microphone), else the first
    one; None elsewhere or without any. A camera address may name it: camera://Name?audio=Microphone name (audio=none: no sound)."""
    name, _, options = device.partition("?")
    chosen = dict(parse_qsl(options)).get("audio")
    if chosen is not None:
        return None if chosen.lower() == "none" else chosen
    if sys.platform != "win32":
        return None
    from shared.utils.video_decode import resolve_media_binary
    listing = subprocess.run([resolve_media_binary("ffmpeg"), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                             capture_output=True, text=True, errors="replace", timeout=20).stderr
    microphones = re.findall(r'"([^"]+)" \(audio\)', listing)
    return next((mic for mic in microphones if name.lower() in mic.lower()), microphones[0] if microphones else None)


class _Microphone:
    """A microphone recorded to a WAV file (48 kHz stereo) on a thread, with the wall time (time.perf_counter) of its first sample."""

    def __init__(self, name):
        handle, self.path = tempfile.mkstemp(suffix=".wav", prefix="wangp_microphone_")
        os.close(handle)
        self.name, self.start, self._stop = name, None, threading.Event()
        self._thread = threading.Thread(target=self._run, name="Live Microphone", daemon=True)
        self._thread.start()

    def _run(self):
        import av
        import wave
        try:
            with av.open(f"audio={self.name}", format="dshow", options={"rtbufsize": "16M"}) as container, wave.open(self.path, "wb") as output:
                output.setnchannels(2)
                output.setsampwidth(2)
                output.setframerate(48000)
                resampler = av.AudioResampler(format="s16", layout="stereo", rate=48000)
                for frame in container.decode(audio=0):
                    if self.start is None:  # the frame arrives with its last sample
                        self.start = time.perf_counter() - frame.samples / frame.sample_rate
                    for chunk in resampler.resample(frame):
                        output.writeframes(chunk.to_ndarray().tobytes())
                    if self._stop.is_set():
                        return
        except Exception as error:  # no sound in the recording, the edit goes on
            print(f"Microphone {self.name}: {error}")

    def stop(self):
        """Stops the recording: (WAV path, wall time of its first sample), None when nothing was recorded."""
        self._stop.set()
        self._thread.join(timeout=3)
        return None if self.start is None else (self.path, self.start)

    def discard(self):
        self.stop()
        if os.path.exists(self.path):
            os.remove(self.path)


# ---------------------------------------------------------------------------------------------------------------- microphones

MICROPHONE_PREFIX = "microphone://"  # microphone://<device>, or microphone://file:<path> (an audio file played as a microphone: tests, demos)


def list_microphones():
    """(label, address) of the microphones of this machine (DirectShow on Windows, AVFoundation on macOS, the default ALSA input elsewhere)."""
    from shared.utils.video_decode import resolve_media_binary
    ffmpeg = resolve_media_binary("ffmpeg") or "ffmpeg"
    if sys.platform.startswith("linux"):
        return [("Microphone: default", MICROPHONE_PREFIX + "default")]
    if sys.platform == "darwin":
        output = subprocess.run([ffmpeg, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""], capture_output=True, text=True, errors="replace").stderr
        return [(f"Microphone: {name}", MICROPHONE_PREFIX + index) for index, name in re.findall(r"\[(\d+)\] (.+)", output.split("audio devices:")[-1])]
    output = subprocess.run([ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"], capture_output=True, text=True, errors="replace").stderr
    return [(f"Microphone: {name}", MICROPHONE_PREFIX + name) for name in re.findall(r'"([^"]+)" \(audio\)', output)]


MICROPHONE_FOLDER = os.path.join(tempfile.gettempdir(), "wangp_microphones")


def microphone_placeholder(address):
    """A one second silent WAV standing for a microphone in an audio input (its address in a file of the same name in the placeholders'
    folder: the audio input hands the model a copy of the WAV, named as it is)."""
    import wave
    folder = MICROPHONE_FOLDER
    os.makedirs(folder, exist_ok=True)
    target = address[len(MICROPHONE_PREFIX):]
    name = re.sub(r"[^A-Za-z0-9]+", "_", os.path.basename(target[len(SIMULATED_CAMERA):]) if target.startswith(SIMULATED_CAMERA) else target).strip("_")[:40]
    path = os.path.join(folder, f"live_microphone_{name}_{hashlib.sha1(address.encode('utf-8')).hexdigest()[:8]}.wav")
    with open(path[:-4] + ".address", "w", encoding="utf-8") as handle:
        handle.write(address)
    if not os.path.isfile(path):
        with wave.open(path, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(bytes(32000))
    return path


def microphone_address(value):
    """The microphone an audio input stands for: a "microphone://<device>" address, or the placeholder the microphone picker made; None for
    an ordinary audio file."""
    if not isinstance(value, str):
        return None
    if value.startswith(MICROPHONE_PREFIX):
        return value
    sidecar = os.path.join(MICROPHONE_FOLDER, os.path.splitext(os.path.basename(value))[0] + ".address")
    if not os.path.basename(value).startswith("live_microphone_") or not os.path.isfile(sidecar):
        return None
    with open(sidecar, encoding="utf-8") as handle:
        address = handle.read().strip()
    return address if address.startswith(MICROPHONE_PREFIX) else None


class CameraAudio:
    """One continuous microphone clock. Video conditioning may advance past stale
    windows, while the recorder and live audio each read all the captured PCM."""

    def __init__(self, rate, fps, limit, *, obs_delay=None):
        self.rate, self.fps, self.limit = rate, fps, limit
        self.obs_delay = obs_delay
        self.frame_samples = rate // fps
        self.skipped_frames = 0
        self.history = None
        # Bounded by the requested duration, 192 kB/s for 48 kHz stereo.
        self._pcm = bytearray()
        self._lock = threading.Lock()

    @property
    def samples(self):
        return len(self._pcm) // 4

    def append(self, wave):
        wave = wave[:, :self.limit - self.samples]
        pcm = (np.clip(wave.T, -1, 1) * 32767).round().astype("<i2").tobytes()
        with self._lock:
            self._pcm.extend(pcm)
        return wave

    def read_pcm(self, start, count):
        with self._lock:
            return bytes(self._pcm[start * 4:(start + count) * 4])

    def advance(self, pending, available, count):
        """Only skip whole video intervals. Start the *next* pose job close
        to the microphone edge, overlapping its capture with current generation."""
        self.history = None
        if available < self.frame_samples * 2:
            return available
        consumed = self.samples - available
        if not consumed:  # Keep the portrait and the start of speech at zero, even on a large initial read.
            return available
        frames = min(available - 1, self.limit - consumed - count) // self.frame_samples
        if frames <= 0:
            return available
        skip = frames * self.frame_samples
        self.skipped_frames += frames
        pending[:] = [np.ascontiguousarray(np.concatenate(pending, axis=1)[:, skip:])]
        # Speech features must see the actual half-second before the new window.
        end = consumed + skip
        size = min(end, self.rate // 2)
        pcm = np.frombuffer(self.read_pcm(end - size, size), dtype="<i2").reshape(-1, 2)
        self.history = np.zeros((2, self.rate // 2), dtype=np.float32)
        self.history[:, -size:] = pcm.T / 32767.
        return available - skip


class LiveMicrophone:
    """A microphone or clocked file. read(samples) returns (channels, samples) float32 at rate.
    A paired camera keeps the whole capture, other uses keep the samples read by the model."""

    camera_audio = None  # LiveFeed has its own initializer and no camera.

    def __init__(self, address, rate=48000, channels=2, *, camera_audio=None):
        self.address, self.rate, self.channels = address, rate, channels
        self._pending, self._kept, self._condition, self._stop, self._error, self._ended = [], [], threading.Condition(), threading.Event(), None, False
        self.camera_audio = camera_audio
        self._thread = threading.Thread(target=self._run, name="Live Microphone", daemon=True)
        if camera_audio is None:
            self._thread.start()

    def _open(self):
        import av
        target = self.address[len(MICROPHONE_PREFIX):]
        if target.startswith(SIMULATED_CAMERA):
            return av.open(target[len(SIMULATED_CAMERA):]), True
        if sys.platform == "win32":  # small capture buffers: the audio reaches the model without delay
            return av.open(f"audio={target}", format="dshow", options={"rtbufsize": "1M", "audio_buffer_size": "40"}), False
        return av.open(target, format="avfoundation" if sys.platform == "darwin" else "alsa"), False

    def _run(self):
        import av
        try:
            container, simulated = self._open()
            with container:
                resampler = av.AudioResampler(format="fltp", layout="stereo" if self.channels == 2 else "mono", rate=self.rate)
                start, played = time.perf_counter(), 0
                frames = container.decode(audio=0)
                # Flush any last fractional resampling block on a finite camera source.
                for frame in chain(frames, (None,)) if self.camera_audio is not None else frames:
                    for chunk in resampler.resample(frame):
                        samples = chunk.to_ndarray().astype(np.float32)
                        if simulated:  # a file plays at its own pace
                            played += samples.shape[1]
                            time.sleep(max(0.0, start + played / self.rate - time.perf_counter()))
                        with self._condition:
                            if self.camera_audio is not None:
                                if self._stop.is_set():
                                    return
                                samples = self.camera_audio.append(samples)
                                self._through = start + self.camera_audio.samples / self.rate if simulated else time.perf_counter()
                            self._pending.append(samples)
                            self._condition.notify_all()
                            if self.camera_audio is not None and self.camera_audio.samples == self.camera_audio.limit:
                                return
                    if self._stop.is_set():
                        return
        except Exception as error:
            self._error = error
        finally:
            with self._condition:
                self._ended = True
                self._condition.notify_all()

    def window_start(self, samples, stopping):
        """Start the camera clock after warmup. Only model inputs can skip ahead."""
        if self._thread.ident is None:
            self._thread.start()
        deadline = time.perf_counter() + CAMERA_SILENCE_SECONDS
        with self._condition:
            while not self._pending and not self._ended:
                if stopping():
                    return None
                if time.perf_counter() > deadline:
                    raise RuntimeError("The live microphone did not supply audio")
                self._condition.wait(0.025)
            if self._error is not None:
                raise self._error
            if not self._pending:
                return None
            available = sum(piece.shape[1] for piece in self._pending)
            # A requested duration at camera FPS may end inside the model's
            # last window. read() pads conditioning, never the recorded PCM.
            available = self.camera_audio.advance(self._pending, available, samples)
            return self._through - available / self.rate

    def read(self, samples, timeout=CAMERA_SILENCE_SECONDS):
        """The next samples (channels, samples) float32, waiting for them; None once the source has ended (a file played to its end)."""
        deadline = time.perf_counter() + timeout
        with self._condition:
            while sum(piece.shape[1] for piece in self._pending) < samples and not self._ended:
                if time.perf_counter() > deadline:
                    raise RuntimeError(f"The microphone sent no sound for {timeout} s")
                self._condition.wait(0.1)
            if self._error is not None:
                raise self._error
            if not self._pending:
                return None
            audio = np.concatenate(self._pending, axis=1)
            taken, rest = np.ascontiguousarray(audio[:, :samples]), audio[:, samples:]  # contiguous: PyTorch copies a strided array with its CPU threads, which then spin
            self._pending = [rest] if rest.shape[1] else []
        if taken.shape[1] < samples:
            taken = np.pad(taken, ((0, 0), (0, samples - taken.shape[1])))
        if self.camera_audio is None:
            self._kept.append(taken)
        return taken

    def soundtrack(self):
        """A WAV of the samples read so far (the recording's soundtrack: its first sample is the first one the model read) and 0.0 (its
        place on the frames' clock, as ClockedSource.soundtrack gives), None when nothing was read."""
        import wave
        if not self._kept and (self.camera_audio is None or not self.camera_audio.samples):
            return None
        handle, path = tempfile.mkstemp(suffix=".wav", prefix="wangp_microphone_")
        os.close(handle)
        with wave.open(path, "wb") as output:
            output.setnchannels(self.channels)
            output.setsampwidth(2)
            output.setframerate(self.rate)
            if self.camera_audio is not None:
                for start in range(0, self.camera_audio.samples, self.rate):
                    output.writeframesraw(self.camera_audio.read_pcm(start, self.rate))
            else:
                audio = (np.clip(np.concatenate(self._kept, axis=1), -1, 1) * 32767).round().astype(np.int16)
                output.writeframes(audio.T.tobytes())
        return path, 0.0

    def close(self):
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=3)


# ------------------------------------------------------------------------------------------------------------------ audio feeds

FEED_PREFIX = MICROPHONE_PREFIX + "feed:"  # microphone://feed:<id>: audio a program sends (create_feed), read as a microphone
_feeds, _feeds_lock = {}, threading.Lock()


def create_feed(rate=48000, channels=2, lead=0.25, turn=None, idle_reads=0, on_idle=None):
    """A LiveFeed, and the placeholder audio file that stands for it in a generation's settings (an audio input, as a microphone's)."""
    feed = LiveFeed(FEED_PREFIX + uuid.uuid4().hex, rate, channels, lead, turn, idle_reads, on_idle)
    return feed, microphone_placeholder(feed.address)


class GpuTurn:
    """The GPU shared in turns between the models reading LiveFeeds (several videos made in turns may share one turn) and the program
    feeding them (a speech synthesizer, a transcriber): never two at once (MMGP's graph scopes and captures are process-wide). Each model (its
    feed) holds the turn from open_microphone() on and gives it while it waits in read() for its pace or for speech; the program takes it
    with hold() and, at its own step boundaries, pause() hands it back to a model that waits for it until the model waits again."""

    def __init__(self):
        self._condition, self._owner, self._waiting, self._ended = threading.Condition(), None, set(), weakref.WeakSet()  # (ended feeds not kept alive)

    def model_acquire(self, model):
        with self._condition:
            self._waiting.add(model)
            while self._owner not in (None, model) and model not in self._ended:
                self._condition.wait()
            self._waiting.discard(model)
            if model not in self._ended:
                self._owner = model
            self._condition.notify_all()

    def model_release(self, model):
        with self._condition:
            if self._owner == model:
                self._owner = None
                self._condition.notify_all()

    def _take(self, token):
        while self._owner not in (None, token):
            self._condition.wait()
        self._owner = token

    @contextlib.contextmanager
    def hold(self):
        """The GPU for the program until the block ends: yields a handle whose pause() lets a waiting model run its step first."""
        handle = _TurnHandle(self)
        with self._condition:
            self._take(handle)
        try:
            yield handle
        finally:
            with self._condition:
                if self._owner is handle:
                    self._owner = None
                self._condition.notify_all()

    def _pause(self, handle):
        with self._condition:
            if not self._waiting or self._owner is not handle:
                return False
            self._owner = None
            self._condition.notify_all()
            while self._owner in (None, handle) and self._waiting:  # a model waiting takes it,
                self._condition.wait()
            while self._owner not in (None, handle):  # runs its step and waits for its pace again
                self._condition.wait()
            self._take(handle)
            return True

    def close(self, model):
        """The model has ended: it gives the turn back and waits for it no more (the program keeps the GPU to itself when it was the last)."""
        with self._condition:
            self._ended.add(model)
            self._waiting.discard(model)
            if self._owner == model:
                self._owner = None
            self._condition.notify_all()


class _TurnHandle:
    def __init__(self, turn):
        self.turn = turn

    def pause(self):
        """Yield to a waiting model between steps. Return False if no handoff took place."""
        return self.turn._pause(self)


def open_microphone(address, rate=48000, channels=2):
    """What a model reads for a microphone address: the LiveFeed of a feed address (create_feed), else the microphone itself."""
    if address.startswith(FEED_PREFIX):
        with _feeds_lock:
            feed = _feeds.get(address)
        if feed is None:
            raise RuntimeError("This audio feed has ended: start the live session again")
        if feed.turn is not None:  # the model's GPU work from now on (its captions, references, chunks) never runs beside the program's
            feed.turn.model_acquire(feed)
        return feed
    return LiveMicrophone(address, rate, channels)


class LiveFeed(LiveMicrophone):
    """Audio a program sends to a model that reads a microphone (a speech synthesizer driving an avatar): push() queues (channels, samples)
    float32 at rate, read() gives them and silence when none are waiting, paced on the wall clock so that the model stays at most lead
    seconds ahead of real time (its frames are shown live: running further ahead would only delay what it says next). After a stall (the
    model suspended), the pace starts again from now instead of catching up. listener(index, audio, speech): each read, its index from 0 and
    the samples of speech it holds (the rest is silence); attach(stream) gives the model's LiveStream to the program (feed.stream). turn: a
    GpuTurn the model holds from open_microphone() on, given back while read() waits for the pace. idle_reads: after that many reads of
    silence in a row with nothing pushed, read() waits for the next push instead of feeding silence (the model stops working: a player loops
    its last frames meanwhile), answering the generation's pause requests and abort; on_idle(first, last) is called when it starts waiting,
    with the indexes of the reads of silence, on_resume() before the model goes on with the speech pushed (on the model's thread). The model
    may set model_waits(waiting): called on its thread with True before such a wait (its turn still held: what it keeps on the GPU for its
    next chunk may leave meanwhile) and with False once it holds its turn again.
    With lead=None a program brackets each line with begin_speech/end_speech. Read as fast as the GPU
    allows, waiting for actual samples between pushes and padding only the last read of a line."""

    def __init__(self, address, rate=48000, channels=2, lead=0.25, turn=None, idle_reads=0, on_idle=None):
        self.address, self.rate, self.channels, self.lead, self.turn = address, rate, channels, lead, turn
        self._pending, self._kept, self._condition = [], [], threading.Condition()
        self._closed, self._clock, self.reads, self.stream, self.listener = False, None, 0, None, None
        self.idle_reads, self.on_idle, self.on_resume, self.model_waits, self._silent, self._rest = idle_reads, on_idle, None, None, 0, False
        self._work, self._returned, self._spoke = deque(maxlen=8), None, False  # the model's time for its last chunks of speech: from a read to the next
        self.chunks_measured = 0
        self._speech_open = False
        self._whole_line = self._pending_line = self._reading_line = None
        self._before_cue = None
        self.jpeg_filter = None
        self._first_in_line = False
        self.batch_start = 0  # read index starting the current GPU turn
        self.joint_reads = False  # producer hint for the next turn, set by models that can share a weight load
        self.opening_silence = 0  # producer guarantees this many silent reads before accepting audio
        # A listener can request a timeline for this read only. The model takes it on return from read().
        self.chunk_timing = None
        # Optional private preparation of the next read while the caller owns the GPU turn.
        self.preview_chunk = self.prepared_chunk = None
        self.keep_audio = True  # for soundtrack(); a reader without one can run for hours
        with _feeds_lock:
            _feeds[address] = self

    def begin_speech(self):
        with self._condition:
            self._speech_open = True

    def end_speech(self):
        with self._condition:
            self._speech_open = False
            self._condition.notify_all()

    def push(self, audio, *, line=None, whole_line=False, new_cue=False, prepared=None):
        """Use the same opaque line token on successive pushes to allow nonblocking read-ahead.
        Untagged or mixed input keeps the normal single-read behaviour. A new cue needs
        its own model turn on the first read starting inside that part of the line."""
        audio = np.asarray(audio, dtype=np.float32)
        audio = np.repeat(audio[None], self.channels, 0) if audio.ndim == 1 else audio
        with self._condition:
            if prepared is not None and not self._pending and self.preview_chunk is not None:
                self.prepared_chunk = prepared
            if new_cue:
                self._before_cue = sum(piece.shape[1] for piece in self._pending)
            self._whole_line = object() if whole_line and not self._pending else None
            token = self._whole_line if whole_line else line
            if not self._pending or self._pending_line is not token:
                self._pending_line = token if not self._pending else None
            self._pending.append(audio)
            self._condition.notify_all()

    def clear(self):
        """Drops the audio not read yet (the speaker interrupted): returns its length in seconds."""
        with self._condition:
            dropped, self._pending = sum(piece.shape[1] for piece in self._pending), []
            self.prepared_chunk = None
            self._before_cue = None
            self._whole_line = self._pending_line = self._reading_line = None
        return dropped / self.rate

    @property
    def reading_line(self):
        """Whether the current read belongs to a tagged line of speech."""
        return self._reading_line is not None

    @property
    def pending_seconds(self):
        with self._condition:
            return sum(piece.shape[1] for piece in self._pending) / self.rate

    def attach(self, stream):
        if self.jpeg_filter is not None:
            stream.jpeg_filter = self.jpeg_filter
        self.stream = stream
        with self._condition:
            self._condition.notify_all()

    def _wait_speech(self):
        """Idle: waits for a push (True) or the end (False: closed, or the generation aborted), checking the generation's pauses meanwhile."""
        if self.on_idle is not None:
            self.on_idle(self.reads - self._silent, self.reads - 1)
        from shared.utils.media_control import current_control
        while True:
            with self._condition:
                if self._closed:
                    return False
                if self._pending:
                    self._clock, self._silent, self._rest = None, 0, False  # the pace starts again from now
                    break
                self._condition.wait(0.1)
            control = current_control()
            if control is not None:
                control.checkpoint()
                if control.gen.get("abort"):
                    return False
        if self.on_resume is not None:
            self.on_resume()
        return True

    def rest(self):
        """The model waits for speech from its next read on, without the reads of silence before (its GPU wanted elsewhere): with nothing
        pushed meanwhile, its next read() waits as after idle_reads of them."""
        with self._condition:
            self._rest = True

    def forget_chunks(self):
        """Drops the chunk times measured so far (a warmup's, slowed by graph captures)."""
        self._work.clear()

    def last_chunk(self):
        """The time of the last chunk of speech measured."""
        return self._work[-1] if self._work else None

    def chunk_seconds(self):
        """The model's time to make a chunk of speech (a program feeding speech shares the GPU with it then: the chunks of silence are
        faster): the mean of its last 8 but the slowest (the one that starts a line encodes its directions), None before 3 chunks."""
        work = sorted(self._work)
        return sum(work[:-1]) / (len(work) - 1) if len(work) >= 3 else None

    def _available(self, samples):
        if (0 < self.reads < self.opening_silence and self.reads == self._silent and not self._closed
                and not self._pending and not self._speech_open and not self._rest and self.lead is None):
            return True
        if self._closed or self._before_cue == 0 or self._reading_line is None or self._pending_line is not self._reading_line:
            return False
        if self._whole_line is not None:
            return bool(self._pending)
        return not self._first_in_line and sum(piece.shape[1] for piece in self._pending) >= samples

    def can_read_following(self, samples):
        """Check before planning a joint pass. The first streamed chunk always gets a turn to itself."""
        with self._condition:
            return self._available(samples)

    def read_following(self, samples):
        """Claim a queued chunk under the current GPU turn. Recheck under the lock after planning.
        Only a known complete line may include a padded tail."""
        with self._condition:
            if not self._available(samples):
                return None
            taken = self._take(samples)
        return self._record(taken, samples)

    def read(self, samples, timeout=None):
        if self._closed:
            return None
        if self._returned is not None and self._spoke:
            self._work.append(time.perf_counter() - self._returned)
            self.chunks_measured += 1
        idle = self.idle_reads and (self._silent >= self.idle_reads or self._rest) and not self._pending
        if idle and self.model_waits is not None:
            self.model_waits(True)
        if self.turn is not None:
            self.turn.model_release(self)
        try:
            taken = self._wait_read(samples, idle)
        finally:
            # Even a cancelled reader still has to close its video cache on the shared model.
            if self.turn is not None:
                self.turn.model_acquire(self)
        if taken is None or self._closed:
            return None
        if self.chunk_timing is not None:
            self.chunk_timing["acquired"] = time.perf_counter()
        if idle and self.model_waits is not None:
            self.model_waits(False)
        return taken

    def _wait_read(self, samples, idle):
        if idle and not self._wait_speech():
            return None
        now = time.perf_counter()
        if self._clock is None or now - (self._clock + self.reads * samples / self.rate) > 0.5:
            self._clock = now - self.reads * samples / self.rate
        due = 0 if self.lead is None else self._clock + self.reads * samples / self.rate - self.lead
        with self._condition:
            # read() has yielded the GPU to the producer. A short packet is not the end of speech.
            while self.lead is None and self._speech_open and not self._closed and sum(p.shape[1] for p in self._pending) < samples:
                self._condition.wait()
            while not self._closed and not self._whole_line and (left := due - time.perf_counter()) > 0:
                self._condition.wait(left)
            if self._closed:
                return None
            self.batch_start = self.reads
            taken = self._take(samples)
        return self._record(taken, samples)

    def _take(self, samples):
        audio = self._pending[0] if len(self._pending) == 1 else np.concatenate(self._pending, axis=1) if self._pending else np.zeros((self.channels, 0), np.float32)
        taken, rest = np.ascontiguousarray(audio[:, :samples]), audio[:, samples:]
        if self._before_cue is not None:
            self._before_cue = max(0, self._before_cue - taken.shape[1]) if self._before_cue else None
        self._pending = [rest] if rest.shape[1] else []
        line = self._pending_line if taken.shape[1] else None
        self._first_in_line = line is not self._reading_line
        self._reading_line = line
        if self._whole_line is not None:
            if not self._pending:
                self._whole_line = None
            self._clock = None  # pace the following silence from the end of the burst
        return taken

    def _record(self, taken, samples):
        speech = taken.shape[1]
        self._silent, self._rest = (0, False) if speech else (self._silent + 1, self._rest)  # speech read: a rest() asked before it is over
        if speech < samples:
            taken = np.pad(taken, ((0, 0), (0, samples - speech)))
        if self.keep_audio:
            self._kept.append(taken)
        index, self.reads = self.reads, self.reads + 1
        if self.listener is not None:
            self.listener(index, taken, speech)
        self._returned, self._spoke = time.perf_counter(), speech > 0  # (its wait for the GPU turn below counts in its chunk's time)
        return taken

    def finish(self):
        """Stop the feed from its producer. The reader keeps its GPU turn through its last chunk and cleanup."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def close(self):
        self.finish()
        if self.turn is not None:
            self.turn.close(self)
        with _feeds_lock:
            _feeds.pop(self.address, None)


CAPTURE_MIN_HEIGHT, CAPTURE_MIN_FPS = 720, 24  # the model works at 688x384 at most: a 4K capture only costs CPU (MJPEG decoding, resizing)
_DSHOW_MODE = re.compile(r"(vcodec|pixel_format)=(\w+)\s+min s=(\d+)x(\d+) fps=([\d.]+)")


@functools.cache
def _capture_mode(name):
    """The DirectShow options of a camera's smallest mode of at least CAPTURE_MIN_HEIGHT lines at CAPTURE_MIN_FPS frames per second or more
    (compressed modes first: a raw mode of that size is often slow), from the modes ffmpeg lists; none (the camera's default mode) when it
    lists none that fits. A camera opened at 4K by default decoded 30 MJPEG frames a second on a CPU core, beside the thread that queues the
    GPU's work: 19 ms more per chunk at 480p."""
    from shared.utils.video_decode import resolve_media_binary
    listing = subprocess.run([resolve_media_binary("ffmpeg"), "-hide_banner", "-f", "dshow", "-list_options", "true", "-i", f"video={name}"],
                             capture_output=True, text=True, errors="replace", timeout=20).stderr
    modes = [(kind, value, int(width), int(height), float(fps)) for kind, value, width, height, fps in _DSHOW_MODE.findall(listing)]
    fast = [mode for mode in modes if mode[4] >= CAPTURE_MIN_FPS]
    if not fast:
        return {}
    largest = max(fast, key=lambda mode: mode[2] * mode[3])  # its aspect ratio is the camera's framing (other ratios crop the sensor)
    fitting = [mode for mode in fast if mode[3] >= CAPTURE_MIN_HEIGHT and abs(mode[2] * largest[3] - mode[3] * largest[2]) <= 0.01 * mode[2] * largest[3]]
    if not fitting:
        return {}
    kind, value, width, height, fps = min(fitting, key=lambda mode: (mode[0] != "vcodec", mode[2] * mode[3], -mode[4]))
    return {kind: value, "video_size": f"{width}x{height}", "framerate": f"{fps:g}"}


# ---------------------------------------------------------------------------------------------------------------- sources

@dataclass(frozen=True)
class _FileTiming:
    time_base: Fraction
    frames: int
    duration: float | None


class FileSource:
    """Read frames on demand. With fps=None keep every decoded frame and its presentation time."""
    live = camera = False  # camera: a camera's frames (or the video standing in for one), which have no beginning to keep

    def __init__(self, path, fps, max_frames=None):
        import av
        self.path, self.max_frames = path, max_frames
        self.container = av.open(path)
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        self.native = fps is None
        self.fps = float(_capture_rate(self.stream)) if self.native else fps
        self.source_size = (self.stream.codec_context.width, self.stream.codec_context.height)
        self.size = self.source_size
        duration = float(self.stream.duration * self.stream.time_base) if self.stream.duration else float(self.container.duration or 0) / 1e6
        self.frame_count = max(1, round(duration * self.fps)) if duration > 0 else None
        if self.native and self.stream.frames:
            self.frame_count = self.stream.frames
        if max_frames is not None:
            self.frame_count = max_frames if self.frame_count is None else min(self.frame_count, max_frames)
        self.has_audio = len(self.container.streams.audio) > 0
        self.soundtrack = path if self.has_audio else None  # the recording's soundtrack (see ClockedSource.soundtrack)
        self.rate = self.fps
        self._frames = self._decode()
        self._emitted = 0

    def recording_timing(self, multiplier):
        # A fixed output rate can use the raw video pipe. Otherwise pass the
        # source timestamp precision through the encoder, including interpolated frames.
        stream = self.stream
        if not self.native or (stream.frames and stream.average_rate and stream.average_rate == stream.base_rate):
            return False
        base = Fraction(1, stream.time_base.denominator * multiplier)
        duration = float(stream.duration * stream.time_base) if stream.duration and multiplier == 1 else None
        return _FileTiming(base, stream.frames, duration)

    def set_size(self, width, height):
        self.size = (width, height)

    def _decode(self):
        origin = previous = None
        source_fps = float(self.stream.average_rate or self.fps)
        index = 0
        for number, frame in enumerate(self.container.decode(self.stream), 1):
            if origin is None:
                origin = frame.time or 0.
            stamp = frame.time - origin if frame.time is not None else None
            if stamp is None or (previous is not None and stamp <= previous):
                stamp = 0. if previous is None else previous + 1 / source_fps
            previous = stamp
            if self.native:
                yield frame.to_ndarray(width=self.size[0], height=self.size[1], format="rgb24"), stamp
                continue
            # Keep the nearest source frame at each fixed-rate tick. At the end
            # hold the final frame for its full duration when sampling faster.
            end = stamp + 0.5 / source_fps
            if number == self.stream.frames and self.frame_count is not None:
                end = (self.frame_count - 1) / self.fps
            pixels = None
            while index / self.fps <= end:
                if pixels is None:
                    pixels = frame.to_ndarray(width=self.size[0], height=self.size[1], format="rgb24")
                yield pixels, index / self.fps
                index += 1

    def read_timed(self, count):
        """Up to count frames (count, height, width, 3) uint8, fewer at the end of the video, with their times in seconds; None once it is over."""
        if self.max_frames is not None:
            count = min(count, self.max_frames - self._emitted)
        if count <= 0:
            return None
        batch = list(islice(self._frames, count))
        if not batch:
            return None
        frames, times = zip(*batch)
        self._emitted += len(frames)
        return np.stack(frames), list(times)

    def close(self):
        self._frames.close()
        self.container.close()


class ClockedSource:
    """Frames on a wall clock: a camera, or a video file played at its own pace (a simulated camera, or a file read with frame skipping,
    whose soundtrack the recording keeps). Each read gives count frames fps apart: the next ones while the model keeps up (it waits for
    them), the newest ones when it is slower (the frames in between are skipped). The first read covers the entire initial chunk.
    The clock resumes after it so the model's warmup skips nothing. Frames are decoded and resized on a
    thread, a camera's as they come (only the last second is kept)."""
    live, camera = True, False
    KEEP_SECONDS = 1.0

    def __init__(self, fps, max_frames=None, path=None, device=None, audio=False, unlocked=False, *, record_microphone=True):
        self.path, self.device = path, device
        self.record_microphone = record_microphone
        self._inputs = contextlib.ExitStack()
        try:
            self.container, options = self._inputs.enter_context(_open_input(path, device))
            self._start_reader(fps, max_frames, audio, unlocked, options)
        except BaseException:
            self._inputs.close()
            raise

    def _start_reader(self, fps, max_frames, audio, unlocked, options):
        device = self.device
        self.stream = self.container.streams.video[0]
        # Frame threading can buffer several camera frames before the first decode.
        self.stream.thread_type = "SLICE" if device is not None else "AUTO"
        self.source_size = (self.stream.codec_context.width, self.stream.codec_context.height)
        source_fps = float(_capture_rate(self.stream, options if device is not None and fps is None else None))
        self.period = 1.0 / source_fps
        # Control Video fps follows the physical camera. An explicit FPS
        # override retains the requested sampling grid even on a slow sensor.
        self.negotiated_period = self.period
        self.follow_camera = device is not None and fps is None
        if fps is None:
            # A native-rate camera uses the same clock for pacing, frame limit,
            # progress and the recording, including when slower than the model.
            fps = source_fps
        self.fps = fps
        # the closest two frames of a chunk may be: 1 / fps, or the source's own frame interval when unlocked (a 30 fps camera edited at up
        # to 30 frames a second when the edit is that fast)
        self.min_step = min(self.period, 1.0 / fps) if unlocked else 1.0 / fps
        self.rate = 1.0 / self.min_step
        self.has_audio = audio and len(self.container.streams.audio) > 0
        # a camera's microphone, recorded while it is read: the saved edit's soundtrack (never played live: no echo)
        microphone = camera_microphone(device) if device is not None and self.record_microphone else None
        self.microphone = _Microphone(microphone) if microphone is not None else None
        self.max_time = None if max_frames is None else (max_frames - 1) / fps
        self.frame_count = max_frames
        if device is None:
            duration = float(self.stream.duration * self.stream.time_base) if self.stream.duration else float(self.container.duration or 0) / 1e6
            if duration > 0:
                self.frame_count = max(1, int(duration * fps)) if max_frames is None else min(max_frames, max(1, int(duration * fps)))
        self.size, self._start, self._previous, self._reads, self._ended, self._error, self._stop = None, None, None, 0, False, None, False
        self._frames = deque()  # (wall time on time.perf_counter's clock, (height, width, 3) RGB uint8)
        self._converting = None
        self._condition = threading.Condition()
        self._release_on_return = False
        self._thread = threading.Thread(target=self._run, name="Live Camera" if device is not None else "Live Clocked Video", daemon=True)
        self._thread.start()

    def set_size(self, width, height):
        with self._condition:
            self.size = (width, height)
            self._condition.notify_all()

    def _run(self):
        try:
            # A PyAV frame caches a mutable swscale context. Keep it on this
            # thread even at startup, when the preview and first read overlap.
            with self._condition:
                self._condition.wait_for(lambda: self._stop or self.size is not None)
                if self._stop:
                    return
            for index, frame in enumerate(self.container.decode(self.stream)):
                if self.device is not None:
                    when = time.perf_counter()
                else:  # Wait at the end of the initial chunk until the model resumes the clock.
                    media_time = frame.time if frame.time is not None else index * self.period
                    with self._condition:
                        while not self._stop and self._reads < 2:
                            if self._start is not None and (not self._frames or self._frames[-1][0] < self._start + self._first_span - self.period / 2):
                                break
                            self._condition.wait(0.1)
                        when = (self._start or 0.0) + media_time
                with self._condition:
                    if self._stop:
                        return
                    size = self.size
                    if self.device is not None:
                        self._converting = when
                pixels = frame.to_ndarray(width=size[0], height=size[1], format="rgb24")
                with self._condition:
                    while not self._stop and time.perf_counter() < when:
                        self._condition.wait(when - time.perf_counter())
                    if self._stop:
                        return
                    self._converting = None
                    self._frames.append((when, pixels))
                    while self._frames[0][0] < when - self.KEEP_SECONDS:
                        self._frames.popleft()
                    self._condition.notify_all()
        except Exception as error:  # raised by the next read
            self._error = error
        with self._condition:
            self._ended = True
            self._condition.notify_all()
            release = self._release_on_return
        if release:
            self._inputs.close()

    def _follow_delivery(self):
        """Fit camera cadence to wall-clock arrivals. Some drivers stamp
        every frame at the advertised rate even when delivery is slower."""
        n = min(13, len(self._frames))
        if n < 9:
            return
        times = [self._frames[i][0] for i in range(-n, 0)]
        gaps = [b - a for a, b in zip(times, times[1:])]
        typical = sorted(gaps)[len(gaps) // 2]
        # Ignore one missing frame. A sustained change should count.
        if sum(gap > 1.6 * typical for gap in gaps) == 1:
            gaps[gaps.index(max(gaps))] = typical
        # Least-squares slope of arrival time against frame index, expressed
        # in intervals so a delayed packet and its early neighbour cancel.
        period = 6 * sum(i * (n - i) * gap for i, gap in enumerate(gaps, 1)) / (n * (n * n - 1))
        if period <= 0:
            return
        # Keep the native grid through ordinary jitter. Follow fractional
        # sensor rates below it without changing the requested duration.
        if period < self.negotiated_period * 1.04:
            period = self.negotiated_period
        elif abs(period / self.period - 1) < .04:
            period = (3 * self.period + period) / 4
        self.period = period
        self.min_step = max(1 / self.rate, self.period)

    def read_timed(self, count, *, finish_at_limit=False, crop=None):
        """count frames (count, height, width, 3) uint8 and their times in seconds on the source's clock; None once the source is over
        or the maximum duration reached. With finish_at_limit the last read can be shorter, even if the edit is late."""
        with self._condition:
            if self.follow_camera:
                self._follow_delivery()
            if finish_at_limit and self.max_time is not None:
                remaining = int((self.max_time - (self._previous or 0.)) / self.min_step + 1e-5) + int(self._previous is None)
                count = min(count, remaining)
                if count <= 0:
                    return None
            now = time.perf_counter()
            native = abs(self.min_step - self.period) < 1e-6 * self.period
            if self._start is None:
                self._first_span = (count - 1) * self.min_step
                self._start = now - self._first_span
                if self.device is not None and count > 1 and self.min_step >= self.period:
                    # The device may still be starting. Wait for one complete
                    # group rather than filling the past with the first frame.
                    deadline = now + self._first_span + CAMERA_SILENCE_SECONDS
                    while (not self._ended and self._first_span <= self.KEEP_SECONDS and
                           (len(self._frames) < count or not native and self._frames[-1][0] - self._frames[0][0] < self._first_span - self.period / 2)):
                        if time.perf_counter() >= deadline:
                            raise RuntimeError(f"The camera did not supply {count} startup frames")
                        self._condition.wait(0.1)
                    if self._frames:
                        self._start = self._frames[-1][0] - self._first_span
            elif self._reads == 1:
                # Preserve the single-frame startup used by Vidu. With a longer
                # first chunk, resume at its end without rushing a fast camera.
                shift = (max(0., now - self._start - self._first_span - count * self.min_step)
                         if self._first_span else now - count / self.fps - self._start)
                self._start += shift
                if self.device is None:
                    self._frames = deque((when + shift, pixels) for when, pixels in self._frames)
            self._reads += 1
            self._condition.notify_all()
            # the chunk's frames spread evenly over the time since the previous chunk's last one (the source resampled at the pace the edit
            # keeps), never closer than min_step (the edit then waits for new frames)
            now_time = now - self._start
            step = self.min_step
            if finish_at_limit and self.max_time is not None:
                # Sample the last interval up to the requested end, even when
                # the previous chunk finished after that time.
                now_time = min(now_time, self.max_time)
            if self._previous is None:
                times = [index * self.min_step for index in range(count)]
            else:
                step = max(self.min_step, (now_time - self._previous) / count)
                # Keep the source grid through scheduling jitter. Accumulating tiny
                # overruns eventually shifts the whole group by a source frame.
                # USB capture may have used its extra half-period of jitter
                # allowance below. Give the next read that same room to catch
                # up. A sustained overrun still resamples up to the wall clock.
                tolerance = self.period if self.device is not None else self.period / 2
                if native and (step - self.min_step) * count < tolerance:
                    step = self.min_step
                times = [self._previous + step * (index + 1) for index in range(count)]
            if self.max_time is not None and times[-1] > self.max_time + 1e-6:
                return None
            due, silence = self._start + times[-1], now + CAMERA_SILENCE_SECONDS
            # A device may deliver less than its negotiated rate. Once more
            # than one frame is missing across the recent samples, sample at
            # the deadline instead of waiting for a frame that is never due.
            slow_sensor = (native and self.device is not None and len(self._frames) >= 8
                           and self._frames[-1][0] - self._frames[-8][0] > 8 * self.period)
            file_boundary = self.device is None and (self._reads == 1 or now_time == self.max_time)
            tolerance = self.period / 2 if native or file_boundary or due - now > self.period / 2 else self.period
            if slow_sensor:
                # Keep the requested output cadence even if an input must
                # be reused. StreamStats reports each such repeat.
                tolerance = 2 * self.period
                while not self._ended and time.perf_counter() < due:
                    self._condition.wait(due - time.perf_counter())
            while not self._ended and (not self._frames or self._frames[-1][0] < due - tolerance):
                if time.perf_counter() > max(silence, due + CAMERA_SILENCE_SECONDS):
                    raise RuntimeError(f"The camera sent no frame for {CAMERA_SILENCE_SECONDS} s")
                self._condition.wait(0.1)
            if self._error is not None:
                raise self._error
            if not self._frames or self._frames[-1][0] < due - max(tolerance, self.period):
                return None  # the video ended before
            picked = []
            if native and self.device is not None and step == self.min_step:
                last = self.last_captures[-1] if self._previous is not None else -float("inf")
                # USB delivery jitter can move two consecutive frames into the
                # same half-period. Allow a short wait for a missing fresh one.
                # Startup and a slow update can leave the sampling grid just
                # ahead of the sensor. A fixed cutoff then repeats the last
                # sample and discards a fresh one on the following read. Allow
                # the measured phase offset, bounded to half a frame. Keep the
                # media clock and the slower-sensor deadline unchanged.
                phase = 0. if slow_sensor else min(self.period / 2, max(0., last + count * self.period - due))
                limit = due + self.period / 2 + phase
                while not slow_sensor and not self._ended and (len(self._frames) < count or self._frames[-count][0] <= last):
                    # The timestamp precedes RGB conversion. A frame already
                    # on time can finish resizing within the same one-frame
                    # jitter budget. Don't admit a later capture in its place.
                    converting = self._converting is not None and self._converting <= limit
                    remaining = (due + self.period if converting else limit) - time.perf_counter()
                    if remaining <= 0:
                        break
                    self._condition.wait(remaining)
                fresh = [frame for frame in self._frames if last < frame[0] <= limit]
                if len(fresh) >= count:
                    picked = fresh[-count:]
                elif fresh and slow_sensor:
                    # Preserve every fresh sample. Spread unavoidable repeats
                    # over the group without carrying stale frames into it.
                    picked = [fresh[round(i * (len(fresh) - 1) / (count - 1))] for i in range(count)]
            if not picked:
                for t in times:  # the frame shown at each time: the newest one at or before it (half a source frame of tolerance)
                    wall = self._start + t + 0.5 * self.period
                    picked.append(next(((when, pixels) for when, pixels in reversed(self._frames) if when <= wall), self._frames[0]))
            self._previous = times[-1]
            self.last_captures = [when for when, _ in picked]  # when each frame came from the camera (time.perf_counter): the stream's latency
        if crop is not None:
            return np.stack([pixels[crop] for _, pixels in picked]), times
        return np.stack([pixels for _, pixels in picked]), times

    def sample_at(self, when, stopping):
        """One RGB frame on an external audio clock. The capture thread owns conversion.
        The first call starts a simulated camera at the same instant as its microphone."""
        with self._condition:
            if self._reads < 2:
                if self.device is None and self._frames:
                    self._frames = deque((stamp + when - self._start, pixels) for stamp, pixels in self._frames)
                self._start, self._reads = when, 2
                self._condition.notify_all()
            deadline = max(when, time.perf_counter()) + CAMERA_SILENCE_SECONDS
            while not self._ended and (not self._frames or self._frames[-1][0] < when - self.period / 2):
                if stopping():
                    return None
                if time.perf_counter() >= deadline:
                    raise RuntimeError("The live camera stopped sending frames")
                self._condition.wait(0.015)
            if self._error is not None:
                raise self._error
            if not self._frames or self._frames[-1][0] < when - self.period:
                return None
            return min(self._frames, key=lambda frame: abs(frame[0] - when))

    def newest_image(self):
        """The newest frame read (PIL), None before the first: what the camera's preview shows while this source reads the camera."""
        with self._condition:
            if not self._frames:
                return None
            pixels = self._frames[-1][1]
        return Image.fromarray(pixels)

    @property
    def soundtrack(self):
        """The recording's soundtrack: the file's own (its times are the frames'), a camera's microphone (a function stopping it, called
        when the recording ends: its file and where its first sample falls on the frames' clock), or None."""
        if self.microphone is not None:
            def stop():
                recorded = self.microphone.stop()
                return None if recorded is None or self._start is None else (recorded[0], recorded[1] - self._start)
            return stop
        return self.path if self.has_audio else None

    def close(self):
        with self._condition:
            self._stop = True
            self._condition.notify_all()
        self._thread.join(timeout=2 * CAMERA_SILENCE_SECONDS)
        with self._condition:
            # A blocked reader must keep the container until the driver returns.
            self._release_on_return = self._thread.is_alive() and not self._ended
        if not self._release_on_return:
            self._inputs.close()
        if self.microphone is not None:
            self.microphone.discard()
        _cameras_in_use.pop(self.device, None)  # its own preview resumes


class ReadAhead:
    """The chunks of a source, `first` frames then `step` at a time: read() gives (frames, times) in order, None at the end. A file's chunks
    are read on a thread ahead of the model (decoding and resizing hidden behind its GPU work); a clocked source is read when asked, so
    that the model gets its newest frames."""

    def __init__(self, source, first, step, depth=2):
        self.source, self.count, self.step, self.error, self.thread = source, first, step, None, None
        if source.live:
            return
        self.queue, self.stop = queue.Queue(depth), threading.Event()
        self.thread = threading.Thread(target=self._run, name="Live Stream Reader", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.stop.is_set():
                read = self.source.read_timed(self.count)
                self.queue.put(read)
                if read is None:
                    return
                self.count = self.step
        except Exception as error:  # raised by read()
            self.error = error
            self.queue.put(None)

    def read(self, *, crop=None):
        if self.thread is None:
            options = {} if crop is None else {"crop": crop}
            read, self.count = self.source.read_timed(self.count, finish_at_limit=True, **options), self.step
            return read
        read = self.queue.get()
        if self.error is not None:
            raise self.error
        return read

    def close(self):
        if self.thread is None:
            return
        self.stop.set()
        while self.thread.is_alive():
            try:
                self.queue.get(timeout=0.05)
            except queue.Empty:
                pass
        self.thread.join()


class CameraPreview:
    """What a camera films, shown in the Control Video input while no generation reads it: one reader per camera for all its viewers, JPEG
    frames at a reduced size. It gives the camera back when a generation opens it (stop_preview: the viewers then get a last picture
    saying so) or a few seconds after its last viewer left."""
    WIDTH, FPS, IDLE_SECONDS = 640, 15, 3.0

    def __init__(self, device):
        self.device, self.jpeg, self.index, self.viewers, self.ended, self.taken = device, None, 0, 0, False, False
        self.left = time.perf_counter()  # when the last viewer left (the reader stops IDLE_SECONDS later)
        self.condition = threading.Condition()
        self.thread = threading.Thread(target=self._run, name="Camera Preview", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            with _open_input(device=self.device) as (container, _):
                stream, last = container.streams.video[0], 0.0
                for frame in container.decode(stream):
                    now = time.perf_counter()
                    with self.condition:
                        if self.taken or self.viewers == 0 and now - self.left > self.IDLE_SECONDS:
                            break
                    if now - last < 1.0 / self.FPS:
                        continue
                    last = now
                    buffer = io.BytesIO()
                    frame.to_image(width=self.WIDTH, height=2 * round(frame.height * self.WIDTH / frame.width / 2)).save(buffer, format="JPEG", quality=80)
                    with self.condition:
                        self.jpeg, self.index = buffer.getvalue(), self.index + 1
                        self.condition.notify_all()
        except Exception as error:  # the camera is busy or gone: the viewers get the card
            print(f"Camera preview of {self.device}: {error}")
        finally:
            with self.condition:
                self.ended = True
                self.condition.notify_all()
            with _previews_lock:
                if _previews.get(self.device) is self:
                    del _previews[self.device]

    def frames(self):
        """The JPEG frames as they come, for one viewer, until the reader stops."""
        with self.condition:
            self.viewers += 1
        try:
            index = 0
            while True:
                with self.condition:
                    while self.index == index and not self.ended:
                        self.condition.wait(1.0)
                    if self.index == index:
                        return
                    index, jpeg = self.index, self.jpeg
                yield jpeg
        finally:
            with self.condition:
                self.viewers -= 1
                self.left = time.perf_counter()


_previews, _previews_lock = {}, threading.Lock()
_cameras_in_use = {}  # device -> the ClockedSource of the generation reading it (its preview then shows that source's frames), None while it opens


def _preview_card(device, text):
    buffer = io.BytesIO()
    card = _camera_card(camera_label(CAMERA_PREFIX + device), CAMERA_PREFIX + device)
    ImageDraw.Draw(card).rectangle((0, 262, 640, 300), fill=(28, 30, 36))
    ImageDraw.Draw(card).text((320, 284), text, font=ImageFont.load_default(size=18), fill=(230, 230, 235), anchor="mm")
    card.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def camera_frames(device):
    """A camera's preview for one viewer, for as long as it watches: while a generation reads the camera, the frames it reads (one reader
    per camera); a card and a new attempt every 2 s while the camera cannot be opened (another program uses it)."""
    while True:
        if device in _cameras_in_use:
            last = 0.0
            while device in _cameras_in_use:
                source, now = _cameras_in_use.get(device), time.perf_counter()
                image = None if source is None or now - last < 1.0 / CameraPreview.FPS else source.newest_image()
                if image is None:
                    time.sleep(0.02)
                    continue
                if image.width > CameraPreview.WIDTH:
                    image = image.resize((CameraPreview.WIDTH, 2 * round(image.height * CameraPreview.WIDTH / image.width / 2)))
                buffer, last = io.BytesIO(), now
                image.save(buffer, format="JPEG", quality=80)
                yield buffer.getvalue()
        preview = camera_preview(device)
        yield from preview.frames()
        if not preview.taken:
            yield _preview_card(device, "The camera could not be opened (used by another program?)")
            time.sleep(2.0)


def camera_preview(device):
    """The preview of a camera (a device, not a simulated camera), started if needed."""
    with _previews_lock:
        preview = _previews.get(device)
        if preview is None or preview.ended or preview.taken:
            preview = _previews[device] = CameraPreview(device)
        return preview


def stop_preview(device):
    """Gives a camera's preview reader up before a generation opens the camera (a camera has one reader at a time)."""
    with _previews_lock:
        preview = _previews.pop(device, None)
    if preview is not None:
        with preview.condition:
            preview.taken = True
            preview.condition.notify_all()
        preview.thread.join(timeout=2 * CAMERA_SILENCE_SECONDS)


def preview_url(address):
    """The URL of the live preview of a camera address, None for a simulated camera."""
    target = address[len(CAMERA_PREFIX):]
    if target.startswith(SIMULATED_CAMERA):
        return None
    key = hashlib.sha1(address.encode("utf-8")).hexdigest()[:16]
    _preview_keys[key] = target
    return f"{PREVIEW_ROUTE}/{key}"


PREVIEW_ROUTE, _preview_keys = "/gradio_api/wangp_camera_ws", {}


def first_frame(value):
    """A picture of what a Control Video shows (PIL), for a prompt enhancer: the first frame of a video file, or what a camera films now (its
    preview's or the generation's newest frame when one reads it, else one frame read from it); None when nothing can be read."""
    import av
    address = camera_address(value)
    target = None if address is None else address[len(CAMERA_PREFIX):]
    if target is not None and not target.startswith(SIMULATED_CAMERA):
        source = _cameras_in_use.get(target)
        if source is not None:
            return source.newest_image()
        preview = _previews.get(target)
        if preview is not None and preview.jpeg is not None:
            return Image.open(io.BytesIO(preview.jpeg)).convert("RGB")
        camera = _open_input(device=target)
    else:
        camera = _open_input(path=value if target is None else target[len(SIMULATED_CAMERA):])
    try:
        with camera as (container, _):
            return next(container.decode(video=0)).to_image()
    except (av.FFmpegError, StopIteration, OSError):
        return None


def open_source(value, fps, max_frames=None, pace="off", *, record_microphone=True):
    """The frame source of a Control Video: a camera address (or its placeholder video), else a video file. pace: "off" reads a file's
    every frame at fps, at the model's pace; "on" reads it on its own clock, resampled evenly when the model is slower than real time, at
    up to fps; "unlock" the same at up to the source's own frame rate. A camera is always read on its clock ("off" as "on").
    With pace="off", pass fps=None to follow a camera's capture rate or keep each original frame of a file."""
    unlocked = pace == "unlock"
    address = camera_address(value)
    if address is not None:
        target = address[len(CAMERA_PREFIX):]
        if target.startswith(SIMULATED_CAMERA):
            source = ClockedSource(fps, max_frames, path=target[len(SIMULATED_CAMERA):], audio=True, unlocked=unlocked)  # its soundtrack, as a camera's microphone
            source.camera = True
            return source
        _cameras_in_use[target] = None  # before the preview gives it up: no viewer starts it again
        stop_preview(target)
        try:
            source = _cameras_in_use[target] = ClockedSource(fps, max_frames, device=target, unlocked=unlocked, record_microphone=record_microphone)
            source.camera = True
            return source
        except BaseException:
            _cameras_in_use.pop(target, None)
            raise
    return FileSource(value, fps, max_frames) if pace == "off" else ClockedSource(fps, max_frames, path=value, audio=True, unlocked=unlocked)


# ---------------------------------------------------------------------------------------------------------------- stream

@dataclass(frozen=True)
class StreamPreview(VideoPreview):
    """A live stream announced to WanGP (callback(latent=stream.preview())): listed in the video gallery, where its item plays the stream,
    until the recording takes its place. API clients get its first picture."""
    url: str = field(default="")
    gallery_file: str = field(default="")

    def to_html(self, modal=False):
        style = "display:block;max-width:100%;max-height:80vh" if modal else "display:block;max-width:100%;max-height:200px"
        return f'<div style="display:flex;justify-content:center"><img src="{self.url}" alt="Live" style="{style}"></div>'


class _Recorder:
    """Frames piped to WanGP's ffmpeg as they come, the source's soundtrack muxed in at the end. Frames with their own times (a camera, frame
    skipping) are recorded with them (variable frame rate): they go to ffmpeg in a NUT stream, which carries a time per frame."""

    def __init__(self, size, fps, audio_source=None, timed=False):
        from shared.utils.video_codecs import get_video_encode_args
        from shared.utils.video_decode import resolve_media_binary
        handle, self.path = tempfile.mkstemp(suffix=".mp4", prefix="wangp_stream_")
        os.close(handle)
        self.ffmpeg, self.audio_source, self.size, self.fps = resolve_media_binary("ffmpeg") or "ffmpeg", audio_source, size, fps
        self.video_path = self.path if audio_source is None else self.path[:-4] + "_video.mp4"  # a file, or a function giving (file, start time)
        self.file_timing = timed if isinstance(timed, _FileTiming) else None
        self.camera_audio = timed if isinstance(timed, CameraAudio) else None
        self.time_base = (Fraction(1, self.camera_audio.rate) if self.camera_audio else
                          self.file_timing.time_base if self.file_timing else MILLISECONDS)
        source = ["-f", "nut", "-i", "-", "-fps_mode", "passthrough", "-enc_time_base:v", "demux", "-video_track_timescale", str(self.time_base.denominator)] if timed else ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(Fraction(fps).limit_denominator(1001)), "-i", "-"]
        encoding = get_video_encode_args(None, "mp4", size=size)
        if timed:
            # MP4 derives duration from decoding timestamps. Reordered frames
            # can shorten the reported duration of a variable-rate recording.
            encoding += ["-bf", "0"]
        if self.file_timing and self.file_timing.frames and self.file_timing.duration:
            encoding += ["-bsf:v", f"setts=duration='if(eq(N,{timed.frames - 1}),round({timed.duration}/TB)-PTS,DURATION)'"]
        # Raw RGB needs only one reader. Bound the concurrent RGB-to-YUV
        # conversion so the recorder leaves CPU time for live motion guides.
        threads = ["-filter_threads", "3", "-threads", "1"] if timed and not self.file_timing else []
        command = [self.ffmpeg, "-y", "-loglevel", "error", *threads, *source, *encoding, "-movflags", "+faststart", self.video_path]
        self.process = media_process.popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.frames, self.duration, self.muxer, self.origin = 0, 0.0, None, 0.0
        if timed:
            import av
            self.muxer = av.open(self.process.stdin, "w", format="nut")
            self.track = self.muxer.add_stream("rawvideo", rate=Fraction(fps).limit_denominator(1001))
            self.track.width, self.track.height, self.track.pix_fmt = size[0], size[1], "rgb24"
            self.track.time_base = self.track.codec_context.time_base = self.time_base

    def write(self, frames, times):
        if self.muxer is None:
            self.process.stdin.write(np.ascontiguousarray(frames).tobytes())
        else:
            import av
            if self.frames == 0:  # the recording starts at its first frame, on the source's clock
                self.origin = times[0]
            times = [t - self.origin for t in times]
            for pixels, t in zip(frames, times):
                # The track is raw RGB24. Mux the packed pixels directly instead
                # of copying a full image into a VideoFrame and back per packet.
                packet = av.Packet(np.ascontiguousarray(pixels))
                packet.stream, packet.time_base = self.track, self.time_base
                packet.pts = packet.dts = round(t / self.time_base)
                packet.is_keyframe = True
                self.muxer.mux(packet)
        self.frames += len(frames)
        self.duration = times[-1] + 1 / self.fps
        if self.file_timing and self.file_timing.duration and self.frames == self.file_timing.frames:
            self.duration = self.file_timing.duration

    def close(self, keep):
        if self.muxer is not None:
            self.muxer.close()
        self.process.stdin.close()
        error = self.process.stderr.read().decode(errors="replace").strip()
        if self.process.wait() != 0:
            raise RuntimeError(f"Live stream recording failed: {error}")
        if not keep or self.frames == 0:
            for path in {self.path, self.video_path}:
                if os.path.exists(path):
                    os.remove(path)
            return None
        if self.audio_source is not None:
            audio = self.audio_source() if callable(self.audio_source) else (self.audio_source, 0.0)
            if audio is None:  # a microphone that recorded nothing
                os.replace(self.video_path, self.path)
                return self.path
            audio = (audio[0], audio[1] - self.origin)
            # where the soundtrack's first sample falls on the frames' clock: later (a delay) or earlier (its start cut)
            shift = ["-itsoffset", f"{audio[1]:.3f}"] if audio[1] > 0 else ["-ss", f"{-audio[1]:.3f}"] if audio[1] < 0 else []
            # Speech can extend past the last completed update on stop or overload.
            trim = [] if self.camera_audio else ["-t", f"{self.duration:.3f}"]
            command = [self.ffmpeg, "-y", "-loglevel", "error", "-i", self.video_path, *shift, "-i", audio[0], "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac",
                       *trim, "-movflags", "+faststart", self.path]
            result = media_process.run(command, capture_output=True)
            os.remove(self.video_path)
            if result.returncode != 0:
                raise RuntimeError(f"Live stream soundtrack muxing failed: {result.stderr.decode(errors='replace').strip()}")
        return self.path


class StreamStats:
    """The figures of a stream, from the times its chunks are published (wall clock) and their frames' times (media clock): frames shown per
    second, time per chunk, speed against real time, frames skipped (frames more than one frame apart on the media clock), chunks."""
    WINDOW = 3.0  # seconds of publishes the rates are taken over

    def __init__(self, fps):
        self.fps, self.publishes, self.chunks, self.frames, self.skipped, self.last_time = fps, deque(), 0, 0, 0, None
        self.source_fps, self.chunk = fps, None
        self._inputs, self.target_fps = deque(), fps
        self._parts = []
        self.count_skips = True
        self.last_capture, self.reused = None, 0
        self.latencies = deque()  # (when sent, seconds from the camera to the viewer) of the frames sent over the last WINDOW seconds

    def sent(self, captured):
        """A frame captured at `captured` (time.perf_counter) leaves for a viewer now."""
        now = time.perf_counter()
        self.latencies.append((now, now - captured))
        while self.latencies and now - self.latencies[0][0] > self.WINDOW:
            self.latencies.popleft()

    def start_chunk(self, times, count, source_fps):
        """An upsampler may emit many pieces per edit. Count the edit once,
        with its original timestamps for skips and its output count for FPS."""
        if self._inputs and self._inputs[0][3] > 1:
            # A causal decoder can submit each latent separately to cut latency.
            # Keep displaying the last complete update until this one's last part.
            self._parts.append((times, count))
            if len(self._parts) < self._inputs[0][3]:
                self.chunk = ()
                return
            times = [stamp for stamps, _ in self._parts for stamp in stamps]
            count = sum(size for _, size in self._parts)
            self._parts.clear()
        self.chunk = times, count
        self.source_fps = source_fps

    def camera_input(self, captures, rate, requested, *, parts=1):
        # One entry per outstanding edit. The interpolated frames share
        # capture stamps, so count actual repeats before interpolation.
        self._inputs.append((captures, rate, requested, parts))

    def publish(self, times, captures=None):
        count = len(times)
        fresh = 0
        if self.chunk is not None:
            if not self.chunk:
                return  # another piece of the same chunk
            times, count = self.chunk
            self.chunk, captures = (), None
        if self._inputs:
            captures, self.source_fps, requested, _ = self._inputs.popleft()
            self.target_fps = self.fps * self.source_fps / requested
        if captures is not None:
            for captured in captures:
                if captured == self.last_capture:
                    self.reused += 1
                else:
                    fresh += 1
                self.last_capture = captured
        now = time.perf_counter()
        self.publishes.append((now, count, fresh))
        while len(self.publishes) > 2 and now - self.publishes[1][0] > self.WINDOW:
            self.publishes.popleft()
        previous = self.last_time
        for t in times:
            if self.count_skips and previous is not None:
                # Round source positions, not each interval. Four edits across
                # six input frames skip two even at a stride of 1.5 frames.
                self.skipped += max(0, round(t * self.source_fps) - round(previous * self.source_fps) - 1)
            previous = t
        self.last_time, self.chunks, self.frames = times[-1], self.chunks + 1, self.frames + count

    def lines(self, size):
        lines = [f"{size[0]}x{size[1]}  chunk {self.chunks}"]
        if len(self.publishes) > 1:
            wall, chunks = self.publishes[-1][0] - self.publishes[0][0], len(self.publishes) - 1
            shown = sum(count for _, count, _ in list(self.publishes)[1:])
            # the edit's speed: frames made per second against the source's (a camera's other frames are skipped)
            lines += [f"{shown / wall:.1f} fps output ({self.source_fps:g} fps source)", f"{1000 * wall / chunks:.0f} ms per chunk",
                      f"{shown / wall / self.target_fps:.2f}x real time"]
            if self.reused:
                unique = sum(fresh for _, _, fresh in list(self.publishes)[1:])
                lines.append(f"{unique / wall:.1f} fps distinct input, {self.reused} repeats")
        lines.append(f"{self.skipped} frames skipped" if self.skipped else f"{self.frames} frames")
        latencies = sorted(latency for _, latency in list(self.latencies))
        if latencies:
            lines.append(f"{1000 * latencies[len(latencies) // 2]:.0f} ms capture to send")
        return lines

    def box(self, lines, height):
        """lines in a translucent box for frames of that height, and where it goes: made once per chunk (its frames share the figures)."""
        size = max(11, height // 64)
        font = ImageFont.load_default(size=size)
        margin, spacing = size // 2, size // 4
        width = max(font.getbbox(line)[2] for line in lines)
        box = Image.new("RGBA", (width + 2 * margin, len(lines) * (size + spacing) - spacing + 2 * margin), (0, 0, 0, 150))
        ImageDraw.Draw(box).multiline_text((margin, margin), "\n".join(lines), font=font, fill=(255, 255, 255, 255), spacing=spacing)
        return box, (margin, 3 * size)  # below the gallery item's LIVE badge

    def draw(self, image, lines):
        """lines in a translucent box in the upper left corner of image (PIL, drawn in place)."""
        box, place = self.box(lines, image.height)
        image.paste(box, place, box)


def _camera_jpeg(rgb, quality, box):
    """Only the small stats area needs PIL during live camera editing.
    Work on the encoder's BGR copy, since the recorder still owns the RGB frame."""
    import cv2
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if box is not None:
        overlay, (x, y) = box
        area = bgr[y:y + overlay.height, x:x + overlay.width]
        if area.size:
            patch = Image.fromarray(area[..., ::-1])
            patch.paste(overlay, (0, 0), overlay)
            area[:] = np.asarray(patch)[..., ::-1]
    ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode the live preview")
    return jpeg.tobytes()


class LiveStream:
    """Frames published by a model, shown live (MJPEG) and recorded. publish() returns at once: JPEG encoding and recording run on a worker
    thread, which keeps only the last seconds of JPEG frames for the viewers. timed: the frames come with their own times (a camera, frame
    skipping), the recording and the viewers follow them. FileSource.recording_timing supplies timing for a variable-rate file."""

    def __init__(self, fps, record=True, audio_source=None, timed=False, quality=85, buffer_seconds=4, stats=False, controls=None, references=(), listen=None, duration=None):
        self.id, self.fps, self.record, self.audio_source, self.timed, self.quality = uuid.uuid4().hex, fps, record, audio_source, timed, quality
        # duration: the video's length in seconds when known (made from a file): its viewers wait at their start for as long as playing it to
        # its end at the model's pace needs (_paced), and its frames are kept until its end (a model faster than real time runs ahead of its
        # viewers), within LIVE_BUFFER_BYTES; otherwise its last buffer_seconds
        self.duration = duration
        self.kept_seconds = buffer_seconds if duration is None else duration + 1.0
        # live instructions (model def "live_controls", declared by the model's handler): the panel the gallery shows under the stream, the
        # instructions its viewers send (take_instructions), and the reference images they can pick (those of the generation, then the
        # ones they add)
        self.controls, self.reference_images, self._instructions = controls, list(references), []
        self.on_take = None  # on_take(batches): called as the model takes instructions (after its read of the chunk they start at)
        self.on_publish = None  # on_publish(times): called as the model publishes frames (their times)
        self.on_pixels = None  # optional observer of borrowed CPU frames and their times, before JPEG encoding
        self.jpeg_filter = None  # optional CPU transformation of a borrowed frame on the JPEG worker
        self.viewer_paces = False  # a timestamped client can own its audio and video playout clock
        self._chunk_left = self._encoded_chunks = 0
        self._next_frame, self._frame_interval, self._chunk_interval = 0., None, None
        self.camera_preview = None  # optional per-update playout ("smooth") or newest frame only ("latest")
        # listen: (audio file, its first sample's time on the frames' clock) the live view plays with the frames it shows
        self.listen = listen
        self.stats = StreamStats(fps) if stats else None  # figures drawn on the streamed frames only
        self.url = f"{ROUTE}/{self.id}"
        self.gallery_file = os.path.join(tempfile.gettempdir(), "wangp_live", f"wangp_live_{self.id}.jpg")
        self._jpegs, self._first_index, self._kept, self._bytes = deque(), 0, max(8, int(self.kept_seconds * fps)), 0  # (time, JPEG, capture time or None, when it was ready)
        self._bursts = deque()  # (when its frames were ready, the video time they reach) of each publish in the last PACE_SECONDS: the model's pace
        self._published, self._ended, self._error, self._viewers = 0, False, None, 0
        self._condition = threading.Condition()
        self._work = queue.Queue(maxsize=32)
        self._recorder = None
        self.first_image = None
        self._worker = threading.Thread(target=self._run, name="Live Stream Encoder", daemon=True)
        self._worker.start()
        with _streams_lock:
            _streams[self.id] = self

    def _run(self):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="Camera Recorder") as recorder:
            self._encode(recorder)

    def _encode(self, recorder):
        recording = None
        box = None
        while True:
            work = self._work.get()
            try:
                if work is None:
                    if recording is not None:
                        recording.result()
                    return
                if self._error is not None:
                    continue
                frames, times, captures, lines, remaining, interval = work
                complete = remaining == 0
                camera = captures is not None
                if self.record and not camera:
                    self._record(frames, times)
                encoded = []
                first = 0
                if camera and self.camera_preview == "latest":
                    first = len(frames) - 1 if complete else len(frames)
                if lines is not None and box is None and first < len(frames):
                    box = self.stats.box(lines, frames.shape[1])
                for index, frame in enumerate(frames[first:], first):
                    pixels = self.jpeg_filter(frame) if self.jpeg_filter is not None else frame
                    if camera and self.camera_preview is not None:
                        encoded.append(_camera_jpeg(pixels, self.quality, box))
                    else:
                        buffer = io.BytesIO()
                        image = Image.fromarray(pixels)
                        if box is not None:
                            image.paste(box[0], box[1], box[0])
                        image.save(buffer, format="JPEG", quality=self.quality)
                        encoded.append(buffer.getvalue())
                    if camera and self.camera_preview == "smooth" and self._frame_interval is None:
                        # Recover a late start over the update, retaining up to
                        # half a frame of natural slack for scheduling jitter.
                        # No wait is added to the first frame of the stream.
                        ahead = max(0., self._next_frame - time.perf_counter() - interval / 2)
                        self._frame_interval = interval - min(CATCH_UP * interval, ahead / (len(frames) + remaining))
                    if index == 0 and (camera or self.viewer_paces) and len(frames) > 1:
                        # Start playout while the rest of the batch is encoded.
                        self._queue_jpegs(encoded, times[:1], captures[:1] if camera else None, complete=False)
                        first, encoded = 1, []
                if encoded:
                    self._queue_jpegs(encoded, times[first:], captures[first:] if camera else None, complete=complete)
                if complete:
                    box = None
                if self.record and camera:
                    # Encode the next preview while FFmpeg consumes this one.
                    # Keep at most one write in flight, in the original order.
                    if recording is not None:
                        recording.result()
                    recording = recorder.submit(self._record, frames, times)
            except Exception as error:  # reported to the model at its next publish or at close
                self._error = error
                if work is None:
                    return

    def _record(self, frames, times):
        if self._recorder is None:
            self._recorder = _Recorder((frames.shape[2], frames.shape[1]), self.fps, self.audio_source, self.timed)
        self._recorder.write(frames, times)

    def _queue_jpegs(self, encoded, times, captures, complete=True):
        with self._condition:
            ready = time.perf_counter()
            for jpeg, t, captured in zip(encoded, times, captures or [None] * len(encoded)):
                due = ready
                if self._frame_interval is not None:
                    due = max(ready, self._next_frame)
                    self._next_frame = due + self._frame_interval
                self._jpegs.append((t, jpeg, captured, due))
                self._bytes += len(jpeg)
            if complete:
                self._frame_interval = None
                self._encoded_chunks += 1
                self._bursts.append((ready, times[-1] + 1.0 / self.fps))
                while ready - self._bursts[0][0] > PACE_SECONDS:
                    self._bursts.popleft()
            while len(self._jpegs) > self._kept or self._bytes > LIVE_BUFFER_BYTES and len(self._jpegs) > 8:
                self._bytes -= len(self._jpegs.popleft()[1])
                self._first_index += 1
            self._condition.notify_all()

    @property
    def frames_published(self):
        return self._published

    def start_chunk(self, times, count, source_fps):
        """One camera update can arrive as many single frames or interpolated pairs."""
        self._chunk_left = count
        self._chunk_interval = self._camera_interval(times, source_fps)
        if self.stats is not None:
            self.stats.start_chunk(times, count, source_fps)

    def _camera_interval(self, times, source_fps):
        # A slower sensor or edit already widened the sample spacing. Spread
        # the generated frames over that time too, even for one-frame emits.
        # Do not replay a long stall or startup pause at the viewer.
        stretch = (times[-1] - times[0]) * source_fps / (len(times) - 1) if len(times) > 1 else 1.
        return min(2., max(1., stretch)) / self.fps

    def wait_for_chunk(self, count):
        """Check periodically for cancellation and upstream errors while the preview catches up."""
        with self._condition:
            if self._error is not None:
                raise self._error
            return self._condition.wait_for(lambda: self._encoded_chunks >= count, timeout=0.05)

    def publish(self, frames, times=None, captures=None):
        """frames: (count, height, width, 3) uint8 in RAM; times: their times in seconds (by default, fps apart after the previous ones);
        captures: when their source frames were captured (time.perf_counter, a camera's: the stats' latency), if known."""
        if self._error is not None:
            raise self._error
        if times is None:
            times = [(self._published + index) / self.fps for index in range(len(frames))]
        if self.first_image is None:  # the gallery item's picture (its thumbnail while the stream plays)
            self.first_image = Image.fromarray(frames[0])
            os.makedirs(os.path.dirname(self.gallery_file), exist_ok=True)
            self.first_image.save(self.gallery_file, format="JPEG", quality=self.quality)
        self._published += len(frames)
        if self.on_publish is not None:
            self.on_publish(times)
        if self.on_pixels is not None:
            self.on_pixels(frames, times)
        lines = None
        if self.stats is not None:
            self.stats.publish(list(times), captures)
            lines = self.stats.lines((frames.shape[2], frames.shape[1]))
        interval = None
        if self._chunk_left:
            interval = self._chunk_interval
            self._chunk_left -= len(frames)
        elif captures is not None:
            interval = self._camera_interval(times, self.fps)
        self._work.put((frames, list(times), captures, lines, self._chunk_left, interval))

    def publish_still(self, jpeg, times):
        """A picture already encoded, shown at each of these times (a stream that is not recorded)."""
        if self.on_publish is not None:
            self.on_publish(times)
        self._published += len(times)
        self._queue_jpegs([jpeg] * len(times), times, None)

    def add_references(self, images):
        """Reference images a viewer adds (PIL) -> their positions in reference_images (from 1)."""
        with self._condition:
            start = len(self.reference_images)
            self.reference_images += list(images)
        return list(range(start + 1, start + 1 + len(images)))

    def instruct(self, instructions):
        """A viewer's instructions ([{"text", "seconds", "refs": positions in reference_images from 1}]): the model takes them at its next chunk."""
        with self._condition:
            self._instructions.append(instructions)

    def take_instructions(self):
        """The instructions sent since the last call, the newest batch last (a list of batches; each batch, one viewer's Send)."""
        with self._condition:
            batches, self._instructions = self._instructions, []
        if batches and self.on_take is not None:
            self.on_take(batches)
        return batches

    @property
    def instructions_waiting(self):
        """Whether instructions were sent since the last take_instructions() (a model running two chunks together waits for them first)."""
        with self._condition:
            return bool(self._instructions)

    def pace(self):
        """(when its frames were ready, the video time they reach) of the publishes of the last PACE_SECONDS."""
        with self._condition:
            return list(self._bursts)

    def preview(self, *, poster=None):
        """Announce the stream to the gallery. An optional poster lets the UI
        open its viewer before the live microphone starts. It is never streamed or recorded."""
        if poster is not None and self.first_image is None:
            os.makedirs(os.path.dirname(self.gallery_file), exist_ok=True)
            poster.save(self.gallery_file, format="JPEG", quality=self.quality)
        return StreamPreview(self.first_image if self.first_image is not None else poster, b"", self.url, self.gallery_file)

    def frames(self, start=None):
        """(time, JPEG, capture time or None, when ready to send) frames from index start (by default the newest: a viewer joins live; the
        first one of a video of known length, kept for its viewers; the oldest kept when start is behind), waiting for new ones; ends with
        the stream."""
        with self._condition:
            if start is None and self.duration is None:
                start = max(self._first_index, self._first_index + len(self._jpegs) - 1)
            index = start or 0
            self._viewers += 1
        try:
            while True:
                with self._condition:
                    while index >= self._first_index + len(self._jpegs) and not self._ended:
                        self._condition.wait(1.0)
                    if index >= self._first_index + len(self._jpegs):
                        return
                    index = max(index, self._first_index)
                    frame = self._jpegs[index - self._first_index]
                yield frame
                index += 1
        finally:
            with self._condition:
                self._viewers -= 1
                self._condition.notify_all()

    def close(self, keep=True):
        """Ends the stream: the viewers get its last frames, the recording (with the source's soundtrack) is finished and its path returned
        (None when keep is False or nothing was published). A kept recording takes the place of the stream's gallery item (gallery_file): a
        video of known length waits for its viewers to show its last frames first (they play behind the model by their playout delay, and
        further behind when the model is faster than real time), at most for its length."""
        self._work.put(None)
        self._worker.join()
        with self._condition:
            self._ended = True
            self._condition.notify_all()
        with _streams_lock:
            _streams.pop(self.id, None)
        path = None
        try:
            path = None if self._recorder is None else self._recorder.close(keep and self._error is None)
            if self._error is not None:
                raise self._error
            if path is not None and self.duration is not None:
                deadline = time.perf_counter() + self.kept_seconds
                with self._condition:
                    while self._viewers and (left := deadline - time.perf_counter()) > 0:
                        self._condition.wait(left)
        finally:
            if path is None and os.path.isfile(self.gallery_file):
                os.remove(self.gallery_file)  # the gallery drops the item (its file is gone) at its next refresh
            elif path is not None:
                _gallery_files[path] = self.gallery_file
        return path


def gallery_file(recording):
    """The gallery item of the live stream that made this recording (WanGP lists the recording in its place), None for other videos."""
    return _gallery_files.pop(recording, None) if recording is not None else None


def is_gallery_item(path):
    """Whether a gallery entry is a live stream's item (a placeholder the recording replaces at the end): workspaces never copy it."""
    return isinstance(path, str) and _LIVE_NAME.search(path) is not None


def forget_gallery_items(gallery):
    """Removes the live items of a gallery (file list, settings list): an edit aborted while it streamed leaves nothing in it."""
    file_list, settings_list = gallery
    for index in reversed(range(len(file_list))):
        if isinstance(file_list[index], str) and _LIVE_NAME.search(file_list[index]):
            del file_list[index], settings_list[index]


CATCH_UP = 0.25  # how much faster than real time a camera stream's viewer plays while it catches up with a delay that went down
LEAD = 0.5  # the playout delay of a stream's viewer while the model's pace is not known yet: about one chunk of a model
LATE = 0.25  # a frame due this long ago: the model stalled, the viewer waits for its playout delay again
PACE_SECONDS = 4.0  # the model's pace is measured over its last seconds of frames
LEAD_MARGIN = 0.1  # beyond what the pace needs: the jitter of a chunk's encoding and sending
HORIZON = 3.0  # the video seconds a viewer's playout delay covers until the model's pace is steady (_playout_delay)
STEADY = 0.2  # the model's pace is steady when it changed less than this between two stalls
LIVE_BUFFER_BYTES = 768 << 20  # the JPEG frames a stream keeps for its viewers at most (a minute at 1080p)


def _playout_delay(stream, t, previous_rate):
    """(how long a viewer waits before playing on from frame time t, the model's pace) at a stream's start or after a stall: what the
    model would fall behind the viewer over the coming video at the pace of its last publishes (stream.pace()), and their jitter (two chunks
    at once, a slower chunk), plus LEAD_MARGIN; LEAD until three publishes give the pace. The coming video is HORIZON seconds, or the rest
    of a video of known length once the pace is steady (about the one measured at the previous stall, previous_rate): the first chunks are
    slower (warmup, graph capture), a delay for the whole video measured on them would wait far longer than needed. If making the rest, 10 s,
    takes 15 s, the viewer waits 5 s and plays it without a stall. Capped by the frames kept."""
    bursts = stream.pace()
    if len(bursts) < 3:
        return LEAD, None
    (first_ready, first_end), (last_ready, last_end) = bursts[0], bursts[-1]
    rate = (last_end - first_end) / max(last_ready - first_ready, 1e-3)  # video seconds made per second
    lateness = [ready - first_ready - (end - first_end) / rate for ready, end in bursts]
    steady = stream.duration is not None and previous_rate is not None and abs(rate / previous_rate - 1) < STEADY
    end = stream.duration if steady else t + HORIZON if stream.duration is None else min(t + HORIZON, stream.duration)
    behind = max(0.0, last_ready + (end - last_end) / rate - time.perf_counter() - (end - t))  # when the model reaches end, when the viewer would
    return min(behind + max(lateness) - min(lateness) + LEAD_MARGIN, stream.kept_seconds - 1.0), rate


def _paced(stream, times=False):
    """The JPEG frames of a stream for one viewer, paced by their times: frames published in bursts (a chunk at a time) are shown one after
    the other after a playout delay (_playout_delay), waited for again when the model stalls; a viewer that falls behind jumps to the oldest
    frame kept. A camera's frames (capture times known) are sent at their time plus a playout delay: the largest lateness (when it was ready less its
    time) of the frames ready in the second before it, so that a chunk's frames, ready at once, are spread over the time they cover. The
    delay follows the stream down: after a slow chunk (the first ones take seconds) the viewer plays CATCH_UP faster until its frames are
    as late as they come, and a jump in the times (frames skipped) is not waited for. Sending each frame a frame's time after the previous
    one instead kept every delay for the rest of the edit (the sleeps' late wake-ups added up): seconds of lag, and fewer frames than
    published at 60 fps."""
    clock, offset, lateness, last, previous, rate = None, None, deque(), 0.0, None, None
    for t, jpeg, captured, ready in stream.frames():
        if times and stream.viewer_paces and captured is None:
            yield t, jpeg
            continue
        now = time.perf_counter()
        if captured is not None and stream.camera_preview is not None:
            delay = ready - now
        elif captured is not None:
            if previous is not None and t - previous > 0.5:  # a jump in the times (frames skipped): not waited for
                offset -= t - previous
                lateness.clear()
            previous = t
            lateness.append((ready, ready - t))
            while lateness[0][0] < ready - 1.0:
                lateness.popleft()
            target = max(late for _, late in lateness)
            offset = target if offset is None or target > offset else max(target, offset - CATCH_UP * (now - last))
            last, delay = now, t + offset - now
        else:
            if clock is None or now - (clock + t) > LATE:
                wait, rate = _playout_delay(stream, t, rate)
                clock = now - t + wait
            delay = clock + t - now
        if delay > 0:
            time.sleep(delay)
        if captured is not None and stream.stats is not None:
            stream.stats.sent(captured)
        yield (t, jpeg) if times else jpeg


def _multipart(jpegs):
    for jpeg in jpegs:
        yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"


def _thumbnail(image, size=160):
    """A small JPEG data URL of a reference image, for the live controls panel."""
    import base64
    image = image.convert("RGB").copy()
    image.thumbnail((size, size))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _data_url_image(url):
    """An image a viewer adds (a data URL from the live controls panel), at most 4096 pixels a side."""
    import base64
    header, _, data = str(url).partition(",")
    if not header.startswith("data:image/") or ";base64" not in header:
        raise ValueError
    image = Image.open(io.BytesIO(base64.b64decode(data, validate=True)))
    if max(image.size) > 4096:
        raise ValueError
    return image.convert("RGB")


def install_gradio_routes():
    """Adds the stream routes to the Gradio app (behind its login, as WanGP's other routes), before the app is created: WebSockets for the
    pages (shared/gradio/live_media.js: an HTTP stream would hold one of the 6 connections Chrome shares between all the pages of a server),
    MJPEG for other clients (StreamPreview's HTML)."""
    global _installed
    if _installed:
        return
    from fastapi import Depends, HTTPException, Request, WebSocket
    from fastapi.responses import FileResponse, StreamingResponse
    from gradio.routes import API_PREFIX, App
    from starlette.concurrency import run_in_threadpool
    from shared.utils.fastapi_routes import iter_app_routes

    original = App.create_app

    def create_app(*args, **kwargs):
        app = original(*args, **kwargs)
        login_check = next(route.endpoint for route in iter_app_routes(app) if getattr(route, "path", None) == f"{API_PREFIX}/login_check")

        def signed_in(socket):  # Gradio's login, read from the socket's cookies as login_check reads a request's
            if app.auth is None and app.auth_dependency is None:
                return True
            if app.auth_dependency is not None:
                return app.auth_dependency(socket) is not None
            token = socket.cookies.get(f"access-token-{app.cookie_id}") or socket.cookies.get(f"access-token-unsecure-{app.cookie_id}")
            return app.tokens.get(token) is not None

        async def send_frames(socket, frames, pictures=True):
            """Each JPEG of the frames generator as a binary message (after a text message with its time, for (time, JPEG) frames; pictures False:
            the times alone), until it ends or the page leaves."""
            if not signed_in(socket):
                await socket.close(code=1008)
                return
            await socket.accept()
            try:
                while (frame := await run_in_threadpool(next, frames, None)) is not None:
                    if isinstance(frame, tuple):
                        await socket.send_text(f'{{"t": {frame[0]:.4f}}}')
                        if not pictures:
                            continue
                        frame = frame[1]
                    await socket.send_bytes(frame)
                await socket.close()
            except Exception:  # the page closed the socket
                pass
            finally:
                frames.close()

        def live_stream(stream_id):
            with _streams_lock:
                return _streams.get(stream_id)

        def obs_source():
            with _streams_lock:
                return next((s for s in reversed(_streams.values()) if isinstance(s.timed, CameraAudio)
                             and s.timed.obs_delay is not None), None)

        from .live_obs import install_obs_routes
        install_obs_routes(app, API_PREFIX, login_check, signed_in, obs_source, send_frames)

        @app.get(f"{API_PREFIX}/wangp_stream/{{stream_id}}", dependencies=[Depends(login_check)])
        def stream_route(stream_id: str):
            stream = live_stream(stream_id)
            if stream is None:
                raise HTTPException(status_code=404, detail="This live stream has ended")
            return StreamingResponse(_multipart(_paced(stream)), media_type="multipart/x-mixed-replace; boundary=frame", headers={"Cache-Control": "no-store"})

        @app.websocket(f"{API_PREFIX}/wangp_stream_ws/{{stream_id}}")
        async def stream_socket(socket: WebSocket, stream_id: str):
            stream = live_stream(stream_id)
            if stream is None:  # ended: the page keeps the picture it has
                await socket.close()
                return
            # times=1: a page that plays its own audio; pictures=0: one that draws the sound in their place and only needs their clock
            await send_frames(socket, _paced(stream, times=stream.listen is not None or socket.query_params.get("times") == "1"), socket.query_params.get("pictures") != "0")

        @app.get(f"{API_PREFIX}/wangp_live_controls/{{stream_id}}", dependencies=[Depends(login_check)])
        def controls_route(stream_id: str):
            """The live controls of a stream ({} when it has none): its instructions panel and the thumbnails of the reference images they can
            pick, the audio its live view plays."""
            stream = live_stream(stream_id)
            if stream is None or not (stream.controls or stream.listen):
                return {}
            with stream._condition:
                images = list(stream.reference_images) if stream.controls else []
            listen = None if stream.listen is None else {"url": f"{API_PREFIX}/wangp_live_audio/{stream_id}", "offset": stream.listen[1]}
            return {"controls": stream.controls or {}, "references": [_thumbnail(image) for image in images], "audio": listen}

        @app.get(f"{API_PREFIX}/wangp_live_audio/{{stream_id}}", dependencies=[Depends(login_check)])
        def audio_route(stream_id: str):
            stream = live_stream(stream_id)
            if stream is None or stream.listen is None or not os.path.isfile(stream.listen[0]):
                raise HTTPException(status_code=404, detail="This live stream has ended or plays no audio")
            return FileResponse(stream.listen[0], media_type="audio/wav", headers={"Cache-Control": "no-store"})

        @app.post(f"{API_PREFIX}/wangp_live_instruct/{{stream_id}}", dependencies=[Depends(login_check)])
        async def instruct_route(stream_id: str, request: Request):
            """{"instructions": [{"text", "seconds", "refs": [positions from 1]}], "images": [data URLs]}: the new images become the next
            reference positions (the instructions name them with negative positions: -1 the first new image)."""
            stream = live_stream(stream_id)
            if stream is None or not stream.controls:
                raise HTTPException(status_code=404, detail="This live stream has ended or takes no instructions")
            body = await request.json()
            try:
                images = [_data_url_image(url) for url in body.get("images", [])]
                limits = stream.controls["instructions"]
                instructions = []
                for item in body["instructions"]:
                    text, seconds = str(item.get("text", "")).strip(), float(item.get("seconds", limits["seconds"]["default"]))
                    refs = [int(ref) for ref in item.get("refs", [])]
                    if not text or not limits["seconds"]["min"] <= seconds <= limits["seconds"]["max"] or len(refs) > limits.get("max_references", 0):
                        raise ValueError
                    instructions.append({"text": text, "seconds": seconds, "refs": refs})
            except (KeyError, TypeError, ValueError):
                raise HTTPException(status_code=400, detail="Invalid instructions")
            if not instructions:
                raise HTTPException(status_code=400, detail="No instruction")
            available = len(stream.reference_images)
            if any(not (1 <= ref <= available or -len(images) <= ref <= -1) for item in instructions for ref in item["refs"]):
                raise HTTPException(status_code=400, detail="Unknown reference image")
            new = stream.add_references(images)
            for item in instructions:
                item["refs"] = [new[-ref - 1] if ref < 0 else ref for ref in item["refs"]]
            stream.instruct(instructions)
            return {"accepted": len(instructions), "references": new}

        @app.websocket(f"{API_PREFIX}/wangp_camera_ws/{{key}}")
        async def camera_socket(socket: WebSocket, key: str):
            device = _preview_keys.get(key)
            if device is None:
                await socket.close()
                return
            await send_frames(socket, camera_frames(device))
        return app

    App.create_app = staticmethod(create_app)
    _installed = True
