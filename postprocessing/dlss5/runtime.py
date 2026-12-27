from __future__ import annotations

import collections
import argparse
import hashlib
import json
import math
import os
import platform
import re
import struct
import subprocess
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache, partial
from pathlib import Path

import cv2
import numpy as np
import torch
from mmgp import offload
from shared.utils import offload_registry
from shared.utils.media_control import controlled_model_loading, loading_callback, checkpoint_modules


RUNTIME = Path(__file__).resolve().parents[2] / "dlss5"
HOST_DIR = RUNTIME / "host"
DLSS_DIR = RUNTIME / "dlss"
DLSSG_DIR = RUNTIME / "dlssg"
USE_DEPTH_GUIDE = True
DEPTH_MODEL_VARIANT = "vitl"
LEGACY_NR_WORKER = HOST_DIR / "nvngx.dll"
DEPTH_NR_WORKER = HOST_DIR / "nr-depth-worker.exe"
NR_WORKER = DEPTH_NR_WORKER if USE_DEPTH_GUIDE else LEGACY_NR_WORKER
DLSSG_LINUX = sys.platform == "linux"
NR_WSL = DLSSG_LINUX and "microsoft" in platform.release().lower()
DLSSG_WORKER = DLSSG_DIR / ("dlssg-worker" if DLSSG_LINUX else "dlssg-worker.exe")

NR_FILES = (
    HOST_DIR / "dxgi.dll",
    HOST_DIR / "renodx-dlss5.addon64",
    HOST_DIR / "nvngx_dlssnr.dll",
    DLSS_DIR / "nvngx_dlss.dll",
    NR_WORKER,
)
DLSSG_FILES = (DLSSG_DIR / ("libnvidia-ngx-dlssg.so.310.9.16" if DLSSG_LINUX else "nvngx_dlssg.dll"), DLSSG_WORKER)

NR_MODES = {
    1.0: ("DLAA", 5),
    1.5: ("Quality", 2),
    1.724: ("Balanced", 1),
    2.0: ("Performance", 0),
    3.0: ("Ultra Performance", 3),
}

DEPTH_RESOLUTION_DIVISORS = {"full": 1, "half": 2, "quarter": 4}
MOTION_VECTOR_METHODS = ("original", "standard", "raft")
RAFT_ITERATIONS = 20
_RAFT_MODELS = {}
_DEPTH_MODELS = {}
_GUIDE_OFFLOADS = {}
_POSTPROCESSOR_CONFIG = {}


def configure_depth_estimator(server_config):
    global DEPTH_MODEL_VARIANT, _POSTPROCESSOR_CONFIG
    DEPTH_MODEL_VARIANT = server_config.get("depth_anything_v2_variant", "vitl")
    _POSTPROCESSOR_CONFIG = server_config


def _offload_guide_model(name, model):
    from postprocessing.memory import configure

    kwargs = {}
    profile = configure(kwargs, _POSTPROCESSOR_CONFIG)
    offloadobj = offload.profile({"model": model}, loading_callback=loading_callback(), profile_no=profile, quantizeTransformer=False, convertWeightsFloatTo=None, pinnedMemory=False, verboseLevel=-1, **kwargs)
    _GUIDE_OFFLOADS[name] = offloadobj
    offload_registry.register_offloadobj(name, offloadobj, release_flow_model)


@controlled_model_loading
def _raft_model(device: torch.device):
    key = str(device)
    if key not in _RAFT_MODELS:
        from preprocessing.raft.raft import RAFT
        from shared.utils import files_locator as fl

        model = RAFT(argparse.Namespace(small=False, mixed_precision=False, alternate_corr=False))
        weights = torch.load(fl.locate_file("flow/raft-things.pth"), map_location="cpu", weights_only=True)
        model.load_state_dict({name.removeprefix("module."): value for name, value in weights.items()})
        model.eval()
        if device.type == "cuda":
            _offload_guide_model("DLSS Motion Vectors", model)
        _RAFT_MODELS[key] = model
    return _RAFT_MODELS[key]


def release_flow_model():
    _close_idle_streams()
    for name, offloadobj in _GUIDE_OFFLOADS.items():
        offload_registry.unregister_offloadobj(name, offloadobj)
        offloadobj.release()
    _GUIDE_OFFLOADS.clear()
    for annotator in _DEPTH_MODELS.values():
        if hasattr(annotator, "close"):
            annotator.close()
        else:
            annotator.model.to("cpu")
    _DEPTH_MODELS.clear()
    _RAFT_MODELS.clear()


@controlled_model_loading
def _depth_model(device: torch.device):
    variant = DEPTH_MODEL_VARIANT
    key = (variant, str(device))
    if key not in _DEPTH_MODELS:
        from shared.utils import files_locator as fl

        if variant == "da3_metric_large":
            from preprocessing.depth_anything_v3.depth import DepthV3VideoAnnotator

            annotator = DepthV3VideoAnnotator({"PRETRAINED_MODEL": fl.locate_file("depth/depth_anything_v3_metric_large_bf16.safetensors"), "MODEL_NAME": "da3metric-large", "PROCESS_RES": 0, "CHUNK_SIZE": 1, "CHUNK_OVERLAP": 8}, device=torch.device("cpu"))
        else:
            from preprocessing.depth_anything_v2.depth import DepthV2Annotator, gpu_dtype

            filename = f"depth/depth_anything_v2_{variant}.pth"
            annotator = DepthV2Annotator({"PRETRAINED_MODEL": fl.locate_file(filename), "MODEL_VARIANT": variant}, device=torch.device("cpu"), dtype=gpu_dtype(device))
        if device.type == "cuda":
            _offload_guide_model(f"DLSS Depth ({variant})", annotator.model)
        _DEPTH_MODELS[key] = annotator
    return _DEPTH_MODELS[key]


def _missing(files: tuple[Path, ...]) -> list[Path]:
    return [path for path in files if not path.is_file()]


def _probe_dlssg() -> dict:
    if _missing(DLSSG_FILES) or (os.name != "nt" and not DLSSG_LINUX):
        return {}
    try:
        result = subprocess.run([str(DLSSG_WORKER), "--probe"], cwd=str(DLSSG_DIR), capture_output=True, text=True, timeout=15, check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        capabilities = json.loads(result.stdout.strip())
        return capabilities if isinstance(capabilities, dict) and "available" in capabilities else {}
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return {}


# The worker's probe (and nvidia-smi for the GPU series) take most of a second: started when this module loads, they run while WanGP
# goes on starting, and the UI that lists the DLSS choices reads their results.
_startup_probes = {}


def _start_probes():
    import concurrent.futures
    pool = concurrent.futures.ThreadPoolExecutor(2, thread_name_prefix="dlss_probe")
    _startup_probes.update(dlssg=pool.submit(_probe_dlssg), gpu_series=pool.submit(_read_gpu_series))
    pool.shutdown(wait=False)


@lru_cache(maxsize=1)
def dlssg_capabilities() -> dict:
    probe = _startup_probes.pop("dlssg", None)
    return _probe_dlssg() if probe is None else probe.result()


@lru_cache(maxsize=1)
def _gpu_series() -> int:
    probe = _startup_probes.pop("gpu_series", None)
    return _read_gpu_series() if probe is None else probe.result()


def _read_gpu_series() -> int:
    if os.name != "nt" and not NR_WSL:
        return 0
    try:
        result = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi" if NR_WSL else "nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=5, check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return 0
    series = [int(match.group(1)) for match in re.finditer(r"GeForce\s+RTX\s+(\d{2})\d{2}", result.stdout, re.IGNORECASE)]
    if not series:
        # Workstation / datacenter cards carry no GeForce tag (e.g. RTX PRO
        # 5000 Blackwell, RTX 5000 Ada, RTX A6000, L40S), so the GeForce-only
        # match above reads them as series 0 and they falsely report
        # "RTX 30+/40+ required". Tier them by architecture instead; GeForce
        # behavior is unchanged.
        up = result.stdout.upper()
        if any(k in up for k in ("PRO 6000", "PRO 5000", "PRO 4000", "B100", "B200", "GB100", "H100", "H200")):
            return 50
        if "ADA" in up or "L40" in up or " L4" in up:
            return 40
        if "RTX A" in up or any(k in up for k in (" A40", " A30", " A16", " A10", " A80")):
            return 30
        if "QUADRO" in up:
            return 20
        match = re.search(r"RTX\D*?(\d{2})\d{2}", up)
        if match:
            return int(match.group(1))
    return max(series, default=0)


def is_rtx_50_series() -> bool:
    return _gpu_series() == 50


@lru_cache(maxsize=1)
def _hags_enabled() -> bool | None:
    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers") as key:
            value, _kind = winreg.QueryValueEx(key, "HwSchMode")
        return {1: False, 2: True}.get(int(value))
    except (OSError, ValueError):
        return None


def unavailable_reason(*, temporal: bool) -> str:
    missing = _missing(DLSSG_FILES if temporal else NR_FILES)
    if missing:
        return f"missing {missing[0].name}"
    if temporal and DLSSG_LINUX:
        capabilities = dlssg_capabilities()
        if not capabilities:
            return "Linux DLSS Frame Generation probe failed (run dlss5/dlssg/dlssg-worker --probe)"
        return "" if capabilities["available"] else capabilities.get("reason", "NVIDIA Vulkan Frame Generation unavailable")
    if not temporal and NR_WSL:
        interop = Path("/proc/sys/fs/binfmt_misc/WSLInterop")
        if not interop.is_file() or not interop.read_text().startswith("enabled\n"):
            return "WSL Windows interoperability must be enabled for Neural Rendering"
    elif os.name != "nt":
        return "Windows 11 required"
    series = _gpu_series()
    minimum = 40 if temporal else 30
    if series < minimum:
        return f"RTX {minimum}+ required"
    if temporal:
        hags_enabled = _hags_enabled()
        if hags_enabled is False:
            return "HAGS disabled"
        capabilities = dlssg_capabilities()
        if capabilities and not capabilities["available"]:
            return "DLSS Frame Generation unavailable (check HAGS and NVIDIA driver)"
    return ""


def require_runtime(*, temporal: bool) -> None:
    reason = unavailable_reason(temporal=temporal)
    if reason:
        raise RuntimeError(f"DLSS {'Frame Generation' if temporal else 'Neural Rendering'} is unavailable: {reason}. See docs/DLSS5.md.")


def _read_exact(stream, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        block = stream.read(size - len(data))
        if not block:
            raise RuntimeError(f"DLSS worker closed after {len(data)} of {size} output bytes")
        data.extend(block)
    return bytes(data)


def _read_array(stream, shape: tuple[int, ...], output: np.ndarray | None = None) -> np.ndarray:
    output = np.empty(shape, dtype=np.uint8) if output is None else output
    view = memoryview(output).cast("B")
    offset = 0
    while offset < len(view):
        count = stream.readinto(view[offset:])
        if not count:
            raise RuntimeError(f"DLSS worker closed after {offset} of {len(view)} output bytes")
        offset += count
    return output


class Worker:
    def __init__(self, command: list[str], cwd: Path):
        self.logs: collections.deque[str] = collections.deque(maxlen=100)
        self.process = subprocess.Popen(command, cwd=str(cwd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._log_thread = threading.Thread(target=self._read_logs, daemon=True)
        self._log_thread.start()

    def _read_logs(self):
        assert self.process.stderr is not None
        for raw in iter(self.process.stderr.readline, b""):
            self.logs.append(raw.decode("utf-8", "replace").rstrip())

    def error(self) -> str:
        return "\n".join(self.logs)

    def read_exact(self, size: int, operation: str) -> bytes:
        assert self.process.stdout is not None
        try:
            return _read_exact(self.process.stdout, size)
        except (OSError, RuntimeError) as error:
            self.close(abort=True)
            code = self.process.returncode
            code_text = "unknown" if code is None else f"{code} (0x{code & 0xFFFFFFFF:08X})"
            details = self.error()
            if code is not None and (code & 0xFFFFFFFF) == 0xC0000135:
                details = f"Windows could not load a DLL dependency. Install the current DLSS 5 worker bundle.\n{details}".rstrip()
            elif not details:
                details = "The worker produced no diagnostic output. Reinstall the current DLSS 5 worker bundle and verify dlss5/host/ReShade.log."
            raise RuntimeError(f"{operation}: {Path(self.process.args[0]).name} exited before replying (exit code {code_text}).\n{details}") from error

    def close(self, *, abort: bool = False):
        process = self.process
        if process.poll() is None:
            try:
                if abort:
                    process.terminate()
                elif process.stdin and not process.stdin.closed:
                    process.stdin.close()
                process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
                process.wait(timeout=5)
        self._log_thread.join(timeout=1)
        if not abort and process.returncode:
            raise RuntimeError(f"DLSS worker exited with code {process.returncode}.\n{self.error()}")


def stream_motion(config, parameters):
    """Share the live motion policy between frame generation and rendering."""
    mode = config["motion_vector"]
    if mode == "original" and (parameters or {}).get("live_camera"):
        return "realtime"
    return mode


def _dis_flow(fast=False):
    if fast:
        return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setUseSpatialPropagation(True)
    flow.setFinestScale(1)
    return flow


_dis_flows = threading.local()  # a DIS estimator per thread (they are not shared between threads)
_guide_pool = None


def _pool() -> ThreadPoolExecutor:
    """The threads computing the motion of frame pairs (OpenCV releases the GIL) and preparing frames, shared by the sessions."""
    global _guide_pool
    if _guide_pool is None:
        _guide_pool = ThreadPoolExecutor(max_workers=max(2, min(8, (os.cpu_count() or 4) // 2)), thread_name_prefix="DLSS guides")
    return _guide_pool


def _done(result) -> Future:
    future = Future()
    future.set_result(result)
    return future


class FlowGuides:
    def __init__(self, width: int, height: int, motion_vector: str):
        self.width, self.height = width, height
        self.use_raft = motion_vector == "raft"
        self.fast = motion_vector == "realtime"
        scale = min(0.5, 640 / max(width, height)) if self.fast else min(1.0, 640 / width)
        self.flow_width = max(64, round(width * scale / 2) * 2)
        self.flow_height = max(64, round(height * scale / 2) * 2)
        self.previous = None
        self.zero = np.zeros((height, width, 2), dtype=np.float16)
        if self.use_raft:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.flow = _raft_model(self.device)
        else:
            self.flow = _dis_flow(self.fast)

    def _small(self, rgba: np.ndarray) -> np.ndarray:
        resized = rgba if rgba.shape[:2] == (self.flow_height, self.flow_width) else cv2.resize(rgba, (self.flow_width, self.flow_height), interpolation=cv2.INTER_AREA)
        return resized if self.use_raft else cv2.cvtColor(resized, cv2.COLOR_RGBA2GRAY)

    def _dis(self, current: np.ndarray, previous: np.ndarray) -> np.ndarray:
        # A thread can serve several sessions and motion presets in turn.
        key = "fast" if self.fast else "original"
        flow = getattr(_dis_flows, key, None)
        if flow is None:
            flow = _dis_flow(self.fast)
            setattr(_dis_flows, key, flow)
        return flow.calc(current, previous, None)

    def _pair(self, current: np.ndarray, previous: np.ndarray | None, estimate) -> tuple[np.ndarray, bool]:
        """The motion from previous to current (frames made by _small) and whether the history resets."""
        if previous is None:
            return self.zero, True
        score = float(np.mean(cv2.absdiff(current, previous))) / 255.0
        duplicate = score < 0.0005
        reset = score > 0.24
        if reset or duplicate:
            return self.zero, reset
        low_resolution_motion = estimate(current, previous)
        motion = low_resolution_motion
        if (self.width, self.height) != (self.flow_width, self.flow_height):
            motion = cv2.resize(motion, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            motion[..., 0] *= self.width / self.flow_width
            motion[..., 1] *= self.height / self.flow_height
        finite = np.isfinite(motion)
        if finite.all():
            return np.ascontiguousarray(motion, dtype=np.float16), False
        finite = finite.all(axis=2)
        motion[~finite] = 0
        reset = float(np.mean(finite)) < 0.98
        return (self.zero, reset) if reset else (np.ascontiguousarray(motion, dtype=np.float16), reset)

    def process_many(self, frames: list[np.ndarray]) -> list[tuple[np.ndarray, bool]]:
        """process() of consecutive frames: with DIS, the motion of their pairs computed in parallel threads (the same values)."""
        return [future.result() for future in self.start_many(frames)]

    def start_many(self, frames: list[np.ndarray]) -> list:
        """process_many() as futures, in order: with DIS each pair's motion is computed in a thread of its own, so that the first frames
        can go on while the next pairs are computed."""
        if self.use_raft:
            return [_done(self.process(frame)) for frame in frames]
        small = list(_pool().map(self._small, frames))
        previous = [self.previous] + small[:-1]
        self.previous = small[-1]
        return [_pool().submit(self._pair, current, before, self._dis) for current, before in zip(small, previous)]

    def _raft(self, current: np.ndarray) -> np.ndarray:
        from preprocessing.raft.utils.utils import InputPadder

        current_tensor = torch.from_numpy(current[..., :3]).permute(2, 0, 1).float().unsqueeze(0).to(self.device)
        previous_tensor = torch.from_numpy(self.previous[..., :3]).permute(2, 0, 1).float().unsqueeze(0).to(self.device)
        padder = InputPadder(current_tensor.shape)
        current_tensor, previous_tensor = padder.pad(current_tensor, previous_tensor)
        with torch.inference_mode(), checkpoint_modules(module for module in self.flow.modules() if not module._modules):
            _low, motion = self.flow(current_tensor, previous_tensor, iters=RAFT_ITERATIONS, test_mode=True)
        return padder.unpad(motion)[0].permute(1, 2, 0).cpu().numpy()

    def process(self, rgba: np.ndarray) -> tuple[np.ndarray, bool]:
        current = self._small(rgba)
        result = self._pair(current, self.previous, (lambda current, _previous: self._raft(current)) if self.use_raft else (lambda current, previous: self.flow.calc(current, previous, None)))
        self.previous = current
        return result


class DepthGuides:
    def __init__(self, width: int, height: int, depth_resolution: str):
        self.width, self.height = width, height
        divisor = DEPTH_RESOLUTION_DIVISORS[depth_resolution]
        self.inference_width = width // divisor
        self.inference_height = height // divisor
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.variant = DEPTH_MODEL_VARIANT
        self.estimator = _depth_model(self.device)
        self.low = self.high = None

    # (Depth Anything V2 runs in FP16 by batches bounded in VRAM: preprocessing.depth_anything_v2.depth.infer_frames; DLSS 5's frames with its
    # FP16 guide against its FP32 one: 53.5 dB, a few edge pixels apart, tests/avatar_plugin/dlss_depth_dtype.py)

    def _inference_frame(self, rgba: np.ndarray) -> np.ndarray:
        return rgba if (self.inference_width, self.inference_height) == (self.width, self.height) else cv2.resize(rgba, (self.inference_width, self.inference_height), interpolation=cv2.INTER_AREA)

    def process_many(self, frames: list[np.ndarray], resets: list[bool]) -> list[np.ndarray]:
        """process() of consecutive frames: Depth Anything V2 runs on batches of them (the same preprocessing; one pass instead of one per
        frame); the normalization follows the frames in order."""
        if self.variant == "da3_metric_large":
            return [self.process(frame, reset) for frame, reset in zip(frames, resets)]
        return [self._normalize(disparity, reset) for disparity, reset in zip(self.infer_many(frames), resets)]

    def infer_many(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """The disparities of frames (Depth Anything V2, by batches: infer_frames)."""
        from preprocessing.depth_anything_v2.depth import depth_input, infer_frames
        model, size = self.estimator.model, min(self.inference_width, self.inference_height)
        prepare = lambda rgba: depth_input(cv2.cvtColor(self._inference_frame(rgba), cv2.COLOR_RGBA2RGB) / 255.0, size)  # (CPU: uploaded on this thread's stream)
        with checkpoint_modules(module for module in model.modules() if not module._modules):
            return infer_frames(model, frames, prepare, self.inference_height, self.inference_width, map_function=_pool().map)

    def process(self, rgba: np.ndarray, reset: bool) -> np.ndarray:
        inference_frame = self._inference_frame(rgba)
        with checkpoint_modules(module for module in self.estimator.model.modules() if not module._modules):
            if self.variant == "da3_metric_large":
                from preprocessing.depth_anything_v3.depth import _run_da3_depth_prediction

                metric_depth = _run_da3_depth_prediction(self.estimator.model, inference_frame[None, ..., :3], self.inference_width, chunk_size=1)[0]
                disparity = 1.0 / np.maximum(metric_depth, 1e-6)
                del metric_depth
            else:  # (infer_image's preprocessing and output size, in the model's dtype)
                disparity = self.infer_many([rgba])[0]
        del inference_frame
        return self._normalize(disparity, reset)

    def _normalize(self, disparity: np.ndarray, reset: bool) -> np.ndarray:
        low, high = (float(value) for value in np.nanpercentile(disparity, (2, 98)))
        if reset or self.low is None:
            self.low, self.high = low, high
        else:
            self.low = 0.95 * self.low + 0.05 * low
            self.high = 0.95 * self.high + 0.05 * high
        disparity -= self.low
        disparity /= max(self.high - self.low, 1e-6)
        np.clip(disparity, 0, 1, out=disparity)
        depth = disparity
        if disparity.shape != (self.height, self.width):
            depth = cv2.resize(disparity, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            del disparity
        return np.ascontiguousarray(depth, dtype=np.float32)


def _sample_info(sample: torch.Tensor) -> tuple[torch.dtype, torch.device, int, int, int, int]:
    if sample.ndim != 4 or sample.shape[0] not in (3, 4):
        raise ValueError("DLSS expects a [3|4, frames, height, width] tensor")
    channels, frames, height, width = sample.shape
    if frames < 1:
        raise ValueError("DLSS requires at least one frame")
    return sample.dtype, sample.device, channels, frames, height, width


def _scaled_dimension(size: int, scale: float) -> int:
    return max(2, math.floor(size * scale / 2 + 0.5) * 2)


def _nr_canvas_size(width: int, height: int, scale: float) -> tuple[int, int, int, int, float]:
    """Align the RenoDX NR output texture width while preserving the requested crop."""
    target_width, target_height = _scaled_dimension(width, scale), _scaled_dimension(height, scale)
    if target_width % 64 == 0:
        return target_width, target_height, width, height, scale
    output_width = math.ceil(target_width / 64) * 64
    render_width = round(output_width * width / target_width)
    worker_scale = output_width / render_width
    render_height = height
    while _scaled_dimension(render_height, worker_scale) < target_height:
        render_height += 1
    return target_width, target_height, render_width, render_height, worker_scale


def validate_nr_dimensions(width: int, height: int, scale: float) -> str:
    _, _, render_width, render_height, worker_scale = _nr_canvas_size(width, height, scale)
    return NeuralRenderingSession.output_size_error(_scaled_dimension(render_width, worker_scale), _scaled_dimension(render_height, worker_scale), scale)


def _convert_frames(frames: np.ndarray, code: int) -> np.ndarray:
    """Pack or strip alpha in one OpenCV pass over a batch of uint8 frames."""
    data = frames.reshape(-1, *frames.shape[-2:])
    return cv2.cvtColor(data, code).reshape(*frames.shape[:3], -1)


def _frame_to_rgba(sample: torch.Tensor, index: int, width: int | None = None, height: int | None = None, *, clean_grid=False) -> np.ndarray:
    channels = sample.shape[0]
    frame = sample[:, index].detach()
    if frame.dtype != torch.uint8:
        frame = frame.add(1).mul(127.5).clamp(0, 255).to(torch.uint8)
    data = frame.to(device="cpu").permute(1, 2, 0).contiguous().numpy()
    if clean_grid:
        data = _StableDetail.remove_grid(data)
    source_height, source_width = data.shape[:2]
    width, height = width or source_width, height or source_height
    if (width, height) == (source_width, source_height):
        return data if channels == 4 else cv2.cvtColor(data, cv2.COLOR_RGB2RGBA)
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:source_height, :source_width, :channels] = data
    if channels == 3:
        rgba[..., 3] = 255
    if width > source_width:
        rgba[:source_height, source_width:] = rgba[:source_height, source_width - 1:source_width]
    if height > source_height:
        rgba[source_height:] = rgba[source_height - 1:source_height]
    return rgba


def _from_rgba_frames(data: np.ndarray, dtype: torch.dtype, device: torch.device, channels: int) -> torch.Tensor:
    output = torch.from_numpy(data).permute(3, 0, 1, 2)
    if channels == 3:
        output = output[:3]
    if device.type != "cpu":
        output = output.to(device=device)
    if dtype != torch.uint8:
        output = output.to(dtype=dtype).div_(127.5).sub_(1)
    return output


class NeuralRenderingSession(Worker):
    VIDEO_MAGIC = 0x34563544
    SETUP_MAGIC = 0x34505553
    DEPTH_VIDEO_MAGIC = 0x3144574E
    DEPTH_SETUP_MAGIC = 0x3152574E
    FRAME_MAGIC = 0x314D5246
    OUT_MAGIC = 0x3154554F
    # Released depth workers before v1.1.3 cap height at 4320 in both orientations.
    _FIXED_HEIGHT_WORKERS = {
        "092e2b7bf476022c59c85a4c11995f8e37109c083a069481e0d5bcbe122c0596",  # v1.0.0 and v1.1.0
        "1af14d9443ec13b717c41c4e64020b8af81322b027985761c417c3bb37381c19",  # v1.1.1
        "0d267c770ed74dfafea26cb5cb14146ef6320f26b3e0b576cd42cbdc7f2cb1f1",  # v1.1.2
    }

    @classmethod
    def output_size_error(cls, output_width, output_height, requested_scale):
        canvas = f"DLSS 5 Neural Rendering at x{requested_scale:g} needs a {output_width}x{output_height} output canvas including alignment padding."
        if max(output_width, output_height) > 7680 or min(output_width, output_height) > 4320:
            return (
                f"{canvas} The maximum is 7680 pixels on the long edge and 4320 on the short edge. "
                "Reduce the scale or resize the source."
            )
        if USE_DEPTH_GUIDE and output_height > 4320:
            if hashlib.sha256(NR_WORKER.read_bytes()).hexdigest() in cls._FIXED_HEIGHT_WORKERS:
                return (
                    f"{canvas} The installed worker supports up to 4320 pixels in height. "
                    "Install DLSS worker bundle v1.1.3 or newer for this portrait size, or reduce the output height."
                )
        return ""

    def __init__(self, width: int, height: int, frames: int, scale: float, intensity: float = 1.0, quality_scale: float | None = None):
        output_width = _scaled_dimension(width, scale)
        output_height = _scaled_dimension(height, scale)
        requested_scale = scale if quality_scale is None else quality_scale
        error = self.output_size_error(output_width, output_height, requested_scale)
        if error:
            raise ValueError(error)
        intensity = max(0.0, min(2.0, float(intensity)))
        command = [str(NR_WORKER), "--nr-intensity", f"{intensity:.4f}", "--wangp-video"] if USE_DEPTH_GUIDE else [str(NR_WORKER), "--video"]
        super().__init__(command, HOST_DIR)
        self.output_width, self.output_height = output_width, output_height
        assert self.process.stdin is not None and self.process.stdout is not None
        if USE_DEPTH_GUIDE:
            self.process.stdin.write(struct.pack("<10I", self.DEPTH_VIDEO_MAGIC, width, height, output_width, output_height, frames, 0, 60, 0, 0))
        else:
            _name, perf_quality = NR_MODES[requested_scale]
            self.process.stdin.write(struct.pack("<14I4f", self.VIDEO_MAGIC, width, height, output_width, output_height, 0, frames, perf_quality, 0, 0, 0, 0, 0, 0, intensity, 1.0, 1.0, -1.0))
        self.process.stdin.flush()
        setup_operation = f"DLSS Neural Rendering setup ({width}x{height} render canvas, {output_width}x{output_height} output)"
        if USE_DEPTH_GUIDE:
            response = struct.unpack("<6I", self.read_exact(struct.calcsize("<6I"), setup_operation))
            if response[0] != self.DEPTH_SETUP_MAGIC or response[1]:
                self.close(abort=True)
                raise RuntimeError(f"DLSS Neural Rendering depth setup failed (NGX 0x{response[1]:08X}).\n{self.error()}")
            self.render_width, self.render_height = response[2], response[3]
            negotiated_output = response[4], response[5]
        else:
            response = struct.unpack("<12I", self.read_exact(struct.calcsize("<12I"), setup_operation))
            if response[0] != self.SETUP_MAGIC or not response[1]:
                self.close(abort=True)
                raise RuntimeError(f"DLSS Neural Rendering setup failed (NGX 0x{response[2]:08X}).\n{self.error()}")
            self.render_width, self.render_height = response[3], response[4]
            negotiated_output = response[5], response[6]
        if negotiated_output != (output_width, output_height):
            self.close(abort=True)
            raise RuntimeError("DLSS worker negotiated unexpected output dimensions")

    def process_frame(self, index: int, rgba: np.ndarray, motion: np.ndarray, reset: bool, output: np.ndarray | None = None, *, depth: np.ndarray | None = None) -> np.ndarray:
        self.send_frame(index, rgba, motion, reset, depth=depth)
        return self.receive_frame(index, output)

    def send_frame(self, index: int, rgba: np.ndarray, motion: np.ndarray, reset: bool, *, depth: np.ndarray | None = None):
        """A frame and its guides to the worker (its output read by receive_frame: frames may be sent ahead, the worker reading them in
        order)."""
        assert self.process.stdin is not None
        self.process.stdin.write(struct.pack("<4Iq", self.FRAME_MAGIC, index, int(reset), 0, index))
        self.process.stdin.write(memoryview(np.ascontiguousarray(rgba, dtype=np.uint8)).cast("B"))
        self.process.stdin.write(memoryview(np.ascontiguousarray(motion, dtype=np.float16)).cast("B"))
        if USE_DEPTH_GUIDE:
            if depth is None:
                raise ValueError("DLSS Neural Rendering depth mode requires a depth guide")
            self.process.stdin.write(memoryview(np.ascontiguousarray(depth, dtype=np.float32)).cast("B"))
        self.process.stdin.flush()

    def receive_frame(self, index: int, output: np.ndarray | None = None) -> np.ndarray:
        assert self.process.stdout is not None
        magic, out_index, ok, byte_count, ngx_result, _pts = struct.unpack("<5Iq", self.read_exact(struct.calcsize("<5Iq"), f"DLSS Neural Rendering frame {index}"))
        expected = self.output_width * self.output_height * 4
        if magic != self.OUT_MAGIC or out_index != index or not ok or byte_count != expected or ngx_result != 1:
            raise RuntimeError(f"DLSS Neural Rendering failed on frame {index} (NGX 0x{ngx_result:08X}).\n{self.error()}")
        return _read_array(self.process.stdout, (self.output_height, self.output_width, 4), output)


IDLE_STREAM_SECONDS = 30  # a finished call's worker stays set up this long for the next call of the same kind (a chunked video's next chunk)
_idle_streams = {}  # kind ("nr" / "fg") -> (key, stream, timer)
_idle_lock = threading.Lock()


def _take_idle_stream(key):
    """The idle stream of an earlier call with the same key, restarted (None when there is none); an idle stream of another key closed."""
    with _idle_lock:
        entry = _idle_streams.pop(key[0], None)
    if entry is None:
        return None
    entry[2].cancel()
    if entry[0] == key and not entry[1].closed:
        entry[1].restart()
        return entry[1]
    entry[1].close(abort=True)
    return None


def _keep_idle_stream(key, stream):
    timer = threading.Timer(IDLE_STREAM_SECONDS, _close_idle_stream, (key[0], stream))
    timer.daemon = True
    with _idle_lock:
        previous = _idle_streams.pop(key[0], None)
        _idle_streams[key[0]] = (key, stream, timer)
    if previous is not None:
        previous[2].cancel()
        previous[1].close(abort=True)
    timer.start()


def _is_idle(stream) -> bool:
    with _idle_lock:
        return any(entry[1] is stream for entry in _idle_streams.values())


def _close_idle_stream(kind, stream):
    with _idle_lock:
        entry = _idle_streams.get(kind)
        if entry is None or entry[1] is not stream:
            return
        del _idle_streams[kind]
    stream.close(abort=True)


def _close_idle_streams():
    with _idle_lock:
        entries = list(_idle_streams.values())
        _idle_streams.clear()
    for _key, stream, timer in entries:
        timer.cancel()
        stream.close(abort=True)


class _StableDetail:
    """Reduce decoder grids before enlargement and stationary shimmer afterwards."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.source = self.previous = None

    @staticmethod
    def remove_grid(source):
        # A two- or four-pixel pattern in the decoded RGB would be enlarged along
        # with the features. Estimate the recurring part of the detail separately
        # at each position in a 4x4 cell, before padding or estimating motion.
        height, width = source.shape[:2]
        if height < 44 or width < 44 or height % 4 or width % 4:
            return source
        rgb = source[..., :3].astype(np.float32)
        detail = cv2.GaussianBlur(rgb, (5, 5), 1.)
        cv2.subtract(rgb, detail, dst=detail)
        # Strong edges should neither determine the estimate nor be softened.
        quiet = cv2.inRange(detail, (-8.,) * 3, (8.,) * 3)
        np.clip(detail, -3., 3., out=detail)
        detail = cv2.copyTo(detail, quiet)
        for row in range(4):
            # The 12 channels are four consecutive RGB pixels. Average each
            # channel only with pixels a multiple of four rows and columns away.
            lattice = detail[row::4].reshape(height // 4, width // 4, 12)
            cv2.boxFilter(lattice, -1, (11, 11), dst=lattice)
        # Compensate for the part of the pattern retained by the Gaussian.
        detail *= 1.3
        corrected = source[..., :3].copy()
        cv2.subtract(rgb, detail, dst=corrected, mask=quiet, dtype=cv2.CV_8U)
        if source.shape[2] == 3:
            return corrected
        result = source.copy()
        result[..., :3] = corrected
        return result

    def apply(self, source, frame, reset):
        if self.previous is not None and not reset:
            # Compare the source as well as the render. Expand moving regions by one native
            # pixel to leave the outline of the mouth, eyes and other moving detail alone.
            low, high = (0, 0, 0, 0), (6, 6, 6, 255)
            still = cv2.inRange(cv2.absdiff(source, self.source), low, high)
            cv2.erode(still, None, dst=still)
            still = cv2.resize(still, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
            close = cv2.inRange(cv2.absdiff(frame, self.previous), low, high)
            cv2.bitwise_and(still, close, dst=still)
            # Limit any correction to five levels out of 255, even after a long static shot.
            cv2.copyTo(cv2.addWeighted(self.previous, .78, frame, .22, 0.), still, frame)
        if self.previous is None:
            # Keep one frame, even when source is a view into an entire input batch.
            self.source = source.copy()
            self.previous = frame.copy()
        else:
            np.copyto(self.source, source)
            np.copyto(self.previous, frame)


class OpeningNeuralRenderStream:
    """Open a live, CPU-guided worker while the model prepares its first frames.
    The existing upsampling queue waits for it before processing frame zero."""
    frame_multiplier = 1

    def __init__(self, width, height, scale, **options):
        self.output_width, self.output_height = _nr_canvas_size(width, height, scale)[:2]
        self.closed = False
        self.opening = _pool().submit(NeuralRenderStream, width, height, scale, **options)

    def warmup(self):
        # This path has no depth model. Check failures already available.
        if self.opening.done():
            self.opening.result()

    def process_frames(self, frames, emit=None):
        return self.opening.result().process_frames(frames, emit=emit)

    def restart(self):
        self.opening.result().restart()

    def release(self):
        if self.closed:
            return
        self.closed = True
        if not self.opening.cancel() and self.opening.exception() is None:
            self.opening.result().release()


class NeuralRenderStream:
    """A DLSS 5 Neural Rendering session for frames that come a chunk at a time (a video, a live generation): the worker set up once, the
    motion and depth guides keeping their history from one chunk to the next. Each chunk: the motion of its frame pairs in parallel
    threads while the depth model runs on batches of its frames, then the frames sent to the worker by a thread while their outputs are
    read (the worker renders one while the next arrives). frames: the frames of a stream of known length (None: open-ended, the worker
    stopped when the stream closes). estimate_depth=False gives the depth worker a flat guide instead of the depth model's: on a talking
    avatar, its frames then differ by a 1-2 pixel line along moving silhouettes (47 dB over 10 s), for no depth model in VRAM and ~40 ms
    less GPU time a chunk of 12 frames at 384x640 (tests/avatar_plugin/dlss_depth_dtype.py)."""
    OPEN_FRAMES = 1 << 20  # the frames an open-ended stream sets the worker up for

    def __init__(self, width: int, height: int, scale: float, *, depth_resolution: str, motion_vector: str, intensity: float = 1.0, frames: int | None = None, still_image: bool = False,
                 estimate_depth: bool = True, stabilize: bool = False):
        require_runtime(temporal=False)
        self.width, self.height, self.frames, self.still_image = width, height, frames, still_image
        self.output_width, self.output_height, render_width, render_height, worker_scale = _nr_canvas_size(width, height, scale)
        self.session = NeuralRenderingSession(render_width, render_height, frames or self.OPEN_FRAMES, worker_scale, intensity, scale)
        if (render_width, render_height) != (width, height):
            print(f"[DLSS 5] Edge padding render canvas {width}x{height} -> {render_width}x{render_height}; output canvas {self.session.output_width}x{self.session.output_height} is cropped to {self.output_width}x{self.output_height}")
        self.flow = None if still_image else FlowGuides(self.session.render_width, self.session.render_height, motion_vector)
        self.zero_motion = np.zeros((self.session.render_height, self.session.render_width, 2), dtype=np.float16) if still_image else None
        self.depth = DepthGuides(self.session.render_width, self.session.render_height, depth_resolution) if USE_DEPTH_GUIDE and estimate_depth else None
        self.flat_depth = np.zeros((self.session.render_height, self.session.render_width), dtype=np.float32) if USE_DEPTH_GUIDE and not estimate_depth else None
        self.index, self.closed = 0, False
        self.stabilizer = _StableDetail() if stabilize and not still_image else None
        self.pipeline_safe = self.depth is None and self.flow is not None and not self.flow.use_raft

    def restart(self):
        """The next frames start a new video: no history kept from the previous ones (the worker stays set up)."""
        if self.flow is not None:
            self.flow.previous = None
        if self.stabilizer is not None:
            self.stabilizer.clear()

    def prepare_frames(self, frames):
        """On the producer thread, queue CPU motion for the next chunk in stream order."""
        if self.stabilizer is not None or frames.shape[1:3] != (self.session.render_height, self.session.render_width):
            return partial(self.process_frames, frames)
        render = list(_convert_frames(frames, cv2.COLOR_RGB2RGBA))
        return partial(self.process_frames, frames, prepared=(render, self.flow.start_many(render)))

    def process(self, sample: torch.Tensor, *, abort_callback=None, progress_callback=None, output: np.ndarray | None = None, emit=None, prepared=None) -> np.ndarray | None:
        """The rendered frames (frames, height, width, 4) uint8 of sample [3|4, frames, height, width] (uint8, or [-1, 1]), the next frames
        of the stream; None when aborted (the stream is then closed)."""
        session = self.session
        channels, frame_count = sample.shape[0], sample.shape[1]
        if prepared is None:
            render = list(_pool().map(lambda index: _frame_to_rgba(sample, index, session.render_width, session.render_height,
                                                                  clean_grid=self.stabilizer is not None), range(frame_count)))
            pending = None
        else:
            render, pending = prepared
        if self.still_image:
            guides = [(self.zero_motion, True)] * frame_count
            depths = self.depth.process_many(render, [True] * frame_count) if self.depth is not None else [self.flat_depth] * frame_count
        elif self.pipeline_safe:
            # Start rendering as soon as the first pair is ready. Flat depth
            # doesn't depend on the scene cuts of the remaining frames.
            if pending is None:
                pending = self.flow.start_many(render)
            guides = [None] * frame_count
            depths = [self.flat_depth] * frame_count
        else:
            motions = _pool().submit(self.flow.process_many, render)  # (CPU) while the depth model runs (GPU)
            disparities = self.depth.infer_many(render) if self.depth is not None and self.depth.variant != "da3_metric_large" else None
            guides = motions.result()
            if self.depth is None:
                depths = [self.flat_depth] * frame_count
            elif disparities is None:
                depths = self.depth.process_many(render, [reset for _, reset in guides])
            else:
                depths = [self.depth._normalize(disparity, reset) for disparity, (_, reset) in zip(disparities, guides)]
        output = np.empty((frame_count, self.output_height, self.output_width, 4), dtype=np.uint8) if output is None else output
        work = None if (session.output_width, session.output_height) == (self.output_width, self.output_height) else np.empty((session.output_height, session.output_width, 4), dtype=np.uint8)
        first, stop, failure = self.index, threading.Event(), []

        def send():
            try:
                for offset in range(frame_count):
                    if stop.is_set():
                        return
                    if pending is not None:
                        guides[offset] = pending[offset].result()
                    session.send_frame(first + offset, render[offset], guides[offset][0], guides[offset][1], depth=depths[offset])
            except BaseException as error:
                failure.append(error)
                session.close(abort=True)  # unblock receive_frame if a guide failed
        sender = threading.Thread(target=send, name="DLSS frames", daemon=True)
        sender.start()
        try:
            for offset in range(frame_count):
                if abort_callback is not None and abort_callback():
                    stop.set()
                    self.close(abort=True)
                    return None
                processed = session.receive_frame(first + offset, output[offset] if work is None else work)
                if self.stabilizer is not None:
                    self.stabilizer.apply(render[offset], processed, guides[offset][1])
                if channels == 4:
                    processed[..., 3] = cv2.resize(render[offset][..., 3], (session.output_width, session.output_height), interpolation=cv2.INTER_LANCZOS4)
                if work is not None:
                    output[offset] = processed[:self.output_height, :self.output_width]
                if emit is not None:  # each frame handed on as soon as it is rendered
                    emit(output[offset:offset + 1])
                if progress_callback is not None:
                    progress_callback("DLSS 5 Neural Rendering", offset + 1, frame_count)
        except BaseException:
            stop.set()
            self.close(abort=True)
            if failure:
                raise failure[0]
            raise
        finally:
            sender.join()
        self.index += frame_count
        return output

    def close(self, *, abort: bool = False):
        """Ends the session: an open-ended stream (or one ended early) stops its worker, which is waiting for more frames."""
        if self.closed:
            return
        self.closed = True
        self.session.close(abort=abort or self.frames is None or self.index < self.frames)

    # the interface of the streams upsampler handlers open for a model (postprocessing.model_upsampling)
    frame_multiplier = 1


    def warmup(self):
        """Loads the depth model before the model's frames come (its first chunk not delayed by it)."""
        if self.depth is not None and self.depth.variant != "da3_metric_large":
            self.depth.infer_many([np.zeros((self.session.render_height, self.session.render_width, 4), dtype=np.uint8)])

    def process_frames(self, frames: np.ndarray, emit=None, *, prepared=None) -> np.ndarray | None:
        """The rendered frames (count, height, width, 3) uint8 of the next frames (count, height, width, 3) uint8 of the stream; emit:
        emit(frames) receives them as they are rendered (then nothing is returned but the frame count)."""
        output = self.process(torch.from_numpy(frames).permute(3, 0, 1, 2), prepared=prepared,
                              emit=None if emit is None else lambda piece: emit(_convert_frames(piece, cv2.COLOR_RGBA2RGB)))
        return None if output is None else len(output) if emit is not None else _convert_frames(output, cv2.COLOR_RGBA2RGB)

    def release(self):
        try:
            self.close(abort=True)
        finally:
            offload_registry.unload_vram(list(_GUIDE_OFFLOADS))


def neural_render(sample: torch.Tensor, scale: float, *, still_image: bool, depth_resolution: str, motion_vector: str, intensity: float = 1.0, abort_callback=None, progress_callback=None) -> torch.Tensor | None:
    dtype, device, channels, frame_count, height, width = _sample_info(sample)
    key = ("nr", width, height, scale, depth_resolution, motion_vector, intensity, still_image, DEPTH_MODEL_VARIANT)
    stream = _take_idle_stream(key) or NeuralRenderStream(width, height, scale, depth_resolution=depth_resolution, motion_vector=motion_vector, intensity=intensity, still_image=still_image)
    try:
        output = stream.process(sample, abort_callback=abort_callback, progress_callback=progress_callback)
        if output is None or abort_callback is not None and abort_callback():
            return None
        _keep_idle_stream(key, stream)
    finally:
        try:
            if not _is_idle(stream):
                stream.close(abort=True)
        finally:
            offload_registry.unload_vram(list(_GUIDE_OFFLOADS))
    return _from_rgba_frames(output, dtype, device, channels)


class FrameGenerationSession(Worker):
    SETUP_MAGIC = 0x31534746
    SETUP_OUT_MAGIC = 0x31524746
    FRAME_MAGIC = 0x31464746
    FRAME_OUT_MAGIC = 0x314F4746

    def __init__(self, width: int, height: int, frames: int, generated_count: int):
        super().__init__([str(DLSSG_WORKER), "--serve"], DLSSG_DIR)
        self.width, self.height = width, height
        self.generated_count = generated_count
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(struct.pack("<5I", self.SETUP_MAGIC, width, height, max(1, frames), generated_count))
        self.process.stdin.flush()
        magic, status, maximum, _reserved = struct.unpack("<4I", self.read_exact(struct.calcsize("<4I"), "DLSS Frame Generation setup"))
        if magic != self.SETUP_OUT_MAGIC or status or maximum < generated_count:
            self.close(abort=True)
            raise RuntimeError(f"DLSS Frame Generation {generated_count + 1}x setup failed (status {status}, runtime maximum {maximum + 1}x).\n{self.error()}")

    def process_frame(self, index: int, rgba: np.ndarray, motion: np.ndarray, timestamp: Fraction, reset: bool, output: np.ndarray | None = None) -> int:
        self.send_frame(index, rgba, motion, timestamp, reset)
        return self.receive_frame(index, output)

    def send_frame(self, index: int, rgba: np.ndarray, motion: np.ndarray, timestamp: Fraction, reset: bool):
        """A frame and its motion to the worker (what it generates read by receive_frame: frames may be sent ahead)."""
        assert self.process.stdin is not None
        self.process.stdin.write(struct.pack("<4I2q", self.FRAME_MAGIC, index, int(reset), 0, timestamp.numerator, timestamp.denominator))
        self.process.stdin.write(memoryview(np.ascontiguousarray(rgba, dtype=np.uint8)).cast("B"))
        self.process.stdin.write(memoryview(np.ascontiguousarray(motion, dtype=np.float16)).cast("B"))
        self.process.stdin.flush()

    def receive_frame(self, index: int, output: np.ndarray | None = None) -> int:
        assert self.process.stdout is not None
        magic, status, generated, disabled = struct.unpack("<4I", self.read_exact(struct.calcsize("<4I"), f"DLSS Frame Generation frame {index}"))
        if magic != self.FRAME_OUT_MAGIC or status:
            raise RuntimeError(f"DLSS Frame Generation failed on frame {index} (status {status}).\n{self.error()}")
        if disabled or generated == 0:
            return 0
        if generated != self.generated_count:
            raise RuntimeError(f"DLSS Frame Generation returned {generated} frames when {self.generated_count} were requested")
        if output is None:
            raise RuntimeError("DLSS Frame Generation returned a frame without a destination buffer")
        for index in range(generated):
            _read_array(self.process.stdout, (self.height, self.width, 4), output[index])
        return generated


class FrameGenerationStream:
    """DLSS Frame Generation for frames that come a chunk at a time (a video, a live generation): the worker set up once, the motion
    guides keeping their history from one chunk to the next. Each chunk: the motion of its frame pairs in parallel threads, then the
    frames sent to the worker by a thread while what it generates is read. frames: the frames of a stream of known length (None:
    open-ended, the worker stopped when the stream closes)."""
    OPEN_FRAMES = 1 << 20

    def __init__(self, width: int, height: int, fps: float, scale: int, *, motion_vector: str, frames: int | None = None):
        require_runtime(temporal=True)
        self.width, self.height, self.fps, self.scale, self.frames = width, height, fps, scale, frames
        self.session = FrameGenerationSession(width, height, frames or self.OPEN_FRAMES, scale - 1)
        self.flow = FlowGuides(width, height, motion_vector)
        self.pipeline_safe = not self.flow.use_raft
        self.index, self.start, self.last, self.closed = 0, 0, None, False

    def restart(self):
        """The next frames start a new video: nothing generated before its first frame, no history kept (the worker stays set up)."""
        self.flow.previous, self.last, self.start = None, None, self.index

    def process(self, frames: list[np.ndarray], *, abort_callback=None, progress_callback=None, emit=None) -> np.ndarray | None:
        """The output frames (count, height, width, 4) uint8 of the next frames of the stream (RGBA uint8): each frame after the stream's
        first preceded by the scale - 1 frames generated between it and the one before (a frame repeated where the history resets); None
        when aborted (the stream is then closed). emit: emit(frames) receives each input frame's output frames as soon as they are made.
        A frame goes to the worker as soon as its motion is known (the pairs' motions computed in parallel threads)."""
        session, scale, count = self.session, self.scale, len(frames)
        guides = self.flow.start_many(frames)
        first, generated_count = self.index, scale - 1
        output = np.empty((count * scale - (generated_count if first == self.start else 0), self.height, self.width, 4), dtype=np.uint8)
        stop, failure = threading.Event(), []

        def send():
            try:
                for offset in range(count):
                    if stop.is_set():
                        return
                    index, (motion, reset) = first + offset, guides[offset].result()
                    session.send_frame(index, frames[offset], motion, Fraction(index, 1) / Fraction(str(self.fps)), reset)
            except BaseException as error:
                failure.append(error)
                session.close(abort=True)
        sender = threading.Thread(target=send, name="DLSS frames", daemon=True)
        sender.start()
        try:
            position = shown = 0
            for offset in range(count):
                if abort_callback is not None and abort_callback():
                    stop.set()
                    self.close(abort=True)
                    return None
                index = first + offset
                if index == self.start:  # nothing shown before a video's first frame
                    session.receive_frame(index, None if index == 0 else np.empty((generated_count, self.height, self.width, 4), dtype=np.uint8))
                else:
                    generated_output = output[position:position + generated_count]
                    generated = session.receive_frame(index, generated_output)
                    if guides[offset].result()[1] or not generated:  # a reset: the previous frame repeated
                        generated_output[:] = self.last if offset == 0 else frames[offset - 1]
                    position += generated_count
                output[position] = frames[offset]
                position += 1
                if emit is not None:
                    emit(output[shown:position])
                    shown = position
                if progress_callback is not None:
                    progress_callback("DLSS Frame Generation", offset + 1, count)
        except BaseException:
            stop.set()
            self.close(abort=True)
            if failure:
                raise failure[0]
            raise
        finally:
            sender.join()
        self.index += count
        self.last = frames[-1]
        return output

    def close(self, *, abort: bool = False):
        if self.closed:
            return
        self.closed = True
        self.session.close(abort=abort or self.frames is None or self.index < self.frames)

    # the interface of the streams upsampler handlers open for a model (postprocessing.model_upsampling)
    @property
    def frame_multiplier(self) -> int:
        return self.scale

    @property
    def output_width(self) -> int:
        return self.width

    @property
    def output_height(self) -> int:
        return self.height

    def warmup(self):
        pass

    def process_frames(self, frames: np.ndarray, emit=None) -> np.ndarray | None:
        """The output frames (height, width, 3) uint8 of the next frames (count, height, width, 3) uint8 of the stream: each one after the
        stream's first preceded by the frames generated before it; emit: emit(frames) receives them as they are made (then nothing is
        returned but the frame count)."""
        rgba = _convert_frames(frames, cv2.COLOR_RGB2RGBA)
        output = self.process(list(rgba), emit=None if emit is None else lambda piece: emit(_convert_frames(piece, cv2.COLOR_RGBA2RGB)))
        return None if output is None else len(output) if emit is not None else _convert_frames(output, cv2.COLOR_RGBA2RGB)

    def release(self):
        try:
            self.close(abort=True)
        finally:
            offload_registry.unload_vram(list(_GUIDE_OFFLOADS))


def _interpolate(frame_count: int, width: int, height: int, frame_getter, fps: float, scale: int, motion_vector: str, abort_callback=None, progress_callback=None) -> np.ndarray | None:
    key = ("fg", width, height, fps, scale, motion_vector)
    stream = _take_idle_stream(key) or FrameGenerationStream(width, height, fps, scale, motion_vector=motion_vector)
    try:
        output = stream.process(list(_pool().map(frame_getter, range(frame_count))), abort_callback=abort_callback, progress_callback=progress_callback)
        if output is None or abort_callback is not None and abort_callback():
            return None
        _keep_idle_stream(key, stream)
    finally:
        try:
            if not _is_idle(stream):
                stream.close(abort=True)
        finally:
            offload_registry.unload_vram(list(_GUIDE_OFFLOADS))
    return output


def frame_generate(sample: torch.Tensor, previous_last_frame: torch.Tensor | None, fps: float, scale: int, *, motion_vector: str, abort_callback=None, progress_callback=None) -> tuple[torch.Tensor | None, torch.Tensor, float]:
    require_runtime(temporal=True)
    dtype, device, channels, frame_count, height, width = _sample_info(sample)
    next_previous = sample[:, -1:].clone()
    has_previous = previous_last_frame is not None
    input_count = frame_count + int(has_previous)

    def input_frame(index):
        return _frame_to_rgba(previous_last_frame if has_previous and index == 0 else sample, index - 1 if has_previous else index)

    output = _interpolate(input_count, width, height, input_frame, fps, scale, motion_vector, abort_callback=abort_callback, progress_callback=progress_callback)
    if output is None:
        return None, next_previous, fps * scale
    if has_previous:
        output = output[1:]
    result = _from_rgba_frames(output, dtype, device, channels)
    return result, next_previous, fps * scale


_start_probes()
