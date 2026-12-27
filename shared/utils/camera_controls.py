# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Power-line frequency of the physical camera while WanGP owns its stream."""
import contextlib
import os
import re
import struct
import subprocess
import sys
import threading


CONFIG_KEY = "camera_anti_flicker"
CHOICES = [("Disabled", "disabled"), ("50 Hz", "50hz"), ("60 Hz", "60hz"), ("Device Default", "device")]
_VALUES = {"disabled": 0, "50hz": 1, "60hz": 2, "device": None}
_lock = threading.Lock()
_active = {}
_interfaces = {}


def setting(config):
    value = config.get(CONFIG_KEY, "disabled")
    return value if value in _VALUES else "disabled"


def dshow_cameras():
    """DirectShow names and corresponding device interfaces, in FFmpeg's selection order."""
    global _interfaces
    from shared.utils.video_decode import resolve_media_binary
    result = subprocess.run([resolve_media_binary("ffmpeg") or "ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                            capture_output=True, text=True, errors="replace", timeout=5)
    cameras = re.findall(r'"([^"]+)" \(video\)(?:\r?\n[^\n]*?Alternative name "@device_pnp_([^"]+)")?', result.stderr)
    # The picker already did this potentially slow scan. Refresh on each listing.
    # FFmpeg opens the first matching device when friendly names coincide.
    _interfaces = dict(reversed(cameras))
    return [label for label, _ in cameras]


def prepare(name):
    """Resolve a CLI/API camera before opening the stream so frames cannot queue during discovery."""
    if sys.platform == "win32" and name not in _interfaces and _current_mode() != "device":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            dshow_cameras()


@contextlib.contextmanager
def _windows(name):
    import ctypes as ct
    import uuid

    path = _interfaces.get(name)
    if not path:
        raise OSError("No power-line control for this camera")
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = ct.c_void_p
    handle = ct.c_void_p(kernel.CreateFileW(path, 0xC0000000, 3, None, 3, 0, None))
    if handle.value == ct.c_void_p(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        # KSPROPERTY_VIDEOPROCAMP_S, PROPSETID_VIDCAP_VIDEOPROCAMP,
        # KSPROPERTY_VIDEOPROCAMP_POWERLINE_FREQUENCY. KS aligns the property to 8 bytes.
        group = uuid.UUID("c6e13360-30ac-11d0-a18c-00a0c9118956").bytes_le

        def control(value=None):
            data = struct.pack("<16sIIiII4x", group, 13, 1 if value is None else 2, value or 0, 0, 0)
            buf = ct.create_string_buffer(data, len(data))
            count = ct.c_ulong()
            if not kernel.DeviceIoControl(handle, 0x2F0003, buf, len(data), buf, len(data), ct.byref(count), None):
                raise ct.WinError(ct.get_last_error())
            if value is None:
                if count.value < 28:
                    raise OSError("Incomplete camera control")
                return struct.unpack_from("<i", buf, 24)[0]

        yield control
    finally:
        kernel.CloseHandle(handle)


@contextlib.contextmanager
def _linux(name):
    import fcntl

    # VIDIOC_G_CTRL / VIDIOC_S_CTRL with V4L2_CID_POWER_LINE_FREQUENCY.
    def control(value=None):
        data = struct.pack("Ii", 0x00980918, value or 0)
        result = fcntl.ioctl(fd, 0xC008561B if value is None else 0xC008561C, data)
        return struct.unpack("Ii", result)[1]

    fd = os.open(name, os.O_RDWR | os.O_NONBLOCK)
    try:
        yield control
    finally:
        os.close(fd)


def _restore(control, original, applied):
    # Leave an external adjustment made during capture alone.
    with contextlib.suppress(OSError):
        if control() == applied:
            control(original)


def _apply(stack, name, mode):
    stack.close()
    value = _VALUES[mode]
    if value is None:
        return
    try:
        control = stack.enter_context(_windows(name) if sys.platform == "win32" else _linux(name))
        original = control()
        if original != value:
            control(value)
            stack.callback(_restore, control, original, value)
    except (OSError, subprocess.SubprocessError):
        # Optional even on USB cameras. A rejected setting must never prevent capture.
        stack.close()


def _current_mode():
    # CLI, API and UI share the live wgp module. Standalone readers use the default.
    return setting(getattr(sys.modules.get("wgp"), "server_config", {}))


@contextlib.contextmanager
def capture(name):
    """Keep the original driver value for release, including aborts and preview handoffs."""
    if sys.platform != "win32" and not sys.platform.startswith("linux"):
        yield
        return
    with _lock:
        stack = contextlib.ExitStack()
        _apply(stack, name, _current_mode())
        _active[stack] = name
    try:
        yield
    finally:
        with _lock:
            del _active[stack]
            stack.close()


def refresh(config):
    """Apply a saved change to open previews and generations without restarting the camera."""
    with _lock:
        for stack, name in _active.items():
            prepare(name)
            _apply(stack, name, setting(config))
