# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Launch FFmpeg and FFprobe with the libraries of the selected installation."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


_BUNDLED = Path(__file__).resolve().parents[1] / "ffmpeg_bins"


def child_env(binary):
    """Keep Python's and the bundled tools' library paths out of external Linux media processes."""
    libraries = os.environ.get("LD_LIBRARY_PATH")
    if not sys.platform.startswith("linux") or not libraries or not binary:
        return None
    path = os.fspath(binary)
    if not os.path.dirname(path):
        path = shutil.which(path)
        if not path:
            return None
    directory = Path(path).resolve().parent
    prefixes = {Path(p).resolve() for p in (sys.prefix, sys.exec_prefix, os.environ.get("CONDA_PREFIX")) if p}
    prefixes.difference_update((Path("/usr"), Path("/usr/local")))
    bundled = _BUNDLED.resolve()
    if directory == bundled or any(directory == prefix / "bin" for prefix in prefixes):
        return None

    # native_runtime prepends the chosen libstdc++ directory. ffmpeg_setup prepends ffmpeg_bins.
    # Keep unrelated paths (drivers, codecs, custom builds) and their original order.
    private = {bundled, *(prefix / "lib" for prefix in prefixes)}
    parts = libraries.split(os.pathsep)
    keep = [part for part in parts if not part or Path(part).resolve() not in private]
    if keep == parts:
        return None
    env = os.environ.copy()
    if keep:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(keep)
    else:
        env.pop("LD_LIBRARY_PATH")
    return env


def run(command, **kwargs):
    return subprocess.run(command, env=child_env(command[0]), **kwargs)


def popen(command, **kwargs):
    return subprocess.Popen(command, env=child_env(command[0]), **kwargs)


def probe(filename, cmd="ffprobe"):
    """ffmpeg-python treats env as a command-line option. Preserve its JSON and error contract."""
    import ffmpeg

    env = child_env(cmd)
    if env is None:
        return ffmpeg.probe(filename, cmd=cmd)
    result = subprocess.run([cmd, "-show_format", "-show_streams", "-of", "json", filename], env=env, stdin=subprocess.DEVNULL, capture_output=True)
    if result.returncode:
        raise ffmpeg.Error("ffprobe", result.stdout, result.stderr)
    return json.loads(result.stdout)


def run_stream(stream, cmd="ffmpeg", *, quiet=True):
    """Run an ffmpeg-python output graph with its selected executable."""
    import ffmpeg

    env = child_env(cmd)
    if env is None:
        return stream.run(cmd=cmd, quiet=quiet)
    result = subprocess.run(stream.compile(cmd=cmd), env=env, stdin=subprocess.DEVNULL, capture_output=quiet)
    if result.returncode:
        raise ffmpeg.Error("ffmpeg", result.stdout, result.stderr)
    return result.stdout, result.stderr


def preflight():
    """Check the Linux loader before starting a video generation."""
    if not sys.platform.startswith("linux"):
        return
    from shared.utils.video_decode import resolve_media_binary

    for name in ("ffprobe", "ffmpeg"):
        binary = resolve_media_binary(name) or name
        try:
            result = run([binary, "-version"], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=10)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Unable to start {binary}: {exc}") from exc
        if result.returncode:
            raise RuntimeError(f"{binary} failed to start (exit {result.returncode}): {result.stderr.strip()}")
