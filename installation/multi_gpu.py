# Copyright (c) 2027 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""--process FILE --gpus 0,1: one WanGP per GPU goes through the same queue, and each task is run by the first one that takes it."""
import argparse
import os
import signal
import subprocess
import sys
import tempfile
import threading
from functools import partial

from installation import restart

_CLAIMS, _GPU_COUNT = "WANGP_QUEUE_CLAIMS", "WANGP_QUEUE_GPUS"  # the folder where the WanGPs of a queue note what they take, and how many they are


def shared_queue():
    """Whether this WanGP is one of those started by --gpus."""
    return _CLAIMS in os.environ


def take(name):
    """Whether this WanGP gets the task: yes for the first one that creates its file, and always without --gpus."""
    if not shared_queue():
        return True
    try:
        open(os.path.join(os.environ[_CLAIMS], str(name)), "x").close()
    except FileExistsError:
        return False
    return True


def leave_queue():
    """After a failed task, whether this WanGP leaves the next ones to the others, as its GPU may be the problem. The last one goes on."""
    return any(take(f"leave{place}") for place in range(1, int(os.environ.get(_GPU_COUNT, 1))))


def run():
    """With --gpus, starts one WanGP per GPU, shows what they print, then exits. Called before WanGP loads anything."""
    if shared_queue() or not any(arg.partition("=")[0] == "--gpus" for arg in sys.argv[1:]):
        return
    parser = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    for option in ("--gpus", "--gpu", "--process", "--output-dir"):
        parser.add_argument(option, default="")
    for option in ("--max-ram", "--perc-reserved-mem-max"):
        parser.add_argument(option, type=float, default=0)
    args, others = parser.parse_known_args()
    if "--dry-run" in others:
        return
    gpus = [int(gpu) if gpu.isdecimal() else -1 for gpu in args.gpus.split(",")]
    if min(gpus) < 0 or len(set(gpus)) < len(gpus):
        parser.error("--gpus expects different GPU numbers, e.g. 0,1")
    if not args.process:
        parser.error("--gpus goes with --process: the web UI runs one generation at a time")

    import psutil
    from shared.cuda_memory import _config_value
    from shared.ffmpeg_setup import download_ffmpeg
    config = partial(_config_value, others, "wgp_config.json")
    # The GPUs share the RAM, and Windows locks at most half of it for all of them together: beyond, CUDA runs out of memory
    max_ram = args.max_ram or psutil.virtual_memory().available / 2**30
    reserved = args.perc_reserved_mem_max or config("perc_reserved_mem_max", 0) / 100 or float(os.getenv("perc_reserved_mem_max") or 0) or (0.4 if os.name == "nt" else 0.6)
    output_dir = args.output_dir or config("save_path", "outputs")
    kernels = os.environ.get("TRITON_CACHE_DIR") or os.path.join(os.environ.get("TRITON_HOME") or os.path.expanduser("~"), ".triton", "cache")

    download_ffmpeg()  # when it is missing: every WanGP would download it at the same time
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    workers = {}
    # As in restart.supervise: Ctrl+C already reaches every WanGP, a request to stop is passed on, and they are waited for
    signal.signal(signal.SIGINT, lambda *_: None)
    signal.signal(signal.SIGTERM, lambda *_: [worker.terminate() for worker in workers.values()])
    with tempfile.TemporaryDirectory(prefix="wangp_queue_", ignore_cleanup_errors=True) as claims:
        env = dict(os.environ, PYTHONUNBUFFERED="1", **{_CLAIMS: claims, _GPU_COUNT: str(len(gpus)), restart._CHILD: "initial"})
        for gpu in gpus:
            # Each WanGP writes to its own folders: one could read a media or a compiled kernel that another is writing, or save under the same name
            env["GRADIO_TEMP_DIR"] = os.path.join(claims, f"gpu{gpu}")
            if workers:  # the first WanGP keeps the usual folder
                env["TRITON_CACHE_DIR"] = os.path.join(kernels, f"gpu{gpu}")
            command = [sys.executable, sys.argv[0], *others, "--process", args.process, "--output-dir", os.path.join(output_dir, f"gpu{gpu}"),
                       "--gpu", f"cuda:{gpu}", "--max-ram", f"{max_ram / len(gpus):.1f}", "--perc-reserved-mem-max", f"{reserved / len(gpus):.3f}"]
            workers[gpu] = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        readers = [threading.Thread(target=_show, args=(gpu, worker.stdout)) for gpu, worker in workers.items()]
        for reader in readers:
            reader.start()
        for reader in readers:
            reader.join()
        failed = [gpu for gpu, worker in workers.items() if worker.wait()]
    for gpu in failed:
        print(f"GPU {gpu} did not complete all its tasks: see its messages above")
    sys.exit(1 if failed else 0)


def _show(gpu, output):
    """Prints the lines of a WanGP after its GPU. A progress bar rewrites its line: only its last state is shown."""
    for line in output:
        text = line.decode("utf-8", "replace").rstrip().rpartition("\r")[2]
        if text:
            print(f"[GPU {gpu}] {text}", flush=True)
