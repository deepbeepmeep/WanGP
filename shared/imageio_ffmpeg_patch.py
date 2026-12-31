# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Isolate imageio's Linux FFmpeg libraries and avoid copying CUDA-pinned host RAM."""
import os
import sys


def _install():
    if sys.platform != "linux":
        return

    from imageio_ffmpeg import _io, _utils
    import subprocess
    from shared import media_process

    original = _utils._popen_kwargs

    def _popen_kwargs(prevent_sigint=False):
        kwargs = original(prevent_sigint)
        if kwargs.get("preexec_fn") is os.setpgrp:
            # A Python pre-exec callback forces fork(), which copies pinned pages.
            # Native subprocess options preserve SIGINT isolation and allow vfork().
            kwargs["preexec_fn"] = None
            if sys.version_info >= (3, 11):
                kwargs["process_group"] = 0
            else:
                kwargs["start_new_session"] = True
        return kwargs

    # Imageio probes candidates before it selects an executable, and its encoder
    # checks bypass _popen_kwargs. Use the actual command in each case. Only
    # imageio's two modules see this adapter; subprocess itself stays unchanged.
    class MediaProcesses:
        run = staticmethod(media_process.run)
        Popen = staticmethod(media_process.popen)

        def check_call(self, command, **kwargs):
            return subprocess.check_call(command, env=media_process.child_env(command[0]), **kwargs)

        def check_output(self, command, **kwargs):
            return subprocess.check_output(command, env=media_process.child_env(command[0]), **kwargs)

        def __getattr__(self, name):
            return getattr(subprocess, name)

    _io.subprocess = _utils.subprocess = MediaProcesses()
    _io._popen_kwargs = _utils._popen_kwargs = _popen_kwargs


_install()
