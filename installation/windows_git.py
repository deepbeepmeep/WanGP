# Copyright (c) 2027-2027 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Git for Windows for Manager's single-request worker and the applications it starts."""

from contextlib import contextmanager
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile

from .execute import Cancelled
from .sources import response
from .state import InstallError, inside


# https://github.com/git-for-windows/git/releases/tag/v2.56.1.windows.2
VERSION = "2.56.1.2"
URL = f"https://github.com/git-for-windows/git/releases/download/v2.56.1.windows.2/MinGit-{VERSION}-64-bit.zip"
SHA256 = "e9a9cad9be796c049d2bf709aadb728d85615011675b8e0c67548bda66f30d28"
SIZE = 52686313
GIT_ENV = "GIT_PYTHON_GIT_EXECUTABLE"


def _works(executable, runner):
    if not executable.is_file():
        return False
    result = runner.run([executable, "--version"], timeout=10, capture=True, emit_output=False, check=False)
    return result.returncode == 0 and result.stdout.startswith("git version ")


def _existing_git(env, runner):
    # Match the worker's cleaned PATH. Never probe the current directory implicitly.
    configured = Path(env.get(GIT_ENV, ""))
    if configured.is_absolute() and _works(configured, runner):
        return configured
    directories = [Path(entry.strip('"')) for entry in env.get("PATH", "").split(os.pathsep) if entry]
    for key, suffix in (("PROGRAMFILES", "Git/cmd"), ("LOCALAPPDATA", "Programs/Git/cmd")):
        if env.get(key):
            directories.append(Path(env[key]) / suffix)
    for directory in directories:
        if directory.is_absolute() and _works(directory / "git.exe", runner):
            return directory / "git.exe"
    return None


def _installed(directory, runner):
    return (directory / "ucrt64/bin/git-remote-https.exe").is_file() and _works(directory / "cmd/git.exe", runner)


def _install(directory, runner):
    runner.events({"type": "progress", "title": "Downloading Git for Windows", "message": f"Installing MinGit {VERSION} for WanGP Manager"})
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        archive = Path(temp) / "git.zip"
        stage = Path(temp) / "git"
        checksum = hashlib.sha256()
        last_event = 0
        with response(URL) as source, archive.open("xb") as output:
            while chunk := source.read(1024 * 1024):
                runner.check_cancelled()
                if output.tell() + len(chunk) > SIZE:
                    raise InstallError("git_download_size", "The Git download exceeded the expected size.")
                output.write(chunk)
                checksum.update(chunk)
                if time.monotonic() - last_event >= 1 / 3:
                    runner.events({"type": "progress", "title": "Downloading Git for Windows", "completed": output.tell(), "total": SIZE})
                    last_event = time.monotonic()
        if checksum.hexdigest() != SHA256:
            raise InstallError("git_checksum", "The Git download failed verification.")
        runner.events({"type": "progress", "title": "Installing Git for Windows", "message": "Preparing Manager's private copy of Git"})
        with zipfile.ZipFile(archive) as bundle:
            for entry in bundle.infolist():
                runner.check_cancelled()
                bundle.extract(entry, stage)
        if not _installed(stage, runner):
            raise InstallError("git_invalid", "The downloaded Git executable failed its version check.")
        runner.check_cancelled()
        # A concurrent worker may have finished while this one downloaded the archive.
        if directory.exists():
            if _installed(directory, runner):
                return
            directory.rename(Path(temp) / "damaged")
        try:
            stage.rename(directory)
        except FileExistsError:
            if not _installed(directory, runner):
                raise


def _resolve(data, env, runner, download):
    git = _existing_git(env, runner)
    if git:
        return git
    directory = inside(data, f"runtime/git/{VERSION}")
    if not _installed(directory, runner):
        if not download:
            return None
        runner.check_cancelled()
        _install(directory, runner)
    return directory / "cmd/git.exe"


@contextmanager
def manager_git(action, args, data, runtime, runner, plan):
    """Provide Git to GitPython, command-line Git and package installers for this worker only."""
    if sys.platform != "win32" or action not in ("preview", "apply", "launch", "recover", "remove_version", "register", "inspect"):
        yield
        return
    root = Path(plan["installation_root"] if plan else args["root"])
    checkout = (root / ".git").exists()
    # Only Git checkout operations require Git to succeed. Browsing and cached file repair stay offline.
    required = action in ("preview", "recover", "remove_version") and checkout
    if action == "preview" and args.get("source"):
        required |= (Path(args["source"]) / ".git").exists()
    if action == "apply":
        required = plan.get("backend") == "conda"
    installing = action == "apply" and not plan.get("source_only") and plan["operation"] != "rollback"
    download = required or installing or action == "launch"
    inspect_checkout = checkout and action in ("register", "inspect")
    if root.is_relative_to(data / "test-workspaces") or not (download or inspect_checkout):
        yield
        return
    try:
        git = _resolve(data, runtime.environment(args.get("python")), runner, download)
    except Cancelled:
        raise
    except (OSError, HTTPException, zipfile.BadZipFile, InstallError) as exc:
        message = f"Could not set up Git for Windows. {exc} Check your connection and retry, or install Git for Windows."
        if required:
            raise InstallError("git_unavailable", message) from exc
        runner.events({"type": "notice", "title": "Git Unavailable", "message": f"{message} Plugin installs and updates need Git."})
        git = None
    if git is None:
        yield
        return
    previous = {key: os.environ.get(key) for key in ("PATH", GIT_ENV)}
    try:
        os.environ[GIT_ENV] = str(git)
        os.environ["PATH"] = str(git.parent) + os.pathsep + os.environ.get("PATH", "")
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
