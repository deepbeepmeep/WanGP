# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Plan missing transfers by their final destination. No directory walks or checkpoint downloads."""
import os
import shutil
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from tqdm import tqdm

from shared.utils.download_progress import DownloadCancelled, check_download_cancelled


@dataclass(frozen=True)
class File:
    path: str
    repo: str = ""
    remote: str = ""
    url: str = ""
    local_dir: str = ""

    @classmethod
    def hub(cls, repo_id, filename, local_dir, subfolder=None):
        remote = "/".join(filter(None, (subfolder, filename)))
        return cls(os.path.join(local_dir, remote), repo_id, remote, local_dir=local_dir)

    @classmethod
    def source(cls, url, path):
        from shared.utils import files_locator
        url = url.split("|", 1)[0]
        if url.startswith("https://huggingface.co/") and "/resolve/main/" in url:
            repo, remote = url[len("https://huggingface.co/"):].split("/resolve/main/", 1)
            folder = os.path.dirname(path) or files_locator.get_download_location()
            # Nested source files are downloaded to a new temporary directory beside the destination.
            return cls(os.path.join(folder, os.path.basename(remote)), repo, remote,
                       local_dir=folder if "/" not in remote else "")
        return cls(path, url=url)


def _metadata(files, gen):
    """One paths-info query per Hub repository, irrespective of how many components share it."""
    from huggingface_hub import HfApi
    import requests

    repos = defaultdict(set)
    result = {}
    for file in files:
        if file.repo:
            repos[file.repo].add(file.remote)
        elif urlsplit(file.url).scheme in ("http", "https"):
            check_download_cancelled(gen)
            try:
                with requests.head(file.url, allow_redirects=True, timeout=5, headers={"Accept-Encoding": "identity"}) as response:
                    response.raise_for_status()
                    result[file.url] = int(response.headers["Content-Length"]), None
            except (requests.RequestException, ValueError, KeyError):
                pass
    for repo, names in repos.items():
        check_download_cancelled(gen)
        try:
            for entry in HfApi().get_paths_info(repo, sorted(names)):
                if getattr(entry, "size", None) is not None:
                    result[repo, entry.path] = entry.size, getattr(getattr(entry, "lfs", None), "sha256", None) or getattr(entry, "blob_id", None)
        except DownloadCancelled:
            raise
        except (OSError, ValueError, requests.RequestException):
            # Private mirrors and signed links may permit a transfer but no metadata query.
            continue
    return result


def _remaining(file, size, etag):
    if file.local_dir and etag:
        # Match only the Hub's exact resumable file for this revision. Do not credit arbitrary partials.
        from huggingface_hub._local_folder import LocalDownloadFilePaths
        target = Path(file.path)
        meta = Path(file.local_dir) / ".cache" / "huggingface" / "download" / (file.remote + ".metadata")
        partial = LocalDownloadFilePaths(file_path=target, metadata_path=meta, lock_path=meta.with_suffix(".lock")).incomplete_path(etag)
        try:
            completed = partial.stat().st_size
        except OSError:
            return size
        if completed <= size:
            return size - completed
    return size


def _volume(path):
    directory = os.path.dirname(os.path.realpath(path))
    while not os.path.isdir(directory) and os.path.dirname(directory) != directory:
        directory = os.path.dirname(directory)
    return os.stat(directory).st_dev, directory


def _gib(size):
    return f"{size / (1 << 30):.2f} GiB" if size >= 1 << 30 else f"{(size + (1 << 20) - 1) >> 20} MiB"


def check(files, gen=None):
    """Reject the entire batch before its first transfer, even when individual files would fit."""
    check_download_cancelled(gen)
    unique = {os.path.normcase(os.path.realpath(f.path)): f for f in files if not os.path.isfile(f.path)}
    if not unique:
        return
    sizes = _metadata(unique.values(), gen)
    check_download_cancelled(gen)
    volumes, required, unknown = {}, defaultdict(int), []
    for path, file in unique.items():
        size, etag = sizes.get((file.repo, file.remote) if file.repo else file.url, (None, None))
        if size is None or size < 0:
            unknown.append(os.path.basename(path))
            continue
        volume, folder = _volume(path)
        volumes.setdefault(volume, folder)
        required[volume] += _remaining(file, size, etag)
    if unknown:
        tqdm.write(f"[Downloads] Size unavailable for {len(unknown)} file(s), including {unknown[0]}. Checking known sizes only.")
    _check_volumes(volumes, required)


def check_transfer(path, size, partial=None):
    """Catch missing metadata or changed free space when the transfer size becomes known."""
    from shared.utils.download import DownloadError
    if blocked():
        raise DownloadError(f"Allow Model Downloads prevents downloading {os.path.basename(path)}. Choose an installed model or disable the feature that needs it.")
    if size is None or size <= 0:
        return
    if partial is not None:
        try:
            done = partial.stat().st_size
        except FileNotFoundError:
            done = 0
        if done <= size:
            size -= done
    volume, folder = _volume(path)
    _check_volumes({volume: folder}, {volume: size})


def _check_volumes(volumes, required):
    from shared.utils.download import DownloadError
    errors = []
    for volume, folder in volumes.items():
        free, need = shutil.disk_usage(folder).free, required[volume]
        if need > free:
            errors.append(f"{folder} needs {_gib(need)}, has {_gib(free)} free, short by {_gib(need - free)}.")
    if errors:
        raise DownloadError("Insufficient space for model downloads. " + " ".join(errors) +
                            " Free space or choose a checkpoints folder on another drive and retry.")


_current = ContextVar("wangp_download_plan", default=None)


class Plan:
    def __init__(self, blocked=False, prepare=None):
        self.blocked = blocked
        self.prepare = prepare
        self.checked = set()
        self.collecting = None


@contextmanager
def scope(blocked=False, prepare=None):
    plan = Plan(blocked, prepare)
    token = _current.set(plan)
    try:
        yield plan
    finally:
        _current.reset(token)


def blocked():
    plan = _current.get()
    return plan is not None and plan.blocked


def plan_model(module, arguments, gen):
    """Resolve the generation's selected files through the same download_models and handler hooks as the actual load.
    Called lazily on the first missing file, never on a fully local generation."""
    from functools import partial
    from shared import config_groups, model_dropdowns
    from shared.utils.generation_overrides import parse_overrides

    model_type = arguments.get("model_type")
    if not model_type or (arguments.get("mode") or "").startswith("edit_") or not hasattr(module, "download_models"):
        return
    definition = module.get_model_def(model_type)
    if not definition:
        return
    q, text_q = module.compute_quantization(parse_overrides(arguments.get("overrides") or ""), model_type)
    deps = module._get_dropdown_deps()
    if arguments.get("config"):
        definition = definition.copy()
        groups = module.get_model_config_groups(model_type, definition)
        for _, _, config in config_groups.selected_model_configs(groups, arguments["config"]):
            definition.update(config)
    handler = module.model_types_handlers[module.get_base_model_type(model_type)]
    resolve = getattr(handler, "resolve_runtime_model_def", None)
    if resolve:
        definition = resolve(definition, dict(deps.server_config, transformer_quantization=q, text_encoder_quantization=text_q,
                                              mixed_precision=deps.server_config.get("mixed_precision", "0"), vae_precision="16"))
    filename = partial(deps.get_model_filename, model_def=definition,
                       quantization="" if module.args.save_quantized else q, dtype_policy=deps.transformer_dtype_policy)
    resolve_files = partial(module.download_models, model_type=model_type, model_def=definition, gen=gen)
    sources = [(filename(model_type, submodel_no=slot), 0, slot) for slot in ((1, 2) if "URLs2" in definition else (1,))]
    modules = model_dropdowns.resolve_module_files(deps, model_type, q, deps.transformer_dtype_policy, definition)
    sources.extend((name, 1, slot) for name, slot in modules or [])
    for name, kind, slot in sources:
        if name:
            resolve_files(name, file_type=kind, submodel_no=slot)
    if not any(name for name, _, _ in sources):
        resolve_files("", submodel_no=-1)
    text = deps.get_model_recursive_prop(model_type, "text_encoder_URLs", return_list=True, model_def=definition)
    if text:
        resolve_files(deps.get_model_filename(model_type, quantization=text_q, dtype_policy=deps.transformer_dtype_policy, URLs=text),
                      file_type=2, submodel_no=-1, force_path=definition.get("text_encoder_folder"))


def preflight(files, gen):
    """Return False during a dry run. The ordinary download functions resolve every destination."""
    from shared.utils.download import DownloadError
    if not files:
        return True
    plan = _current.get()
    if plan is None:
        check(files, gen)
        return True
    if plan.blocked:
        raise DownloadError(f"Allow Model Downloads prevents downloading {os.path.basename(files[0].path)}. "
                            "Choose an installed model or disable the feature that needs this file.")
    if plan.collecting is not None:
        plan.collecting.extend(files)
        return False
    if plan.prepare is not None:
        prepare, plan.prepare = plan.prepare, None
        plan.collecting = []
        try:
            prepare()
            files = [*files, *plan.collecting]
        finally:
            plan.collecting = None
    pending = [f for f in files if f not in plan.checked]
    if pending:
        check(pending, gen)
        plan.checked.update(pending)
    return True
