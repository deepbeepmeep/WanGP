# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import posixpath
import re

CHECKPOINT_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.safetensors$")


def build_hf_url(repo_id, *path_parts):
    repo = (repo_id or "").strip("/")
    parts = [part.strip("/\\") for part in path_parts if part]
    path = posixpath.join(*parts) if parts else ""
    if not path:
        return f"https://huggingface.co/{repo}/resolve/main"
    return f"https://huggingface.co/{repo}/resolve/main/{path}"


def remaining_checkpoint_urls(first_url):
    """Companion URLs for a numbered safetensors checkpoint. Keep the optional |folder on every part."""
    url, sep, folder = first_url.partition("|")
    match = CHECKPOINT_SHARD.search(url)
    if not match:
        return []
    if match[1] != "00001":
        raise ValueError(f"Expected the first numbered safetensors shard, got {url!r}")
    count = int(match[2])
    if not count:
        raise ValueError("A checkpoint must have at least one shard")
    return [f"{url[:match.start()]}-{i:05d}-of-{count:05d}.safetensors{sep}{folder}" for i in range(2, count + 1)]


def resolve_sharded_checkpoint(model_def, first_url):
    """Keep downloads and installed-file checks on the same release without mutating the catalog."""
    return dict(model_def, URLs=[first_url], checkpoint_folder=first_url.partition("|")[2],
                preload_URLs=remaining_checkpoint_urls(first_url))
