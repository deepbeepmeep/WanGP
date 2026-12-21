# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Hardware and format preferences for discovery. Every row still names a real model."""
from collections import defaultdict
from dataclasses import dataclass
import os

from shared.checkpoint_selection import format_rank

# Only group alternate representations of the same workflow. Architecture and
# shared URLs also link unrelated revisions, accelerators and fine-tunes.
_FAMILIES = {
    "vidu_s3_editing_mini": ("w4a8", "nvfp4"),
    "vidu_s3_avatar_mini": ("w4a8", "nvfp4"),
    "wearact": ("w4a8", "nvfp4"),
    "flux2_dev": ("nvfp4",),
    "pi_flux2": ("nvfp4",),
    "flux3_klein": ("nvfp4",),
    "flux3_klein_base": ("nvfp4",),
    "ltx2_19B": ("nvfp4",),
    "ltx2_22B": ("nvfp4",),
    "ltx2_25_22B_distilled": ("nvfp4",),
    "ltx2_distilled": ("gguf_q4_k_m", "gguf_q6_k", "gguf_q8_0"),
    "ltx2_22B_distilled": ("gguf_q4_k_m", "gguf_q6_k", "gguf_q8_0"),
    "minimax_h3_fasth3_omni": ("nvfp4",),
    "fish_drama3": ("int4",),
    "nemotron_transcribe": ("q4",),
}


@dataclass(frozen=True)
class Variant:
    group: str
    encodings: tuple[str, ...]


def _primary_formats(model_id, registry):
    seen = set()
    while model_id not in seen:
        seen.add(model_id)
        urls = registry.get(model_id, {}).get("URLs", [])
        if not isinstance(urls, str):
            break
        model_id = urls
    else:
        return ()
    formats = []
    for url in urls or ():
        if isinstance(url, str):
            name = os.path.basename(url).lower()
            formats.append(next((tag for tag in ("nvfp4", "w4a8", "int8", "fp8") if tag in name), "bf16"))
    return tuple(dict.fromkeys(formats))


def build_index(registry, trusted):
    """Index once at registry refresh. Never probe disk or load a model from a menu."""
    result = {}
    for base, suffixes in _FAMILIES.items():
        if base not in trusted:
            continue
        result[base] = Variant(base, _primary_formats(base, registry) or ("bf16",))
        for suffix in suffixes:
            key = f"{base}_{suffix}"
            if key in trusted:
                result[key] = Variant(base, (suffix,))
    for key in registry:
        if key in result:
            continue
        formats = _primary_formats(key, registry)
        if key.endswith("_nvfp4") or formats == ("nvfp4",):
            result[key] = Variant(key, ("nvfp4",))
        elif key.endswith("_w4a8") or formats == ("w4a8",):
            result[key] = Variant(key, ("w4a8",))
        elif key in trusted and "_nunchaku_" in key and key.endswith("_fp4"):
            result[key] = Variant(key, ("nvfp4",))
        elif len(formats) > 1:
            result[key] = Variant(key, formats)
    return result


def checkbox_variants(index) -> set[str]:
    """Exact checkbox rows whose edits select Custom, using the refreshed index.

    Inline encodings within one ordinary row are not checkbox alternatives.
    """
    groups = {}
    for mid, variant in index.items():
        groups.setdefault(variant.group, set()).add(mid)
    grouped = {mid for members in groups.values() if len(members) > 1 for mid in members}
    gpu_specific = {mid for mid, variant in index.items()
                    if variant.encodings in (("nvfp4",), ("w4a8",))}
    return grouped | gpu_specific


def compatible_ids(ids, index, cuda_major):
    """The user's hardware preferences for ordinary browsing, independent of replay."""
    hidden = {"nvfp4", "w4a8"}
    if cuda_major >= 12:
        hidden.remove("nvfp4")
    elif 8 <= cuda_major < 10:
        hidden.remove("w4a8")
    return [mid for mid in ids if mid not in index or not hidden.issuperset(index[mid].encodings)]


def inline_precision(variant, mode, quantization):
    """Select the existing precision setting for a model with multiple primary URLs."""
    if not variant or len(variant.encodings) < 2 or mode not in ("quality", "memory"):
        return None
    return min(variant.encodings, key=lambda encoding: format_rank(encoding, mode, quantization))


def ranked_groups(ids, index, mode, quantization):
    """Rank only compatible, checked options within each family of representations."""
    if mode not in ("memory", "quality"):
        return {}
    families = defaultdict(list)
    for mid in ids:
        if mid in index:
            families[index[mid].group].append(mid)

    def rank(mid):
        variant = index[mid]
        best = min(format_rank(encoding, mode, quantization) for encoding in variant.encodings)
        # If only GGUF choices remain, quality favors the least compressed file.
        return best, mid != variant.group, -format_rank(variant.encodings[0], "memory", quantization), mid

    return {min(members, key=rank): members for members in families.values() if len(members) > 1}
