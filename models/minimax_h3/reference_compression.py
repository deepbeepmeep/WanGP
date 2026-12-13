# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Reference compression of MiniMax H3 Ref2VA (CodecOPSD, arXiv 2611.31184): the tokens of the reference pictures and videos that an
H.264 encoder spends neither motion nor residual on are left out of the packed sequence (shared.codec_pruning), and a LoRA of the
model itself, applied to the remaining reference rows only (mmgp offload.own_lora), keeps the result close to the one with
every token. The LoRA is one of the model's LoRAs in its LoRA folder: the pipeline adds it to the generation's LoRAs
(get_loras_transformer), which downloads it on first use."""
import os
from concurrent.futures import ThreadPoolExecutor

from shared import codec_pruning

H3_REFERENCE_COMPRESSION_SETTING = "h3_reference_compression"
H3_REFERENCE_COMPRESSION_DROPS = {"on": 0.7, "strong": 0.9}  # share of each reference video's tokens left out; pictures follow their own threshold
H3_REFERENCE_COMPRESSION = {
    "id": H3_REFERENCE_COMPRESSION_SETTING, "name": "Compress References", "label": "Compress Control Video and Reference Frames for up to x2 faster Generation",
    "type": "dropdown", "default": "off", "video_prompt_type": "IV",  # shown with reference pictures or a reference / control video
    "choices": [("Off", "off"), ("On [static and flat areas of the references are left out]", "on"),
                ("Strong [reference videos keep a tenth of their tokens: effects, calm footage]", "strong")],
}
H3_REFERENCE_LORA_KEY = "minimax_h3_lora_reference_compression"  # model def: the URL of the LoRA that goes with the compression
H3_REFERENCE_LORA_FILE = "minimax_h3_ref2va_codecopsd_lora_bf16.safetensors"  # its metadata says lora_rows = model: mmgp keeps it off but on the rows the model gives it
REFERENCE_LORA = os.environ.get("WGP_H3_REFERENCE_LORA", "1") != "0"  # comparison switch: 0 leaves tokens out without the LoRA
REFERENCE_LORA_TEST_FILE = os.environ.get("WGP_H3_REFERENCE_LORA_FILE")  # development: another LoRA file in its place
# "exact" leaves out the share of each reference video and no more; "max" (comparison switch, the method's default) leaves out more when the
# video's threshold decision does: an almost still, flat video (a 3D mock-up) then keeps about 1 % of its tokens, and the picture showed a
# plain slab in the background that it does not show at the share
REFERENCE_SELECT = os.environ.get("WGP_H3_REFERENCE_SELECT", "exact")

_pool = None


def reference_compression_drop(custom_settings, video_prompt_type=None):
    """The share of each reference video's tokens to leave out, None when the compression is off or, given the generation's
    video_prompt_type, when it has nothing to compress: no reference picture (I) and no reference or in-context control video (V; with G
    the video is the one being denoised, with 2 an aligned guide: neither is a reference)."""
    drop = H3_REFERENCE_COMPRESSION_DROPS.get((custom_settings or {}).get(H3_REFERENCE_COMPRESSION_SETTING) or "off")
    if drop is not None and video_prompt_type is not None:
        flags = video_prompt_type or ""
        if "I" not in flags and not ("V" in flags and "G" not in flags and "2" not in flags):
            return None
    return drop


def submit_reference_masks(frames, kind, drop):
    """A future of the masks of a reference (frames [C, T, H, W], a picture one frame): computed in a thread while the VAE encodes it."""
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="h3-reference-masks")
    return codec_pruning.submit(_pool, frames.cpu(), kind, drop=drop if kind == "video" else None, select=REFERENCE_SELECT)


def kept_tokens(future, latent):
    """The tokens a reference keeps, in the row order of its latent (frames, rows, columns): a flat bool tensor."""
    keep = future.result().keep
    tokens = (latent.shape[2], latent.shape[-2] // 2, latent.shape[-1] // 2)
    if tuple(keep.shape) != tokens:
        raise ValueError(f"MiniMax H3 reference compression: masks of {tuple(keep.shape)} tokens for a reference of {tokens}")
    return keep.reshape(-1)
