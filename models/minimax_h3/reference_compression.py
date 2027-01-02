# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Reference compression of MiniMax H3 Ref2VA (CodecOPSD, arXiv 2611.31184): the tokens of the reference pictures and videos that an
H.264 encoder spends neither motion nor residual on are left out of the packed sequence (shared.codec_pruning), and a LoRA of the
model itself, applied to the remaining reference rows only (mmgp offload.own_lora), keeps the result close to the one with
every token. The LoRA is one of the model's LoRAs in its LoRA folder: the pipeline adds it to the generation's LoRAs
(get_loras_transformer), which downloads it on first use.

The same setting offers PCRG (arXiv 2611.22717), training-free and without a LoRA: the most redundant tokens of each reference (flat in
its VAE latent and, in a video, static) are candidates to leave out, and the candidates the prompt attends to in the text encoder
(text_encoder.IMPORTANCE_LAYER) stay. The tokens are chosen once the prompt is encoded (pcrg_kept_tokens)."""
import os
from concurrent.futures import ThreadPoolExecutor

import torch

from shared import codec_pruning

H3_REFERENCE_COMPRESSION_SETTING = "h3_reference_compression"
H3_REFERENCE_COMPRESSION_DROPS = {"on": 0.7, "strong": 0.9, "pcrg": 0.7}  # share of each reference video's tokens left out; pictures follow their own threshold (PCRG: PCRG_PICTURE_DROP)
H3_REFERENCE_COMPRESSION_PCRG = "pcrg"
H3_REFERENCE_COMPRESSION = {
    "id": H3_REFERENCE_COMPRESSION_SETTING, "name": "Compress References", "label": "Compress Control Video and Reference Frames for up to x2 faster Generation",
    "type": "dropdown", "default": "off", "video_prompt_type": "IV",  # shown with reference pictures or a reference / control video
    "choices": [("Off", "off"), ("On [static and flat areas of the references are left out]", "on"),
                ("Strong [reference videos keep a tenth of their tokens: effects, calm footage]", "strong"),
                ("PCRG [flat and static areas the prompt does not mention are left out, no LoRA]", H3_REFERENCE_COMPRESSION_PCRG)],
}
H3_REFERENCE_LORA_KEY = "minimax_h3_lora_reference_compression"  # model def: the URL of the LoRA that goes with the compression
H3_REFERENCE_LORA_FILE = "minimax_h3_ref2va_codecopsd_lora_bf16.safetensors"  # its metadata says lora_rows = model: mmgp keeps it off but on the rows the model gives it
REFERENCE_LORA = os.environ.get("WGP_H3_REFERENCE_LORA", "1") != "0"  # comparison switch: 0 leaves tokens out without the LoRA
REFERENCE_LORA_TEST_FILE = os.environ.get("WGP_H3_REFERENCE_LORA_FILE")  # development: another LoRA file in its place
# "exact" leaves out the share of each reference video and no more; "max" (comparison switch, the method's default) leaves out more when the
# video's threshold decision does: an almost still, flat video (a 3D mock-up) then keeps about 1 % of its tokens, and the picture showed a
# plain slab in the background that it does not show at the share
REFERENCE_SELECT = os.environ.get("WGP_H3_REFERENCE_SELECT", "exact")
PCRG_PICTURE_DROP = 0.5  # share of each reference picture's tokens that PCRG makes candidates to leave out
PCRG_THRESHOLD = 0.4  # candidates whose importance to the prompt is above it stay
PCRG_TILE = 3  # a reference video leaves out the same tokens in every frame, taken in turn from each 3 x 3 tile of tokens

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


def reference_compression_pcrg(custom_settings):
    """Whether the compression is PCRG: its tokens are chosen from the latents and the prompt, with no LoRA."""
    return (custom_settings or {}).get(H3_REFERENCE_COMPRESSION_SETTING) == H3_REFERENCE_COMPRESSION_PCRG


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


def _scaled(values):
    return (values - values.min()) / (values.max() - values.min() + 1e-9)


def pcrg_kept_tokens(latent, drop, importance=None):
    """PCRG: the tokens a reference keeps (latent [1, C, T, H, W]), in the row order of its latent (frames, rows, columns): a flat bool
    tensor. The share `drop` of its most redundant tokens are candidates to leave out; a token's redundancy is 1 - the spatial gradient of
    the mean of its latent, averaged in a video with 1 - its variance over the frames. A video leaves out the same tokens in every frame,
    the tiles of PCRG_TILE x PCRG_TILE tokens taking turns, so that no area of the frame loses all of them. Candidates whose importance
    (a [rows, columns] map in [0, 1], any grid: the attention the prompt pays to them in the text encoder) is above PCRG_THRESHOLD stay."""
    channels, frames, height, width = latent.shape[1:]
    rows, columns = height // 2, width // 2
    tokens = latent[0].float().reshape(channels, frames, rows, 2, columns, 2).mean(dim=(3, 5)).cpu()
    mean = tokens.mean(dim=(0, 1))
    edge = torch.zeros_like(mean)
    edge[:, :-1] += (mean[:, 1:] - mean[:, :-1]).abs()
    edge[:-1] += (mean[1:] - mean[:-1]).abs()
    redundancy = 1.0 - _scaled(edge.flatten())
    if frames == 1:
        candidates = torch.zeros(redundancy.numel(), dtype=torch.bool)
        candidates[torch.argsort(redundancy, descending=True, stable=True)[:round(drop * redundancy.numel())]] = True
    else:
        redundancy = 0.5 * (redundancy + 1.0 - _scaled(tokens.var(dim=1).mean(dim=0).flatten()))
        tile = (torch.arange(rows) // PCRG_TILE).repeat_interleave(columns) * -(-columns // PCRG_TILE) + (torch.arange(columns) // PCRG_TILE).repeat(rows)
        order = torch.argsort(tile - 0.5 * redundancy)  # tokens grouped by tile, the most redundant first
        counts = torch.bincount(tile)
        count = counts[tile[order]]
        first = counts.cumsum(0)[tile[order]] - count
        rank = torch.empty_like(redundancy)
        rank[order] = (torch.arange(redundancy.numel()) - first + 0.5) / count  # its place in its tile, from 0 to 1
        candidates = torch.zeros(redundancy.numel(), dtype=torch.bool)
        candidates[torch.argsort(rank - 1e-3 * redundancy)[:round(drop * redundancy.numel())]] = True
    if importance is not None:
        importance = torch.nn.functional.interpolate(importance[None, None].float().cpu(), size=(rows, columns), mode="bilinear", align_corners=False)
        candidates &= importance.flatten() <= PCRG_THRESHOLD
    return (~candidates).repeat(frames)
