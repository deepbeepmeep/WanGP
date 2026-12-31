# Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. See LICENSE and NOTICE.
# Modified for WanGP by DeepBeepMeep, 2026. Based on inference/model/text_encoder.py.
"""Qwen3.5-27B joint reference and prompt encoding for MAGI-2 Full."""

import math

import numpy as np
import torch
from accelerate import init_empty_weights
from mmgp import offload, runtime

from models.moss_image.text_encoder import TextEncoder
from shared import media_process
from shared.prompt_enhancer.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from shared.prompt_enhancer.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
from shared.utils import files_locator as fl
from shared.utils.phase_progress import GenerationAborted, set_phase_status, text_encoding_progress
from .assets import VISION_FILE, VISION_FOLDER, VISION_SHARD
from .references import FFMPEG, load_image, media_seconds, video_size
from .sampling import PREFIX


class JointTextEncoder(TextEncoder):
    def _encode(self, prompt, skip_layers):
        if isinstance(prompt, torch.Tensor):
            return super()._encode(prompt, skip_layers)
        ids, positions, features = prompt
        hidden = self.embed_tokens(ids)
        for start, rows in features:
            hidden[0, start:start + len(rows)].copy_(rows)
        return self._layers(hidden, positions, skip_layers)


def load_vision():
    config = Qwen3_5VisionConfig(depth=27, hidden_size=1152, num_heads=16, intermediate_size=4304, out_hidden_size=5120,
                                hidden_act="gelu_pytorch_tanh", num_position_embeddings=2304, in_channels=3, patch_size=16,
                                temporal_patch_size=2, spatial_merge_size=2, deepstack_visual_indexes=[])
    config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        tower = Qwen3_5VisionModel(config)
    path = fl.locate_file(f"{VISION_FOLDER}/{VISION_FILE}", error_if_none=False)
    options = {}
    if not path:
        path = fl.locate_file(f"{VISION_FOLDER}/{VISION_SHARD}")
        options["modelPrefix"] = "model.visual"
    splits = {"qkv": {"mapped_modules": ["q_proj", "k_proj", "v_proj"], "split_sizes": [config.hidden_size] * 3}}
    offload.load_model_data(tower, path, default_dtype=torch.bfloat16, fused_split_map=splits, **options)
    return tower.eval().requires_grad_(False)


def _video_frames(path):
    # Qwen processes pairs of frames at 2 fps, on a separate grid from the video VAE.
    width, height = video_size(path)
    count = max(2, math.ceil(min(30, media_seconds(path)) * 2))
    w, h = (max(1, round(side / 32)) * 32 for side in (width, height))
    area = round(count / 2) * 2 * h * w
    if area > 25165824 or area < 4096:
        scale = math.sqrt((25165824 if area > 25165824 else 4096) / (count * height * width))
        adjust = math.floor if area > 25165824 else math.ceil
        w, h = (max(1, adjust(side * scale / 32)) * 32 for side in (width, height))
    command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
               "-t", "30", "-i", str(path), "-map", "0:V:0", "-an", "-sn", "-vf", f"fps=2,scale={w}:{h}:flags=lanczos",
               "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    raw = media_process.run(command, capture_output=True, check=True).stdout
    if not raw or len(raw) % (h * w * 3):
        raise ValueError(f"Unable to decode reference video {path}")
    return torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).copy())


def _image_frames(image):
    from torchvision.transforms.functional import resize, InterpolationMode
    image = load_image(image)
    w, h = image.size
    width, height = (max(1, round(side / 32)) * 32 for side in (w, h))
    if width * height > 16777216 or width * height < 65536:
        scale = math.sqrt((16777216 if width * height > 16777216 else 65536) / (w * h))
        adjust = math.floor if width * height > 16777216 else math.ceil
        width, height = (max(1, adjust(side * scale / 32)) * 32 for side in (w, h))
    pixels = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)
    return resize(pixels, [height, width], InterpolationMode.BICUBIC, antialias=True).permute(1, 2, 0)[None]


def _patches(frames):
    count, height, width, _ = frames.shape
    if count % 2:
        frames = torch.cat((frames, frames[-1:]))
    t, h, w = frames.shape[0] // 2, height // 16, width // 16
    pixels = frames.float().div_(255).sub_(0.5).div_(0.5)
    pixels = pixels.reshape(t, 2, h // 2, 2, 16, w // 2, 2, 16, 3)
    return pixels.permute(0, 2, 5, 3, 6, 8, 1, 4, 7).reshape(-1, 1536), (t, h, w)


def _visual_features(refs, interrupted):
    if not refs.images and not refs.videos:
        return []
    set_phase_status("Encoding Visual References")
    tower = load_vision()
    manager = offload.profile({"reference_vision": tower}, 0, budgets={"reference_vision": 0}, quantizeTransformer=False)
    results = []
    def check_abort(*args):
        if interrupted():
            raise GenerationAborted
    hooks = [block.register_forward_hook(check_abort) for block in tower.blocks]
    try:
        device = runtime.execution_device(tower)
        for kind, sources, prepare in (("image", refs.images, _image_frames), ("video", refs.videos, _video_frames)):
            for index, source in enumerate(sources, 1):
                check_abort()
                set_phase_status(f"Encoding {kind.title()} Reference {index}/{len(sources)} for Prompt")
                frames = prepare(source)
                pixels, grid = _patches(frames)
                count = len(frames)
                del frames
                output = tower(pixels.to(device=device, dtype=torch.bfloat16), grid_thw=torch.tensor([grid], device=device))
                results.append((kind, index, grid, count, output.pooler_output.cpu()))
                del pixels, output
    finally:
        for hook in hooks:
            hook.remove()
        manager.release()
    return results


def _prompt_inputs(tokenizer, prompt, visual, audio_count, device):
    # Build exactly the released template. Tokenize the final newline and the prompt
    # separately to prevent a BPE merge at the start of the conditioning suffix.
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    message = PREFIX.removesuffix("User Prompt:")
    grids = []
    for ordinal, (kind, index, (t, h, w), count, rows) in enumerate(visual, 1):
        name = "figure" if kind == "image" else "video"
        message += f"ref_{ordinal} / {name}_{index}: "
        for frame, features in enumerate(rows.chunk(t)):
            if kind == "video":
                timestamp = (2 * frame + min(count - 1, 2 * frame + 1)) / 4
                message += f"<{timestamp:.1f} seconds>"
            message += f"<|vision_start|><|{kind}_pad|><|vision_end|>"
            grids.append((h // 2, w // 2, features))
        message += "\n"
    for index in range(1, audio_count + 1):
        message += f"ref_{len(visual) + index} / audio_{index}: [音频素材]\n"
    content = encode(prompt)
    if len(content) > 16384:
        raise ValueError("MAGI-2 accepts up to 16384 prompt tokens")
    prefix = encode(message + "User Prompt:") + encode("\n")
    start_token = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ids, positions, features = [], [], []
    cursor = offset = 0

    def text(tokens):
        nonlocal offset
        ids.extend(tokens)
        positions.append(torch.arange(offset, offset + len(tokens), dtype=torch.long, device="cpu").expand(3, -1))
        offset += len(tokens)

    for h, w, rows in grids:
        at = prefix.index(start_token, cursor) + 1
        text(prefix[cursor:at])
        features.append((len(ids), rows))
        ids.extend([prefix[at]] * len(rows))
        cells = torch.arange(h * w, dtype=torch.long, device="cpu")
        positions.append(torch.stack((torch.zeros_like(cells), cells // w, cells % w)) + offset)
        cursor = at + 1
        offset += max(h, w)
    text(prefix[cursor:])
    start = len(ids)
    text(content + encode("<|im_end|>\n"))
    return (torch.tensor([ids], device=device), torch.cat(positions, dim=1).unsqueeze(1).to(device), features), start


def encode_prompt(encoder, tokenizer, prompt, refs, interrupted):
    visual = _visual_features(refs, interrupted)
    inputs, start = _prompt_inputs(tokenizer, prompt, visual, refs.parents.count(-1), runtime.execution_device(encoder))
    with text_encoding_progress(encoder.layers[:-2], prompt_count=1, calls=1):
        # A contiguous suffix can still retain the entire visual context.
        hidden = encoder([inputs], skip_layers=2)[0][0, start:].clone()
    if not torch.isfinite(hidden).all():
        raise ValueError("MAGI-2 reference prompt encoder returned nonfinite features")
    return hidden
