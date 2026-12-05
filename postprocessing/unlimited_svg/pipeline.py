# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Unlimited-SVG pipeline: an image redrawn as SVG markup.

- UnlimitedSVG(lm_files, vision_file, assets_dir, lm_features, kv_cache_int8=True): .transformer is the DeepSeek-V2 decoder (dense weights; routed experts as MMGP
  expert banks), .vision the DeepEncoder. MMGP manages both (the caller's offload profile).
- generate(image, temperature=0.0, max_new_tokens=30000, seed=0, on_text=None, abort_fn=None) -> {"svg": str | None (framed on the image), "raw_text": str,
  "token_ids": list, "tokens": int, "truncated": bool, "looped": bool, "finished": bool}, None when interrupted. A drawing that starts repeating
  itself is resumed from where the repetition began with sampling (looped), up to RESUMES times; then its open elements are closed. on_text(raw_text, token_count) receives the markup written so far (throttled by the engine).

Input preparation follows the release: EXIF orientation, transparency flattened onto white, the long edge scaled to 2048 and the image centered on
a 2048 x 2048 gray canvas; the prompt is "<image> SVG:" after the beginning-of-sentence token."""
import json
import math
import re
from pathlib import Path
from xml.etree import ElementTree

import torch
from mmgp import offload, runtime
from PIL import Image, ImageOps

from .deepencoder import IMAGE_SIZE, DeepEncoder, image_token_count

IMAGE_TOKEN_ID = 128815
BOS_ID, EOS_ID = 0, 1
PROMPT_SUFFIX = " SVG:"
PAD_COLOR = (127, 127, 127)
SVG_PATTERN = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
# defaults of DeepseekV2Config that the released language config leaves out
LM_DEFAULTS = {"rms_norm_eps": 1e-6, "rope_theta": 10000.0, "norm_topk_prob": False, "routed_scaling_factor": 1.0, "moe_layer_freq": 1, "attention_bias": False, "hidden_act": "silu",
               "tie_word_embeddings": False}


def lm_config(config):
    from transformers import PretrainedConfig
    values = {**LM_DEFAULTS, **{key: value for key, value in config["language_config"].items() if key not in ("architectures", "auto_map", "torch_dtype")}}
    return PretrainedConfig(**values, torch_dtype="bfloat16")


def load_language_model(files, config, use_triton):
    """The DeepSeek-V2 decoder (dense file, then the routed-expert file) on meta, loaded from mmap; the routers stay as stored."""
    from shared.llm_engines.lmgp.models.deepseek_v2 import DeepseekV2ForCausalLM
    with torch.device("meta"):
        model = DeepseekV2ForCausalLM(lm_config(config), use_triton=use_triton).to(torch.bfloat16)
    offload.load_model_data(model, [str(path) for path in files], writable_tensors=False, default_dtype=None)
    model._convertWeightsFloatTo = None
    model._model_dtype = torch.bfloat16
    model._mm_graph_keys = 32  # its decoding passes: one token
    model._mm_graph_placement_key = True  # only MMGP moves its weights: the key of a whole-model graph is checked in constant time
    for block in model.model.layers:
        block._mm_graph_keys = 32
    # INT8 KV cache of a full-length drawing (12 layers x 2 x 1280 values per token, with their scales) and the activations, beside the weights MMGP keeps in RAM
    model._mm_cpu_compute_reserve = model.config.max_position_embeddings * 2 * model.config.hidden_size * model.config.num_hidden_layers * 9 // 8 + (1 << 30)
    runtime.map_in_ram(model.model.embed_tokens)  # the head is not tied to it: the prompt and each decoding pass read a few rows over the bus
    return model.eval()


def load_vision(file):
    with torch.device("meta"):
        vision = DeepEncoder().to(torch.bfloat16)
    offload.load_model_data(vision, str(file), writable_tensors=False, default_dtype=torch.bfloat16)
    return vision.eval()


def prepare_image(image):
    """[1, 3, 2048, 2048] in [-1, 1]: the release's padding of the whole image onto the gray canvas."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, (255, 255, 255))
        image.paste(rgba, mask=rgba.getchannel("A"))
    image = ImageOps.pad(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BICUBIC, color=PAD_COLOR)
    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(IMAGE_SIZE, IMAGE_SIZE, 3).permute(2, 0, 1)
    return (pixels.float().div_(255).sub_(0.5).div_(0.5))[None]


TAG_PATTERN = re.compile(r"<(/?)([A-Za-z][\w:.-]*)[^<>]*?(/?)>")


def close_svg(raw_text):
    """The drawing written so far as a well-formed SVG: cut after its last complete tag, a closing tag closing the elements still open inside
    it (a resumed drawing may close fewer groups than it opened), stray closing tags dropped, its open elements closed; None before the first."""
    start = raw_text.find("<svg")
    end = raw_text.rfind(">")
    if start < 0 or end < start:
        return None
    text, pieces, stack, position = raw_text[start:end + 1], [], [], 0
    for match in TAG_PATTERN.finditer(text):
        closing, name, empty = match.groups()
        if closing:
            pieces.append(text[position:match.start()])
            position = match.start() if name in stack else match.end()  # a closing tag of nothing open is dropped
            while name in stack:
                inner = stack.pop()
                if inner != name:
                    pieces.append(f"</{inner}>")
                else:
                    break
            if not stack:  # the root is closed: anything after it is not part of the drawing
                pieces.append(text[position:match.end()])
                position = len(text)
                break
        elif not empty:
            stack.append(name)
    pieces.append(text[position:])
    text = "".join(pieces) + "".join(f"</{name}>" for name in reversed(stack))
    try:
        ElementTree.fromstring(text)
    except ElementTree.ParseError:
        return None
    return text


ROOT_PATTERN = re.compile(r"<svg\b[^>]*>")
SIZE_ATTRIBUTES = re.compile(r'\s(?:width|height|viewBox)="[^"]*"')


ID_PATTERN = re.compile(r'(\sid=")([^"]+)(")')
OPEN_TAG = re.compile(r"<([A-Za-z][\w:.-]*)\b[^<>]*>")
HREF = re.compile(r'(\s(?:xlink:)?href="#)([^"]+)(")')
URL = re.compile(r"(url\(\s*['\"]?#)([^)'\"\s]+)")
PAINT = {"linearGradient", "radialGradient", "pattern", "clipPath", "mask", "filter", "marker"}  # what url(#...) designates


def unique_ids(svg):
    """The drawing with its ids made unique. The model sometimes gives one name to a paint definition and a shape (<linearGradient
    id="node-fill"> beside <ellipse id="node-fill">, then <use href="#node-fill" fill="url(#node-fill)">, or <g id="face"> beside a gradient
    "face"): a renderer resolves both references to the first, leaving shapes unpainted or undrawn. Later duplicates get a numbered suffix,
    and each reference goes to the element of its kind: url(...) to a gradient, pattern, clip, mask, filter or marker, href to a shape
    (a gradient's href to a gradient)."""
    kinds, seen = {}, {}  # name -> [(new name, paint)]

    def rename_tag(match):
        tag = match.group(0)
        found = ID_PATTERN.search(tag)
        if found is None:
            return tag
        name = found.group(2)
        seen[name] = seen.get(name, 0) + 1
        new = name if seen[name] == 1 else f"{name}-{seen[name]}"
        kinds.setdefault(name, []).append((new, match.group(1) in PAINT))
        return tag if new == name else tag[:found.start(2)] + new + tag[found.end(2):]
    svg = OPEN_TAG.sub(rename_tag, svg)
    duplicated = {name: entries for name, entries in kinds.items() if len(entries) > 1}
    if not duplicated:
        return svg

    def target(name, paint):
        entries = duplicated.get(name)
        return name if entries is None else next((new for new, kind in entries if kind == paint), entries[0][0])

    def retarget_tag(match):
        tag, paint_href = match.group(0), match.group(1) in PAINT
        tag = HREF.sub(lambda ref: ref.group(1) + target(ref.group(2), paint_href) + ref.group(3), tag)
        return URL.sub(lambda ref: ref.group(1) + target(ref.group(2), True), tag)
    svg = OPEN_TAG.sub(retarget_tag, svg)
    return URL.sub(lambda ref: ref.group(1) + target(ref.group(2), True), svg)  # url(#...) in <style> text


def fit_to_image(svg, size):
    """The drawing framed on the image of size (width, height): the model draws on the square canvas the image was padded to, so its
    viewBox is cropped to the image's centered area and its size set to the image's (the coordinates are unchanged); its ids made unique."""
    root = ROOT_PATTERN.match(svg)
    box = re.search(r'viewBox="([^"]+)"', root.group())
    if box is None:
        return svg
    x, y, w, h = map(float, box.group(1).replace(",", " ").split())
    width, height = size
    scale = min(w / width, h / height)
    crop_w, crop_h = width * scale, height * scale
    viewbox = f"{x + (w - crop_w) / 2:.6g} {y + (h - crop_h) / 2:.6g} {crop_w:.6g} {crop_h:.6g}"
    tag = SIZE_ATTRIBUTES.sub("", root.group()).replace("<svg", f'<svg width="{width}" height="{height}" viewBox="{viewbox}"', 1)
    return unique_ids(tag + svg[root.end():])


PATH_TOKEN = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
PATH_ARGS = {"m": 2, "l": 2, "h": 1, "v": 1, "c": 6, "s": 4, "q": 4, "t": 2, "a": 7, "z": 0}
ATTRIBUTE = re.compile(r'([\w:-]+)="([^"]*)"')
NUMBER = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
DRAWN = {"path", "line", "polyline", "polygon", "rect", "circle", "ellipse", "text"}
UNDRAWN = {"defs", "clipPath", "mask", "pattern", "symbol", "marker"}  # their contents are not drawn where they are written


def _path_end(d):
    """The current point after a path's data (where the pen stopped)."""
    x = y = start_x = start_y = 0.0
    command, values = None, []
    for token in PATH_TOKEN.findall(d):
        if token.isalpha():
            command, values = token, []
            if command in "Zz":
                x, y = start_x, start_y
            continue
        if command is None or command in "Zz":
            continue
        values.append(float(token))
        count = PATH_ARGS[command.lower()]
        if len(values) < count:
            continue
        relative, kind = command.islower(), command.lower()
        if kind == "h":
            x = x * relative + values[0]
        elif kind == "v":
            y = y * relative + values[0]
        else:
            x, y = x * relative + values[-2], y * relative + values[-1]
        if kind == "m":
            start_x, start_y = x, y
            command = "l" if relative else "L"  # further pairs after a move are lines
        values = []
    return x, y


def _pen_position(name, attributes):
    def number(key):
        value = NUMBER.match(attributes.get(key, "").strip())
        return float(value.group()) if value else 0.0
    if name == "path":
        return _path_end(attributes.get("d", ""))
    if name == "line":
        return number("x2"), number("y2")
    if name in ("polyline", "polygon"):
        points = [float(value) for value in NUMBER.findall(attributes.get("points", ""))]
        return (points[-2], points[-1]) if len(points) >= 2 else None
    if name == "rect":
        return number("x") + number("width"), number("y") + number("height")
    if name in ("circle", "ellipse"):
        return number("cx"), number("cy")
    return number("x"), number("y")


TRANSFORM = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")


def _matrix(transform):
    """The affine matrix (a, b, c, d, e, f) of an SVG transform attribute."""
    result = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    for kind, arguments in TRANSFORM.findall(transform or ""):
        v = [float(value) for value in NUMBER.findall(arguments)]
        if kind == "matrix":
            step = tuple(v[:6])
        elif kind == "translate":
            step = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0)
        elif kind == "scale":
            step = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif kind == "rotate":
            cos, sin = math.cos(math.radians(v[0])), math.sin(math.radians(v[0]))
            cx, cy = (v[1], v[2]) if len(v) > 2 else (0, 0)
            step = (cos, sin, -sin, cos, cx - cos * cx + sin * cy, cy - sin * cx - cos * cy)
        else:
            tan = math.tan(math.radians(v[0]))
            step = (1, 0, tan, 1, 0, 0) if kind == "skewX" else (1, tan, 0, 1, 0, 0)
        a, b, c, d, e, f = result
        result = (a * step[0] + c * step[1], b * step[0] + d * step[1], a * step[2] + c * step[3], b * step[2] + d * step[3],
                  a * step[4] + c * step[5] + e, b * step[4] + d * step[5] + f)
    return result


def with_pen(svg):
    """A closed drawing with a mark on top where the pen stopped: the end of its last drawn element, through its groups' transforms."""
    root = ElementTree.fromstring(svg)
    last = None

    def visit(element, matrices):
        nonlocal last
        name = element.tag.rsplit("}", 1)[-1]
        if name in UNDRAWN:
            return
        matrices = matrices + [element.get("transform")]
        if name in DRAWN:
            last = (name, element.attrib, matrices)
        for child in element:
            visit(child, matrices)
    visit(root, [])
    if last is None:
        return svg
    name, attributes, matrices = last
    try:
        x, y = _pen_position(name, attributes)
        for transform in reversed(matrices):
            a, b, c, d, e, f = _matrix(transform)
            x, y = a * x + c * y + e, b * x + d * y + f
    except (TypeError, ValueError, IndexError):
        return svg
    box = re.search(r'viewBox="([^"]+)"', ROOT_PATTERN.match(svg).group())
    radius = (float(box.group(1).replace(",", " ").split()[2]) if box else 1024) * 0.012
    mark = f'<circle cx="{x:.6g}" cy="{y:.6g}" r="{radius:.4g}" fill="#ff2d2d" stroke="#ffffff" stroke-width="2" vector-effect="non-scaling-stroke"/>'
    end = svg.rfind("</svg>")
    return svg[:end] + mark + svg[end:]


def drawing_so_far(raw_text, size, pen=False):
    """The drawing written so far, closed and framed on the image (with a mark where the pen stopped), None before its first complete element."""
    svg = close_svg(raw_text)
    return None if svg is None else fit_to_image(with_pen(svg) if pen else svg, size)


def rasterize(svg, size):
    """RGB image of the drawing at size (width, height), on white; references to files outside the drawing are dropped."""
    from shared.deepy import svg_drawing
    if references := svg_drawing.references(svg):
        svg = svg_drawing.rewrite(svg, {reference: "" for reference in references})
    image = svg_drawing.rasterize(svg, size[0], None, "white").convert("RGB")
    return image if image.size == tuple(size) else image.resize(tuple(size), Image.Resampling.LANCZOS)


LOOP_LINES, LOOP_PERIOD = 12, 4  # a drawing whose last lines repeat one element (or a block of up to 4 lines) over 12 lines is looping
RESUMES, RESUME_TEMPERATURE = 2, 0.6  # a looping drawing is resumed before the repetition, sampled (the release's advice for photos)


class _Looping(Exception):
    def __init__(self, raw_text):
        self.raw_text = raw_text


def loop_start(raw_text):
    """Where a drawing starts repeating itself (the same complete lines again and again, as greedy decoding of photos can), None when it
    does not: identical consecutive elements draw nothing new."""
    lines = raw_text.splitlines(keepends=True)[:-1]  # the last line may still be written
    for period in range(1, LOOP_PERIOD + 1):
        block, end, count = [line.strip() for line in lines[-period:]], len(lines), 0
        while end >= period and [line.strip() for line in lines[end - period:end]] == block:
            end, count = end - period, count + 1
        if count >= 4 and count * period >= LOOP_LINES:
            return sum(len(line) for line in lines[:end])
    return None


def extract_svg(raw_text):
    """The first complete <svg> element of the output, None when there is none or it is not well-formed XML."""
    match = SVG_PATTERN.search(raw_text)
    if match is None:
        return None
    try:
        ElementTree.fromstring(match.group())
    except ElementTree.ParseError:
        return None
    return match.group()


class UnlimitedSVG:
    def __init__(self, lm_files, vision_file, assets_dir, lm_features, kv_cache_int8=True):
        from transformers import PreTrainedTokenizerFast
        self.assets_dir, self.lm_file, self.lm_features = Path(assets_dir), str(lm_files[0]), lm_features
        self.config = json.loads((self.assets_dir / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(self.assets_dir / "tokenizer.json"))
        self.transformer = load_language_model(lm_files, self.config, lm_features.triton)
        self.transformer._lm_engine_mmgp = True  # MMGP manages its weights: the engine sizes its KV cache without reading the free VRAM
        self.transformer._lm_engine_mmgp_graphs = lm_features.graphs  # decoding passes are MMGP graphs: the LM may stream its layers
        self.vision = load_vision(vision_file)
        self.kv_cache_int8 = kv_cache_int8
        self.engine = None

    def release(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    def _engine(self):
        if self.engine is None:
            from shared.llm_engines.lmgp.vllm_support import TextEngine
            self.engine = TextEngine(self.transformer, self.lm_file, self.tokenizer, enforce_eager=not self.lm_features.graphs, kv_cache_int8=self.kv_cache_int8)
        return self.engine

    def prompt(self, features):
        """The prompt ids and their embeddings: the image tokens' rows replaced by the DeepEncoder's features."""
        ids = [BOS_ID] + [IMAGE_TOKEN_ID] * features.shape[0] + self.tokenizer.encode(PROMPT_SUFFIX, add_special_tokens=False)
        runtime.ensure_loaded(self.transformer)
        embeds = self.transformer.model.embed_tokens(torch.tensor(ids, dtype=torch.long, device=runtime.execution_device(self.transformer)))
        embeds[1:1 + features.shape[0]] = features.to(device=embeds.device, dtype=embeds.dtype)
        return ids, embeds

    @torch.inference_mode()
    def encode(self, image, check_abort=None):
        from shared.attention import attention_shared_state
        device = runtime.execution_device(self.vision)
        with attention_shared_state():
            features = self.vision(prepare_image(image).to(device), check_abort)
        if features.shape[0] != image_token_count():
            raise RuntimeError(f"DeepEncoder returned {features.shape[0]} image embeddings, {image_token_count()} expected")
        return features

    @torch.inference_mode()
    def generate(self, image, temperature=0.0, max_new_tokens=30000, seed=0, on_text=None, abort_fn=None):
        def check_abort():
            if abort_fn is not None and abort_fn():
                raise InterruptedError("Vectorization interrupted")

        try:
            return self._generate(image, temperature, max_new_tokens, seed, on_text, check_abort)
        except InterruptedError:
            return None

    def _generate(self, image, temperature, max_new_tokens, seed, on_text, check_abort):
        """The drawing, resumed with sampling where it starts repeating itself (RESUMES times at most), within max_new_tokens in all."""
        from shared.llm_engines.lmgp import SamplingParams
        from shared.llm_engines.lmgp.engine.block_manager import BlockManager
        from shared.llm_engines.lmgp.layers.kv_formats import overlay_slots
        image_ids, image_embeds = self.prompt(self.encode(image, check_abort))
        engine = self._engine()
        engine.reserve_runtime(len(image_ids), max_new_tokens, 1.0)  # the capacity of every attempt: a resumed prompt holds the tokens it replaces
        engine._ensure_llm()
        llm = engine._llm
        llm.scheduler.eos = EOS_ID
        llm.model_runner.ensure_runtime_ready()
        placed = [runtime.place_experts(self.transformer)]
        text, text_ids, ended, looped, truncated = "", [], False, False, False
        for attempt in range(RESUMES + 1):
            budget = max_new_tokens - len(text_ids)
            if budget <= 0:
                truncated = True
                break
            prefix = text

            def report(raw_text="", token_count=0, **_event):
                # the engine's throttled stream (3 per second): no Python between decoding passes
                check_abort()
                if (start := loop_start(raw_text)) is not None:  # repeating itself: resumed from where the repetition began
                    raise _Looping(raw_text[:start])
                if not placed[0]:  # GPU copies of the experts once MMGP accepts (after the first passes)
                    placed[0] = runtime.place_experts(self.transformer)
                if on_text is not None:
                    on_text(prefix + raw_text, len(text_ids) + token_count)

            ids = image_ids + text_ids
            embeds = image_embeds if not text_ids else torch.cat([image_embeds, self.transformer.model.embed_tokens(torch.tensor(text_ids, dtype=torch.long, device=image_embeds.device))])
            # greedy as asked for the first attempt; sampled once it repeated itself (the release's advice for photos)
            current = temperature if attempt == 0 else max(temperature, RESUME_TEMPERATURE)
            sampling = dict(temperature=1.0, top_k=1) if current <= 0 else dict(temperature=float(current))
            params = SamplingParams(max_tokens=budget, seed=seed + attempt, **sampling)
            positions = torch.arange(len(ids), dtype=torch.long, device="cpu").repeat(3, 1)
            # prompts differ by their image embeddings, not by their token ids: no prefix may be reused from an earlier request
            llm.scheduler.block_manager = BlockManager(llm.config.num_kvcache_blocks, llm.config.kvcache_block_size, overlay_slots(llm.config))
            try:
                generated = list(llm.generate_embedded([ids], [embeds], [positions], params, use_tqdm=False, stream_callback=report)[0]["token_ids"])
                ended = bool(generated) and generated[-1] == EOS_ID
                text += self.tokenizer.decode(generated[:-1] if ended else generated)
                text_ids = self.tokenizer.encode(text, add_special_tokens=False)
                truncated = not ended
                break
            except _Looping as stop:
                looped, text = True, prefix + stop.raw_text
                text_ids = self.tokenizer.encode(text, add_special_tokens=False)
            finally:
                llm.reset()
        size = ImageOps.exif_transpose(image).size
        svg = extract_svg(text) if ended else None
        svg = drawing_so_far(text, size) if svg is None else fit_to_image(svg, size)
        return {"svg": svg, "raw_text": text, "token_ids": text_ids, "tokens": len(text_ids), "truncated": truncated or not ended and not looped, "looped": looped,
                "finished": ended}
