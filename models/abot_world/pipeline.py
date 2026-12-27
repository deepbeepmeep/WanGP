# Adapted from AMAP CV Lab ABot-World Iris, Apache-2.0. See LICENSE and NOTICE.
import io
import json
import queue
import time
import uuid
import zipfile
from copy import copy

import numpy as np
import torch
from accelerate import init_empty_weights
from mmgp import offload, runtime
from PIL import Image
from safetensors.torch import load, save
from tqdm import tqdm

from models.wan.modules.t5 import T5EncoderModel
from models.wan.modules.vae2_2 import Wan2_2_VAE
from models.wan.modules.vae import _use_fast
from shared.cuda_memory import mmgp_vram_allocator
from shared.image_vae import tiling
from shared.utils import files_locator as fl
from shared.utils.phase_progress import check_abort, generation_progress, set_phase_status, text_encoding_progress, vae_decoding_progress
from shared.utils.text_encoder_cache import TextEncoderCache
from shared.utils.world_exploration import EXPLORE_PROMPT, exploration_for
from shared.utils.world_instructions import split_instructions
from .action_conditions import ActionConditions
from .decoder_state import DecoderState, auto_mode
from .history import IrisHistory
from .iris_handler import CHUNK, CONTROLS, FPS, VAE_MODES, WINDOW, WINDOWS
from .transformer import IrisTransformer, REF_ROWS, WIDTH

BODY_KEYS = {"jump": "Space", "crouch": "Ctrl", "sprint": "Shift", "attack": "MouseLeft", "aim": "MouseRight", "roll": "Alt"}
SIGMAS = tuple(5 * s / (1 + 4 * s) for s in (1., .75, .5, .25))


def jpeg(frame, thumbnail=False):
    buffer = io.BytesIO()
    image = Image.fromarray(frame.permute(1, 2, 0).contiguous().numpy())
    if thumbnail:
        image.thumbnail((320, 320))
    image.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue()


class IrisWorld:
    def __init__(self, filename, model_type, text_filename, vae_dtype, save_quantized):
        self.model_type = model_type
        filename = filename[0] if isinstance(filename, (tuple, list)) else filename
        with init_empty_weights():
            self.transformer = IrisTransformer()
        offload.load_model_data(self.transformer, filename, default_dtype=torch.bfloat16, writable_tensors=False)
        self.transformer.eval().requires_grad_(False)
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(self.transformer, model_type, filename, torch.bfloat16, None)
        self.text_encoder = T5EncoderModel(512, torch.bfloat16, torch.device("cpu"), text_filename, fl.locate_folder("umt5-xxl"))
        self.vae = Wan2_2_VAE(vae_pth=fl.locate_file("Wan2.2_VAE.safetensors"), dtype=vae_dtype, device="cpu")
        self.text_cache = TextEncoderCache()
        self._interrupt = False
        self.history = None
        self.decoder_state = None
        self.tile = 0
        self.close_session()

    @property
    def device(self):
        return runtime.execution_device(self.transformer)

    def close_session(self):
        if self.decoder_state is not None:
            self.decoder_state.close()
            if self.decoder_state.mode != "vram":
                runtime.unload(self.vae.model)
            self.decoder_state = None
        if self.history is not None:
            self.history.close()
        self.history = self.decoder = self.manifest = self.poster = None
        self.vae_resolved = False
        self.refs = self.mask = None
        self.latents, self.contexts = [], {}
        self.actions, self.held = ActionConditions(), set()

    def _configure_vae(self, requested, height, width, *, announce=False):
        if requested not in VAE_MODES:
            raise ValueError(f"Unknown Iris VAE decoding mode {requested!r}. Choose from {', '.join(VAE_MODES)}.")
        mode = requested
        if mode == "auto":
            weights = list(self.vae.model.parameters())
            room = runtime.free_vram() + sum(p.nbytes for p in weights if p.is_cuda)
            pixels = height * width
            fast = _use_fast(torch.empty(0, dtype=self.vae.dtype, device=self.device))
            tile_pixels = min(pixels, self.tile**2) if self.tile and fast and mmgp_vram_allocator() else pixels
            workspace = tiling.estimate(self.vae.COSTS[fast]["decode"], tile_pixels)
            mode = auto_mode(room, pixels, tile_pixels, sum(p.nbytes for p in weights), workspace, runtime.pass_weight_bytes(self.transformer))
            if announce:
                tqdm.write(f"Iris VAE Decoding - {VAE_MODES[mode]} ({room / 2**30:.1f} GiB available)")
        self.decoder_state = DecoderState(mode)

    def _texts(self, items):
        def encode(items):
            device = runtime.execution_device(self.text_encoder.model)
            inputs = [[tensor.to(device) for tensor in self.text_encoder.tokenizer([prompt], return_mask=True, add_special_tokens=True, max_length=length)] for prompt, length in items]
            with text_encoding_progress(self.text_encoder.model.blocks, prompt_count=len(items), calls=len(items)):
                texts = self.text_encoder.model([ids for ids, _ in inputs], [mask for _, mask in inputs])
            return [text[0].masked_fill_(~mask[0].bool().unsqueeze(-1), 0) for text, (_, mask) in zip(texts, inputs)]
        return self.text_cache.encode(encode, items, cache_keys=items, device="cpu", parallel=True)

    def _context(self, description, local):
        pair = (description, local)
        if pair not in self.contexts:
            self.contexts[pair] = torch.cat(self._texts([(description, 384), (local, 128)])).unsqueeze(0)
        return self.contexts[pair]

    def _reset_history(self, new_blocks):
        m = self.manifest
        total = None if new_blocks is None else len(m["blocks"]) + new_blocks
        self.history = IrisHistory(self.transformer, m["window"], (m["height"] // 32) * (m["width"] // 32), REF_ROWS, total)
        self.decoder = None

    def _new(self, image, refs, description, height, width, seed, window, vae_mode="auto", new_blocks=None):
        self.close_session()
        self._configure_vae(vae_mode, height, width)
        self.vae.device = runtime.execution_device(self.vae.model)
        set_phase_status("Preparing Image Conditioning")
        self.latents = [self.vae.encode([image.to(self.vae.device).unsqueeze(1)], tile_size=self.tile)[0].to("cpu", torch.bfloat16)]
        self.refs = torch.zeros((5, 48, 1, 32, 32), dtype=torch.bfloat16, device="cpu")
        self.mask = torch.zeros(5, dtype=torch.bfloat16, device="cpu")
        for index, ref in enumerate(refs):
            pixels = np.asarray(ref.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)).copy()
            rgb = torch.from_numpy(pixels).permute(2, 0, 1).to(self.vae.device, torch.float32).div_(127.5).sub_(1)
            self.refs[index].copy_(self.vae.encode([rgb.unsqueeze(1)], tile_size=self.tile)[0])
            self.mask[index] = 1
        if self.decoder_state.mode != "vram":
            runtime.unload(self.vae.model)
        self.manifest = {"format": "wgpworld", "version": 1, "world_id": uuid.uuid4().hex, "model_type": self.model_type,
                         "height": height, "width": width, "seed": seed, "fps": FPS, "steps": 4, "window": window, "iris_vae_mode": vae_mode,
                         "world": {"description": description, "segments": []}, "segments": [], "blocks": []}
        self._reset_history(new_blocks)

    def _forward(self, latent, timestep, text, keys, write):
        first = self.history.frames == 0
        return self.transformer(latent, timestep, text, keys, self.refs.to(self.device) if first else None,
                                self.mask.to(self.device) if first else None, self.history, write)

    def _decode(self, blocks, keep=True, *, park=True, replay=False):
        # A VAE already in VRAM starts no new load to end the transformer's measurement.
        runtime.finish_pass(self.transformer)
        if self.decoder is None and self.manifest["iris_vae_mode"] == "auto" and not self.vae_resolved:
            # The first transformer pass has now established the actual residency of the selected profile.
            self._configure_vae("auto", self.manifest["height"], self.manifest["width"], announce=True)
            self.vae_resolved = True
        if self.history is None and self.decoder is None:
            # A finite walk has finished all transformer work. Give its memory
            # to the decoder. Interactive moves keep the transformer available.
            runtime.unload(self.transformer, collect=False)
        self.vae.device = runtime.execution_device(self.vae.model)
        runtime.ensure_loaded(self.vae.model)
        if self.decoder is None:
            self.decoder = self.vae.decode_stream((self.manifest["height"], self.manifest["width"]), self.tile)
            self.decoder_state.attach(self.decoder, self.vae.model)
        exact = self.decoder.exact
        spatial_tiles = 1 if exact is None else sum(len(tiles) for _, _, _, tiles in exact.work)
        total = spatial_tiles * sum(z.shape[1] for z in blocks)
        frames = []
        # A full replay must apply Q8 at the same historical move boundaries as live playback.
        boundaries = set(self.manifest.get("vae_q8_after_block", ())) if replay and self.decoder_state.mode == "q8" else set()
        with vae_decoding_progress(total, self.vae.model.decoder):
            for index, block in enumerate(blocks):
                pack_last = index in boundaries or (park and index == len(blocks) - 1)
                for latent_index, z in enumerate(block.split(1, dim=1)):
                    self.decoder_state.write_q8 = pack_last and latent_index == block.shape[1] - 1
                    video = self.vae.stream_decode(z, self.decoder)
                    pixels = video.float().add_(1).mul_(127.5).round_().clamp_(0, 255).to("cpu", torch.uint8)
                    self.poster = pixels[:, -1]
                    if keep:
                        frames.append(pixels)
                    check_abort()
        if park and self.decoder_state.mode != "vram":
            runtime.unload(self.vae.model)
        return torch.cat(frames, 1) if keep else None

    def _prepare_move(self, description, keys, event, count):
        held = {BODY_KEYS[k] for k in keys if k in BODY_KEYS}
        captions = []
        for _ in range(count):
            _, caption = self.actions.step(held, held - self.held)
            self.held = held
            captions.append(event or caption)
        for local in dict.fromkeys(captions):
            self._context(description, local)
        return captions

    def _block(self, description, keys, local, callback, progress):
        text = self.contexts[description, local].to(self.device)
        first = self.history.frames == 0
        if first:
            self._forward(self.latents[0][None].to(self.device), 0, text, keys, True)
        chunk = len(self.manifest["blocks"])
        # Chunk-indexed generators make continuation and saved-world replay deterministic.
        rng = torch.Generator(device=self.device).manual_seed((self.manifest["seed"] + chunk) % (2**63))
        shape = (1, 3, 48, self.manifest["height"] // 16, self.manifest["width"] // 16)
        def noise():
            return torch.randn(shape, generator=rng, dtype=torch.bfloat16, device=self.device).transpose(1, 2)
        latent = noise()
        for index, sigma in enumerate(SIGMAS):
            flow = self._forward(latent, sigma * 1000, text, keys, False)
            clean = (latent.float() - sigma * flow.float()).to(torch.bfloat16)
            if index + 1 < len(SIGMAS):
                s = SIGMAS[index + 1]
                latent = ((1 - s) * clean.float() + s * noise().float()).to(clean.dtype)
            progress.update()
            if callback is not None:
                callback(progress.n - 1, clean[0], False)
            check_abort()
        # A saved walk contains the clean latents. Reopening rebuilds the history,
        # so only an interactive move or another block needs this last K/V pass.
        if chunk + 1 != self.history.total:
            self._forward(clean, 0, text, keys, True)
        self.latents.append(clean[0].cpu())
        self.manifest["blocks"].append({"keys": sorted(keys), "description": description, "local": local})

    def _move(self, description, keys, event, captions, instruction, callback, progress):
        first = len(self.manifest["blocks"]) == 0
        blocks = self.transformer.blocks
        # The description and local caption are fixed through one clean write
        # and its denoising passes. Keep the low-memory streamed path unchanged.
        cache = None
        eligible = self.history.dynamic
        if eligible:
            projections = [self.transformer.text_embedding[0], self.transformer.text_embedding[2]]
            projections.extend(layer for block in blocks for layer in (block.cross_attn.k, block.cross_attn.v))
            eligible = not any(offload.lora_active(layer) for layer in projections)
        try:
            for index, local in enumerate(captions):
                if cache is not None and local != captions[index - 1]:
                    cache.park()
                    self.history.conditioning = cache = None
                if eligible and cache is None:
                    text = self.contexts[description, local]
                    required = 2 * len(blocks) * text.shape[1] * WIDTH * torch.bfloat16.itemsize
                    if runtime.state_room(blocks) >= required:
                        self.history.conditioning = cache = self.history.text_cache()
                self._block(description, keys, local, callback, progress)
        finally:
            self.history.conditioning = None
            if cache is not None:
                cache.park()
        self.manifest["segments"].append({"video_frames": len(captions) * CHUNK + int(first)})
        self.manifest["world"]["segments"].append({"visual_description_long": description, "description_change": event,
                                                  "instruction": instruction, "camera": {"keys": "+".join(keys)}})

    def _file(self):
        buffer = io.BytesIO()
        contexts = list(self.contexts)
        tensors = {"latents": torch.cat(self.latents, 1).contiguous(), "refs": self.refs, "mask": self.mask}
        tensors.update({f"text_{i}": self.contexts[k].contiguous() for i, k in enumerate(contexts)})
        # Pulsed actions continue over a block boundary (e.g. the second block of Attack).
        actions = [self.actions.selected, self.actions.pulse, self.actions.remaining, sorted(self.held)]
        manifest = dict(self.manifest, contexts=contexts, action_state=actions, world_id=uuid.uuid4().hex)
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("manifest.json", json.dumps(manifest))
            archive.writestr("tensors.safetensors", save(tensors))
            archive.writestr("thumbnail.jpg", jpeg(self.poster, thumbnail=True))
            archive.writestr("poster.jpg", jpeg(self.poster))
        return buffer.getvalue()

    def _open(self, path, decode, vae_mode=None, new_blocks=None):
        self.close_session()
        with zipfile.ZipFile(path) as archive:
            m = json.loads(archive.read("manifest.json"))
            if (m["format"], m["version"], m["model_type"]) != ("wgpworld", 1, self.model_type) or m["window"] not in WINDOWS:
                raise ValueError("Select a world saved by ABot-World Iris.")
            tensors = load(archive.read("tensors.safetensors"))
            self.poster = torch.from_numpy(np.asarray(Image.open(io.BytesIO(archive.read("poster.jpg")))).copy()).permute(2, 0, 1)
        self.manifest, self.refs, self.mask = m, tensors["refs"], tensors["mask"]
        vae_mode = m.get("iris_vae_mode", "auto") if vae_mode is None else vae_mode
        self._configure_vae(vae_mode, m["height"], m["width"])
        if self.decoder_state.mode != "vram":
            runtime.unload(self.vae.model)
        m["iris_vae_mode"] = vae_mode
        self.contexts = {tuple(pair): tensors[f"text_{i}"] for i, pair in enumerate(m["contexts"])}
        latent = tensors["latents"]
        self.latents = [latent[:, :1], *latent[:, 1:].split(3, dim=1)]
        self._reset_history(new_blocks)
        set_phase_status("Restoring World History")
        for i, block in enumerate(m["blocks"]):
            text = self.contexts[(block["description"], block["local"])].to(self.device)
            keys = block["keys"]
            if i == 0:
                self._forward(self.latents[0][None].to(self.device), 0, text, keys, True)
            self._forward(self.latents[i + 1][None].to(self.device), 0, text, keys, True)
        if decode:
            self._decode(self.latents, keep=False, replay=True)
        selected, self.actions.pulse, self.actions.remaining, held = m["action_state"]
        self.actions.selected, self.held = tuple(selected), set(held)

    def _explore(self, exploration, callback, vae_mode=None):
        try:
            self._open(exploration.world_path, True, vae_mode)
            description = self.manifest["world"]["description"]
            world_frames = sum(s["video_frames"] for s in self.manifest["segments"])
            exploration.publish("ready")
            moves = 0
            while not exploration.left.is_set():
                check_abort()
                try:
                    request = exploration.next_request(.25)
                except queue.Empty:
                    continue
                if request is None:
                    break
                if "save" in request:
                    exploration.publish("saved", data=self._file(), moves=moves)
                    continue
                if "render" in request:
                    self.decoder_state.close()
                    self.decoder = None
                    frames = self._decode(self.latents, replay=True)
                    exploration.publish("rendered", frames=frames.permute(1, 2, 3, 0).numpy(), fps=FPS, record=request["render"], moves=moves)
                    continue
                keys = (request["keys"] or {}).get("keys", "").split("+")
                keys = [k for k in keys if k]
                count = max(1, round(request["seconds"] * FPS / CHUNK))
                torch.cuda.reset_peak_memory_stats(self.device)
                start = time.perf_counter()
                captions = self._prepare_move(description, keys, request["text"], count)
                if callback is not None:
                    callback(-1, None, True, override_num_inference_steps=count * 4)
                with tqdm(total=count * 4, desc="Exploring World") as progress:
                    if self.decoder_state.mode == "q8":
                        self.manifest.setdefault("vae_q8_after_block", []).append(len(self.manifest["blocks"]))
                    self._move(description, keys, request["text"], captions, "", callback, progress)
                frames = self._decode(self.latents[-count:]).permute(1, 2, 3, 0).numpy()
                moves += 1
                explored = 1 + CHUNK * len(self.manifest["blocks"])
                visible = min(self.history.frames, self.history.window)
                stats = {"move_seconds": round(time.perf_counter() - start, 2), "video_seconds": len(frames) / FPS,
                         "steps": 4, "moves": moves, "peak_gb": round(torch.cuda.max_memory_allocated(self.device) / 2**30, 2),
                         "world": {"seconds": round(world_frames / FPS, 2)}, "explored": {"seconds": round(explored / FPS, 2)},
                         "explored_moves": {"seconds": round((explored - world_frames) / FPS, 2)},
                         "memory_line": f"Visual memory: {visible} of {self.history.window} latent frames (Q8) · VAE: {VAE_MODES[self.decoder_state.mode]}"}
                exploration.publish("clip", frames=frames, fps=FPS, stats=stats, seq=request.get("seq"))
        finally:
            exploration.publish("ended")
            self.close_session()

    @torch.inference_mode()
    def explore(self, world_path):
        exploration = exploration_for(world_path)
        if exploration is not None:
            # The gallery can borrow this model while its regular generation is paused.
            # Keep the paused walk's latents, VAE stream and MMGP ring alive for resume.
            session = copy(self)
            session.history = session.decoder_state = None
            session._explore(exploration, None, exploration.custom_settings.get("iris_vae_mode"))

    @generation_progress
    @torch.inference_mode()
    def generate(self, input_prompt, seed, frame_num, height, width, image_start=None, original_input_ref_images=None,
                 input_custom=None, callback=None, set_progress_status=None, world_output=None, VAE_tile_size=0, custom_settings=None, **kwargs):
        self.tile = VAE_tile_size or 0
        vae_mode = (custom_settings or {}).get("iris_vae_mode")
        if input_custom and input_prompt.strip() == EXPLORE_PROMPT:
            exploration = exploration_for(input_custom)
            if exploration is not None:
                self._explore(exploration, callback, vae_mode)
            return
        description, instructions = split_instructions(input_prompt, CONTROLS)
        decode = world_output in ("video", "world_video")
        moves = [(item["keys"], item["event"], max(1, round((item["seconds"] or CHUNK/FPS) * FPS/CHUNK)), item["text"]) for item in instructions]
        if not moves:
            moves = [([], "", max(1, round((frame_num - 1) / CHUNK)), "")]
        new_blocks = sum(move[2] for move in moves)
        try:
            if input_custom:
                self._open(input_custom, False, vae_mode, new_blocks)
                description = description or self.manifest["world"]["description"]
                self.manifest["world"]["description"] = description
            else:
                window = int((custom_settings or {}).get("iris_history_frames", WINDOW))
                if window not in WINDOWS:
                    raise ValueError("Iris supports memory windows of 21 or 42 latent frames.")
                self._new(image_start, original_input_ref_images or [], description, height, width, seed, window, vae_mode or "auto", new_blocks)
            prepared = [(keys, event, self._prepare_move(description, keys, event, count), line) for keys, event, count, line in moves]
            total = 4 * new_blocks
            if callback is not None:
                callback(-1, None, True, override_num_inference_steps=total)
            first_output = len(self.latents) if input_custom else 0
            with tqdm(total=total, desc="Generating World") as progress:
                for keys, event, captions, line in prepared:
                    self._move(description, keys, event, captions, line, callback, progress)
            self.history.close()
            self.history = None
            if decode:
                if first_output:
                    self._decode(self.latents[:first_output], keep=False, park=False, replay=True)
                video = self._decode(self.latents[first_output:], park=False)
            else:
                # Stream the causal decoder through the walk, retaining just the final view for the gallery.
                self._decode(self.latents, keep=False, park=False, replay=True)
                video = self.poster[:, None]
            result = {"x": video}
            if world_output != "video":
                result["side_files"] = {".wgpworld": self._file()}
            return result
        finally:
            self.close_session()
