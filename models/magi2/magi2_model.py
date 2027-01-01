# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from mmgp import allocator, cuda_graphs, offload, runtime, transfer
from PIL import Image
from tqdm import tqdm

from shared.image_vae.output import float_to_video_bytes
from shared.utils.cancellation import interrupt_checker
from shared.utils import files_locator as fl
from shared.utils.phase_progress import GenerationAborted, generation_progress, set_phase_status
from shared.utils.text_encoder_cache import TextEncoderCache
from shared.utils.utils import calculate_new_dimensions
from shared.utils.video_decode import decode_video_frames_ffmpeg
from shared.prompt_enhancer.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from models.moss_image.text_encoder import TextEncoder
from models.magi_human.magi_human_model import MagiVAE, _ZeroSNRDDPMDiscretization
from inference.model.sa_audio import SAAudioFeatureExtractor  # MAGI Human's vendored code (same Stable Audio Open VAE)
from inference.model.turbo_vaed import get_turbo_vaed
from inference.pipeline.scheduler_unipc import FlowUniPCMultistepScheduler
from inference.pipeline.video_process import resample_audio_sinc

from . import text_encoder as te
from .preview_model import Magi2PreviewTransformer, MagiAbortRequested, lock_stored_dtypes, pack_sequence, split_modality_weights
from .refiner_model import Magi2RefinerTransformer, refiner_sequence, refiner_tokens

NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, "
    "low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"
    ", low quality, worst quality, poor quality, noise, background noise, hiss, hum, buzz, crackle, static, compression artifacts, "
    "MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, reverb, room echo, over-reverberated, hollow sound, "
    "distant, washed out, harsh, shrill, piercing, grating, tinny, thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, "
    "jarring transition, sudden silence, looping artifact, music, instrumental, sirens, alarms, crowd noise, unrelated sound effects, "
    "chaotic, disorganized, messy, cheap sound"
    ", emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, undynamic, boring, "
    "reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, exaggerated, overly dramatic, melodramatic, "
    "cheesy, cringey, hesitant, unconfident, tired, weak voice, stuttering, stammering, mumbling, slurred speech, mispronounced, "
    "bad articulation, lisp, vocal fry, creaky voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, "
    "plosives, p-pops, coughing, clearing throat, sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural pauses, "
    "awkward silence, choppy, disconnected, multiple speakers, two voices, background talking, out of tune, off-key, autotune artifacts"
)
FIGURE = "<Figure 1>"
REFERENCE_HINT = "The first frame refers to <Figure 1>"
SECONDS = 10.0  # the only clip length MAGI-2 Preview supports
PREVIEW_FPS = 12.5  # a decoded preview: 4 frames per latent frame of 8 frames of the clip's 25 fps
VIDEO_FPS = 25.0  # the clip's real rate: the preview latent covers it at 8 frames per latent frame (12.5 fps once decoded), the refiner's at 4
# The refiner learned to sharpen one trilinear upsampling of the preview latent, by 68 / 32 (the released pairing: 896x512 previews,
# 1920x1088 output): previews are sized from the output by this factor; a larger one (832x480 -> 1920x1088, x2.3) overshoots into
# doubled edges and a fine mesh.
REFINER_SCALE = 68 / 32
AUDIO_LATENT_FPS = 25.0
LATENT_CHANNELS, AUDIO_CHANNELS = 48, 64


def add_reference_hint(prompt):
    """MAGI-2 addresses the conditioning image from the prompt: a reference_layer field (JSON captions) or appended text."""
    try:
        caption = json.loads(prompt)
    except (json.JSONDecodeError, TypeError):
        caption = None
    if isinstance(caption, dict):
        caption["reference_layer"] = [REFERENCE_HINT]
        return json.dumps(caption, ensure_ascii=False)
    return prompt + "reference_layer:" + REFERENCE_HINT


def letterbox(image, height, width):
    """Fit the image inside a height x width canvas (white bars), as upstream: the image conditions the clip, it is not cropped."""
    w, h = image.size
    scale = min(width / w, height / h)
    target = (max(1, round(w * scale)), max(1, round(h * scale)))
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    canvas.paste(image.convert("RGB").resize(target, resample=Image.Resampling.LANCZOS), ((width - target[0]) // 2, (height - target[1]) // 2))
    return canvas


class Magi2Model:
    def __init__(self, model_filename, model_type, base_model_type, model_def, text_encoder_filename=None, save_quantized=False, VAE_dtype=torch.bfloat16, submodel_no_list=None, **kwargs):
        self.device = torch.device("cuda")
        self.model_def, self.model_type, self.base_model_type = model_def, model_type, base_model_type
        self._interrupt = False
        folder = model_def["text_encoder_folder"]
        tokenizer_folder = os.path.dirname(fl.locate_file(f"{folder}/config.json"))
        self.full = bool(model_def.get("magi2_full"))
        if self.full:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_folder, padding_side="right", local_files_only=True)
        else:
            self.tokenizer = te.load_tokenizer(tokenizer_folder)
        with open(os.path.join(tokenizer_folder, "config.json"), encoding="utf-8") as f:
            encoder_config = Qwen3_5TextConfig(**json.load(f))
        encoder_class = TextEncoder
        if self.full:
            from .full.vision import JointTextEncoder, load_vision
            encoder_class = JointTextEncoder
        with init_empty_weights():
            self.text_encoder = encoder_class(encoder_config)
        offload.load_model_data(self.text_encoder, text_encoder_filename, writable_tensors=False, default_dtype=torch.bfloat16, fused_split_map=self.text_encoder.split_linear_modules_map)
        self.text_encoder.eval().requires_grad_(False)

        paths = list(model_filename) if isinstance(model_filename, (list, tuple)) else [model_filename]
        self.refiner_only = bool(model_def.get("magi2_refiner", False))  # the refiner alone, on a preview video
        self.text_encoder._interrupt = False
        self._refiner_sigmas = _ZeroSNRDDPMDiscretization()(1000, do_append_zero=False, flip=True)
        self._refiner_sequences = {}  # CFG branch -> (sizes, its token layout kept between generations: _refine)
        self.text_encoder_cache = TextEncoderCache()
        self.vae = MagiVAE(vae_pth=fl.locate_file("Wan2.2_VAE.safetensors"), dtype=VAE_dtype, device="cpu")
        self.vae.device = self.device
        self.turbo_vae = None  # video decoder: the Wan 2.2 VAE's own (model def video_decoder "wan") or SandAI's Turbo decoder ("turbo")
        if model_def["video_decoder"] == "turbo":
            self.turbo_vae = get_turbo_vaed(fl.locate_file("turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json"), fl.locate_file("turbo_vae/TurboV3-Wan22-TinyShallow_7_7.safetensors"), device="cpu", weight_dtype=VAE_dtype)
        if self.refiner_only:
            self.transformer = self.refiner = self._load_refiner(paths[0])
            self.audio_vae = None
            if save_quantized:
                from wgp import save_quantized_model
                save_quantized_model(self.refiner, model_type, paths[0], torch.bfloat16, None)
            return
        if self.full:
            from .full.transformer import FullTransformer, load_shards, prepare_weights
            from .magi2_handler import FULL_FOLDER, VISION_FILE, VISION_FOLDER
            from shared.utils.hf import remaining_checkpoint_urls
            with init_empty_weights(include_buffers=True):
                self.transformer = FullTransformer()
            folder = model_def.get("checkpoint_folder", FULL_FOLDER)
            index = fl.locate_file(f"{folder}/model.safetensors.index.json") if remaining_checkpoint_urls(paths[0]) else None
            modules = []
            if submodel_no_list and len(submodel_no_list) == len(paths):
                modules = [path for path, number in zip(paths, submodel_no_list) if number == 0]
                paths = [path for path, number in zip(paths, submodel_no_list) if number != 0]
            offload.load_model_data(self.transformer, load_shards(paths[0], index, modules), default_dtype=None, preprocess_sd=prepare_weights,
                                    fused_split_map=self.transformer.split_map())
            if model_def.get("single_term_activations"):
                from shared.qtypes import use_single_term
                use_single_term(self.transformer)
            if torch.cuda.is_available():
                self.transformer.limit_memory(runtime.vram_capacity())
        else:
            with init_empty_weights():
                self.transformer = Magi2PreviewTransformer()
            offload.load_model_data(self.transformer, paths[0], writable_tensors=False, default_dtype=None, preprocess_sd=split_modality_weights(self.transformer))
        self.transformer.eval().requires_grad_(False)
        self.transformer._convertWeightsFloatTo = None
        lock_stored_dtypes(self.transformer)
        # fp32 tokens, coordinates and time embeddings reach the root and its adapters: no rounding to bf16 by MMGP
        self.transformer._lock_dtype = self.transformer.pre_adapter._lock_dtype = self.transformer.post_adapter._lock_dtype = torch.float32
        self.transformer._interrupt_check = interrupt_checker(self)
        self.refiner = self._load_refiner(paths[1]) if len(paths) > 1 else None
        if save_quantized:
            from wgp import save_quantized_model
            if "_bf16" in os.path.basename(paths[0]):  # the preview's NVFP4 file is already its quantized form
                save_quantized_model(self.transformer, model_type, paths[0], torch.bfloat16, None)
            if self.refiner is not None:
                save_quantized_model(self.refiner, model_type, paths[1], torch.bfloat16, None, submodel_no=2)

        if self.full:
            from .full.audio import load_codec
            self.vision_encoder = load_vision(fl.locate_file(f"{VISION_FOLDER}/{VISION_FILE}"))
            self.audio_encoder, self.audio_vae = load_codec(fl.locate_file(f"{FULL_FOLDER}/pretrained_weight/ear_vae_44k.pyt"),
                                                           fl.locate_file(f"{folder}/audio_latent_stats.safetensors"))
            self.audio_encoder._interrupt_check = interrupt_checker(self)
            self.audio_vae._interrupt_check = interrupt_checker(self)
        else:
            self.audio_vae = SAAudioFeatureExtractor(device="cpu", model_path=fl.locate_folder("stable-audio-open-1.0"))

    def _load_refiner(self, path):
        with init_empty_weights():
            refiner = Magi2RefinerTransformer()
        offload.load_model_data(refiner, path, writable_tensors=False, default_dtype=None, preprocess_sd=split_modality_weights(refiner))
        refiner.eval().requires_grad_(False)
        refiner._convertWeightsFloatTo = None
        lock_stored_dtypes(refiner)
        refiner._lock_dtype = refiner.pre_adapter._lock_dtype = refiner.post_adapter._lock_dtype = torch.float32
        refiner._interrupt_check = interrupt_checker(self)
        return refiner

    def request_early_stop(self):
        self._interrupt = self.text_encoder._interrupt = True

    def _encode(self, prompts):
        if self.full:
            from .full.sampling import encode
        else:
            encode = te.encode
        return self.text_encoder_cache.encode(lambda items: encode(self.text_encoder, self.tokenizer, items), prompts, device=self.device, parallel=True)

    def _encode_reference(self, image, height, width):
        """The image letterboxed at its own aspect with its long edge at the clip's, VAE-encoded: one clean latent frame [48, 1, h, w]."""
        pixels = image.float().clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        image = Image.fromarray(pixels)
        longest = max(height, width)
        if image.width > image.height:
            target_w, target_h = longest, int(image.height * longest / image.width)
        else:
            target_h, target_w = longest, int(image.width * longest / image.height)
        image = letterbox(image, target_h, target_w)
        image = image.resize((target_w // 32 * 32, target_h // 32 * 32), resample=Image.Resampling.LANCZOS) if (target_w % 32 or target_h % 32) else image
        tensor = torch.from_numpy(np.asarray(image)).to(self.device).permute(2, 0, 1).float().div(127.5).sub(1)
        return self.vae.encode([tensor.unsqueeze(1)], tile_size=0)[0].float()

    def _predict(self, branches, latent, audio_latent, t_norm, joint_pass):
        """Velocity of every CFG branch: [(video [48, T, H, W], audio [L, 64])]."""
        packed = [pack_sequence(self.transformer, latent, audio_latent, text, t_norm, refs, specials) for text, refs, specials in branches]
        sequences, tokens = [p[0] for p in packed], [p[1] for p in packed]
        del packed
        try:
            # Boost: the branches together through each block, only where it saves the transfers of the streamed blocks (the experts
            # stream for each branch either way): else one after the other, a branch's residual less in VRAM
            if len(sequences) == 1 or joint_pass and runtime.joint_pass_useful(self.transformer, sum(sequences[0].sizes), self.transformer.config["hidden_size"], len(sequences)):
                outputs = self.transformer(sequences, tokens)
            else:
                outputs = [self.transformer([seq], [tok])[0] for seq, tok in zip(sequences, tokens)]
        except MagiAbortRequested:
            return None
        return [(video.t().reshape(latent.shape), audio) for video, audio in outputs]

    @torch.inference_mode()
    @generation_progress
    def generate(self, seed=None, input_prompt="", n_prompt="", sampling_steps=100, image_start=None, frame_num=125, height=512, width=896,
                 guide_scale=5.0, audio_cfg_scale=7.0, shift=7.0, callback=None, joint_pass=True, VAE_tile_size=None, video_guide=None,
                 fit_into_canvas=None, fps=PREVIEW_FPS, sample_solver="euler", image_refs_relative_size=0,
                 original_input_ref_images=None, input_ref_images=None, video_prompt_type="", video_guide2=None, video_guide3=None,
                 audio_prompt_type="", audio_guide=None, audio_guide2=None, audio_guide3=None, **kwargs):
        self._interrupt = self.text_encoder._interrupt = False
        seed = int(seed if seed is not None and seed >= 0 else torch.seed() % (2**32 - 1))
        if self.full:
            try:
                from .full.references import reference_inputs
                refs = reference_inputs(dict(video_prompt_type=video_prompt_type, video_guide=video_guide, video_guide2=video_guide2,
                                             video_guide3=video_guide3, audio_prompt_type=audio_prompt_type, audio_guide=audio_guide,
                                             audio_guide2=audio_guide2, audio_guide3=audio_guide3), original_input_ref_images or input_ref_images)
                return self._generate_full(input_prompt, image_start, seed, width, height, frame_num, float(fps), int(sampling_steps),
                                           float(shift), callback, VAE_tile_size, sample_solver, refs, image_refs_relative_size)
            except (GenerationAborted, MagiAbortRequested):
                return None
        generator = torch.Generator(device=self.device).manual_seed(seed)
        if self.refiner_only:
            return self._refine_video(video_guide, height, width, fit_into_canvas, input_prompt, n_prompt, int(sampling_steps), float(guide_scale), float(shift), generator, callback, VAE_tile_size)
        latent_frames = (round(SECONDS * VIDEO_FPS) - 1) // 8 + 1
        audio_frames = round(SECONDS * AUDIO_LATENT_FPS)
        output_size = (height, width)
        if self.refiner is not None:
            height, width = (max(1, round(size / 16 / REFINER_SCALE)) * 16 for size in (height, width))
        latent_h, latent_w = height // 16, width // 16

        prompt = input_prompt
        refs, specials = (), ()
        if image_start is not None:
            set_phase_status("Encoding Reference Image")
            refs = (self._encode_reference(image_start, latent_h * 16, latent_w * 16),)
            prompt = add_reference_hint(prompt)
        use_cfg = guide_scale != 1.0 or audio_cfg_scale != 1.0 or self.refiner is not None
        try:
            texts = self._encode([prompt, n_prompt or NEGATIVE_PROMPT] if use_cfg else [prompt])
        except GenerationAborted:
            return None
        if refs:
            specials = (te.special_token(self.tokenizer, prompt, FIGURE, texts[0]),)
        # the unconditional branch keeps the reference image and its special token (upstream use_ref_for_uncond)
        branches = [(text, refs, specials) for text in texts]

        latent = torch.randn((LATENT_CHANNELS, latent_frames, latent_h, latent_w), generator=generator, device=self.device, dtype=torch.float32)
        audio_latent = torch.randn((audio_frames, AUDIO_CHANNELS), generator=generator, device=self.device, dtype=torch.float32)
        video_scheduler, audio_scheduler = FlowUniPCMultistepScheduler(), FlowUniPCMultistepScheduler()
        video_scheduler.set_timesteps(int(sampling_steps), device=self.device, shift=float(shift))
        audio_scheduler.set_timesteps(int(sampling_steps), device=self.device, shift=float(shift))
        timesteps = video_scheduler.timesteps
        passes = 2 if self.refiner is not None else 1
        if callback is not None:
            callback(-1, None, True, override_num_inference_steps=len(timesteps), pass_no=1)
        for step, t in enumerate(tqdm(timesteps, desc="Phase 1/2" if passes > 1 else None)):
            if self._interrupt:
                return None
            outputs = self._predict(branches, latent, audio_latent, float(t) / 1000.0, joint_pass)
            if outputs is None:
                return None
            (video, audio), uncond = outputs[0], outputs[1:]
            if uncond:
                video_u, audio_u = uncond[0]
                video = video_u + guide_scale * (video - video_u)
                audio = audio_u + audio_cfg_scale * (audio - audio_u)
            del outputs, uncond
            latent = video_scheduler.step(video.unsqueeze(0), t, latent.unsqueeze(0), return_dict=False)[0][0]
            audio_latent = audio_scheduler.step(audio.unsqueeze(0), t, audio_latent.unsqueeze(0), return_dict=False)[0][0]
            del video, audio
            if callback is not None:
                callback(step, latent.detach(), pass_no=1)
        if self._interrupt:
            return None
        if self.refiner is not None:
            md = self.model_def
            latent = self._refine(latent, texts, output_size, generator, callback, int(md["refiner_steps"]), float(md["refiner_shift"]), float(md["refiner_guidance"]), 2)
            if latent is None:
                return None
        return self._decode(latent, audio_latent, VAE_tile_size)

    def _encode_full_references(self, refs, tile, output_pixels, image_refs_relative_size):
        from .full.references import References, load_reference_audio, prepare_reference_image, prepare_reference_video
        def encode_visual(sources, prepare, label, pixel_budget):
            latents = []
            for index, source in enumerate(sources, 1):
                if self._interrupt:
                    raise GenerationAborted
                set_phase_status(f"Encoding {label} Reference {index}/{len(sources)}")
                pixels = torch.from_numpy(prepare(source, pixel_budget=pixel_budget)).permute(3, 0, 1, 2).to(device=self.device, dtype=torch.float32)
                pixels.div_(127.5).sub_(1)
                latents.append(self.vae.encode([pixels.to(self.vae.dtype)], tile_size=tile)[0].float())
                del pixels
            return tuple(latents)

        audios = []
        for index, (path, parent) in enumerate(zip(refs.audios, refs.parents), 1):
            if self._interrupt:
                raise GenerationAborted
            set_phase_status(f"Encoding Audio Reference {index}/{len(refs.audios)}")
            waveform = torch.from_numpy(load_reference_audio(path, own_track=parent >= 0))
            audios.append(self.audio_encoder(waveform.to(self.device)))
        image_pixels = int(output_pixels * image_refs_relative_size / 100) if refs.images else 0
        return References(encode_visual(refs.images, prepare_reference_image, "Image", image_pixels),
                          encode_visual(refs.videos, prepare_reference_video, "Video", output_pixels), tuple(audios), refs.parents)

    def _generate_full(self, prompt, image, seed, width, height, frames, fps, steps, shift, callback, tile, sample_solver="euler", refs=None,
                       image_refs_relative_size=0):
        from .full.prompts import render_caption
        from .full.sampling import denoise

        prompt = render_caption(prompt)
        if refs:
            from .full.vision import encode_prompt
            refs.validate()
            # A prompt alone cannot identify conditioning from different media.
            text = encode_prompt(self.text_encoder, self.vision_encoder, self.tokenizer, refs.prompt(prompt), refs, interrupt_checker(self))
            refs = self._encode_full_references(refs, tile, width * height, image_refs_relative_size)
        else:
            text, = self._encode([prompt])
        first_frame = None
        if image is not None:
            set_phase_status("Encoding First Frame")
            pixels = image.to(device=self.device, dtype=self.vae.dtype)
            if pixels.shape[-2:] != (height, width):
                pixels = F.interpolate(pixels[None].float(), size=(height, width), mode="bicubic", align_corners=False, antialias=True)[0].clamp_(-1, 1)
            first_frame = self.vae.encode([pixels.unsqueeze(1)], tile_size=tile)[0].float()
            del pixels
        latent, audio = denoise(self.transformer, text, first_frame, seed=seed, width=width, height=height, frames=frames, fps=fps,
                                steps=steps, shift=shift, sample_solver=sample_solver, callback=callback, interrupted=interrupt_checker(self), refs=refs)
        del text, first_frame, refs
        if self._interrupt:
            return None
        video = self._decode_video(latent, tile)
        if self._interrupt:
            return None
        if fps == 25 and video.shape[1] == frames - 1:
            output = video.new_empty((video.shape[0], frames, *video.shape[2:]))
            transfer.ram_copy_(output[:, :-1], video)
            transfer.ram_copy_(output[:, -1:], video[:, -1:])
            video = output
        elif video.shape[1] > frames:
            video = video[:, :frames]
        set_phase_status("Audio VAE Decoding")
        samples = self.audio_vae(audio)[:round(frames * 44100 / fps)].float().cpu().numpy()
        return {"x": video, "audio": samples, "audio_sampling_rate": 44100}

    def _refine_video(self, video_path, height, width, fit_into_canvas, prompt, n_prompt, steps, scale, shift, generator, callback, VAE_tile_size):
        """The refiner alone on a MAGI-2 preview, the Control Video, read here from its file (WanGP does not preprocess it) at the
        preview's 12.5 fps. The output takes the source's aspect ratio within the requested size (WanGP's canvas fitting); the frames
        are brought once to the preview size the refiner expects (the output divided by REFINER_SCALE, antialiased bicubic; untouched
        when already there) and encoded by the Wan 2.2 VAE (the preview's latent space, a latent frame per 4); _refine upsamples that
        latent by the trained factor and doubles its frame rate. WanGP keeps the control video's soundtrack as the output's."""
        count = round(SECONDS * PREVIEW_FPS)
        frames = decode_video_frames_ffmpeg(video_path, 0, count, target_fps=PREVIEW_FPS)  # uint8 [T, H, W, C]
        if frames.shape[0] < count:
            raise ValueError(f"The Control Video lasts {frames.shape[0] / PREVIEW_FPS:.1f} s. MAGI-2 Refiner requires a {SECONDS:.0f} s clip.")
        source_h, source_w = frames.shape[1:3]
        output_size = calculate_new_dimensions(height, width, source_h, source_w, fit_into_canvas)
        if fit_into_canvas == 2:  # crop mode: the source's centre at the output's aspect ratio
            crop_h, crop_w = min(source_h, round(source_w * output_size[0] / output_size[1])), min(source_w, round(source_h * output_size[1] / output_size[0]))
            top, left = (source_h - crop_h) // 2, (source_w - crop_w) // 2
            frames = frames[:, top:top + crop_h, left:left + crop_w]
        preview_size = tuple(max(1, round(size / 16 / REFINER_SCALE)) * 16 for size in output_size)
        video = torch.empty((3, count, *preview_size), dtype=self.vae.dtype, device=self.device)
        for start in range(0, count, 16):
            chunk = frames[start:start + 16].to(self.device).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)  # [t, C, H, W]
            if tuple(chunk.shape[2:]) != preview_size:
                chunk = F.interpolate(chunk, size=preview_size, mode="bicubic", align_corners=False, antialias=True).clamp_(-1, 1)
            video[:, start:start + chunk.shape[0]] = chunk.transpose(0, 1)
            del chunk
        del frames
        latent = self.vae.encode([video], tile_size=VAE_tile_size)[0].float()
        del video
        try:
            texts = self._encode([prompt, n_prompt or NEGATIVE_PROMPT])
        except GenerationAborted:
            return None
        latent = self._refine(latent, texts, output_size, generator, callback, steps, shift, scale, 1)
        return None if latent is None else {"x": self._decode_video(latent, VAE_tile_size)}

    def _refine(self, latent, texts, output_size, generator, callback, steps, shift, scale, pass_no):
        """Upstream's refiner: the preview latent resized to twice its frame rate and to the output size, renoised at ZeroSNR sigma[noise],
        a few UniPC steps with video CFG on the cond / uncond texts; no audio tokens, no time input (the steps only drive the scheduler)."""
        md = self.model_def
        size = (2 * latent.shape[1] - 1, output_size[0] // 16, output_size[1] // 16)
        latent = F.interpolate(latent.unsqueeze(0), size=size, mode="trilinear", align_corners=True)[0]
        sigma = self._refiner_sigmas[int(md["refiner_noise"])].to(latent.device)
        latent = latent * sigma + torch.randn(latent.shape, generator=generator, device=latent.device, dtype=latent.dtype) * (1 - sigma**2) ** 0.5
        scheduler = FlowUniPCMultistepScheduler()
        scheduler.set_timesteps(steps, device=self.device, shift=shift)
        # each branch's token layout once: its tensors are read in place by the layers' CUDA graphs
        seqs = [refiner_sequence(self.refiner, size, 0, text.shape[0], latent.device) for text in texts]
        rows = max(s.rows for s in seqs)
        for i, fresh in enumerate(seqs):
            fresh.rows = rows  # one residual shape for both branches: their graphs share one static buffer instead of one per text length
            # the branch's layout of the previous generation with the same sizes: the same objects and addresses (held buffers, given back
            # between generations), so that the graphs kept by MMGP's graph cache replay instead of being captured again
            key = (size, fresh.sizes, rows, str(latent.device))
            kept = self._refiner_sequences.get(i)
            if kept is not None and kept[0] == key and cuda_graphs.unpark_object(kept[1], fresh):
                seqs[i] = kept[1]
            else:
                self._refiner_sequences[i] = (key, cuda_graphs.hold_object(fresh))
            cuda_graphs.register_state(self.refiner, f"sequence{i}", seqs[i].tensors(), holders=(seqs[i],))
        try:
            return self._refine_steps(latent, texts, seqs, scheduler, callback, steps, scale, pass_no)
        finally:
            if allocator.active == "vmm":
                for seq in seqs:  # their VRAM given back, the graphs and their state kept for the next generation
                    cuda_graphs.park_object(seq)
            else:  # (without held buffers they would stay in VRAM)
                self._refiner_sequences = {}
                for i in range(len(seqs)):
                    cuda_graphs.release_state(self.refiner, f"sequence{i}")

    def _refine_steps(self, latent, texts, seqs, scheduler, callback, steps, scale, pass_no):
        if callback is not None:
            callback(-1, None, True, override_num_inference_steps=steps, pass_no=pass_no)
        for step, t in enumerate(tqdm(scheduler.timesteps, desc="Phase 2/2" if pass_no == 2 else None)):
            if self._interrupt:
                return None
            # the CFG branches one after the other: at 1080p each holds an FP32 residual of ~8.4 GB (upstream's single GPU path too)
            outputs = []
            try:
                for text, seq in zip(texts, seqs):
                    outputs.append(self.refiner([seq], [refiner_tokens(self.refiner, seq, latent, text)])[0][0].t().reshape(latent.shape))
            except MagiAbortRequested:
                return None
            cond, uncond = outputs
            del outputs
            latent = scheduler.step((uncond + scale * (cond - uncond)).unsqueeze(0), t, latent.unsqueeze(0), return_dict=False)[0][0]
            del cond, uncond
            if callback is not None:
                callback(step, latent.detach(), pass_no=pass_no)
        return latent

    def _decode(self, latent, audio_latent, VAE_tile_size):
        video = self._decode_video(latent, VAE_tile_size)
        set_phase_status("Audio VAE Decoding")
        audio_dtype = next(self.audio_vae.vae_model.parameters()).dtype
        audio = self.audio_vae.decode(audio_latent.T.to(audio_dtype)).float().squeeze(0).T.cpu().numpy()
        return {"x": video, "audio": resample_audio_sinc(audio, 441 / 512), "audio_sampling_rate": 44100}

    def _decode_video(self, latent, VAE_tile_size):
        """uint8 frames [C, T, H, W] in RAM: the Wan 2.2 VAE's decoder at the VAE Tiling tile, or the Turbo decoder at its own tile."""
        if self.turbo_vae is None:
            return self.vae.decode_to_cpu_uint8([latent], tile_size=VAE_tile_size)[0]
        turbo_dtype = next(self.turbo_vae.parameters()).dtype
        latents = latent.unsqueeze(0).to(device=self.device, dtype=turbo_dtype)
        tile = self.vae.turbo_tile
        if tile is None:
            tile = self.turbo_vae._resolve_spatial_tile_size(latents, 0)
        return self.turbo_vae.decode_to_ram(latents, float_to_video_bytes, tile_size=tile)[0]
