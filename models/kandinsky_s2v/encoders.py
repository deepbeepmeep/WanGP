# Copyright (c) 2026 Kandinsky Lab. MIT License (see LICENSE).
# Kandinsky S2V conditioning: the Qwen2.5-Omni Thinker reads the system prompt, the user prompt and the speech; the DiT takes the last
# hidden states of the user prompt span, the audio-tower features of the speech and the pooled CLIP ViT-L/14 text embedding. Same
# inputs as the Diffusers port (Qwen2_5OmniProcessor + Thinker forward), built from the Thinker's language model and audio tower
# only: the vision tower and the LM head never load.
import json
import os
import types

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from mmgp import offload, runtime
from shared.utils.phase_progress import text_encoding_progress
from transformers import (
    AutoTokenizer,
    CLIPTextModel,
    CLIPTokenizer,
    WhisperFeatureExtractor,
)
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniAudioEncoderConfig,
    Qwen2_5OmniTextConfig,
)
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniAudioEncoder,
    Qwen2_5OmniThinkerTextModel,
)

SYSTEM_PROMPT = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, "
                 "as well as generating text and speech.")
AUDIO_SAMPLE_RATE = 16000
# The reference talking-head prompt, used when the prompt is left empty: the DiT always needs text tokens.
DEFAULT_PROMPT = (
    "The video presents a stable medium close-up of a subject facing the camera directly. The subject exhibits natural, lifelike body "
    "dynamics: the head and shoulders move fluidly with the rhythm of speech. The lighting is even, maintaining a balanced natural exposure "
    "to clearly define facial features without washout. Throughout the sequence, the subject engages in continuous speech marked by "
    "precise, high-fidelity articulation. The lips move in a rhythmic, natural pattern: alternating between brief firm closures and relaxed "
    "openings. During these openings, the tips of the upper teeth are momentarily and realistically visible, exhibiting natural enamel "
    "texture. The upper lip lifts subtly over the teeth during enunciation, while the jaw performs minimal vertical oscillations "
    "synchronized with the speech cadence. Facial micro-expressions are active yet restrained; eyebrows rise and lower slightly with minute "
    "asymmetry. The eyes maintain a steady, engaged gaze forward, punctuated by smooth, deliberate blinks."
)
DEFAULT_NEGATIVE_PROMPT = (
    "vivid color tones, static, motionless, frozen, subtitles, text, watermark, low quality, jpeg "
    "artifacts, blurred, malformed anatomy, deformed hands, extra limbs, mutation, disfigured, teeth, "
    "fangs, chaotic background, camera shake, painting, illustration "
)
AUDIO_TOKEN, AUDIO_BOS = "<|AUDIO|>", "<|audio_bos|>"
CLIP_MAX_LENGTH = 77


def chat_text(prompt, audio_tokens):
    """Qwen2.5-Omni chat template of a system turn and a user turn of text then speech (the processor's rendering)."""
    audio = f"{AUDIO_BOS}{AUDIO_TOKEN * audio_tokens}<|audio_eos|>" if audio_tokens else ""
    return f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{prompt}{audio}<|im_end|>\n"


def _load(model_class, config_class, config_dict, filename, prefix, unused=()):
    """A Thinker submodule from its config and the keys under `prefix` of a checkpoint (the other keys are not read); `unused`:
    submodules its forward never runs, not in the checkpoint."""
    config = config_class(**config_dict)
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        model = model_class(config)
    for name in unused:
        delattr(model, name)
    offload.load_model_data(model, filename, modelPrefix=prefix, writable_tensors=False, ignore_unused_weights=True, default_dtype=torch.bfloat16)
    return model.eval().requires_grad_(False)


def _windowed_attention(self, hidden_states, cu_seqlens=None, attention_mask=None, **kwargs):
    """Audio-tower self-attention run window by window, as transformers 5 does (and the Diffusers reference saw); transformers 4.x runs one
    block-masked SDPA over all windows instead, other bits."""
    length = hidden_states.shape[0]
    q, k, v = (proj(hidden_states).reshape(length, self.num_heads, -1).transpose(0, 1).unsqueeze(0) for proj in (self.q_proj, self.k_proj, self.v_proj))
    sizes = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    out = torch.cat([F.scaled_dot_product_attention(qw, kw, vw, scale=self.scaling).transpose(1, 2)
                     for qw, kw, vw in zip(q.split(sizes, 2), k.split(sizes, 2), v.split(sizes, 2))], dim=1)
    return self.out_proj(out.reshape(length, -1))


def _no_audio_mask(inputs_tensor, cu_seqlens):
    return None


class OmniSpeechTextEncoder:
    def __init__(self, folder, max_prompt_tokens):
        self.max_prompt_tokens = max_prompt_tokens
        # Both submodules share the official Thinker checkpoint. mmgp selects each by prefix.
        filename = os.path.join(folder, "text_encoder", "model.safetensors")
        with open(os.path.join(folder, "text_encoder", "config.json"), encoding="utf-8") as reader:
            config = json.load(reader)
        self.model = _load(Qwen2_5OmniThinkerTextModel, Qwen2_5OmniTextConfig, config["text_config"], filename, "model")
        runtime.lookup_on_cpu(self.model.embed_tokens)
        self.audio_tower = _load(Qwen2_5OmniAudioEncoder, Qwen2_5OmniAudioEncoderConfig, config["audio_config"], filename,
                                 "audio_tower", unused=("audio_bos_eos_token",))
        folder = os.path.join(folder, "tokenizer")
        for layer in self.audio_tower.layers:
            layer.self_attn.forward = types.MethodType(_windowed_attention, layer.self_attn)
        # Each layer already splits Q/K/V by cu_seqlens. Transformers 4.x would
        # otherwise allocate an unused quadratic mask for the whole recording.
        self.audio_tower._prepare_attention_mask = _no_audio_mask
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        with open(os.path.join(folder, "processor_config.json"), encoding="utf-8") as reader:
            self.feature_extractor = WhisperFeatureExtractor(**json.load(reader)["feature_extractor"])
        self.audio_token_id = self.tokenizer.convert_tokens_to_ids(AUDIO_TOKEN)
        self.audio_bos_id = self.tokenizer.convert_tokens_to_ids(AUDIO_BOS)
        self.user_offset = len(self.tokenizer("user\n", add_special_tokens=False).input_ids)
        self.im_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")

    @property
    def max_seconds(self):
        return self.feature_extractor.n_samples / self.feature_extractor.sampling_rate

    def _speech_features(self, waveform, device):
        """Audio-tower features of a 16 kHz waveform (the processor's max_length padding, then the masked mel frames only)."""
        inputs = self.feature_extractor(waveform, sampling_rate=AUDIO_SAMPLE_RATE, padding="max_length", return_attention_mask=True, return_tensors="pt")
        mask = inputs["attention_mask"].to(device)
        features = inputs["input_features"].to(device=device, dtype=torch.bfloat16)
        lengths = mask.sum(-1)
        features = features.permute(0, 2, 1)[mask.bool()].permute(1, 0)
        aftercnn_lengths, _ = self.audio_tower._get_feat_extract_output_lengths(lengths)
        return self.audio_tower(features, feature_lens=lengths, aftercnn_lens=aftercnn_lengths).last_hidden_state

    def _prompt_states(self, prompt, speech, device):
        """Last hidden states of the user prompt span, the speech features scattered over the audio placeholders as the Thinker does."""
        # Validate the actual chat span on CPU before allocating embeddings or scattering speech.
        if any(marker in prompt for marker in ("<|im_start|>", "<|im_end|>", AUDIO_BOS, AUDIO_TOKEN, "<|audio_eos|>")):
            raise ValueError("Kandinsky S2V prompts cannot contain Qwen chat or audio control tokens")
        input_ids = self.tokenizer([chat_text(prompt, 0 if speech is None else speech.shape[0])], return_tensors="pt").input_ids
        ids = input_ids[0].tolist()
        start = len(ids) - 1 - ids[::-1].index(self.im_start_id) + 1 + self.user_offset
        end = ids.index(self.audio_bos_id) if speech is not None else len(ids) - 2
        if not 0 < end - start <= self.max_prompt_tokens:
            label = "prompt" if speech is not None else "negative prompt"
            raise ValueError(f"Expected 1 to {self.max_prompt_tokens} {label} tokens, got {end - start}")
        input_ids = input_ids.to(device)
        embeds = self.model.embed_tokens(input_ids)
        if speech is not None:
            embeds = embeds.masked_scatter((input_ids == self.audio_token_id)[..., None].expand_as(embeds), speech.to(embeds.dtype))
        hidden = self.model(inputs_embeds=embeds, attention_mask=torch.ones_like(input_ids), use_cache=False).last_hidden_state[0]
        return hidden[start:end]

    @torch.no_grad()
    def encode(self, prompt, waveform, device):
        """prompt and a 16 kHz mono waveform (or None): (prompt states (S, 3584), speech features (S_audio, 3584) or None)."""
        with text_encoding_progress(list(self.model.layers), prompt_count=1):
            speech = None if waveform is None else self._speech_features(waveform, device)
            return self._prompt_states(prompt, speech, device), speech


class ClipPooledEncoder:
    def __init__(self, folder):
        self.model = offload.fast_load_transformers_model(os.path.join(folder, "model.safetensors"), writable_tensors=False, modelClass=CLIPTextModel,
                                                          ignore_unused_weights=True, forcedConfigPath=os.path.join(folder, "text_config.json"),
                                                          default_dtype=None).eval()
        self.model._convertWeightsFloatTo = None  # Preserve the shared WanGP CLIP checkpoint precision.
        self.tokenizer = CLIPTokenizer.from_pretrained(folder)

    @torch.no_grad()
    def encode(self, prompt, device):
        inputs = self.tokenizer([prompt], max_length=CLIP_MAX_LENGTH, truncation=True, add_special_tokens=True, padding="max_length",
                                return_tensors="pt").to(device)
        return self.model(**inputs).pooler_output


def load_waveform(path):
    import librosa

    return librosa.load(path, sr=AUDIO_SAMPLE_RATE)[0].astype(np.float32)


def pad_with_silence(waveform, seconds):
    """Silence appended up to `seconds` (as the reference: nothing within 10 ms), then cut to `seconds`."""
    original = waveform.shape[0] / AUDIO_SAMPLE_RATE
    if seconds > original + 0.01:
        waveform = np.concatenate([waveform, np.zeros(int((seconds - original) * AUDIO_SAMPLE_RATE), dtype=waveform.dtype)])
    return waveform[:int(AUDIO_SAMPLE_RATE * seconds)]
