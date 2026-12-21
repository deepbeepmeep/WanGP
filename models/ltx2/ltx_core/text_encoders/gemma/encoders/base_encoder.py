import functools
from typing import NamedTuple
from pathlib import Path

import torch
from einops import rearrange
from transformers import AutoImageProcessor, Gemma3ForConditionalGeneration, Gemma3Processor, Gemma3ForCausalLM

from mmgp import offload, runtime
from ....loader.module_ops import ModuleOps
from ..embeddings_connector import Embeddings1DConnector
from ..feature_extractor import GemmaFeaturesExtractorProjLinear
from ..tokenizer import LTXVGemmaTokenizer
from shared.utils import files_locator as fl
from shared.utils.gguf_mapping import has_standard_gguf_tensor_names, remap_state_dict_triplet
from .....ltx2_handler import  _GEMMA_FOLDER, family_handler

import os

class GemmaTextEncoderModelBase(torch.nn.Module):
    """
    Gemma Text Encoder Model.
    This base class combines the tokenizer, Gemma model and feature extractor to provide a preprocessing
    for implementation classes for multimodal pipelines. It processes input text through tokenization,
    obtains hidden states from the base language model, applies a linear feature extractor.
    Args:
        tokenizer (LTXVGemmaTokenizer): The tokenizer used for text preprocessing.
        model (Gemma3ForConditionalGeneration): The base Gemma LLM.
        feature_extractor_linear (GemmaFeaturesExtractorProjLinear): Linear projection for hidden state aggregation.
        dtype (torch.dtype, optional): The data type for model parameters (default: torch.bfloat16).
    """

    def __init__(
        self,
        feature_extractor_linear: GemmaFeaturesExtractorProjLinear | None,
        tokenizer: LTXVGemmaTokenizer | None = None,
        model: Gemma3ForConditionalGeneration | None = None,
        img_processor: Gemma3Processor | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self._gemma_root = None
        self.tokenizer = tokenizer
        self.model = model
        self.processor = img_processor
        if feature_extractor_linear is not None:
            self.feature_extractor_linear = feature_extractor_linear.to(dtype=dtype)
        else:
            self.feature_extractor_linear = None

    def encode_raw(self, text: str, padding_side: str = "left") -> "RawTextEmbeddings":
        return self.encode_raws([text], padding_side)[0]

    def encode_raws(self, texts: list[str], padding_side: str = "left") -> list["RawTextEmbeddings"]:
        """The raw embeddings of each text, in one pass over the text encoder."""
        from shared.utils.layerwise_encoding import encode_together
        language_model = self.model.model if hasattr(self.model, "model") else self.model
        layers = self.model.get_decoder().layers if isinstance(self.model, Gemma3ForConditionalGeneration) else language_model.layers
        inputs = []
        for text in texts:
            token_pairs = self.tokenizer.tokenize_with_weights(text)["gemma"]
            input_ids = torch.tensor([[t[0] for t in token_pairs]], device=self.model.device)
            inputs.append((input_ids, torch.tensor([[w[1] for w in token_pairs]], device=self.model.device)))

        def encode(input_ids, attention_mask):
            return language_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False).hidden_states

        # the projection reads every hidden state
        hidden_states = encode_together([functools.partial(encode, *values) for values in inputs], layers, hidden_states=range(1, len(layers) + 1), next_status="Processing Text Embeddings")
        return [RawTextEmbeddings(states, attention_mask, padding_side) for states, (_, attention_mask) in zip(hidden_states, inputs)]

    def _run_feature_extractor(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor, padding_side: str = "right"
    ) -> torch.Tensor:
        if self.feature_extractor_linear is None:
            raise ValueError("feature_extractor_linear is not available for this text encoder")
        video_features, _ = self.feature_extractor_linear(hidden_states, attention_mask, padding_side=padding_side)
        return video_features

    def _convert_to_additive_mask(self, attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return (attention_mask - 1).to(dtype).reshape(
            (attention_mask.shape[0], 1, -1, attention_mask.shape[-1])
        ) * torch.finfo(dtype).max

    def _preprocess_text(self, text: str, padding_side: str = "left") -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Encode a given string into feature tensors suitable for downstream tasks.
        Args:
            text (str): Input string to encode.
        Returns:
            tuple[torch.Tensor, dict[str, torch.Tensor]]: Encoded features and a dictionary with attention mask.
        """
        raw = self.encode_raw(text, padding_side=padding_side)
        attention_mask = raw.attention_mask
        projected = self._run_feature_extractor(
            hidden_states=raw.hidden_states, attention_mask=attention_mask, padding_side=padding_side
        )
        return projected, attention_mask

    def _init_image_processor(self) -> None:
        img_processor = AutoImageProcessor.from_pretrained(self._gemma_root, local_files_only=True)
        if not self.tokenizer:
            raise ValueError("Tokenizer is not loaded, cannot load image processor")
        self.processor = Gemma3Processor(image_processor=img_processor, tokenizer=self.tokenizer.tokenizer)

    def _enhance(
        self,
        messages: list[dict[str, str]],
        image: torch.Tensor | None = None,
        max_new_tokens: int = 512,
        seed: int = 42,
    ) -> str:
        if self.processor is None:
            self._init_image_processor()
        text = self.processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        model_inputs = self.processor(
            text=text,
            images=image,
            return_tensors="pt",
        ).to(self.model.device)
        pad_token_id = self.processor.tokenizer.pad_token_id if self.processor.tokenizer.pad_token_id is not None else 0
        model_inputs = _pad_inputs_for_attention_alignment(model_inputs, pad_token_id=pad_token_id)

        with torch.inference_mode(), torch.random.fork_rng(devices=[self.model.device]):
            torch.manual_seed(seed)
            outputs = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
            )
            generated_ids = outputs[0][len(model_inputs.input_ids[0]) :]
            enhanced_prompt = self.processor.tokenizer.decode(generated_ids, skip_special_tokens=True)

        return enhanced_prompt

    def enhance_t2v(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        system_prompt: str | None = None,
        seed: int = 42,
    ) -> str:
        """Enhance a text prompt for T2V generation."""

        system_prompt = system_prompt or self.default_gemma_t2v_system_prompt

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"user prompt: {prompt}"},
        ]

        return self._enhance(messages, max_new_tokens=max_new_tokens, seed=seed)

    def enhance_i2v(
        self,
        prompt: str,
        image: torch.Tensor,
        max_new_tokens: int = 512,
        system_prompt: str | None = None,
        seed: int = 42,
    ) -> str:
        """Enhance a text prompt for I2V generation using a reference image."""
        system_prompt = system_prompt or self.default_gemma_i2v_system_prompt
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"User Raw Input Prompt: {prompt}."},
                ],
            },
        ]
        return self._enhance(messages, image=image, max_new_tokens=max_new_tokens, seed=seed)

    @functools.cached_property
    def default_gemma_i2v_system_prompt(self) -> str:
        return _load_system_prompt("gemma_i2v_system_prompt.txt")

    @functools.cached_property
    def default_gemma_t2v_system_prompt(self) -> str:
        return _load_system_prompt("gemma_t2v_system_prompt.txt")

    def forward(self, text: str, padding_side: str = "left") -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("This method is not implemented for the base class")


class RawTextEmbeddings(NamedTuple):
    hidden_states: tuple[torch.Tensor, ...]
    attention_mask: torch.Tensor
    padding_side: str


def _apply_feature_extractor(
    hidden_states: tuple[torch.Tensor, ...],
    attention_mask: torch.Tensor,
    padding_side: str,
    feature_extractor_linear: GemmaFeaturesExtractorProjLinear,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    return feature_extractor_linear(hidden_states, attention_mask, padding_side=padding_side)


def _apply_connectors(
    encoded_video_input: torch.Tensor,
    encoded_audio_input: torch.Tensor | None,
    attention_mask: torch.Tensor,
    embeddings_connector: Embeddings1DConnector,
    audio_embeddings_connector: Embeddings1DConnector,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    connector_attention_mask = (attention_mask - 1).to(encoded_video_input.dtype).reshape(
        (attention_mask.shape[0], 1, -1, attention_mask.shape[-1])
    ) * torch.finfo(encoded_video_input.dtype).max
    encoded, encoded_connector_attention_mask = embeddings_connector(
        encoded_video_input,
        connector_attention_mask,
    )
    attention_mask_out = (encoded_connector_attention_mask < 0.000001).to(torch.int64)
    attention_mask_out = attention_mask_out.reshape([encoded.shape[0], encoded.shape[1], 1])
    encoded = encoded * attention_mask_out
    yield  # the audio connector after the video connector of every prompt
    encoded_for_audio, encoded_audio_connector_attention_mask = audio_embeddings_connector(
        encoded_video_input if encoded_audio_input is None else encoded_audio_input,
        connector_attention_mask,
    )
    audio_attention_mask_out = (encoded_audio_connector_attention_mask < 0.000001).to(torch.int64)
    audio_attention_mask_out = audio_attention_mask_out.reshape([encoded_for_audio.shape[0], encoded_for_audio.shape[1], 1])
    return encoded, encoded_for_audio, attention_mask_out.squeeze(-1), audio_attention_mask_out.squeeze(-1)

def _norm_and_concat_padded_batch(
    encoded_text: torch.Tensor,
    sequence_lengths: torch.Tensor,
    padding_side: str = "right",
) -> torch.Tensor:
    """Normalize and flatten multi-layer hidden states, respecting padding.
    Performs per-batch, per-layer normalization using masked mean and range,
    then concatenates across the layer dimension.
    Args:
        encoded_text: Hidden states of shape [batch, seq_len, hidden_dim, num_layers].
        sequence_lengths: Number of valid (non-padded) tokens per batch item.
        padding_side: Whether padding is on "left" or "right".
    Returns:
        Normalized tensor of shape [batch, seq_len, hidden_dim * num_layers],
        with padded positions zeroed out.
    """
    b, t, d, l = encoded_text.shape  # noqa: E741
    device = encoded_text.device

    # Build mask: [B, T, 1, 1]
    token_indices = torch.arange(t, device=device)[None, :]  # [1, T]

    if padding_side == "right":
        # For right padding, valid tokens are from 0 to sequence_length-1
        mask = token_indices < sequence_lengths[:, None]  # [B, T]
    elif padding_side == "left":
        # For left padding, valid tokens are from (T - sequence_length) to T-1
        start_indices = t - sequence_lengths[:, None]  # [B, 1]
        mask = token_indices >= start_indices  # [B, T]
    else:
        raise ValueError(f"padding_side must be 'left' or 'right', got {padding_side}")

    mask = rearrange(mask, "b t -> b t 1 1")

    eps = 1e-6

    # Compute masked mean: [B, 1, 1, L]
    masked = encoded_text.masked_fill(~mask, 0.0)
    denom = (sequence_lengths * d).view(b, 1, 1, 1)
    mean = masked.sum(dim=(1, 2), keepdim=True) / (denom + eps)

    # Compute masked min/max: [B, 1, 1, L]
    x_min = encoded_text.masked_fill(~mask, float("inf")).amin(dim=(1, 2), keepdim=True)
    x_max = encoded_text.masked_fill(~mask, float("-inf")).amax(dim=(1, 2), keepdim=True)
    range_ = x_max - x_min

    # Normalize only the valid tokens
    normed = 8 * (encoded_text - mean) / (range_ + eps)

    # concat to be [Batch, T,  D * L] - this preserves the original structure
    normed = normed.reshape(b, t, -1)  # [B, T, D * L]

    # Apply mask to preserve original padding (set padded positions to 0)
    mask_flattened = rearrange(mask, "b t 1 1 -> b t 1").expand(-1, -1, d * l)
    normed = normed.masked_fill(~mask_flattened, 0.0)

    return normed


@functools.lru_cache(maxsize=2)
def _load_system_prompt(prompt_name: str) -> str:
    with open(Path(__file__).parent / "prompts" / f"{prompt_name}", "r") as f:
        return f.read()


def _find_matching_dir(root_path: str, pattern: str) -> str:
    """
    Recursively search for files matching a glob pattern and return the parent directory of the first match.
    """

    matches = list(Path(root_path).rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"No files matching pattern '{pattern}' found under {root_path}")
    return str(matches[0].parent)


def _find_merged_gemma_file(gemma_root: str) -> str | None:
    root_path = Path(gemma_root)
    if root_path.is_file() and root_path.suffix == ".safetensors":
        return str(root_path)

    base_name = root_path.name
    candidates = [
        root_path / "model.safetensors",
        root_path / f"{base_name}.safetensors",
        root_path / f"{base_name}_bf16.safetensors",
        Path("c:/temp") / f"{base_name}.safetensors",
        Path("c:/temp") / f"{base_name}_bf16.safetensors",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


@functools.lru_cache(maxsize=4)
def _gemma3_gguf_name_map(config_path: str) -> dict[str, str]:
    from accelerate import init_empty_weights
    from transformers import AutoConfig
    from transformers.modeling_gguf_pytorch_utils import get_gguf_hf_weights_map

    config = AutoConfig.from_pretrained(config_path, local_files_only=True)
    with init_empty_weights():
        model = Gemma3ForCausalLM(config)
    return get_gguf_hf_weights_map(model)


@functools.lru_cache(maxsize=2)
def _gemma4_gguf_name_map(config_path: str) -> dict[str, str]:
    import json

    with open(config_path, "r", encoding="utf-8") as reader:
        config = json.load(reader)
    name_map = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output.weight": "lm_head.weight",
        "output_norm.weight": "model.norm.weight",
    }
    layer_suffixes = {
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "attn_norm.weight": "input_layernorm.weight",
        "post_attention_norm.weight": "post_attention_layernorm.weight",
        "ffn_norm.weight": "pre_feedforward_layernorm.weight",
        "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
        "layer_output_scale.weight": "layer_scalar",
    }
    for layer_index in range(config["num_hidden_layers"]):
        for gguf_suffix, model_suffix in layer_suffixes.items():
            name_map[f"blk.{layer_index}.{gguf_suffix}"] = f"model.layers.{layer_index}.{model_suffix}"
    return name_map


def _force_gemma_tied_embeddings(tied_weights_map):
    source = "model.embed_tokens.weight"
    target = "lm_head.weight"
    tied_weights_map = dict(tied_weights_map or {})

    # Make the embedding the sole source for lm_head even if checkpoint metadata
    # describes a different relationship.
    for name, tied_names in list(tied_weights_map.items()):
        filtered = [tied_name for tied_name in tied_names if tied_name != target]
        if filtered:
            tied_weights_map[name] = filtered
        else:
            tied_weights_map.pop(name)
    tied_weights_map.setdefault(source, []).append(target)
    return tied_weights_map


def _preprocess_gemma_state_dict(sd, qm, twm, config_path=None):
    if len(sd) == 0:
        return sd, qm, twm

    if has_standard_gguf_tensor_names(sd):
        if config_path is None:
            config_path = fl.locate_file(os.path.join(_GEMMA_FOLDER, "config_light.json"))
        original = (sd, qm, twm)
        sd, qm, twm = remap_state_dict_triplet(
            sd,
            qm,
            twm,
            _gemma3_gguf_name_map(os.path.abspath(config_path)),
            keep_unmapped=False,
        )
        if "model.embed_tokens.weight" not in sd:
            sd, qm, twm = original
        else:
            # GGUF folds Gemma's `1 + weight` RMSNorm offset into the stored tensor.
            for name, tensor in sd.items():
                if "norm.weight" in name:
                    sd[name] = tensor - 1

    sd.pop("spiece_model", None)
    from mmgp.offload import map_state_dict
    rules = {"model.language_model": "model",  "model.vision_tower": None, "model.multi_modal_projector": None, "multi_modal_projector": None }
    sd, qm, twm = map_state_dict([sd, qm, twm], rules=rules)

    if "model.embed_tokens.weight" in sd:
        twm = _force_gemma_tied_embeddings(twm)

    return sd, qm, twm


def _preprocess_gemma4_state_dict(sd, qm, twm, config_path: str):
    if len(sd) == 0:
        return sd, qm, twm
    if has_standard_gguf_tensor_names(sd):
        sd, qm, twm = remap_state_dict_triplet(sd, qm, twm, _gemma4_gguf_name_map(os.path.abspath(config_path)), keep_unmapped=False)
    sd.pop("tokenizer_json", None)
    from mmgp.offload import map_state_dict
    sd, qm, twm = map_state_dict(
        [sd, qm, twm],
        rules={
            "text_embedding_projection": None,
            "vision_model": None,
            "multi_modal_projector": None,
            "audio_projector": None,
            "hf_asset__chat_template": None,
            "hf_asset__generation_config": None,
            "hf_asset__processor_config": None,
            "hf_asset__tokenizer_config": None,
        },
    )
    if "model.embed_tokens.weight" in sd:
        twm = _force_gemma_tied_embeddings(twm)
    return sd, qm, twm


def build_gemma_text_encoder(
    gemma_root: str,
    default_dtype: torch.dtype = torch.bfloat16,
    side_files_root: str | None = None,
) -> GemmaTextEncoderModelBase:

    gemma_path = gemma_root
    if not gemma_path or not os.path.isfile(gemma_path):
        raise FileNotFoundError(f"Gemma checkpoint not found: {gemma_root}")
    side_files_root = fl.locate_folder(side_files_root or _GEMMA_FOLDER)
    tokenizer_path = side_files_root
    gemma4_config_path = os.path.join(side_files_root, "config.json")
    if os.path.isfile(gemma4_config_path):
        import json
        with open(gemma4_config_path, "r", encoding="utf-8") as reader:
            gemma4 = json.load(reader).get("model_type") == "gemma4_unified_text"
    else:
        gemma4 = False
    config_path = gemma4_config_path if gemma4 else os.path.join(side_files_root, "config_light.json")
    preprocess_sd = functools.partial(_preprocess_gemma4_state_dict, config_path=config_path) if gemma4 else functools.partial(_preprocess_gemma_state_dict, config_path=config_path)
    from accelerate import init_empty_weights
    with init_empty_weights():
        text_encoder = GemmaTextEncoderModelBase(feature_extractor_linear=None, tokenizer=None, model=None, dtype=default_dtype)
    if gemma4:
        from ..gemma4_unified import Gemma4UnifiedForCausalLM, register_gemma4_config
        register_gemma4_config()
        model_class = Gemma4UnifiedForCausalLM
    else:
        model_class = Gemma3ForCausalLM
    text_encoder.model = offload.fast_load_transformers_model(
        gemma_path,
        modelClass=model_class,
        defaultConfigPath=config_path,
        writable_tensors=False,
        preprocess_sd=preprocess_sd,
        forcedConfigPath= config_path,
        default_dtype=default_dtype,
        ignore_unused_weights=gemma4,
    )
    # the 1.9 GB token table stays in RAM: mmgp looks up the prompt's rows on the CPU; its tied head never runs
    runtime.lookup_on_cpu(text_encoder.model.model.embed_tokens)
    runtime.unused(text_encoder.model.lm_head)
    text_encoder.tokenizer = LTXVGemmaTokenizer(tokenizer_path, 1024, fix_mistral_regex=gemma4)
    text_encoder._gemma_root = side_files_root

    return text_encoder


def module_ops_from_gemma_root(gemma_root: str) -> tuple[ModuleOps, ...]:
    gemma_path = gemma_root
    gemma_root = os.path.dirname(gemma_root)
    tokenizer_path =  fl.locate_folder(os.path.join(_GEMMA_FOLDER)) #, "tokenizer.model"

    def load_gemma(module: GemmaTextEncoderModelBase) -> GemmaTextEncoderModelBase:
        config_path = fl.locate_file(os.path.join(_GEMMA_FOLDER, "config.json"))
        module.model = offload.fast_load_transformers_model(
            gemma_path,
            modelClass=Gemma3ForConditionalGeneration,
            defaultConfigPath=config_path,
            writable_tensors=False,
            preprocess_sd=_preprocess_gemma_state_dict,
        )
        module._gemma_root = module._gemma_root or gemma_root
        return module

    def load_tokenizer(module: GemmaTextEncoderModelBase) -> GemmaTextEncoderModelBase:
        module.tokenizer = LTXVGemmaTokenizer(tokenizer_path, 1024)
        module._gemma_root = module._gemma_root or gemma_root
        return module

    gemma_load_ops = ModuleOps(
        "GemmaLoad",
        matcher=lambda module: isinstance(module, GemmaTextEncoderModelBase) and module.model is None,
        mutator=load_gemma,
    )
    tokenizer_load_ops = ModuleOps(
        "TokenizerLoad",
        matcher=lambda module: isinstance(module, GemmaTextEncoderModelBase) and module.tokenizer is None,
        mutator=load_tokenizer,
    )
    return (gemma_load_ops, tokenizer_load_ops)


def encode_text(text_encoder: GemmaTextEncoderModelBase, prompts: list[str]) -> list[RawTextEmbeddings]:
    """
    Encode prompts with the Gemma text encoder, returning raw embeddings for later post-processing.
    """
    return text_encoder.encode_raws(prompts)


def postprocess_text_embeddings(
    embeddings: list[RawTextEmbeddings],
    feature_extractor_linear: GemmaFeaturesExtractorProjLinear,
    embeddings_connector: Embeddings1DConnector,
    audio_embeddings_connector: Embeddings1DConnector,
    return_attention_masks: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Apply projection and connector post-processing to raw embeddings.
    """
    projected = []
    for item in embeddings:
        attention_mask = item.attention_mask.to("cuda")
        encoded_video_input, encoded_audio_input = _apply_feature_extractor(
            item.hidden_states,
            attention_mask,
            item.padding_side,
            feature_extractor_linear,
        )
        projected.append((encoded_video_input, encoded_audio_input, attention_mask))
    from shared.utils.layerwise_encoding import run_together
    results = []
    connected = run_together(_apply_connectors(*values, embeddings_connector, audio_embeddings_connector) for values in projected)
    for video_ctx, audio_ctx, video_attention_mask_out, audio_attention_mask_out in connected:
        if return_attention_masks:
            results.append((video_ctx, audio_ctx, video_attention_mask_out, audio_attention_mask_out))
        else:
            results.append((video_ctx, audio_ctx))
    return results


def resolve_text_connectors(
    text_encoder: GemmaTextEncoderModelBase,
    text_connectors: dict | None,
) -> tuple[GemmaFeaturesExtractorProjLinear, Embeddings1DConnector, Embeddings1DConnector]:
    if text_connectors is not None:
        feature_extractor = text_connectors.get("feature_extractor_linear")
        video_connector = text_connectors.get("embeddings_connector")
        audio_connector = text_connectors.get("audio_embeddings_connector")
    else:
        feature_extractor = getattr(text_encoder, "feature_extractor_linear", None)
        video_connector = getattr(text_encoder, "embeddings_connector", None)
        audio_connector = getattr(text_encoder, "audio_embeddings_connector", None)

    missing = []
    if feature_extractor is None:
        missing.append("feature_extractor_linear")
    if video_connector is None:
        missing.append("embeddings_connector")
    if audio_connector is None:
        missing.append("audio_embeddings_connector")
    if missing:
        raise ValueError(f"Missing text connector modules: {', '.join(missing)}")
    return feature_extractor, video_connector, audio_connector


def _cat_with_padding(
    tensor: torch.Tensor,
    padding_length: int,
    value: int | float,
) -> torch.Tensor:
    """Concatenate a tensor with a padding tensor of the given value."""
    return torch.cat(
        [
            tensor,
            torch.full(
                (1, padding_length),
                value,
                dtype=tensor.dtype,
                device=tensor.device,
            ),
        ],
        dim=1,
    )


def _pad_inputs_for_attention_alignment(
    model_inputs: dict[str, torch.Tensor],
    pad_token_id: int = 0,
    alignment: int = 8,
) -> dict[str, torch.Tensor]:
    """Pad sequence length to multiple of alignment for Flash Attention compatibility.
    Flash Attention within SDPA requires sequence lengths aligned to 8 bytes.
    This pads input_ids, attention_mask, and token_type_ids (if present) to prevent
    'p.attn_bias_ptr is not correctly aligned' errors.
    """
    seq_len = model_inputs.input_ids.shape[1]
    padded_len = ((seq_len + alignment - 1) // alignment) * alignment
    padding_length = padded_len - seq_len

    if padding_length > 0:
        model_inputs["input_ids"] = _cat_with_padding(model_inputs.input_ids, padding_length, pad_token_id)

        model_inputs["attention_mask"] = _cat_with_padding(model_inputs.attention_mask, padding_length, 0)

        if "token_type_ids" in model_inputs and model_inputs["token_type_ids"] is not None:
            model_inputs["token_type_ids"] = _cat_with_padding(model_inputs["token_type_ids"], padding_length, 0)

    return model_inputs
