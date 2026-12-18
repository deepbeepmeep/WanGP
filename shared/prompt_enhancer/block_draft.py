# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Optional parallel draft checkpoints for Qwen3.8/Bonsai 27B and Qwen4-35B-A3B (DFlash2)."""
import json

from .config import BLOCK_DRAFT_METHODS, BONSAI_QUANTIZATIONS


BLOCK_DRAFT_ASSETS = {
    "dspark": {"folder": "Qwen3_8_27B_Uncensored", "config": "Qwen3_8_27B_DSpark.config.json", "weights": "Qwen3_8_27B_DSpark_int8_convrot.safetensors", "drafts": 7},
    "dflash2": {"folder": "Qwen3_8_27B_Uncensored", "config": "Qwen3_8_27B_DFlash2.config.json", "weights": "Qwen3_8_27B_DFlash2_int8_convrot.safetensors", "drafts": 7},
    "dflash2_bonsai": {"folder": "Qwen3_8_27B_Uncensored", "config": "Bonsai_2_27B_DFlash2.config.json", "weights": "Bonsai_2_27B_DFlash2_int8_convrot.safetensors", "drafts": 5},
    "dspine": {"folder": "Qwen3_8_27B_Uncensored", "config": "Qwen3_8_27B_DSpine.config.json", "weights": "Qwen3_8_27B_DSpine_int8_convrot.safetensors", "drafts": 7},
    "dflash2_qwen4": {"folder": "Qwen4_35B_A3B", "config": "Qwen4_35B_A3B_DFlash2.config.json", "weights": "Qwen4_35B_A3B_DFlash2_int8_convrot.safetensors", "drafts": 7,
                      "parts": "Qwen4_35B_A3B_DFlash2_fp8_rows.safetensors",  # parts: the same drafter as the LM decoding kernels read it (beside a model that runs on them), downloaded where they run
                      "repo": "DeepBeepMeep/Qwen4"},
}
BLOCK_DRAFT_VARIANTS = {"27b": ("dspark", "dflash2", "dspine"), "qwen4_35b_a3b": ("dflash2",)}  # the prompt enhancer variants with parallel drafters, and theirs
BLOCK_DRAFT_LABELS = {"dspark": "DSpark", "dflash2": "DFlash2", "dspine": "DSpine"}


def block_draft_spec(method, *, bonsai=False, variant="27b"):
    if method not in BLOCK_DRAFT_VARIANTS.get(variant, ()):
        raise ValueError(f"No {BLOCK_DRAFT_LABELS[method]} drafter for this model.")
    if variant == "qwen4_35b_a3b":
        return BLOCK_DRAFT_ASSETS["dflash2_qwen4"]
    if method == "dspine" and bonsai:
        raise ValueError("DSpine drafts for Qwen3.8 27B only: its refinement reads the target's output rows, which Bonsai stores rotated.")
    return BLOCK_DRAFT_ASSETS["dflash2_bonsai" if method == "dflash2" and bonsai else method]


def draft_download_def(spec):
    files = [spec["config"], spec["weights"]]
    if "parts" in spec:
        import torch
        from shared.kernels import lm_parts
        if torch.cuda.is_available() and lm_parts.available(torch.device("cuda", torch.cuda.current_device())):
            files.append(spec["parts"])
    return dict(repoId=spec.get("repo", "DeepBeepMeep/Wan2.1"), sourceFolderList=[spec["folder"]], fileList=[files])


def ensure_block_draft_assets(process_files_def, method, variant, backend):
    if variant not in BLOCK_DRAFT_VARIANTS:
        raise ValueError("Parallel draft models require Qwen3.8-27B, Bonsai 27B or Qwen4-35B-A3B.")
    spec = block_draft_spec(method, bonsai=backend in BONSAI_QUANTIZATIONS, variant=variant)
    process_files_def(**draft_download_def(spec))


def _load_draft_config(config_path):
    from transformers import Qwen3Config

    with open(config_path, encoding="utf-8") as f:
        values = json.load(f)
    # Recent exports put RoPE in rope_parameters. Supported Transformers
    # versions also include Qwen3 implementations that read only these legacy
    # fields; otherwise DFlash2 silently uses theta=10,000 instead of 10,000,000.
    if "rope_parameters" in values:
        rope = values["rope_parameters"]
        values["rope_theta"] = rope["rope_theta"]
        values["rope_scaling"] = {key: value for key, value in rope.items() if key != "rope_theta"}
    return Qwen3Config.from_dict(values)


BLOCK_LONG_CHAIN_FLOOR = 0.6  # the lowest recent acceptance a block drafter's long chain is taken from, where its measured cost allows it


def install_block_draft(model, method, *, bonsai=False, variant="27b"):
    import torch
    from mmgp import offload, quant_router
    from shared.utils import files_locator
    from shared.qtypes.prism import preserve_checkpoint_dtypes
    from shared.llm_engines.lmgp.models.block_draft import BlockDraft

    spec = block_draft_spec(method, bonsai=bonsai, variant=variant)
    config_path = files_locator.locate_file(f"{spec['folder']}/{spec['config']}")
    config = _load_draft_config(config_path)
    if config.hidden_size != model.config.hidden_size or config.vocab_size != model.config.vocab_size:
        raise ValueError("Draft checkpoint hidden size/vocabulary does not match the target model.")
    print(f"Loading - {BLOCK_DRAFT_LABELS[method]} {'Qwen4' if variant == 'qwen4_35b_a3b' else 'Bonsai 2' if bonsai and method == 'dflash2' else 'Qwen3.8'} Draft Model")
    if spec["weights"].endswith("_int8_convrot.safetensors"):
        quant_router.register_handler("shared.qtypes.int8_convrot")
    with torch.device("meta"):
        draft = BlockDraft(config, method, block_size=spec["drafts"] + 1 if method == "dspine" else None)
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    with torch.device("cpu"):
        draft.rotary_emb = Qwen3RotaryEmbedding(config)
    offload.load_model_data(draft, files_locator.locate_file(f"{spec['folder']}/{spec['weights']}"), writable_tensors=False, default_dtype=torch.bfloat16, pre_load_callback=preserve_checkpoint_dtypes)
    draft.eval()
    reference = files_locator.locate_file(f"{spec['folder']}/{spec['parts']}", error_if_none=False) if "parts" in spec and torch.cuda.is_available() else None
    if reference and getattr(model, "_lm_engine_parts", False):  # its passes on the LM decoding parts where they serve this drafter of a model that runs on them (its parts file, if among the checkpoints)
        from shared.llm_engines.lmgp.models import block_draft_parts
        block_draft_parts.attach(draft, reference, torch.device("cuda", torch.cuda.current_device()))
    model.mtp = draft
    model._block_draft_asset_folder = spec["folder"]
    model._block_draft_max_tokens = spec["drafts"]
    model._block_draft = True
    model._prompt_enhancer_speculative_decoding = True
    model._prompt_enhancer_speculative_tokens = spec["drafts"]
    model._prompt_enhancer_speculative_sampling_tokens = spec["drafts"]
    if reference and getattr(model, "_lm_engine_parts", False):
        from shared.kernels import lm_parts
        # an automatic count takes each window's drafts (0 to all) from the passes and the acceptance measured here, instead of the usual chain or the long one
        model._lm_engine_measured_drafts = "measured" in lm_parts.PARTS and block_draft_parts.eligible(draft)
        if "chain_floor" in lm_parts.PARTS and block_draft_parts.eligible(draft):
            # the long chain from the acceptance its measured cost asks for: a block's later drafts hold about as often as its first ones (the usual bound is that of chains
            # whose later drafts hold less often)
            model._lm_engine_long_chain_floor = BLOCK_LONG_CHAIN_FLOOR
