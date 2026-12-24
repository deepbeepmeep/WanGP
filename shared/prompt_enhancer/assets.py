# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

from typing import Any


FLORENCE2_FOLDER = "Florence2"
LLAMA32_FOLDER = "Llama3_2"
LLAMAJOY_FOLDER = "llama-joycaption-beta-one-hf-llava"
PROMPT_ENHANCER_REPO = "DeepBeepMeep/LTX_Video"

FLORENCE2_FILES = ["config.json", "configuration_florence2.py", "model.safetensors", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json"]
LLAMA32_FILES = ["config.json", "generation_config.json", "Llama3_2_quanto_bf16_int8.safetensors", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"]
LLAMAJOY_FILES = ["config.json", "llama_config.json", "llama_joycaption_quanto_bf16_int8.safetensors", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"]

QWEN35_TEXT_GGUF_FILENAME = "Qwen3.5-9B-Abliterated-text-Q4_K_M_bis.gguf"
QWEN35_9B_ABLITERATED_TEXT_INT8_VERSION = 1
QWEN35_TEXT_INT8_FILENAME_V1 = "Qwen3.5-9B-Abliterated_quanto_bf16_int8.safetensors"
QWEN35_TEXT_INT8_FILENAME_V2 = "Qwen3.5-9B-Abliterated_v2_quanto_bf16_int8.safetensors"
QWEN35_TEXT_INT8_FILENAME = QWEN35_TEXT_INT8_FILENAME_V2 if QWEN35_9B_ABLITERATED_TEXT_INT8_VERSION == 2 else QWEN35_TEXT_INT8_FILENAME_V1
QWEN35_9B_MTP_FILENAME = "Qwen3.5-9B-Abliterated_mtp_int8_convrot.safetensors"
QWEN35_VISION_FILENAME = "Qwen3.5-9B-vision_bf16.safetensors"
QWEN35_ABLITERATED_REPO = "DeepBeepMeep/Wan2.1"
QWEN35_ABLITERATED_TEXT_REQUIRED_FILES = (
    "chat_template.jinja",
    "config.json",
)
QWEN35_4B_TEXT_GGUF_FILENAME = "Qwen3.5-4B-Abliterated-text-Q4_K_M.gguf"
QWEN35_4B_VISION_FILENAME = "Qwen3.5-4B-vision_bf16.safetensors"
QWEN35_4B_TEXT_INT8_FILENAME = "Qwen3.5-4B-Abliterated_quanto_bf16_int8.safetensors"
QWEN35_VARIANT_9B = "9b"
QWEN35_VARIANT_4B = "4b"
QWEN38_VARIANT_27B = "27b"
QWEN38_VARIANT_9B = "qwen38_9b"
QWEN38_27B_ASSETS_REPO = "Qwen/Qwen3.8-27B"
QWEN38_27B_GGUF_REPO = QWEN35_ABLITERATED_REPO
QWEN38_27B_GGUF_REPO_SUBFOLDER = "Qwen3_8_27B_Uncensored"
QWEN38_27B_TEXT_GGUF_FILENAME = "Qwen3.8-27B-Uncensored-Q4_K_M.gguf"
QWEN38_27B_TEXT_GGUF_Q3_FILENAME = "Qwen3.8-27B-Uncensored-noMTP-IQ3_S.gguf"
QWEN38_27B_TEXT_GGUF_Q2_FILENAME = "Qwen3.8-27B-Uncensored-IQ2_M.gguf"
QWEN38_27B_TEXT_GGUF_PTQ1_FILENAME = "Ternary-Bonsai-2-27B-Abliterated-v2-PTQ1_0-gdn_grouped.gguf"  # BoldingBuilds v2: v1's refusal edit, and a </think> row that ends the reasoning
QWEN38_27B_TEXT_GGUF_PTQ1_V1_FILENAME = "Ternary-Bonsai-2-27B-Abliterated-PTQ1_0.gguf"  # v1, until 11-24: it often wrote its answer inside its reasoning
QWEN38_27B_MTP_GGUF_FILENAME = "Qwen3.8-27B-Uncensored-MTP-Q4_K_M.gguf"
QWEN38_9B_TEXT_GGUF_FILENAME = "Qwen3.8-9B-Uncensored-Heretic-Q4_K_M.gguf"
QWEN38_9B_TEXT_GGUF_Q8_FILENAME = "Qwen3.8-9B-Uncensored-Heretic-Q8_0.gguf"
BONSAI2_27B_MTP_GGUF_FILENAME = "Ternary-Bonsai-2-27B-MTP-Q8_0.gguf"
BONSAI25_27B_TEXT_GGUF_FILENAME = "Ternary-Bonsai-2.5-27B-PTQ1_0-gdn_grouped.gguf"  # the publisher's tensors, the rows of its recurrent layers stored in the order they run in
BONSAI_GGUF_HEAD_ORDER_FILENAMES = ("Ternary-Bonsai-2-27B-Abliterated-v2-PTQ1_0.gguf", "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")  # until 12-03: those rows in the GGUF head order, moved in RAM at load
BONSAI25_27B_MTP_GGUF_FILENAME = "Ternary-Bonsai-2.5-27B-MTP-Q4_0.gguf"  # the publisher's own MTP head (blk.64 of its -mtp GGUF)
LOYAL_6GB_FILENAME = "Loyal-6GB-27B-TQ1_0-gdn_grouped.gguf"
LOYAL_6GB_ORIGINAL = "loyal-6gb.gguf"
BONSAI25_27B_REFUSAL_FILENAME = "Ternary-Bonsai-2.5-27B-Uncensored-direction.safetensors"  # the refusal direction projected out at run time
QWEN38_27B_VISION_FILENAME = "Qwen3.8-27B-Uncensored-vision-f16.gguf"
QWEN38_VARIANT_FLASH_NEXT = "flash_next"
QWEN38_FLASH_NEXT_FOLDER = "Qwen3_8_Flash_Next"
QWEN38_FLASH_NEXT_TEXT_FILENAME = "Qwen3.8-Flash-Next-Uncensored-q8g-main-IQ3_S.gguf"
QWEN38_FLASH_NEXT_NGRAM_FILENAME = "Qwen3.8-Flash-Next-ngram-table-IQ4_NL.gguf"
QWEN38_FLASH_NEXT_VISION_FILENAME = "Qwen3.8-Flash-Next-vision-FP16.gguf"  # the dtype the tower runs in: mapped as it is
QWEN38_FLASH_NEXT_VISION_BF16_FILENAME = "Qwen3.8-Flash-Next-vision-BF16.gguf"  # until 12-03: converted to FP16 in RAM at load
QWEN38_FLASH_NEXT_MTP_FILENAME = "Qwen3.8-Flash-Next-drafter-MTP-Q2_0.safetensors"
QWEN4_VARIANT_35B_A3B = "qwen4_35b_a3b"
QWEN4_35B_A3B_FOLDER = "Qwen4_35B_A3B"
QWEN4_REPO = "DeepBeepMeep/Qwen4"  # the model by components (QWEN4_35B_A3B_SPLIT_FILES), its n-gram table, vision tower, drafters and tokenizer files
# Qwen4-35B-A3B by components, each stored once (a load reads the base, a dense file, the head file(s), an experts file, and the drafter layer with MTP drafts):
# base = metadata, token table, indexer, norms; dense = the dense weights of the 40 layers and of the output mix, as K-quants (ud) or as row-scaled FP8 in the layouts of the
# LM decoding kernels (fp8: quantized from the BF16 weights of the NVFP4 release by the engine these kernels come from); head = the output head, Q6_K or the same FP8 rows.
QWEN4_35B_A3B_IQ2_EXPERTS_FILENAME = "Qwen4-35B-A3B-experts-UD-IQ2_XS.gguf"  # the routed experts of unsloth's UD-IQ2_XS (IQ2_XS / IQ2_S gate and up, IQ2_S / IQ3_XXS down) beside the other components: no file of its own holds the whole model
QWEN4_35B_A3B_REFUSAL_FILENAME = "Qwen4-35B-A3B-uncensored-directions.safetensors"  # SC117's abliteration (Apache 2.0) as two directions per writer of layers 8-33
QWEN4_35B_A3B_SPLIT_FILES = {"base": "Qwen4-35B-A3B-base.gguf", "head": {"q6_k": "Qwen4-35B-A3B-head-Q6_K.gguf", "fp8": "Qwen4-35B-A3B-head-FP8.gguf"},
                             "dense": {"ud": "Qwen4-35B-A3B-dense-UD.gguf", "fp8": "Qwen4-35B-A3B-dense-FP8.gguf"},
                             "experts": {"gguf_iq4_xs": "Qwen4-35B-A3B-experts-UD-IQ4_XS.gguf", "gguf_nvfp4": "Qwen4-35B-A3B-experts-NVFP4.gguf", "gguf_iq2_xs": QWEN4_35B_A3B_IQ2_EXPERTS_FILENAME}, "mtp": "Qwen4-35B-A3B-mtp-UD.gguf"}
# The dense and head components a GPU reads, by the kernels it runs (qwen35_vl.split_components): lm_parts = the LM decoding kernels (RTX 50). mtp_head: the head the
# drafter layer reads, loaded with MTP drafts when it is not the model's (the DFlash2 drafter reads the model's FP8 head). WGP_QWEN4_SET=dense=ud,head=fp8+q6_k tries another set.
QWEN4_35B_A3B_SPLIT_SETS = {"lm_parts": {"dense": "fp8", "head": ("fp8",), "mtp_head": "q6_k"}, "default": {"dense": "ud", "head": ("q6_k",), "mtp_head": "q6_k"}}
QWEN4_35B_A3B_NGRAM_FILENAME = "Qwen4-35B-A3B-ngram-table-IQ4_NL.gguf"  # the n-gram table, the second shard of every unsloth quantization
QWEN4_35B_A3B_VISION_FILENAME = "Qwen4-35B-A3B-vision-F16.gguf"  # the vision tower in the dtype it runs in
INKLING2_VARIANT_MINI = "inkling2_mini"
INKLING2_REPO = "DeepBeepMeep/Inkling_2"
INKLING2_MINI_FOLDER = "Inkling_2_Mini"
INKLING2_MINI_TEXT_FILENAME = "Inkling-2-Mini-Uncensored-NVFP4.safetensors"  # mixed-precision language model with NVFP4 / MXFP8 experts
INKLING2_MINI_VISION_FILENAME = "Inkling-2-Mini-vision-BF16.safetensors"  # the vision tower (model.visual.*), shared by every quantization of the language model
INKLING2_MINI_DRAFTER_FILENAME = "Inkling-2-Mini-drafter-DSpark-BF16.safetensors"  # the DSpark block drafter
INKLING2_MINI_GGUF_Q2_XL_FILENAME = "Inkling-2-Mini-Uncensored-GSQ-RCO-Q2_K_XL-exps_split.gguf"  # the expert gate and up projections stored apart: mapped as they are
INKLING2_MINI_GGUF_Q2_XL_PACKED_FILENAME = "Inkling-2-Mini-Uncensored-GSQ-RCO-Q2_K_XL.gguf"  # until 12-03: both in one tensor per block, copied apart in RAM at load
QWEN35_VARIANT_SPECS = {
    QWEN35_VARIANT_9B: {
        "display_name": "Qwen3.5-9B Abliterated",
        "assets_dir_name": "Qwen3_5_9B_Abliterated",
        "root_repo": QWEN35_ABLITERATED_REPO,
        "repo_subfolder": "Qwen3_5_9B_Abliterated",
        "root_files": [
            "chat_template.jinja",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "video_preprocessor_config.json",
            "vocab.json",
        ],
        "text_repo": QWEN35_ABLITERATED_REPO,
        "text_required_files": list(QWEN35_ABLITERATED_TEXT_REQUIRED_FILES),
        "text_int8_filename": QWEN35_TEXT_INT8_FILENAME,
        "text_mtp_filename": QWEN35_9B_MTP_FILENAME,
        "text_int8_tie_word_embeddings": QWEN35_9B_ABLITERATED_TEXT_INT8_VERSION == 2,
        "text_int8_log_ssm_a": QWEN35_9B_ABLITERATED_TEXT_INT8_VERSION == 2,
        "text_int8_log_ssm_a_filenames": [QWEN35_TEXT_INT8_FILENAME_V2],
        "gguf_repo": QWEN35_ABLITERATED_REPO,
        "text_gguf_filename": QWEN35_TEXT_GGUF_FILENAME,
        "vision_filename": QWEN35_VISION_FILENAME,
        "tie_word_embeddings": False,
        "supports_mtp": True,
        "mtp_draft_vocab_size": 98304,  # GGUF checkpoint: the MTP head drafts over the first 98304 tokens, as the 27B
        "mtp_speculative_tokens": 2,
        "mtp_speculative_sampling_tokens": 2,
        "mtp_speculative_confidence": 0.0,
    },
    QWEN35_VARIANT_4B: {
        "display_name": "Qwen3.5-4B Abliterated",
        "assets_dir_name": "Qwen3_5_4B_Abliterated",
        "root_repo": QWEN35_ABLITERATED_REPO,
        "repo_subfolder": "Qwen3_5_4B_Abliterated",
        "root_files": [
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "merges.txt",
            "tokenizer.json",
            "tokenizer_config.json",
            "video_preprocessor_config.json",
            "vocab.json",
        ],
        "text_repo": None,
        "text_required_files": [],
        "text_int8_filename": QWEN35_4B_TEXT_INT8_FILENAME,
        "gguf_repo": QWEN35_ABLITERATED_REPO,
        "text_gguf_filename": QWEN35_4B_TEXT_GGUF_FILENAME,
        "vision_filename": QWEN35_4B_VISION_FILENAME,
        "tie_word_embeddings": True,
    },
    QWEN38_VARIANT_9B: {
        # Not offered in the UI (poor quality; ENGINE_QWEN38_9B). Heretic ablation of the Qwen3.8 9B distill (Qwen3.5-9B architecture). It shares the
        # Qwen3.5-9B tokenizer, config and vision tower; its GGUF embeds the MTP layer.
        "display_name": "Qwen3.8-9B Uncensored",
        "assets_dir_name": "Qwen3_5_9B_Abliterated",
        "root_repo": QWEN35_ABLITERATED_REPO,
        "repo_subfolder": "Qwen3_5_9B_Abliterated",
        "root_files": [
            "chat_template.jinja",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "video_preprocessor_config.json",
            "vocab.json",
        ],
        "text_repo": None,
        "text_required_files": [],
        "gguf_repo": QWEN35_ABLITERATED_REPO,
        "gguf_repo_subfolder": QWEN38_27B_GGUF_REPO_SUBFOLDER,
        "text_gguf_filename": QWEN38_9B_TEXT_GGUF_FILENAME,
        "text_gguf_q8_filename": QWEN38_9B_TEXT_GGUF_Q8_FILENAME,
        "vision_filename": QWEN35_VISION_FILENAME,
        "backend": "gguf",
        "tie_word_embeddings": False,
        "supports_mtp": True,
        "mtp_speculative_tokens": 2,
        "mtp_speculative_sampling_tokens": 2,
        "mtp_speculative_confidence": 0.0,
    },
    QWEN38_VARIANT_27B: {
        "display_name": "Qwen3.8-27B",
        "assets_dir_name": "Qwen3_8_27B_Uncensored",
        "root_repo": QWEN38_27B_ASSETS_REPO,
        "repo_subfolder": "",
        "root_files": [
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "merges.txt",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "video_preprocessor_config.json",
            "vocab.json",
        ],
        "text_repo": None,
        "text_required_files": [],
        "gguf_repo": QWEN38_27B_GGUF_REPO,
        "gguf_repo_subfolder": QWEN38_27B_GGUF_REPO_SUBFOLDER,
        "text_gguf_filename": QWEN38_27B_TEXT_GGUF_FILENAME,
        "text_gguf_q3_filename": QWEN38_27B_TEXT_GGUF_Q3_FILENAME,
        "text_gguf_q2_filename": QWEN38_27B_TEXT_GGUF_Q2_FILENAME,
        "text_gguf_ptq1_filename": QWEN38_27B_TEXT_GGUF_PTQ1_FILENAME,
        "text_gguf_q3_mtp_filename": QWEN38_27B_MTP_GGUF_FILENAME,
        "text_gguf_ptq1_mtp_filename": BONSAI2_27B_MTP_GGUF_FILENAME,
        "text_gguf_ptq1_25_filename": BONSAI25_27B_TEXT_GGUF_FILENAME,
        "text_gguf_ptq1_25_mtp_filename": BONSAI25_27B_MTP_GGUF_FILENAME,
        "text_gguf_tq1_filename": LOYAL_6GB_FILENAME,
        "quantization_extra_files": {"gguf_ptq1_25": [BONSAI25_27B_REFUSAL_FILENAME], "gguf_tq1": [BONSAI25_27B_REFUSAL_FILENAME]},
        "vision_filename": QWEN38_27B_VISION_FILENAME,
        "backend": "gguf",
        "supports_mtp": True,
        "mtp_draft_vocab_size": 98304,
        "mtp_speculative_tokens": 2,
        "mtp_speculative_sampling_tokens": 2,
        "mtp_speculative_confidence": 0.30,
        "tie_word_embeddings": False,
        "vision_budget": 1500,
        "embedding_budget": 2500,
        "llm_budget": 18000,
    },
    QWEN38_VARIANT_FLASH_NEXT: {
        # 125B parameters, much larger than the VRAM of a PC: MMGP keeps its routed experts in RAM with the most used in VRAM, and its n-gram table stays on the drive
        "display_name": "Qwen3.8 Flash-Next",
        "architecture": "qwen4_exp",
        "assets_dir_name": QWEN38_FLASH_NEXT_FOLDER,
        "root_repo": "Qwen/Qwen3.8-Flash-Next",
        "repo_subfolder": "",
        "root_files": [
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "merges.txt",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "video_preprocessor_config.json",
            "vocab.json",
        ],
        "text_repo": None,
        "text_required_files": [],
        "gguf_repo": QWEN35_ABLITERATED_REPO,
        "gguf_repo_subfolder": QWEN38_FLASH_NEXT_FOLDER,
        "text_gguf_q3_filename": QWEN38_FLASH_NEXT_TEXT_FILENAME,
        "text_gguf_q3_mtp_filename": QWEN38_FLASH_NEXT_MTP_FILENAME,
        "text_gguf_extra_files": [QWEN38_FLASH_NEXT_NGRAM_FILENAME],
        "ngram_table_filename": QWEN38_FLASH_NEXT_NGRAM_FILENAME,
        "vision_filename": QWEN38_FLASH_NEXT_VISION_FILENAME,
        "backend": "gguf_q3",
        "supports_mtp": True,
        "mtp_speculative_tokens": 4,
        "mtp_speculative_sampling_tokens": 4,
        "mtp_speculative_confidence": 0.5,
        "mtp_speculative_sampling_confidence": 0.8,
        "mtp_draft_vocab_size": 98304,  # the MTP head drafts over the first 98304 tokens, as the 27B: Han starts at 96000, so that CJK text is verified without drafts
        "tie_word_embeddings": False,
        "vision_budget": 1500,
        "embedding_budget": 2500,
        "llm_budget": 18000,
    },
    QWEN4_VARIANT_35B_A3B: {
        # Flash-Next's architecture at 35B parameters, 3B active: whole in the VRAM of a 32 GB card, its experts by usage below; its drafter is a layer of the main file
        "display_name": "Qwen4-35B-A3B",
        "architecture": "qwen4_exp",
        "gguf_window_rows": 8,  # verification windows of up to 8 rows on the row-invariant MMVQ kernels (shared.qtypes.gguf.decode_window_rows): its drafter's whole block
        "assets_dir_name": QWEN4_35B_A3B_FOLDER,
        "root_repo": QWEN4_REPO,
        "repo_subfolder": QWEN4_35B_A3B_FOLDER,
        "root_files": [
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "merges.txt",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "video_preprocessor_config.json",
            "vocab.json",
        ],
        "text_repo": None,
        "text_required_files": [],
        "gguf_repo": QWEN4_REPO,
        "gguf_repo_subfolder": QWEN4_35B_A3B_FOLDER,
        # a checkpoint is its experts file, which stands for its set of components (qwen35_vl.split_components): unsloth's dynamic IQ4_XS experts (Apache 2.0), or RadixArk's
        # NVFP4 routed experts (ModelOpt, Apache 2.0) in the layout of WanGP's row banks
        "text_gguf_iq4_xs_filename": QWEN4_35B_A3B_SPLIT_FILES["experts"]["gguf_iq4_xs"],
        "text_gguf_nvfp4_filename": QWEN4_35B_A3B_SPLIT_FILES["experts"]["gguf_nvfp4"],
        "text_gguf_iq2_xs_filename": QWEN4_35B_A3B_IQ2_EXPERTS_FILENAME,  # by components only (split_files)
        "split_files": QWEN4_35B_A3B_SPLIT_FILES,  # downloaded with the experts file: qwen_split_files
        "split_sets": QWEN4_35B_A3B_SPLIT_SETS,
        "text_gguf_extra_files": [QWEN4_35B_A3B_NGRAM_FILENAME, QWEN4_35B_A3B_REFUSAL_FILENAME],  # downloaded with every choice (the directions: 853 KB)
        "ngram_table_filename": QWEN4_35B_A3B_NGRAM_FILENAME,
        "vision_filename": QWEN4_35B_A3B_VISION_FILENAME,
        "refusal_filename": QWEN4_35B_A3B_REFUSAL_FILENAME,  # the uncensoring edit applied at run time (qwen4_exp.UNCENSORED)
        "backend": "gguf_iq4_xs",
        "chat_format": "qwen4",
        "supports_mtp": True,
        "mtp_speculative_tokens": 2,  # RTX 5090, code / chat / reasoning, greedy: 310 / 258 / 318 tokens/s against 298 / 246 / 304 with 3 drafts and 233 / 200 / 267 with 4 (confidence 0.5)
        "mtp_speculative_sampling_tokens": 2,
        "mtp_speculative_confidence": 0.0,  # RTX 5090, 2 drafts, greedy: the 0.3 gate changed 1-2 % of the speed; without a gate the drafts come from one graph (mtp_gpu_chain)
        "mtp_speculative_sampling_confidence": 0.8,
        "mtp_gpu_chain": True,
        "mtp_draft_vocab_size": 98304,  # the vocabulary of Qwen3.5: Han starts at 96000
        "expert_usage": None,  # no measured routing yet: the placement adapts from the first prompt
        "tie_word_embeddings": False,
        "vision_budget": 1500,
        "embedding_budget": 2500,
        "llm_budget": 18000,
    },
    INKLING2_VARIANT_MINI: {
        # 24 looped blocks of routed experts
        "display_name": "Inkling 2 Mini",
        "architecture": "inkling2",
        "assets_dir_name": INKLING2_MINI_FOLDER,
        "root_repo": INKLING2_REPO,
        "repo_subfolder": INKLING2_MINI_FOLDER,
        "root_files": [
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "processor_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
        "text_repo": None,
        "text_required_files": [],
        "gguf_repo": INKLING2_REPO,
        "text_safetensors_filename": INKLING2_MINI_TEXT_FILENAME,
        "text_gguf_q2_xl_filename": INKLING2_MINI_GGUF_Q2_XL_FILENAME,
        "text_mtp_filename": INKLING2_MINI_DRAFTER_FILENAME,  # the key every model declares its drafter file with
        "vision_filename": INKLING2_MINI_VISION_FILENAME,
        "backend": "safetensors",
        "supports_mtp": True,
        "tie_word_embeddings": False,
        "llm_budget": 18000,
    },
}


QWEN_CHECKPOINTS = {
    "quanto_int8": ("text_int8_filename", "Quanto INT8"),
    "safetensors": ("text_safetensors_filename", "NVFP4"),
    "gguf": ("text_gguf_filename", "GGUF Q4_K_M"),
    "gguf_q8": ("text_gguf_q8_filename", "GGUF Q8_0"),
    "gguf_q3": ("text_gguf_q3_filename", "GGUF IQ3_S"),
    "gguf_iq4_xs": ("text_gguf_iq4_xs_filename", "GGUF UD-IQ4_XS"),
    "gguf_nvfp4": ("text_gguf_nvfp4_filename", "GGUF UD, NVFP4 experts"),
    "gguf_iq2_xs": ("text_gguf_iq2_xs_filename", "GGUF UD, IQ2_XS experts"),
    "gguf_q2_xl": ("text_gguf_q2_xl_filename", "GSQ-RCO Q2_K_XL"),
    "gguf_q2": ("text_gguf_q2_filename", "GGUF IQ2_M"),
    "gguf_ptq1": ("text_gguf_ptq1_filename", "GGUF PTQ1_0"),
    "gguf_ptq1_25": ("text_gguf_ptq1_25_filename", "GGUF PTQ1_0"),
    "gguf_tq1": ("text_gguf_tq1_filename", "GGUF TQ1_0"),
}
BONSAI_MODELS = {"gguf_ptq1": "Bonsai 2.0 27B", "gguf_ptq1_25": "Bonsai 2.5 27B"}  # the Bonsai checkpoints of Qwen3.8 27B, by quantization
TERNARY_MODELS = {**BONSAI_MODELS, "gguf_tq1": "Loyal 6GB 27B"}


def qwen_draft_key(backend):
    """The spec key of a checkpoint's MTP drafter file."""
    if backend == "gguf_tq1":
        return "text_gguf_ptq1_25_mtp_filename"
    return {"gguf_q3": "text_gguf_q3_mtp_filename", "gguf_ptq1": "text_gguf_ptq1_mtp_filename", "gguf_ptq1_25": "text_gguf_ptq1_25_mtp_filename"}.get(backend, "text_mtp_filename")


def qwen_extra_files(spec, backend):
    """The files a checkpoint reads beside its weights: the model's own, then those of this quantization."""
    return [*spec.get("text_gguf_extra_files", ()), *spec.get("quantization_extra_files", {}).get(backend, ())]


def split_formats(spec):
    """The dense and head components of a model stored by components that this GPU reads (spec["split_sets"]): those of the LM decoding kernels where they run (RTX 40xx and
    50xx), else the K-quant ones. WGP_QWEN4_SET=dense=ud,head=fp8+q6_k tries another set."""
    import os
    import torch
    from shared.kernels import lm_parts
    kernels = torch.cuda.is_available() and lm_parts.available(torch.device("cuda", torch.cuda.current_device()))
    formats = dict(spec["split_sets"]["lm_parts" if kernels else "default"])
    for item in filter(None, os.environ.get("WGP_QWEN4_SET", "").split(",")):
        key, _, value = item.partition("=")
        formats[key] = tuple(value.split("+")) if key == "head" else value
    return formats


def qwen_split_files(spec, backend):
    """The components a checkpoint stored by components downloads beside its experts file: the base, the drafter layer, and the dense and head files of split_formats (with
    the head MTP drafts read: a change of drafts then needs no download)."""
    split = spec.get("split_files")
    if not split or spec.get(QWEN_CHECKPOINTS[backend][0]) not in split["experts"].values():
        return []
    formats = split_formats(spec)
    return [split["base"], split["mtp"], split["dense"][formats["dense"]], *(split["head"][head] for head in dict.fromkeys((*formats["head"], formats["mtp_head"])))]


def _files(repo, folder, names, target=None):
    definition = {"repoId": repo, "sourceFolderList": [folder], "fileList": [list(names)]}
    if target is not None:
        definition["targetFolderList"] = [target]
    return definition


def qwen_download_defs(spec, backend, speculative_decoding=False, *, uncensored=True):
    folder = spec.get("repo_subfolder", "")
    shared_files = list(spec["root_files"])
    gguf = backend.startswith("gguf")
    key = QWEN_CHECKPOINTS[backend][0]
    filename = spec[key]
    checkpoint_folder = spec.get("gguf_repo_subfolder", folder) if gguf else folder
    extras = qwen_extra_files(spec, backend)
    if not uncensored:
        extras = [name for name in extras if not name.endswith("-direction.safetensors")]
    draft_key = qwen_draft_key(backend)
    draft = [spec[draft_key]] if speculative_decoding and draft_key in spec else []
    defs = []
    if spec["root_repo"] == spec["gguf_repo"]:
        weights = [filename, *qwen_split_files(spec, backend), *extras]
        if checkpoint_folder != folder:
            defs.append(_files(spec["gguf_repo"], checkpoint_folder, weights))
        shared_files.append(spec["vision_filename"])
        if checkpoint_folder == folder:
            shared_files.extend(weights)
        shared_files.extend(draft)
    defs.append(_files(spec["root_repo"], folder, shared_files, None if folder else spec["assets_dir_name"]))
    if spec["root_repo"] != spec["gguf_repo"]:
        defs.append(_files(spec["gguf_repo"], checkpoint_folder, [spec["vision_filename"], filename, *qwen_split_files(spec, backend), *extras, *draft]))
    if spec.get("text_required_files"):
        defs.append(_files(spec["text_repo"], folder, spec["text_required_files"]))
    return defs


def florence_llama_download_def(enhancer_id):
    folder, files = (LLAMA32_FOLDER, LLAMA32_FILES) if enhancer_id == 1 else (LLAMAJOY_FOLDER, LLAMAJOY_FILES)
    return {"repoId": PROMPT_ENHANCER_REPO, "sourceFolderList": [FLORENCE2_FOLDER, folder], "fileList": [FLORENCE2_FILES, files]}


def checkpoint_inventory():
    """Local model choices, including unselected formats and optional draft weights."""
    from shared.utils.files_locator import installed_copies
    from .block_draft import BLOCK_DRAFT_ASSETS, BLOCK_DRAFT_LABELS, draft_download_def

    for number, label in [(1, "Llama 3.2 3B"), (2, "Llama Joy 8B")]:
        yield {"name": "Florence 2", "variant": label, "download_defs": [florence_llama_download_def(number)]}
    for spec in QWEN35_VARIANT_SPECS.values():
        for backend, (key, label) in QWEN_CHECKPOINTS.items():
            if key in spec:
                defs = qwen_download_defs(spec, backend, uncensored=False)
                # Manually installed GGUF/vision weights can also be resolved by the runtime at the checkpoint root or beside the tokenizer.
                aliases = {}
                for definition in defs:
                    source = definition["sourceFolderList"][0]
                    target = definition.get("targetFolderList", [""])[0]
                    for filename in definition["fileList"][0]:
                        if filename in (spec[key], spec.get("vision_filename")):
                            path = "/".join(part for part in (target, source, filename) if part)
                            aliases[path] = [filename, f"{spec['assets_dir_name']}/{filename}"]
                model = TERNARY_MODELS.get(backend, spec["display_name"])
                if backend == "gguf_tq1":
                    aliases[f"{spec['gguf_repo_subfolder']}/{spec[key]}"].extend([LOYAL_6GB_ORIGINAL, f"{spec['assets_dir_name']}/{LOYAL_6GB_ORIGINAL}"])
                yield {"name": model, "variant": label, "download_defs": defs, "alternate_paths": aliases}
        directions = {name for files in spec.get("quantization_extra_files", {}).values() for name in files if name.endswith("-direction.safetensors")}
        if directions:
            yield {"name": spec["display_name"], "variant": "Uncensored (Bonsai 2.5 and Loyal)", "download_defs": [_files(spec["gguf_repo"], spec["gguf_repo_subfolder"], sorted(directions))]}
        for key, model, label in [("text_mtp_filename", spec["display_name"], "MTP"), ("text_gguf_q3_mtp_filename", spec["display_name"], "Q3 MTP"), ("text_gguf_ptq1_mtp_filename", BONSAI_MODELS["gguf_ptq1"], "MTP"), ("text_gguf_ptq1_25_mtp_filename", BONSAI_MODELS["gguf_ptq1_25"], "MTP")]:
            if key in spec:
                yield {"name": model, "variant": label, "download_defs": [_files(spec["gguf_repo"], spec["assets_dir_name"], [spec[key]])]}
    for name, spec in BLOCK_DRAFT_ASSETS.items():
        method, _, target = name.partition("_")
        model = BONSAI_MODELS["gguf_ptq1"] if target == "bonsai" else QWEN35_VARIANT_SPECS[QWEN4_VARIANT_35B_A3B if target == "qwen4" else QWEN38_VARIANT_27B]["display_name"]
        method = BLOCK_DRAFT_LABELS[method]
        yield {"name": model, "variant": f"{method} Draft", "download_defs": [draft_download_def(spec)]}
        if "parts" in spec and installed_copies(f"{spec['folder']}/{spec['parts']}"):  # read beside the drafter where the LM decoding kernels run (downloaded there)
            yield {"name": model, "variant": f"{method} Draft, LM decoding kernels", "files": [f"{spec['folder']}/{spec['parts']}"]}
    for spec in QWEN35_VARIANT_SPECS.values():  # a model's weights by components (the sets of the other GPUs' kernels included, when installed)
        split = spec.get("split_files", {})
        labels = {"base": "Base", "mtp": "MTP Layer", "head": "Head", "dense": "Dense Layers", "experts": "Experts"}
        for component, files in split.items():
            for variant, filename in (files.items() if isinstance(files, dict) else [(None, files)]):
                if installed_copies(f"{spec['assets_dir_name']}/{filename}"):
                    label = labels[component] + ("" if variant is None else f" {QWEN_CHECKPOINTS[variant][1] if variant in QWEN_CHECKPOINTS else variant.upper()}")
                    yield {"name": spec["display_name"], "variant": f"Component - {label}", "files": [f"{spec['assets_dir_name']}/{filename}"]}

    # Earlier 9B weights can remain beside the current releases after an upgrade.
    spec = QWEN35_VARIANT_SPECS[QWEN35_VARIANT_9B]
    for filename, label in [(QWEN35_TEXT_INT8_FILENAME_V1, "Quanto INT8 v1"), (QWEN35_TEXT_INT8_FILENAME_V2, "Quanto INT8 v2"),
                            ("Qwen3.5-9B-Abliterated-text-Q4_K_M.gguf", "GGUF Q4_K_M (original)")]:
        if filename not in (spec["text_int8_filename"], spec["text_gguf_filename"]):
            paths = [f"{spec['assets_dir_name']}/{filename}", filename]
            installed = [path for path in paths if installed_copies(path)]
            if installed:
                yield {"name": spec["display_name"], "variant": label, "files": installed}
    # Bonsai 2.0 v2 and Bonsai 2.5 with the rows of their recurrent layers in the GGUF head order, replaced on 12-03
    spec = QWEN35_VARIANT_SPECS[QWEN38_VARIANT_27B]
    for filename, model in zip(BONSAI_GGUF_HEAD_ORDER_FILENAMES, BONSAI_MODELS.values()):
        installed = [path for path in (f"{spec['assets_dir_name']}/{filename}", filename) if installed_copies(path)]
        if installed:
            yield {"name": model, "variant": "GGUF PTQ1_0 (earlier release)", "files": installed}
    # Bonsai 2.0 Abliterated v1, replaced by v2 on 11-24
    spec = QWEN35_VARIANT_SPECS[QWEN38_VARIANT_27B]
    installed = [path for path in (f"{spec['assets_dir_name']}/{QWEN38_27B_TEXT_GGUF_PTQ1_V1_FILENAME}", QWEN38_27B_TEXT_GGUF_PTQ1_V1_FILENAME) if installed_copies(path)]
    if installed:
        yield {"name": BONSAI_MODELS["gguf_ptq1"], "variant": "GGUF PTQ1_0 v1 (earlier release)", "files": installed}
    # Flash-Next vision tower stored in BF16, replaced by its FP16 file on 12-03
    spec = QWEN35_VARIANT_SPECS[QWEN38_VARIANT_FLASH_NEXT]
    installed = [path for path in (f"{spec['assets_dir_name']}/{QWEN38_FLASH_NEXT_VISION_BF16_FILENAME}", QWEN38_FLASH_NEXT_VISION_BF16_FILENAME) if installed_copies(path)]
    if installed:
        yield {"name": spec["display_name"], "variant": "Vision BF16 (earlier release)", "files": installed}
    # Inkling 2 Mini GGUF with the expert gate and up projections in one tensor, replaced on 12-03
    spec = QWEN35_VARIANT_SPECS[INKLING2_VARIANT_MINI]
    installed = [path for path in (f"{spec['assets_dir_name']}/{INKLING2_MINI_GGUF_Q2_XL_PACKED_FILENAME}", INKLING2_MINI_GGUF_Q2_XL_PACKED_FILENAME) if installed_copies(path)]
    if installed:
        yield {"name": spec["display_name"], "variant": "GSQ-RCO Q2_K_XL (earlier release)", "files": installed}
    # Qwen3.8-9B GGUFs downloaded before 11-23 went one folder too deep, where Deepy never read them
    spec = QWEN35_VARIANT_SPECS[QWEN38_VARIANT_9B]
    for key, label in [("text_gguf_filename", "GGUF Q4_K_M (earlier location)"), ("text_gguf_q8_filename", "GGUF Q8_0 (earlier location)")]:
        installed = installed_copies(f"{spec['assets_dir_name']}/{spec['gguf_repo_subfolder']}/{spec[key]}")
        if installed:
            yield {"name": spec["display_name"], "variant": label, "files": installed}


def query_prompt_enhancer_download_defs() -> list[dict[str, Any]]:
    return [definition for entry in checkpoint_inventory() for definition in entry.get("download_defs", ())]
