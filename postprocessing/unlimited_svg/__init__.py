# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Unlimited-SVG (Baidu, MIT): redraws an image as an editable SVG (DeepEncoder + DeepSeek-V2 MoE decoder)."""
REPO_ID = "DeepBeepMeep/3D"
ASSET_FOLDER = "unlimited_svg"
VISION_FILE = "unlimited_svg_vision_bf16.safetensors"
LM_FILE = "unlimited_svg_lm_bf16.safetensors"
LM_INT8_FILE = "unlimited_svg_lm_int8_convrot.safetensors"
EXPERTS_FILE = "unlimited_svg_experts_int8_convrot.safetensors"
ASSET_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json"]
