# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Settings of the image models of the walk."""

FILL_TRUE_CFG = 4.0
FILL_PROMPT_TOKENS = 512
FILL_NEGATIVE_PROMPT = "objects floating in the sky"
FILL_GUIDANCE_SCALE = 1.0
FILL_NUM_STEPS = 16
FILL_STRENGTH = 1.0
FILL_FBCACHE_THRESHOLD = 0.08
FLUX_SEED = 0

FILL_WORK_WIDTH = 2048
FILL_REFERENCE_RESOLUTION = 1024
MASK_ALPHA_THRESHOLD = 0.95
SKY_COMPOSE_THRESHOLD = 0.8
DIFIX_SEED = 81
