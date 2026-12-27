<!-- Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt) -->
# Loxi-Edit

[Soul-AILab](https://github.com/Soul-AILab/Loxi-Edit/tree/94e91ee5edc5d67ac985325dc48250caa17b8c24) released the [Loxi-Edit transformers](https://huggingface.co/Soul-AILab/Loxi-Edit/tree/e1b108f9da487a4a7cc8cf5b11abf4964e7c7825) and the [character replacement context](https://github.com/Soul-AILab/Loxi-Edit/blob/94e91ee5edc5d67ac985325dc48250caa17b8c24/replace.npz) under the [Apache License 2.0](https://github.com/Soul-AILab/Loxi-Edit/blob/94e91ee5edc5d67ac985325dc48250caa17b8c24/LICENSE).

WanGP implements the released temporal attention layout, conditioning and sampling schedule with its [Wan 2.1](https://github.com/Wan-Video/Wan2.1) layers and video VAE. The BF16 files correspond to the upstream `high_noise_model` and `low_noise_model` files named `diffusion_pytorch_model.safetensors`. The INT8 ConvRot, W4A8 and NVFP4 variants quantize the transformer block projections.

The optional Tiny VAE encoder and decoder use [TAEHV](https://github.com/madebyollin/taehv) by Ollin Boer Bohan. See the [MIT license](../../../shared/tinyvae/LICENSES/taehv-MIT.txt) and [checkpoint sources](../../../shared/tinyvae/sources.json).
