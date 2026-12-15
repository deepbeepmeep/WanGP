<!-- Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt) -->
# WearAct 480p

The [WearAct-480p checkpoint](https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p/tree/d2548274eb0c05e4fd96fc7572f617a56b3de994) is from TaobaoTmall-AlgorithmProducts. The model card identifies the license as [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The original BF16 file is named `model.safetensors` and has SHA-256 `a6b70792b44a83b48ee7de91f9b7d9a691422ee9937ef38ac93e391b2a2224a0`. The INT8 ConvRot, W4A8 and NVFP4 variants are local quantizations of the transformer block projections.

WanGP implements the temporal window, garment conditioning and sampling schedule described by the [WearAct authors](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct/tree/ad677e4549c1ab64da1b2f99315313d883143bf7) using its existing [Wan 2.2](https://github.com/Wan-Video/Wan2.2) layers, UMT5 encoder and video VAE. The [Vidu S3 notices](../../vidu_s3/THIRD_PARTY_NOTICES.md) cover the optional Shengshu LightVAE decoder.

The optional video encoder uses [TAEHV](https://github.com/madebyollin/taehv) by Ollin Boer Bohan. The [MIT license](../../../shared/tinyvae/LICENSES/taehv-MIT.txt) and [checkpoint sources](../../../shared/tinyvae/sources.json) accompany WanGP's shared Tiny VAE implementation.
