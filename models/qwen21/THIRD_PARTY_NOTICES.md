Qwen Image 2.1 model code is adapted from Qwen/Hugging Face Diffusers
(`transformer_qwenimage21.py`, `autoencoder_kl_qwenimage21.py`, and prompt encoding
from `pipeline_qwenimage21.py`). Copyright 2026 Qwen and Hugging Face teams.

The local Qwen3-VL layers, position calculations, and vision utilities are adapted
from Hugging Face Transformers **v5.17.0**. Copyright 2025 Qwen and Hugging Face.
Image preprocessing follows the released Qwen Image 2.1 processor configuration
and Qwen3-VL spatial/temporal patch ordering. Only image prefill is used here;
autoregressive generation, training, distributed execution, and hub kernel
integrations are not included.

These sources are licensed under Apache License 2.0; see LICENSE-APACHE-2.0. The model weights retain the Qwen Research License in LICENSE.

Weights: https://huggingface.co/Qwen/Qwen-Image-2.1
Pinned weight revision: `b3179ad355be050328e483a9dfdd9e60cd62adfa`.
Verified original and Quanto INT8 checkpoints and required assets were uploaded to https://huggingface.co/DeepBeepMeep/Qwen_image_2 at commit `a629f8f95c11cc18b8dbd11137452f14a7c9aa9f`. All 22 remote file sizes and every checkpoint LFS SHA-256 match the local upload manifest.

Enhancer profiles adapt the official Qwen Image 2.1 prompt_rewrite guidance to WanGP plain-text output and user-controlled dimensions.

Diffusers transformer source revision: `6256aa7666cedd47443adc8f82da9a10e110b09c`. Official prompt guidance revision: `7307809d2c9d582be700a1b9b04d393fc9cdf865`.
RGB preview coefficients are the published QwenImage21 values from ComfyUI `comfy/latent_formats.py`.

Qwen Image 2.1 Turbo DWD (`dwd.py`, the DWD paths of `transformer.py` and `pipeline.py`) follows Pruna AI's P-Q-Image-2.1-DWD
(https://huggingface.co/PrunaAI/P-Q-Image-2.1-DWD, revision `d58e062a6b26410227de8d126a506afb5ff4b301`): its `pq_image_dwd` code is
Copyright 2026 Pruna AI under the Apache License 2.0 (see LICENSE-APACHE-2.0), its normalized Oklab encoding follows AsymFlow's
OklabColorEncoder (LakonLab, Apache License 2.0) and the Oklab matrices are by Bjorn Ottosson (public domain). The tail and head weights
(`dwd_tail.safetensors`, SHA-256 `05a0088ffe90d0c479633e42aa59cdbfa1efac5792a3bde79601b4eb63d7551c`) are a modification of
Qwen-Image-2.1-Turbo under the Qwen Research License (see LICENSE); WanGP stores them under the transformer's `dwd_tail` module names,
in BF16 and INT8 ConvRot.
