# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import torch

from shared.utils.hf import build_hf_url
from shared.utils.world_instructions import split_instructions

MODEL = "abot_world_iris_5b"
CONTROLS = ("walk", "look", "jump", "sprint", "crouch", "attack", "aim", "roll", "event")
FPS = 16
CHUNK = 12
LATENT_STRIDE = 4
WINDOW = 21
WINDOWS = (WINDOW, 42)
VAE_MODES = {
    "auto": "Auto [Recommended]",
    "vram": "Keep VAE and Exact History in VRAM [Fastest, Highest VRAM]",
    "q8": "Q8 in VRAM Between Moves [Lower Denoising VRAM]",
    "q8_vram": "Q8 in VRAM at Every Layer [Lower Decoding VRAM]",
    "q8_ram": "Stream Q8 History From RAM [Low VRAM, Lower RAM]",
    "ram": "Stream Exact History From RAM [Lowest VRAM, More RAM]",
}
VAE_SETTING = {"id": "iris_vae_mode", "name": "VAE Decoding", "label": "VAE Decoding Between Moves", "type": "dropdown",
               "default": "auto", "choices": [(label, value) for value, label in VAE_MODES.items()],
               "info": "Auto chooses a mode based on available VRAM. Q8 compresses decoder history and can slightly change pixels. Streaming keeps history in system RAM and frees VRAM for the next move. Open the model Infos for a comparison of memory use and image quality."}
REFERENCE_VIEWS_LABEL = "Optional character views (1 Head close-up, 2 Full-body front, 3 Left, 4 Right, 5 Back)"
INPUT_INFOS = """### Start image

A new world needs a start image and a written scene description. The image sets the opening frame. If you want to follow a character, show them already in the scene at the intended size, position and facing direction. Frame the shot from the camera angle you want. For a third-person walk, you might show the character from behind with the path ahead.

### Optional character views

The start image can be your only image. To help Iris keep the character recognizable as they turn, add up to five separate images of the same character and outfit. Gallery position determines each view's role, regardless of filename.

1. **Head close-up.** Use a front-facing portrait cropped from the shoulders up. Keep the whole head, including hair, a hat or a helmet, in the frame.
2. **Front.** Show the whole character facing the camera, from head to toe.
3. **Left.** Show the whole character from their left side.
4. **Right.** Show the whole character from their right side.
5. **Back.** Show the whole character from behind.

Start with the head and use consecutive slots. For two references, supply the head close-up followed by the full-body front view. Each reference is resized to 512 × 512, so a square crop preserves its proportions. Keep the original background or use a plain one of any color. An ordinary photo works without a cutout or green screen.

### Explore or resume

Use the keyboard to explore, or add movement and event instructions to the scene description. Each move generates 12 new frames per block. Iris remembers recent views as you move. To continue a saved world, select its `.wgpworld` file. It already contains the start frame and character references.

### VAE decoding and visual memory

The Wan 2.2 VAE turns each generated block into visible frames. Its decoder keeps a short history so motion continues smoothly across blocks. The **VAE Decoding Between Moves** setting controls where that history lives and whether to compress it. **New World Memory Window** controls how far back Iris can look when generating a move. That separate transformer cache uses Q8. With dynamic preload and the VMM allocator, MMGP keeps as much of it in VRAM as fits and streams the rest from system RAM. Other configurations stream the cache from system RAM. Choose its default 21 latent frames or the experimental 42 when creating the world.

**Auto [Recommended]** checks the available GPU memory (VRAM), the memory profile and the decode tile size. It first tries exact history in VRAM, then Q8 in VRAM between moves, then Q8 in VRAM at every layer. When GPU history leaves too little room for decoding or the next move, Auto streams Q8 from system RAM if the decoding workspace fits. With tighter VRAM it streams exact history, which needs more system RAM but avoids the temporary Q8 buffers.

- **Keep VAE and Exact History in VRAM** keeps the decoder weights and full-precision history on the GPU. Choose this for the fastest moves when VRAM is plentiful.
- **Q8 in VRAM Between Moves** compresses history once at the end of a move. It frees VRAM while the transformer generates the next move, then expands the full history for decoding. The decoding peak is similar to exact GPU decoding.
- **Q8 in VRAM at Every Layer** keeps each layer's history compressed until that layer needs it. This also lowers peak VRAM while decoding.
- **Stream Q8 History From RAM** fetches each layer's compressed history as needed and sends its replacement back to system RAM. This uses roughly half the host memory and transfer volume of exact streaming.
- **Stream Exact History From RAM** streams the same way at full precision. Choose it for the lowest decoding VRAM or to preserve exact pixels when GPU history is too large.

All four Q8 or streaming choices unload the VAE weights between moves. In a 61-frame comparison against exact GPU decoding, exact RAM streaming reproduced every pixel. The largest difference in an 8-bit color channel was 3 levels out of 255 for between-move Q8 and 7 for either per-layer Q8 mode.

### Measured memory on a walk

These figures are in GiB for the second 12-frame move in a 1440 × 1440 world, with memory profile 4 and untiled decoding. The history column counts only the decoder cache between moves. The two peak columns include all live GPU allocations in each stage. Resolution, tiling and memory profile affect the peaks.

| Mode | History between moves | Denoising VRAM peak | Decoding VRAM peak |
| --- | --- | ---: | ---: |
| Exact in VRAM | 6.89 VRAM | 9.85 | 16.23 |
| Q8 in VRAM between moves | 3.66 VRAM | 5.31 | 16.23 |
| Q8 in VRAM at every layer | 3.66 VRAM | 5.31 | 14.51 |
| Stream Q8 from RAM | 3.66 RAM | 1.65 | 11.64 |
| Stream exact from RAM | 6.89 RAM | 1.65 | 10.82 |"""

PROMPT_INFOS = """Describe the opening image in the first paragraph. Mention the setting, the character already visible there and the camera viewpoint. Put each move or event on its own line.

```text
A hiker with a red backpack stands on a redwood trail, seen from behind.
[Forward 3s]
[Look_Left]
[Forward+Jump]
[Event] Birds cross the path.
```

Character references are optional. Add the views in the numbered order shown above the uploader."""

DEEPY_INFOS = """For a new world use `image_prompt_type="S"`, `image_start` and a scene description in `prompt`. The opening frame sets the composition. A character intended to appear at the start must already be pictured at the intended scale, position, facing direction and camera angle.

For optional identity references set `video_prompt_type="I"` and provide 1–5 separate `image_refs` of the same character and outfit. Start the list with a front-facing head-and-shoulders close-up (whole head including hair or headgear), followed by head-to-toe front, left side, right side and back views. List position assigns each role. Two inputs mean head and front. Square crops preserve proportions at the 512 × 512 reference size. Existing backgrounds and plain backgrounds of any color are fine. A cutout is optional. With no references, omit `I` and `image_refs`.

Continue a saved `.wgpworld` through `custom_guide`. Its stored start frame and references are reused."""
DEEPY_PROMPT_INFOS = """Write the scene description in `prompt` first. Describe the setting, character and viewpoint shown in `image_start`. Follow with one bracketed instruction per line, such as `[Forward 3s]`, `[Look_Left]`, `[Forward+Jump]` or `[Event] Birds cross the path.` Use `multi_prompts_gen_type="FG"` to keep the description and instructions together."""


class family_handler:
    @staticmethod
    def query_supported_types():
        return [MODEL]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "abot_world"

    @staticmethod
    def query_family_infos():
        return {"abot_world": (63, "ABot-World")}

    @staticmethod
    def get_lora_dir(base_model_type):
        return base_model_type

    @staticmethod
    def query_model_def(base_model_type, model_def):
        return {
            "device_explicit": True, "cuda_graphs": ["transformer"], "world_outputs": True, "accelerated": "native", "dtype": "bf16",
            "fps": FPS, "vae_block_size": 32, "frames_minimum": 13, "frames_steps": CHUNK,
            "frames_selection_maximum": 1441, "sliding_window": False, "image_prompt_types_allowed": "TS",
            "no_negative_prompt": True, "guidance_max_phases": 0, "inference_steps": False,
            "profiles_dir": [base_model_type], "tiny_vae_architecture": "ti2v_2_2",
            "custom_settings": [{"id": "iris_history_frames", "name": "Visual Memory", "label": "New World Memory Window",
                "type": "dropdown", "default": str(WINDOW), "choices": [("21 Latent Frames", "21"), ("42 Latent Frames (Experimental)", "42")],
                "info": "The longer window uses more RAM and can change the scene. A saved world keeps the window it was created with."},
                VAE_SETTING],
            "image_ref_choices": {"label": REFERENCE_VIEWS_LABEL, "choices": [("None", ""), ("Add views in order, starting with a head close-up", "I")],
                                  "letters_filter": "I"},
            "no_background_removal": True, "custom_guide": {"id": "custom_guide", "name": "World",
                "label": "Continue a World (.wgpworld)", "type": "file", "default": None, "file_types": [".wgpworld"], "required": False},
            "text_encoder_folder": "umt5-xxl", "text_encoder_URLs": [
                build_hf_url("DeepBeepMeep/Wan2.1", "umt5-xxl", "models_t5_umt5-xxl-enc-bf16.safetensors"),
                build_hf_url("DeepBeepMeep/LongCat", "umt5-xxl", "models_t5_umt5-xxl-enc-int8_convrot.safetensors")],
            "infos": INPUT_INFOS, "prompt_infos": PROMPT_INFOS, "deepy_infos": DEEPY_INFOS, "deepy_prompt_infos": DEEPY_PROMPT_INFOS,
        }

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        return [{"repoId": "DeepBeepMeep/Wan2.1", "sourceFolderList": ["umt5-xxl"],
                 "fileList": [["spiece.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]]},
                {"repoId": "DeepBeepMeep/Wan2.2", "sourceFolderList": [""], "fileList": [["Wan2.2_VAE.safetensors"]]}]

    @staticmethod
    def query_world_explorer(base_model_type, manifest, memory):
        window = manifest["window"]
        return {"controls": CONTROLS, "queue_moves": True, "start_setting": VAE_SETTING,
                "seconds": [(n * CHUNK / FPS, f"{n * CHUNK / FPS:g} s", n * CHUNK // LATENT_STRIDE) for n in (1, 2, 4)],
                "steps": [(4, "4 Steps")], "memory": [(window, f"{window * LATENT_STRIDE / FPS:g}", "Q8 visual memory")],
                "memory_title": "How much recent video Iris remembers. The window is set when the world is created.",
                "defaults": {"seconds": CHUNK / FPS, "steps": 4, "memory": window},
                "task": {"image_prompt_type": "T", "video_length": 13, "num_inference_steps": 4,
                         "custom_settings": {"iris_vae_mode": manifest.get("iris_vae_mode", "auto")}}}

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, text_encoder_filename=None,
                   VAE_dtype=torch.float16, save_quantized=False, **kwargs):
        from .pipeline import IrisWorld
        model = IrisWorld(model_filename, model_type, text_encoder_filename, VAE_dtype, save_quantized)
        return model, {"pipe": {"transformer": model.transformer, "text_encoder": model.text_encoder.model, "vae": model.vae.model},
                       "coTenantsMap": {"transformer": ["vae"], "vae": ["transformer"]}}

    @staticmethod
    def get_rgb_factors(base_model_type):
        from shared.RGB_factors import get_rgb_factors
        return get_rgb_factors("wan", "ti2v_2_2")

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        description, _ = split_instructions(inputs["prompt"], CONTROLS)
        if inputs["custom_guide"] is None and ("S" not in inputs["image_prompt_type"] or not description):
            return "Starting an Iris world requires a start image and a scene description."
        if len(inputs.get("image_refs") or []) > 5:
            return "Iris accepts up to five character views (head close-up, full-body front, left, right, back)."

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        ui_defaults.update(num_inference_steps=4, guidance_scale=1, video_length=49, resolution="1280x704",
                           image_prompt_type="S", multi_prompts_gen_type="FG")
