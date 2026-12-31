# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Optional Qwen vision weights used only by the Full model's image and video references."""

VISION_FOLDER = "Qwen3.5-27B"
VISION_FILE = "qwen3_5_27b_vision_bf16.safetensors"
VISION_SHARD = "model.safetensors-00011-of-00011.safetensors"


def vision_files():
    # All 333 model.visual tensors are in the last shard.
    return {"repoId": "Qwen/Qwen3.5-27B", "sourceFolderList": [""], "targetFolderList": [VISION_FOLDER],
            "fileList": [[VISION_SHARD]]}


def prepare_vision(process_files, gen):
    from shared.utils import files_locator as fl
    if not fl.locate_file(f"{VISION_FOLDER}/{VISION_FILE}", error_if_none=False):
        process_files(vision_files(), gen=gen)


def query_checkpoint_inventory():
    return [{"name": "MAGI-2 Full Reference Images and Videos", "variant": "Qwen3.5-27B", "download_defs": [vision_files()]}]
