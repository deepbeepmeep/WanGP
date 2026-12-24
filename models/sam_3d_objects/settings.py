# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Lightweight SAM 3D model and asset declarations."""

from shared.utils.object_masks import COLORS, INSTANCE_COLORS

ARCH = "sam_3d_objects"
REPO = "DeepBeepMeep/3D"
ENCODERS = {key: ("dinov2_vitl14_reg_" + suffix, "moge_v1_vitl14_" + suffix)
            for key, suffix in (("bf16", "bf16.safetensors"), ("int8", "int8_convrot.safetensors"))}
SPECIALITIES = [
    {"name": "multi-object 3D localization",
     "aliases": ["multi-object localization", "multi-object localisation", "multiple object localization", "3D object localization",
                 "3D scene layout", "scene layout", "relative object placement"],
     "description": "Estimate relative positions, orientations and sizes of multiple objects and people from one photo. Each selection becomes a separately editable GLB node."},
    {"name": "3D object reconstruction", "aliases": ["SAM 3D Objects", "Magic Object Picker", "object extraction", "clothed people"],
     "description": "Reconstruct selected objects or clothed people with native vertex colors and links to their source masks."},
]
MODES = {"label": "Extract", "default": "objects",
         "choices": [("Objects", "objects"), ("People With Clothing", "clothed"),
                     ("Objects and People With Clothing", "scene"), ("Objects and SAM 3D Body", "body")]}
INFOS = """# SAM 3D Objects

Use this model to locate **multiple objects and people in one 3D scene**. For example, select a table and two chairs
to estimate where each chair sits relative to the table. Each subject gets a separate mesh in the same GLB.
Positions, orientations and sizes are estimates. A single photo cannot establish exact distances or points of contact.

Upload the original **Control Image**, keeping the surroundings for depth and placement. Click the photo to open
**Magic Object Picker**. Select each subject by clicking or entering keywords, then choose **Apply Selection**.
Each saved mask color represents one part of the GLB. Reopening a saved mask restores numbered objects.

- **Objects** reconstructs the selected objects, or treats the full image as one object.
- **People With Clothing** reconstructs each selected person, including clothes and hair. With no selection it finds people automatically.
- **Objects and People With Clothing** combines objects and clothed people in the same scene.
- **Objects and SAM 3D Body** adds untextured human meshes using the DINOv3 body model. Only this mode loads Body.

For a mixed scene, select the objects first and the people last. Set **People at End** to the number of people you picked
or leave it at zero to find people in the original photo.

Choose **Scene Layout** to check placement quickly with coarse shapes. **Detailed Mesh** (default) keeps the same
predicted placement and adds finer geometry and native vertex colors. The step count applies to each stage per subject.
SAM 3D Body always uses its own mesh. For human landmarks and pose parameters, use the standalone **SAM 3D Body** model.

The `_scene.json` file links each GLB node's object ID to its 3D bounds and original image box. For selected subjects,
the mask color identifies the same region in `_masks.png`. Deepy can move, remove or extract individual parts by ID.
Use Late Post Processing on an extracted object for additional refinement or texturing.
"""

DEEPY_INFOS = """For multi-object 3D localization, keep the full photo as `image_guide`. Run `wangp_toolbox` action `create_mask` on it with `instances=true` and keywords or points. In `wangp_generate`, use the mask ID as `image_mask` with `video_prompt_type="VA"`.

- For relative placement, set `custom_settings.reconstruction="layout"` (coarse meshes). The default `"detailed"` adds geometry and vertex colors. Distances are in relative scene units. Contact and occluded shapes are estimates.
- `model_mode="objects"` gives one part per selection. Without masks it treats the photo as one object. `"clothed"` reconstructs selected people with clothes and hair or detects people when unmasked.
- Mix objects with clothed people using `"scene"` or with untextured human bodies using `"body"`. Select objects first, then people. Set `custom_settings.person_masks` to the number of people at the end, or 0 for automatic detection. Use `sam_3d_body_dinov3` for landmarks and MHR parameters.

Call `wangp_toolbox` action `scene_objects` with the GLB `media_id` to list source pixel boxes, mask colors, 3D centers and sizes. Match each `object_id` to its original selection. Compare centers in camera coordinates (+X right, +Y up, +Z toward camera). The companions are `_scene.json` and `_masks.png`.

Pass `object_ids` to `transform`, `extract`, `remove` or `mask` (original selection where a mask color exists). Keep drafts in `output_path` under `@documents/` and reuse the returned path as `media_id`. Check with `render_3d_views` and `gallery=false`. Omit `output_path` for the final edit."""

PROMPT_INFOS = """# Asset Name

Give the file a short name such as `Table and two chairs`. Select subjects in **Magic Object Picker**.
The name has no effect on which subjects appear or where they are placed."""
DEEPY_PROMPT_INFOS = """Use a short `prompt` such as `Table and two chairs` to name the asset. Put selection terms such as `["table", "chair"]` in `create_mask.keywords`. Only the photo and selections guide reconstruction."""


def definition():
    return {
        "specialities": SPECIALITIES, "infos": INFOS, "deepy_infos": DEEPY_INFOS,
        "prompt_infos": PROMPT_INFOS, "deepy_prompt_infos": DEEPY_PROMPT_INFOS,
        "extra_outputs": ["json", "png"], "dtype": "bf16",
        "mesh_postprocessing": False,
        "capability_overrides": {"text_to_3d": False, "inpainting": False},
        "inference_steps": True, "lock_inference_steps": False, "guidance_max_phases": 1,
        "cuda_graphs": ["transformer"], "model_modes": MODES.copy(),
        "custom_settings": [
            {"id": "person_masks", "name": "People at End", "type": "int", "default": 0, "min": 0, "max": 100, "inc": 1,
             "label": "People at End (0 Detects Automatically)", "model_mode": ["scene", "body"]},
            {"id": "reconstruction", "name": "Reconstruction", "label": "Reconstruction", "type": "dropdown",
             "choices": [("Scene Layout", "layout"), ("Detailed Mesh", "detailed")], "default": "detailed"}],
        "guide_preprocessing": {"selection": ["V"], "visible": False},
        "mask_preprocessing": {"selection": ["A"], "visible": False, "optional": True},
        "control_image_object_picker": True, "magic_mask_object_colors": INSTANCE_COLORS,
        "custom_preprocessor": "Preparing Scene Photo and Object Masks",
        "custom_preprocessor_raw_inputs": True, "uint8_guides": True,
    }


def files(model_def):
    variants = [model_def["sam_encoders"]] if "sam_encoders" in model_def else ENCODERS.values()
    vision, depth = zip(*variants)
    return [{"repoId": REPO, "sourceFolderList": ["flito", ARCH],
             "fileList": [list(vision), [*depth, "ss_decoder_bf16.safetensors", "slat_decoder_mesh_bf16.safetensors", "LICENSE"]]}]
