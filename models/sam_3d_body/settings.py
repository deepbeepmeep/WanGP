# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Lightweight declarations used by model discovery, the reconstruction handler and the pipeline."""
DINO = "sam_3d_body_dinov3"
VITH = "sam_3d_body_vith"
ARCHITECTURES = (DINO, VITH)
MODES = {"label": "Pose", "choices": [("Body and Hands", "full"), ("Body Only", "body")], "default": "full"}
SETTINGS = [
    {"id": "backbone", "name": "Body Backbone", "label": "Body Backbone", "type": "dropdown", "default": "dinov3",
     "choices": [("DINOv3", "dinov3"), ("ViT-H", "vith")]},
    {"id": "person", "name": "Person", "type": "int", "default": 0, "min": -1, "max": 100, "inc": 1,
     "label": "Person (0 for Largest, -1 for All, 1 and Up From Left to Right)"},
    {"id": "focal_length", "name": "Focal Length", "type": "float", "default": 0, "min": 0, "max": 100000, "inc": 1,
     "label": "Focal Length in Source Pixels (0 Uses the Photo Diagonal)"},
]
DEFAULTS = {item["id"]: item["default"] for item in SETTINGS}
SPECIALITY = {"name": "human body reconstruction",
              "aliases": ["SAM 3D Body", "human pose", "3D human pose estimation", "multi-person pose estimation", "MHR", "3D keypoints"],
              "description": "Estimate 3D poses for one or more people in one photo. Export untextured body meshes, 70 landmarks per person and MHR parameters."}

INFOS = """# SAM 3D Body

Choose **one photo** of a person or group to estimate body poses and landmarks. A clear view of the entire body works best.
For clothing or the relative placement of people and objects together, choose **SAM 3D Objects**.

- **Body Backbone** selects DINOv3 or the smaller, faster ViT-H. Use **Magic Object Picker** to isolate a subject in the reference image.
- **Body and Hands** runs a second pass for visible hands. Small or uncertain hands keep their original pose. **Body Only** skips this pass.
- **Person** defaults to the largest detection. Use 1 for the leftmost person, 2 for the next, or -1 for everyone. For a missed detection, supply a cutout with a transparent background. Its alpha channel selects one foreground subject.
- **Focal Length** accepts the original camera focal length in pixels. Leave it at zero to estimate it from the image diagonal.

WanGP saves a static, untextured GLB with a separate mesh for each selected person. The companion `_pose.json` contains the camera, boxes, 2D and 3D landmarks, MHR parameters and joint positions. Depth, scale and occluded anatomy are estimates. Clothing and hair are omitted."""

DEEPY_INFOS = """For human poses, pass one photo in `image_refs` with `video_prompt_type="I"`. Set `custom_settings.person=-1` for everyone, 0 for the largest (default), or 1 and up from left to right. A transparent cutout selects one subject.

Use `model_mode="full"` to refine visible hands or `"body"` to skip that pass. Set `custom_settings.backbone` to `"dinov3"` (default) or the lighter `"vith"`. Supply `custom_settings.focal_length` in source pixels if known. Zero uses the photo diagonal.

The static GLB has one untextured mesh per person. Read `_pose.json` for image boxes, landmarks, joints and MHR parameters. Add `translation_m` to `keypoints_3d_m` for camera space. Depth is estimated. For clothed people or individually editable objects and people in a shared scene, use `sam_3d_objects`."""

PROMPT_INFOS = """# Asset Name

Use a short name such as `Group pose` for the output file. Choose **Person** to select whose pose to reconstruct."""
DEEPY_PROMPT_INFOS = """Use a short asset name such as `Group pose` for `prompt`. The photo supplies the pose and `custom_settings.person` selects the subjects."""
