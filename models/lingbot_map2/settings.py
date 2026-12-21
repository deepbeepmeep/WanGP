# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from models.recon3d.settings import MAX_FRAMES, MAX_POINTS

ARCH = "lingbot_map2"
CONFIG_FILE = "lingbot_map2.json"
SETTINGS = [
    dict(MAX_FRAMES, default=32, min=8, max=1024),
    dict(MAX_POINTS, label="Max Points (shared evenly across views)"),
    {"id": "confidence", "name": "Confidence", "label": "Minimum Point Confidence", "type": "float",
     "default": 1.5, "min": 1.0, "max": 5.0, "inc": 0.1},
    {"id": "export_depth", "name": "Depth Maps", "label": "Save Per-View Depth and Confidence (.npz)", "type": "dropdown", "choices": [("Off", 0), ("On", 1)], "default": 0},
]
DEFAULTS = {setting["id"]: setting["default"] for setting in SETTINGS}


INFOS = """### Capture a Scene

Supply at least eight overlapping views of one static scene, in camera order. Photos come first, followed by evenly spaced frames from the reference video. The first photo, or the video when used alone, sets the framing for the sequence. The longer edge is 512 pixels and the shorter edge is rounded to the nearest 16 pixels. Views with a different aspect ratio are centre-cropped to match. Slow camera motion and clear texture help tracking.

### Reconstruction

The viewer opens at the first camera. WanGP saves the coloured point cloud and camera poses alongside the splat file. Scene scale is relative.

- Raise **Minimum Point Confidence** to remove uncertain surfaces.
- Raise **Max Points** to show finer detail. WanGP divides this budget evenly across views.
- Enable **Save Per-View Depth and Confidence** for the full-resolution predictions."""
DEEPY_INFOS = ("Use video_prompt_type I for ordered image_refs, V for video_guide, or IV for photos followed by video. At least eight combined views. "
               "max_frames selects evenly spaced video frames. The first photo or video sets the aspect ratio, with a 512-pixel long edge and a short edge rounded to the nearest 16 pixels. Outputs a relative-scale splat PLY, point PLY and camera JSON. "
               "export_depth=1 adds per-view depth and confidence to an NPZ.")
SPECIALITY = {"name": "streaming scene reconstruction", "aliases": ["photogrammetry", "point cloud", "camera tracking", "video to 3D"],
              "description": "Estimates relative scene geometry and a camera trajectory from an ordered camera pass."}
