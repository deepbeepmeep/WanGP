# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Grog3D output modes, tuning settings and help, shared by the Reconstruct family handler (models/recon3d) and the pipeline."""
from models.recon3d.settings import MAX_FRAMES

ARCH = "grog3d"
FILES_FOLDER = "grog3d"
VGGT_FILE = "vggt_omega/vggt_omega_1b_512_bf16.safetensors"
MAX_VIEWS = 16  # photos and video frames together: the views the upstream release was evaluated with at most
BAKE_FACES = 400000  # a textured scene is reduced to this many faces before its UV atlas is packed (upstream texture bake)
OUTDOOR_FILTERS = {"cull_radius": 3.0, "drop_floaters": 0.01}  # the upstream outdoor recipe (ETH3D)

MODEL_MODES = {"choices": [("Textured Mesh (PBR)", "textured"), ("Geometry Only (Faster)", "geometry")], "default": "textured", "label": "Output"}

SETTINGS = [
    dict(MAX_FRAMES, default=8, min=1, max=MAX_VIEWS, info="Frames taken evenly over the Reference Video, after the photos; photos and frames together are capped at 16 views."),
    {"id": "scene", "name": "Scene", "label": "Scene Type", "type": "dropdown", "default": "indoor",
     "choices": [("Indoor or Object (Keep Every Point)", "indoor"), ("Outdoor (Drop the Sky, Distant Points and Floaters)", "outdoor")],
     "info": "Outdoor drops the points far from the scene's centre and small detached pieces before the scene is framed, so that the sky and the background do not stretch it."},
    {"id": "gravity", "name": "Levelling", "label": "Level the Scene", "type": "dropdown", "default": 0,
     "choices": [("Off (Frame of the First View)", 0), ("On (Detect Floor and Walls)", 1)],
     "info": "Runs the model in a frame aligned with the scene's dominant floor and walls, which helps with tilted cameras; the result stays in the first view's frame."},
    {"id": "max_faces", "name": "Max Faces", "label": "Max Faces", "type": "int", "default": 1000000, "min": 50000, "max": 2000000, "inc": 50000,
     "model_mode": ["geometry"]},
    {"id": "texture_size", "name": "Texture Size", "label": "Texture Size", "type": "dropdown", "default": 2048,
     "choices": [("1024", 1024), ("2048", 2048), ("4096", 4096)], "model_mode": ["textured"]},
]
DEFAULTS = {setting["id"]: setting["default"] for setting in SETTINGS}

LICENSE_NOTE = ("**License:** FAIR Noncommercial Research License (models/grog3d/LICENSE): non-commercial research use only, for the model "
                "and for what it produces.")

INFOS = f"""### Complete a Scene from a Few Photos

Grog3D turns one or more photos of a scene, or frames of a video, into a **complete 3D mesh of the scene**: walls, floor and furniture,
including the parts no photo shows, which it invents in keeping with the rest. It suits rooms, courtyards, gardens and other places you
want to walk through.

- **Photos**: one to sixteen photos of the same static scene, taken from different places. The first photo is the reference: the scene
  is placed in its camera frame, and photos with another shape are centre-cropped to it. Even one photo works: everything behind it is
  then invented.
- **Reference Video**: a pan or walk through the scene; **Video Frames Used** frames are taken evenly over it, after the photos.
- **Prompt**: the scene name, used for file names only.

### Output

- **Textured Mesh (PBR)**: the mesh with a base colour, metallic and roughness texture (reduced to 400,000 faces).
- **Geometry Only**: an untextured mesh, faster.

The viewer opens inside the scene at the first camera. The scene has the size of the first view's estimated depth, not metres.

### Settings

- **Scene Type**: choose **Outdoor** for open scenes: it removes the sky, distant background and floating pieces before the scene is
  framed. Keep **Indoor** for rooms and objects.
- **Level the Scene**: helps when the photos were taken with a tilted camera.
- **Max Faces** (geometry) and **Texture Size** (textured) set the size of the result.

### Limits

Unseen parts are plausible guesses, not the real place. Shiny, transparent or textureless surfaces (glass, mirrors, plain walls) can be
misplaced. A large outdoor scene is modelled as one block of space, so fine details far from the cameras are coarse.

{LICENSE_NOTE}"""

DEEPY_INFOS = ("Scene completion: `image_refs` photos (1-16, first = reference view, others centre-cropped to its aspect) and/or a `video_guide` "
               "(`video_prompt_type` \"I\" photos, \"V\" video, \"IV\" both; `max_frames` evenly spaced frames, 16 views in total at most) -> one closed "
               "GLB mesh of the whole scene, unseen parts generated (not reconstructed). `model_mode` \"textured\" (PBR texture, 400K faces) or "
               "\"geometry\" (faster, `max_faces`, default 1M). `scene` \"outdoor\" removes sky, distant points and floaters (use it for open "
               "scenes), \"indoor\" otherwise; `gravity` 1 levels a tilted capture. Relative scale, first view's frame, viewer opens at the first "
               "camera (`_cameras.json`). The prompt is only the asset name. Non-commercial license.")

SPECIALITY = {"name": "scene completion", "aliases": ["room to 3D", "scene mesh", "photos to 3D scene", "video to 3D mesh"],
              "description": "Builds a complete, optionally textured mesh of a room or place from a few photos or a video, inventing what the photos do not show."}
