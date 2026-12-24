# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""ActionMesh V2 settings, shared by the handler (UI declarations) and the pipeline (defaults)."""

WINDOW = 16  # frames generated together: the shortest video

CUSTOM_SETTINGS = [
    {"id": "max_frames", "name": "Max Frames", "label": "Max Frames (16 to 301)", "type": "int", "default": 46, "min": WINDOW, "max": 301, "inc": 15,
     "info": "Longest animation, in frames read from the Control Video. The motion is generated 16 frames at a time, each pass adding 15: 16, 31, 46, 61... use every pass fully."},
    {"id": "frame_step", "name": "Frame Step", "label": "Frame Step (1 = every frame of the video)", "type": "int", "default": 1, "min": 1, "max": 10, "inc": 1,
     "info": "Reads one frame out of this many, to cover a longer action with the same number of frames. The animation keeps the speed of the video."},
    {"id": "smoothing", "name": "Motion Smoothing", "label": "Motion Smoothing (0 = Off)", "type": "float", "default": 0.5, "min": 0.0, "max": 5.0, "inc": 0.1,
     "info": "Removes the jitter between frames. Raise it for a slow, steady motion; lower it to keep fast and sharp movements."},
    {"id": "max_faces", "name": "Generated Mesh Faces", "label": "Generated Mesh Faces (without an Input Mesh)", "type": "int", "default": 100000, "min": 5000, "max": 500000, "inc": 5000,
     "info": "Number of faces the mesh made from the first frame is reduced to. A 3D Refiner whose Refined Max Faces is 0 also uses it. An Input Mesh that is not refined keeps all its faces."},
]

DEFAULT_CUSTOM_SETTINGS = {one["id"]: one["default"] for one in CUSTOM_SETTINGS}
