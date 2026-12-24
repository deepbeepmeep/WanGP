# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
INFOS = """
# ActionMesh V2

ActionMesh V2 (Meta) copies the **motion of a video** onto a **3D mesh**. The result is one animated GLB, with a skeleton-like rig made
automatically, that plays in the 3D gallery, Blender and game engines.

## Inputs

- **Control Video** (required): one subject, entirely visible from the first to the last frame read, filmed by a steady camera. Its
  background is removed automatically: a plain background gives the cleanest result. At least 16 frames.
- **Input Mesh** (optional, .glb/.obj/.ply/.stl): the 3D version of the subject, **in the pose it has in the first frame**, upright, facing any
  way. Its textures, UVs and colours are kept, unless you choose a 3D Refiner or a Texturer.
- **Asset Name / Description**: names the files and is stored in the metadata. The motion comes from the video only.

## With or without an Input Mesh

- **Without a mesh**, one is first made from the first frame. It has no texture unless you choose a **Texturer**. It is also saved next to
  the animation (the file ending in `_mesh.glb`), so that you can use it again as Input Mesh.
- **With a mesh**, the animation applies to it as it is, or once refined and textured if you ask for it.
- A mesh in another pose than the first frame (arms open while the video starts with arms crossed) follows the motion badly.

## Detail and textures

Choose them in the **Post Processing** tab. Both work on the mesh before it is animated, from the first frame of the video, so that the whole
animation shows the result.

- **Texturer** paints the mesh. *SUPRA-Tex* is the most faithful to the picture. *Hunyuan3D 2.1 Paint* is the safe choice when the mesh and
  the picture differ, or when the subject is seen from behind, but its colours can be brighter than in the video. *TRELLIS.2 Texture* is the fastest, with approximate colours.
- **3D Refiner** adds geometric detail and replaces the surface of the mesh, textures included: add a Texturer to paint it. Set its **Refined
  Max Faces** to 300000 or more to keep the finest detail; the file grows with it. At 0, it uses **Generated Mesh Faces**.

The first frame decides the quality: choose a video that starts sharp, with the subject large in the picture. The sides it does not show are
made up. Each option adds its own models to download the first time, and its own time to the generation.

## Settings

- **Max Frames** (46): the longest animation, in frames read from the video. 16, 31, 46, 61 and so on are the most efficient lengths.
- **Frame Step** (1): 2 reads every other frame, which covers twice the time with the same number of frames. The animation keeps the speed
  of the video.
- **Motion Smoothing** (0.5): removes jitter. Raise it for calm motions, lower it for fast ones.
- **Generated Mesh Faces** (100000): size of the mesh made from the first frame.
- **Steps** (15) and **Guidance** (1.4): the recommended values. More guidance follows the video more strictly.
- **Number of Samples**: several animations, each with the seed plus its index. Without an Input Mesh, each has its own mesh.

## Limits

- One subject at a time. A subject that leaves the picture or is hidden gives a wrong motion.
- The shape bends and turns but keeps its parts: nothing can appear, split or merge during the animation.
- What the video does not show (the far side, legs under the picture's edge) moves plausibly, not exactly.
- Camera moves are read as motions of the subject.

**License:** ActionMesh V2 and what it produces are for **non-commercial use only** (FAIR Noncommercial Research License,
models/actionmesh_v2/LICENSE).
"""

PROMPT_INFOS = """
# ActionMesh V2 Prompts

The prompt is only the asset name: it names the output files and is stored in the metadata. The motion follows the Control Video.
Example: `Fox running`.
"""

DEEPY_INFOS = ("Video to animated mesh: `video_guide` with `video_prompt_type` 'V' = a video of one subject on a plain background (steady camera, entirely "
               "visible, at least 16 frames; background removed automatically) -> animated GLB (automatic rig, skinned). `custom_guide` = optional mesh of the "
               "subject (.glb/.obj/.ply/.stl, +Y up) in the pose of the first frame read, facing any way, textures kept; without it an untextured mesh is made from the first "
               "frame and also returned as the `_mesh.glb` side file. For a textured result set `temporal_upsampling` ('supratex' faithful, 'hunyuan3d_paint' "
               "robust or seen from behind, 'trellis2_texture' fast): it paints the mesh from the first frame before the animation, replacing the textures of a "
               "`custom_guide`. `spatial_upsampling` = 3D refiner of the same mesh ('hi3d', 'direct3d_v3'): adds detail, drops textures, combine with `temporal_upsampling`; its "
               "face count in spatial_postprocessing_parameters (`hi3d_max_faces` / `direct3d_max_faces`, 300000+ keeps the detail, 0 = `max_faces`). "
               "custom_settings: `max_frames` (46; 16 + 15n is efficient, up to 301), `frame_step` (1; 2 covers twice the time), `smoothing` (0.5, 0 = off), "
               "`max_faces` (100000, generated mesh only). `num_inference_steps` 15, `guidance_scale` 1.4. Text-driven motion of a mesh: animate_any_mesh. "
               "Non-commercial use only, outputs included (FAIR Noncommercial Research License).")

DEEPY_PROMPT_INFOS = "`prompt`: asset name only (file names, metadata); the motion comes from the video."
