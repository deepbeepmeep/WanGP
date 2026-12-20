# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
_LICENSE_NOTE = ("Direct3D-V3 (DreamTech, Nanjing University) is released under the MIT License (models/direct3d_v3/LICENSE); its image "
                 "encoder, DINOv3 ViT-H+, is covered by the DINOv3 License.")

DIRECT3D_V3_INFOS = f"""
# Direct3D-V3

Direct3D-V3 refines a **coarse 3D mesh** into **high-resolution geometry** guided by a **picture of the same object**: engravings,
ornaments, armour trims, scales, folds and sharp edges that image-to-3D generators only hint at. The result is a geometry-only GLB.

## Inputs

- **Object Image** (required): the object the mesh shows, from the same viewpoint as the picture the coarse mesh was made from. The
  background is removed automatically; an image with a transparent background keeps its own cutout.
- **Input Mesh** (required, .glb/.obj/.ply/.stl): the coarse mesh, for example a TRELLIS.2, Pixal3D, Hunyuan3D 2.1 Shape or TripoSG
  result. Select it in the 3D gallery and use its **To Input Mesh** button. Its orientation should follow glTF (Y up, front towards
  +Z), as WanGP's 3D generators produce.
- **Asset Name / Description**: names the files and is stored in the metadata. The geometry comes from the mesh and the image.

## Richer detail from a normal map

The finest relief comes from an Object Image that shows the shape rather than the colours: a **surface normal map** or a **white clay
render** of the same picture, keeping its viewpoint, framing, pose and silhouette. Make it with an image editor such as Qwen-Image 2.1
Turbo Edit (ask for a normal map of the figure, same pose and framing, smooth plain surfaces, fine ornaments raised, white background),
then refine the coarse mesh made from the original colour picture with it. A colour picture works too, with smoother small details.

## Settings

- **Refinement Level**: the grid of the final stage.
  - **512**: one stage, a quick upgrade.
  - **1024** (recommended): two stages, much finer detail.
  - **1536**: three stages for the finest relief, several times slower than 1024. On a large or complex object the finest stages run
    with the mesh scaled down inside the grid (see Max Surface Patches), which limits the gain.
- **Steps** (15 per stage) and **Guidance** (4): fewer steps are faster but leave a noisier surface; more guidance follows the picture
  more strictly.
- **Max Faces**: 0 keeps 4 million faces, as the original release; a lower value gives lighter files.
- **Max Surface Patches**: the surface patches a stage may refine (VRAM grows with them). A mesh that needs more is scaled down inside
  the grid, with a little less detail; lower it if the GPU runs out of memory.
- **Number of Samples**: several refinements of the same mesh, each with the seed plus its index.

## Output

A closed GLB mesh in the position, orientation and scale of the Input Mesh, without UVs or materials. To texture it, choose a
**Texturer** in the Post Processing tab (SUPRA-Tex keeps every face; with Hunyuan3D 2.1 Paint, raise its Textured Max Faces), or texture
it later with SUPRA-Tex Texture or Hunyuan3D 2.1 Paint and the original colour picture.

## Limits

- Direct3D-V3 keeps the overall shape of the coarse mesh: missing or wrong parts, merged limbs or a base plate stay. Fix the coarse mesh
  first.
- Sides hidden in the picture are completed plausibly, not reconstructed.
- The image and the mesh must show the same object facing the same way; a different picture can add unrelated relief.

{_LICENSE_NOTE}
"""

DIRECT3D_V3_PROMPT_INFOS = """
# Direct3D-V3 Prompts

The prompt is only the asset name: it names the output files and is stored in the metadata. The refinement follows the Object Image and
the Input Mesh. Example: `Bull guardian statue, refined`.
"""

DIRECT3D_V3_DEEPY_INFOS = ("Mesh refinement: `image_refs` = one picture of the object (background removed automatically, alpha cutouts kept; a "
                           "surface normal map or white clay render of the same view gives the finest relief) + `custom_guide` = the coarse mesh "
                           "(.glb/.obj/.ply/.stl, e.g. a TRELLIS.2, Pixal3D, Hunyuan3D 2.1 or TripoSG GLB, glTF axes) -> geometry-only GLB with fine "
                           "detail, same frame and scale as the input mesh. custom_settings: `level` 512 (1 stage) / 1024 (default, 2 stages) / "
                           "1536 (3 stages, several times slower), `max_faces` (0 = 4M), `max_tokens` (surface patches per stage, default 180000: "
                           "lower it when VRAM runs out; a mesh needing more is scaled down inside the grid). `num_inference_steps` per stage (15), "
                           "`guidance_scale` (4). Keeps the coarse structure: fix structural errors upstream. Texture in the same task with "
                           "temporal_upsampling 'supratex' or 'hunyuan3d_paint' (raise temporal_postprocessing_parameters.texture_max_faces), or "
                           "later with supratex_texture / hunyuan3d_21_paint and the colour picture. MIT License (DINOv3 License for its encoder).")

DIRECT3D_V3_DEEPY_PROMPT_INFOS = "`prompt`: asset name only (file names, metadata); the geometry comes from the image and the mesh."
