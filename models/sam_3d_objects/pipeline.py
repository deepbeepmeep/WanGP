# Copyright (c) Meta Platforms, Inc. and affiliates. SAM License (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Inference port of facebookresearch/sam-3d-objects, f91db41.
"""Mask-conditioned object reconstruction with optional MHR subjects in the same camera."""
import math

from accelerate import init_empty_weights
from mmgp import cuda_graphs, runtime
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from models.recon3d.geometry import opencv_to_gltf
from models.sam_3d_body.pipeline import _load
from shared.mesh3d import Mesh, marching_cubes, preview, render, vertex_normals
from shared.mesh3d.scene import encode_scene
from shared.mesh3d.cleanup import remove_floaters
from shared.mesh3d.render import perspective
from shared.utils import files_locator as fl
from shared.utils.phase_progress import check_abort, generation_progress, set_phase_status
from shared.utils.utils import convert_tensor_to_image

from .conditioning import MoGe, Vision, views
from .decoder import MeshDecoder, Occupancy
from .dit import LATENTS, Transformer
from .selection import identities, inputs, selections

SLAT_MEAN = (.12211431, .37204156, -1.26521907, -2.05276058, -3.10432536, -.11294304, -.85146744, .45506954)
SLAT_STD = (2.37326008, 2.13174402, 2.2413953, 2.30589401, 2.1191894, 1.8969511, 2.41684989, 2.08374642)
ROT_MEAN = (-.063660849, .008438225, .000170848, .000712661, -.003091673, .516609375)
ROT_STD = (.665697197, .678701227, .303450106, .439450442, .398179739, .617628687)


def denoise(model, x, context, steps, guidance, title, callback, plan=None):
    t = np.linspace(0, 1, steps + 1)
    if plan is None:
        t = t / (1 + 2 * (1 - t))
    times = torch.as_tensor(t * 1000, dtype=torch.float32, device=context.device)
    args = () if plan is None else (plan,)
    if plan is not None:
        runtime.next_block(model.input_blocks[-1], model.blocks[0])
        runtime.next_block(model.blocks[-1], model.out_blocks[0])
        runtime.next_block(model.out_blocks[-1], model.t_embedder.mlp[0])
    set_phase_status(title)
    if callback:
        callback(-1, None, True, override_num_inference_steps=steps, progress_title=title)
    with cuda_graphs.scope(), tqdm(total=steps, desc=title, unit="step") as bar:
        for i in range(steps):
            check_abort()
            if i == steps - 1:
                runtime.next_block(model.blocks[-1] if plan is None else model.out_blocks[-1], None)
            elif i == 0 and plan is None:
                runtime.next_block(model.blocks[-1], model.t_embedder.mlp[0])
            guided = bool(guidance and t[i] <= .5)
            predictions = model(x, times[i:i + 1], context, guided, *args)
            for name, velocity in predictions[0].items():
                if guided:
                    velocity = torch.lerp(velocity, predictions[1][name], -guidance)
                x[name].add_(velocity, alpha=float(t[i + 1] - t[i]))
            bar.update()
            if callback:
                callback(i, None, False, override_num_inference_steps=steps, progress_title=title)
    return x


def placement(state, shift, scale, factor):
    rot = state["6drotation_normalized"][0]
    a, b = (rot * rot.new_tensor(ROT_STD) + rot.new_tensor(ROT_MEAN)).chunk(2)
    a = F.normalize(a, dim=0)
    b = F.normalize(b - b.dot(a) * a, dim=0)
    rotation = torch.stack((a, b, torch.linalg.cross(a, b)), -1)
    size = state["scale"].exp().mean() * scale * factor
    translation = state["translation"][0] * scale + shift
    axes = shift.new_tensor([-1., 1., -1.])
    return size, rotation * axes, translation * axes


def layout_surface(inside):
    # Samples at voxel centers in the canonical cube. One empty cell around the grid closes boundary faces.
    half = .5 + .5 / inside.shape[0]
    return marching_cubes(F.pad(inside.float(), (1,) * 6), .5, bounds=(-half, half), method="torch")


def finish_mesh(vertices, faces, normals, colors, size, rotation, translation):
    positioned = (vertices * size) @ rotation + translation
    mesh = remove_floaters(Mesh(positioned, faces, colors=colors), min_face_ratio=0., min_diameter_ratio=.01)
    check_abort()
    # Keep finished parts in the decoder's disposable buffers, outside the graph pool.
    vertices[:len(mesh.vertices)].copy_(mesh.vertices)
    faces[:len(mesh.faces)].copy_(mesh.faces)
    normals[:len(mesh.vertices)].copy_(vertex_normals(mesh.vertices, mesh.faces))
    if colors is not None:
        colors[:len(mesh.vertices)].copy_(mesh.colors)
    return len(mesh.vertices), len(mesh.faces)


def combine(parts):
    offsets, base = [], 0
    for part in parts:
        offsets.append(part.faces + base)
        base += len(part.vertices)
    colors = None
    if any(p.colors is not None for p in parts):
        colors = torch.cat([p.colors if p.colors is not None else torch.ones_like(p.vertices) for p in parts])
    return Mesh(torch.cat([p.vertices for p in parts]), torch.cat(offsets), torch.cat([p.normals for p in parts]), colors=colors)


def bounds(mask):
    y, x = np.where(mask)
    return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], dtype=np.float32)


def scene_preview(mesh, focal):
    # Crop in the source camera's image plane. Moving the eye would change the apparent
    # separation of foreground and background subjects.
    p = mesh.vertices
    xy = p[:, :2] * (focal / (-p[:, 2:]).clamp_min(.001))
    low, high = xy.amin(0), xy.amax(0)
    half = max(float((high - low).amax()) * .55, 1.)
    view = torch.eye(4, device=p.device)
    projection = perspective(math.degrees(2 * math.atan(half / focal)), 1., .001, 1000., device=p.device)
    projection[:2, 2] = (high + low) / (2 * half)
    return render(mesh, (view, projection), 640, "shaded", supersample=2)[0].permute(2, 0, 1) * 2 - 1


class Pipeline:
    def __init__(self, filenames, model_type, model_def, save_quantized=False):
        self._interrupt = False
        with init_empty_weights(include_buffers=True):
            self.transformer = Transformer().to(dtype=torch.bfloat16)
            self.depth, self.vision = MoGe().to(dtype=torch.bfloat16), Vision().to(dtype=torch.bfloat16)
            self.occupancy, self.mesh_decoder = Occupancy(), MeshDecoder()
        _load(self.transformer, filenames[0])
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(self.transformer, model_type, filenames[0], torch.bfloat16, None,
                                 convrot_prefixes=("ss.blocks.", "slat.blocks."))
        vision, depth = model_def["sam_encoders"]
        _load(self.vision, fl.locate_file("flito/" + vision))
        _load(self.depth, fl.locate_file("sam_3d_objects/" + depth))
        _load(self.occupancy, fl.locate_file("sam_3d_objects/ss_decoder_bf16.safetensors"))
        _load(self.mesh_decoder, fl.locate_file("sam_3d_objects/slat_decoder_mesh_bf16.safetensors"))
        # The small occupancy head runs between the two towers. Managing it with the generator
        # keeps MMGP's dynamic preload and graph replay active across that boundary.
        self.transformer.occupancy = self.occupancy
        self.body = None
        if "URLs2" in model_def:
            from models.sam_3d_body.pipeline import Pipeline as Body
            from models.sam_3d_body.settings import DINO
            self.body = Body(filenames[1], DINO, DINO)

    def pipe(self):
        models = dict(transformer=self.transformer, vision=self.vision, depth=self.depth, mesh_decoder=self.mesh_decoder)
        if self.body is not None:
            models.update(body_transformer=self.body.transformer, pose_detector=self.body.detector)
        return models

    def _object(self, rgb, mask, points, layout, steps, guidance, generator, callback, suffix, full):
        set_phase_status("Encoding Object" + suffix)
        pixels, xyz, shift, scale = views(rgb, torch.as_tensor(mask, device=rgb.device), points)
        if full is None:
            features = self.vision(pixels)
            full = features[1:2].clone()
        else:
            features = self.vision(torch.cat((pixels[:1], pixels[2:])))
            features = torch.cat((features[:1], full, features[1:]))
        check_abort()
        ss, slat = self.transformer(features, xyz, layout)
        del features, pixels, xyz

        def noise(rows, width):
            return torch.randn((rows, width), device=rgb.device, generator=generator, dtype=torch.float32)

        state = {k: noise(4096 if k == "shape" else 1, c) for k, c in LATENTS.items()}
        state = denoise(self.transformer.ss, state, ss, steps, guidance, "Denoising Object Structure" + suffix, callback)
        del ss
        # The accumulated latents are independent of the graph's static buffers.
        # Release scratch across the occupancy pass and resume on the next block.
        cuda_graphs.suspend(self.transformer)
        set_phase_status("Decoding Object Structure" + suffix)
        structure, factor, voxels = self.occupancy(state.pop("shape"), layout)
        size, rotation, translation = placement(state, shift, scale, factor)
        check_abort()
        if layout:
            set_phase_status("Building Scene Layout" + suffix)
            vertices, faces = layout_surface(structure)
            colors = None
        else:
            plan = self.transformer.slat.plan(structure)
            latent = denoise(self.transformer.slat, {"slat": noise(voxels, 8)}, slat, steps, 1.,
                             "Denoising Object Details" + suffix, callback, plan)["slat"]
            del plan, slat
            cuda_graphs.suspend(self.transformer)
            set_phase_status("Decoding Object Mesh" + suffix)
            latent = latent * latent.new_tensor(SLAT_STD) + latent.new_tensor(SLAT_MEAN)
            vertices, faces, colors = self.mesh_decoder(latent, structure)
        normals = torch.empty_like(vertices)
        info = dict(bbox_xyxy=bounds(mask).tolist(), scale=size.item(), rotation_rows=rotation.tolist(),
                    translation=translation.tolist(), voxels=voxels)
        with cuda_graphs.scope():
            nv, nf = cuda_graphs.pooled(self.transformer, finish_mesh, vertices, faces, normals, colors, size, rotation, translation)
        mesh = Mesh(vertices[:nv], faces[:nf], normals[:nv], colors=None if colors is None else colors[:nv])
        return mesh, info, full

    def _people(self, rgb, masks, points, focal):
        from models.sam_3d_body.crop import Crop
        from models.sam_3d_body.pipeline import _mesh, _select
        from preprocessing.dwpose.detection import inference_detector

        set_phase_status("Locating People")
        people = [(bounds(mask), mask) for mask in masks] if masks else [
            (box, None) for box in _select(inference_detector(self.body, rgb[:, :, ::-1]), -1)]
        for i, (box, mask) in enumerate(people):
            check_abort()
            crop = Crop(rgb, box[None], points.device, mask=None if mask is None else mask.astype(np.uint8), focal=focal)
            body = self.body._estimate(rgb, crop, True, f" - Person {i + 1}/{len(people)}")
            vertices = body.vertices[0] + opencv_to_gltf(body.translation)[0]
            # Estimate the conversion from MHR metres to relative scene units along the camera rays.
            # Use joint depths for detected people so background pixels inside a large box do not dominate.
            if mask is not None:
                depth = points[..., 2][torch.as_tensor(mask, device=points.device)]
            else:
                x, y = body.pixels[0].round().long().unbind(-1)
                inside = (x >= 0) & (x < rgb.shape[1]) & (y >= 0) & (y < rgb.shape[0])
                depth = points[y[inside], x[inside], 2]
            scale = depth.nanmedian() / (-vertices[:, 2]).median()
            if not torch.isfinite(scale) or scale <= 0:
                raise ValueError(f"No usable scene depth for Person {i + 1}. Supply a person mask or use a clearer photo.")
            mesh = _mesh(vertices * scale, self.body.transformer.rig.faces)
            mesh.colors = torch.full_like(vertices, .78)
            yield mesh, mask, dict(node=f"Person {i + 1}", bbox_xyxy=box.tolist(), scene_units_per_meter=scale.item())

    @generation_progress
    @torch.inference_mode()
    def generate(self, seed, sampling_steps, guide_scale, input_frames, input_masks=None, custom_settings=None,
                 model_mode="objects", callback=None, set_progress_status=None, **kwargs):
        settings = custom_settings or {}
        clothed = model_mode in ("clothed", "scene")
        fit_body = model_mode == "body"
        labels = convert_tensor_to_image(input_masks, mask_levels=True) if input_masks is not None else None
        rgb, masks, colors = inputs(convert_tensor_to_image(input_frames), labels, full_frame=not clothed, with_colors=True)
        picked = identities(masks, colors)
        objects, people = selections(rgb, masks, model_mode, settings.get("person_masks", 0))
        reconstruction = settings.get("reconstruction", "detailed")
        layout = reconstruction == "layout"
        device = runtime.execution_device(self.depth)
        photo = torch.as_tensor(rgb, device=device).permute(2, 0, 1).float().div_(255)
        set_phase_status("Estimating Scene Depth")
        points, focal = self.depth(photo)
        parts, nodes, source_masks, full = [], [], {}, None
        next_id = max((number for number, _ in picked.values()), default=0) + 1

        def add_part(part, info, mask, kind):
            nonlocal next_id
            if id(mask) in picked:
                number, color = picked[id(mask)]
                if color is not None:
                    info["source_mask_color"] = list(color)
            else:
                number = next_id
                next_id += 1
            if mask is not None:
                source_masks[number] = mask
            nodes.append(dict(object_id=number, kind=kind, **info))
            parts.append(part)

        groups = [("Object", objects)]
        if clothed:
            groups.append(("Person", people))
        for kind, group in groups:
            for i, mask in enumerate(group, 1):
                check_abort()
                name = f"{kind} {i}"
                suffix = f" - {name}/{len(group)}" if len(group) > 1 or clothed else ""
                generator = torch.Generator(device=device).manual_seed(int(seed) + len(parts))
                part, info, full = self._object(photo, mask, points, layout, int(sampling_steps), float(guide_scale),
                                               generator, callback, suffix, full)
                add_part(part, dict(node=name, **info), mask, kind.lower())
        del full
        if fit_body:
            for part, mask, info in self._people(rgb, people, points, focal):
                add_part(part, info, mask, "body")
        del points
        del photo
        check_abort()
        set_phase_status("Rendering Scene Preview")
        owner = self.body.transformer if fit_body else self.transformer
        with cuda_graphs.scope():
            if len(parts) == 1 and not clothed:
                image = cuda_graphs.pooled(owner, preview, parts[0])
            else:
                scene = parts[0] if len(parts) == 1 else combine(parts)
                image = cuda_graphs.pooled(owner, scene_preview, scene, focal)
                del scene
        check_abort()
        set_phase_status("Exporting Scene Mesh")
        data = dict(image_size_wh=[rgb.shape[1], rgb.shape[0]], focal_length_px=focal, nodes=nodes,
                    coordinates="Camera at origin, right +X, up +Y, forward -Z. Relative scene units. Transforms baked into vertices.")
        data["reconstruction"] = reconstruction
        glb, side_files = encode_scene(parts, data, source_masks)
        return {"x": image[:, None], "meshes": [glb], "side_files": side_files}
