# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Static 3D scenes with identifiable parts and original image selections."""
import io
import json

import numpy as np
from PIL import Image

from shared.utils.object_masks import INSTANCE_COLORS
from .glb import glb_read_extras, meshes_to_glb

SCENE = "wangp_scene"
MASKS = "wangp_object_masks"


def png(array):
    data = io.BytesIO()
    Image.fromarray(array).save(data, format="PNG", compress_level=2)
    return data.getvalue()


def encode_scene(parts, scene, masks):
    """IDs belong to the source selection, independently of node order. Keep overlapping masks losslessly in the GLB."""
    nodes = scene["nodes"]
    width, height = scene["image_size_wh"]
    labels = np.zeros((height, width, 3), dtype=np.uint8)
    files, tags = {}, []
    for node, mesh in zip(nodes, parts, strict=True):
        number = node["object_id"]
        tags.append({"object_id": number})
        lo, hi = mesh.vertices.amin(0), mesh.vertices.amax(0)
        node["bounds_xyz"] = [lo.tolist(), hi.tolist()]
        if number in masks:
            mask = masks[number]
            color = INSTANCE_COLORS[number - 1] if number <= len(INSTANCE_COLORS) else (255, number // 256 + 2, number % 256)
            node["mask_color"] = list(color)
            files[str(number)] = png(mask)
            labels[mask] = color
    scene["masks"] = {"file": "_masks.png", "buffer_views": MASKS, "overlap": "Later nodes cover earlier ones in the PNG. The GLB keeps each original mask."}
    data = meshes_to_glb(parts, [n["node"] for n in nodes], extras={SCENE: scene}, node_extras=tags, files={MASKS: files})
    side_files = {"_scene.json": json.dumps(scene, allow_nan=False, indent=2).encode(), "_masks.png": png(labels)}
    return data, side_files


def read_scene(path):
    scene = glb_read_extras(path).get(SCENE)
    if not isinstance(scene, dict) or not scene.get("nodes"):
        raise ValueError("This asset has no editable object IDs. Generate a scene with SAM 3D Objects.")
    return scene


def inventory(scene):
    """Small enough for a tool reply. Boxes and masks always refer to the unedited source photo."""
    objects = []
    for node in scene["nodes"]:
        lo, hi = np.array(node["bounds_xyz"])
        objects.append({k: node[k] for k in ("object_id", "node", "kind", "bbox_xyxy", "mask_color") if k in node} |
                       {"center": ((lo + hi) / 2).round(6).tolist(), "size": (hi - lo).round(6).tolist()})
    return {"reconstruction": scene["reconstruction"], "image_size_wh": scene["image_size_wh"], "focal_length_px": scene["focal_length_px"],
            "coordinates": scene["coordinates"], "objects": objects}


def _transform(mesh, node, offset, rotation, scale):
    """Apply a similarity around this part's own bounding-box center in the scene's camera axes."""
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_euler("xyz", rotation, degrees=True).as_matrix().T
    pivot = np.mean(node["bounds_xyz"], axis=0)
    shift = pivot + offset - (pivot * scale) @ rotation
    matrix = mesh.vertices.new_tensor(rotation)
    mesh.vertices = (mesh.vertices * scale) @ matrix + mesh.vertices.new_tensor(shift)
    if mesh.normals is not None:
        mesh.normals = mesh.normals @ matrix
    if "rotation_rows" in node:
        node.setdefault("original_transform", {k: node[k] for k in ("scale", "rotation_rows", "translation")})
        node["scale"] *= scale
        node["rotation_rows"] = (np.array(node["rotation_rows"]) @ rotation).tolist()
        node["translation"] = ((np.array(node["translation"]) * scale) @ rotation + shift).tolist()
    elif "scene_units_per_meter" in node:
        node["scene_units_per_meter"] *= scale


def _read_masks(data, scene, ids):
    from .glb import glb_read_files
    masks = {}
    files = glb_read_files(data, MASKS)
    for number in ids:
        if str(number) in files:
            with Image.open(io.BytesIO(files[str(number)][0])) as im:
                if list(im.size) != scene["image_size_wh"]:
                    raise ValueError(f"Object {number} has an inconsistent mask size.")
                masks[number] = np.asarray(im.convert("1"), dtype=bool)
    return masks


def scene_operation(path, operation="list", object_ids=None, *, translate=None, rotate=None, scale=None):
    """Read or edit a copy of a tagged scene. Return a description and optional (file bytes, companions)."""
    from pathlib import Path
    from .glb import _load_document, _gltf_to_mesh
    scene = read_scene(path)
    ids = set(object_ids or [])
    available = {node["object_id"] for node in scene["nodes"]}
    if operation not in ("list", "extract", "remove", "transform", "mask"):
        raise ValueError("Choose list, extract, remove, transform or mask.")
    if ids - available:
        raise ValueError(f"Unknown object IDs {sorted(ids - available)}. This scene contains {sorted(available)}.")
    if operation != "list" and not ids:
        raise ValueError("Choose one or more object_ids from the scene's list.")
    moving = any(v is not None for v in (translate, rotate, scale))
    if (operation == "transform") != moving:
        raise ValueError("Supply translate, rotate or scale only for a transform, and at least one of them.")
    if operation == "list":
        if ids:
            scene["nodes"] = [node for node in scene["nodes"] if node["object_id"] in ids]
        return inventory(scene), None, {}
    if operation == "transform":
        translate = np.asarray(translate if translate is not None else [0.] * 3, dtype=float)
        rotate = np.asarray(rotate if rotate is not None else [0.] * 3, dtype=float)
        scale = float(scale if scale is not None else 1)
        if translate.shape != (3,) or rotate.shape != (3,) or not np.isfinite([translate, rotate]).all() or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Use finite XYZ values and a positive scale.")
    keep = available if moving else available - ids if operation == "remove" else ids
    if not keep:
        raise ValueError("Keep at least one object in the scene.")
    data = Path(path).read_bytes()
    masks = _read_masks(data, scene, keep)
    if operation == "mask":
        if ids - masks.keys():
            raise ValueError(f"No original mask for {sorted(ids - masks.keys())}. These subjects have only a box.")
        return {"object_ids": sorted(ids)}, png(np.logical_or.reduce(list(masks.values()))), {}

    doc, buffers, base = _load_document(data)
    if doc.get("animations") or doc.get("skins") or any(n.get("children") for n in doc["nodes"]):
        raise ValueError("Object editing requires static scene nodes without a hierarchy.")
    indices = {n["extras"]["object_id"]: i for i, n in enumerate(doc["nodes"]) if "object_id" in n.get("extras", {})}
    scene["nodes"] = [n for n in scene["nodes"] if n["object_id"] in keep]
    parts = []
    for node in scene["nodes"]:
        number = node["object_id"]
        if number not in indices:
            raise ValueError(f"No GLB node for object {number}.")
        isolated = dict(doc, scene=0, scenes=[{"nodes": [indices[number]]}])
        mesh = _gltf_to_mesh(isolated, buffers, base, "cpu")
        if moving and number in ids:
            _transform(mesh, node, translate, rotate, scale)
        parts.append(mesh)
    glb, side_files = encode_scene(parts, scene, masks)
    return inventory(scene), glb, side_files
