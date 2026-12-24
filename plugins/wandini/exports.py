# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Named, standalone gallery imports. The project keeps its original assets."""
from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

from pydantic import Field

from .store import Contract


class Export(Contract):
    name: str = Field(default="Object", max_length=128)

    def filename(self, extension):
        from shared.utils.utils import sanitize_file_name, truncate_for_filesystem
        stem = sanitize_file_name(self.name, "_").strip(" .")
        stem = re.sub(r"\.(?:png|glb)$", "", stem, flags=re.I).rstrip(" .")
        stem = truncate_for_filesystem(stem, 160).rstrip(" .") or "Object"
        if re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])", stem.split(".")[0].rstrip(), re.I):
            stem = "_" + stem
        return stem + extension

    def write(self, source, target):
        shutil.copyfile(source, target)

    def publish(self, client, source):
        # The public importer owns workspace selection, suffixes for conflicting
        # names and gallery notifications. Never rename a shared project asset.
        with tempfile.TemporaryDirectory(prefix="wandini-") as directory:
            named = Path(directory) / self.filename(source.suffix)
            self.write(source, named)
            saved = client.add_to_user_gallery(named)
            return {"saved": True, "name": Path(saved["path"]).name}


class MeshExport(Export):
    front_yaw: float = 0
    front_pitch: float = 0
    yaw: float = 0
    pitch: float = 0
    rotation: float = 0
    flip_x: bool = False
    flip_y: bool = False

    def write(self, source, target):
        target.write_bytes(self.posed(source))

    def posed(self, source):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from shared.mesh3d.glb import _pack_glb, _split_glb

        raw = source.read_bytes()
        # Match pose.js: source alignment in XYZ order, then the YXZ pivot.
        # The final canvas transform uses clockwise degrees in a Y-down view.
        front = Rotation.from_euler("XY", [self.front_pitch, self.front_yaw], degrees=True)
        pivot = Rotation.from_euler("YX", [self.yaw, self.pitch], degrees=True)
        roll = Rotation.from_euler("Z", -self.rotation, degrees=True)
        flip = np.diag([-1 if self.flip_x else 1, -1 if self.flip_y else 1, 1])
        matrix = np.eye(4)
        matrix[:3, :3] = roll.as_matrix() @ flip @ (pivot * front).as_matrix()
        if np.allclose(matrix, np.eye(4), atol=1e-12, rtol=0):
            return raw

        # A parent node rotates every part together. No mesh conversion or
        # texture encoding, so materials, UVs and the full BIN chunk survive.
        gltf, _, end = _split_glb(raw)
        nodes = gltf.get("nodes", [])
        if not nodes:
            raise ValueError("The model has no scene nodes.")
        if not gltf.get("scenes"):
            children = {i for n in nodes for i in n.get("children", [])}
            gltf["scenes"] = [{"nodes": [i for i in range(len(nodes)) if i not in children]}]
            gltf["scene"] = 0
        scene = gltf["scenes"][gltf.get("scene", 0)]
        if not scene.get("nodes"):
            raise ValueError("The model has no visible scene.")
        nodes.append({"name": "WanDini pose", "matrix": matrix.T.ravel().tolist(), "children": scene["nodes"]})
        scene["nodes"] = [len(nodes) - 1]
        return _pack_glb(gltf, raw[end:])
