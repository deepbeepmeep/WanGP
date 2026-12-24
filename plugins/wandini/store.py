# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Source files are immutable. Revisions, forks and undo records only refer to their IDs."""
from __future__ import annotations

import hashlib
import json
import re
import struct
import threading
import time
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, model_validator

Asset = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Key = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Color = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]
Dimension = Annotated[int, Field(ge=1, le=16384)]
Offset = Annotated[float, Field(ge=-65536, le=65536)]
MAX_PIXELS = 40_000_000


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_max_length=8192)


class Pose(Contract):
    mesh: Asset
    source: Asset
    mode: Literal["relief", "pbr"]
    front: tuple[float, float] = (0, 0)
    yaw: float
    pitch: float
    # Cropped rectangle in the square orthographic render, in normalized coordinates.
    frame: tuple[float, float, float, float]

    @model_validator(mode="after")
    def check_frame(self):
        x, y, w, h = self.frame
        if min(x, y) < 0 or min(w, h) < 1 / 16384 or max(x + w, y + h) > 1.00001:
            raise ValueError("Invalid 3D framing.")
        return self


class Layer(Contract):
    id: Key
    kind: Literal["image", "text", "solid"]
    name: str = Field(max_length=128)
    asset: Asset | None = None
    resize_method: str = Field(default="", max_length=128)
    mask: Asset | None = None
    isolated: bool = False
    smart_edges: bool = False
    pose: Pose | None = None
    group: Key | None = None
    x: Offset
    y: Offset
    w: float = Field(gt=0, le=65536)
    h: float = Field(gt=0, le=65536)
    rotation: float = 0
    flipX: bool = False
    flipY: bool = False
    opacity: float = Field(default=1, ge=0, le=1)
    blend: Literal["source-over", "multiply", "screen", "overlay", "soft-light", "darken", "lighten", "difference"] = "source-over"
    visible: bool = True
    locked: bool = False
    text: str = Field(default="", max_length=2048)
    font: Literal["Arial", "Georgia", "Verdana", "Impact", "Courier New", "Trebuchet MS"] = "Arial"
    bold: bool = True
    align: Literal["left", "center", "right"] = "center"
    color: Color = "#ffffff"
    brightness: float = Field(default=100, ge=0, le=200)
    contrast: float = Field(default=100, ge=0, le=200)
    saturation: float = Field(default=100, ge=0, le=200)
    warmth: float = Field(default=0, ge=-100, le=100)
    shadow: float = Field(default=0, ge=0, le=100)
    recipe: Key | None = None


class SuggestionProgress(Contract):
    applied: list[Annotated[int, Field(ge=0, lt=16)]] = Field(max_length=16)
    targets: dict[Key, list[Key]] = Field(default_factory=dict, max_length=16)


class Document(Contract):
    title: str = Field(max_length=100)
    width: Dimension
    height: Dimension
    layers: list[Layer] = Field(max_length=160)
    # Progress travels with the edit through save, undo and version restoration.
    suggestions: dict[Key, SuggestionProgress] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_layers(self):
        if self.width * self.height > MAX_PIXELS:
            raise ValueError("The canvas is limited to 40 megapixels.")
        if len({l.id for l in self.layers}) != len(self.layers):
            raise ValueError("Duplicate layer ID.")
        if any((l.kind == "image") != bool(l.asset) for l in self.layers):
            raise ValueError("An image layer needs an asset.")
        if any(l.pose and l.kind != "image" for l in self.layers):
            raise ValueError("A 3D object needs a rendered image.")
        return self


class Conflict(ValueError):
    pass


def uid():
    return uuid4().hex


def write_json(path, data):
    tmp = path.with_suffix("." + uid() + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    if not path.is_file():
        raise ValueError("That project or saved version is no longer available.")
    return json.loads(path.read_text(encoding="utf-8"))


def read_image(source):
    try:
        with Image.open(source, formats=("JPEG", "PNG", "WEBP", "BMP", "GIF", "TIFF", "AVIF")) as img:
            if img.width * img.height > MAX_PIXELS or max(img.size) > 16384:
                raise ValueError("Use an image within 40 megapixels and 16,384 px per side.")
            return ImageOps.exif_transpose(img).convert("RGBA")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Cannot open this image. Try PNG, JPEG or WebP.") from error


class Store:
    def __init__(self, root, client=None):
        self.root = Path(root)
        self.client = client
        self.assets = self.root / "assets"
        self.assets.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def workspace(self, client, project):
        title = self.get(project)["doc"]["title"].strip() or "Untitled"
        return client.ensure_workspace(title, self.folder(project) / "media", rename=True)

    def asset(self, key):
        if not key or not re.fullmatch("[a-f0-9]{64}", key) or not (path := self.assets / (key + ".png")).is_file():
            raise ValueError("Missing image asset.")
        return path

    def resize_key(self, source, method):
        # A step always doubles one immutable source. The next step is keyed
        # by this one's output so different objects and processors never mix.
        key = hashlib.sha256(f"{source}/{method}".encode()).hexdigest()
        return self.assets / (key + ".resize")

    def mesh(self, key):
        if not re.fullmatch("[a-f0-9]{64}", key) or not (path := self.assets / (key + ".glb")).is_file():
            raise ValueError("Missing 3D object.")
        return path

    def put_mesh(self, data):
        # Both the local relief and FLiTo embed geometry and textures in a single GLB.
        if not 28 <= len(data) <= 96 * 1024**2:
            raise ValueError("Invalid 3D object size.")
        magic, version, length, size, kind = struct.unpack_from("<4sIII4s", data)
        if (magic, version, length, kind) != (b"glTF", 2, len(data), b"JSON") or size > min(len(data) - 28, 4_000_000):
            raise ValueError("Invalid GLB header.")
        info = json.loads(data[20:20 + size])
        binary, kind = struct.unpack_from("<I4s", data, 20 + size)
        if kind != b"BIN\0" or binary + size + 28 > length or not isinstance(info, dict) or not info.get("meshes"):
            raise ValueError("Invalid GLB geometry.")
        for field in ("buffers", "images"):
            items = info.get(field)
            if not isinstance(items, list) or not items or any(not isinstance(item, dict) or "uri" in item for item in items):
                raise ValueError("Use a GLB with embedded geometry and textures.")
        key = hashlib.sha256(data).hexdigest()
        with self.lock:
            path = self.assets / (key + ".glb")
            if not path.exists():
                tmp = self.assets / (uid() + ".tmp")
                try:
                    tmp.write_bytes(data)
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        return key

    def put(self, image):
        if image.width * image.height > MAX_PIXELS or max(image.size) > 16384:
            raise ValueError("Image exceeds the canvas limits.")
        # Hash the normalized file, without retaining source metadata or EXIF location.
        tmp = self.assets / (uid() + ".tmp")
        try:
            image.save(tmp, format="PNG", compress_level=2)
            with tmp.open("rb") as f:
                digest = hashlib.sha256()
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
                key = digest.hexdigest()
            with self.lock:
                target = self.assets / (key + ".png")
                if not target.exists():
                    tmp.replace(target)
            return {"asset": key, "width": image.width, "height": image.height}
        finally:
            tmp.unlink(missing_ok=True)

    def fragment(self, image):
        """Tight editable bounds, with the original frame for exact placement."""
        bounds = image.getbbox()
        crop = bounds and bounds != (0, 0, *image.size)
        part = image.crop(bounds) if crop else image
        if part.mode == "RGBA" and part.getchannel("A").getextrema()[0] == 0:
            # Don't carry the original photograph in the cutout's invisible RGB.
            if not crop:
                part = part.copy()
            part.paste((0, 0, 0, 0), (0, 0, *part.size), part.getchannel("A").point(lambda a: 0 if a else 255))
        item = self.put(part)
        if crop:
            item["frame"] = [*image.size, *bounds[:2]]
        return item

    def folder(self, project):
        if not re.fullmatch("[a-f0-9]{32}", project):
            raise ValueError("Invalid project ID.")
        return self.root / project

    def get(self, project):
        with self.lock:
            return read_json(self.folder(project) / "current.json")

    def index(self):
        with self.lock:
            items = [read_json(p) for p in self.root.glob("*/current.json")]
        return sorted([{"id": d["id"], "revision": d["revision"], "title": d["doc"]["title"],
                        "updated": d["updated"], "count": len(d["doc"]["layers"])} for d in items],
                      key=lambda d: d["updated"], reverse=True)

    def delete(self, project, revision):
        # A project owns its description, versions and takes. PNGs and meshes
        # are immutable and can still be in use by copies and other projects.
        with self.lock:
            if self.get(project)["revision"] != revision:
                raise Conflict("This project changed. Reload it before deleting.")
            trash = self.root / ".trash"
            trash.mkdir(exist_ok=True)
            self.folder(project).rename(trash / project)

    def save(self, project, revision, doc, version=""):
        for layer in doc.layers:
            if layer.pose:
                self.mesh(layer.pose.mesh)
                self.asset(layer.pose.source)
            for asset in (layer.asset, layer.mask):
                if asset:
                    self.asset(asset)
        with self.lock:
            register = not project
            if not project:
                # Copies and imported archives have their own task history.
                doc = doc.model_copy(update={"suggestions": {}})
                project = uid()
                self.folder(project).mkdir()
                versions = []
                revision = 0
            else:
                if not (self.folder(project) / "current.json").is_file():
                    raise Conflict("This project was deleted. Save a copy to keep your changes.")
                current = self.get(project)
                register = current["doc"]["title"] != doc.title
                if revision != current["revision"]:
                    raise Conflict("Edited in another tab. Save a copy to keep your draft, or reload the latest version.")
                versions = current["versions"]
            data = doc.model_dump()
            now = int(time.time() * 1000)
            if version:
                key = uid()
                write_json(self.folder(project) / (key + ".json"), data)
                versions.append({"id": key, "name": version, "updated": now})
            result = dict(id=project, revision=revision + 1, updated=now, doc=data, versions=versions)
            write_json(self.folder(project) / "current.json", result)
        # The workspace manager can call back into the store. Never hold the
        # document lock while publishing a new workspace or renaming one.
        if register and self.client:
            self.workspace(self.client(), project)
        return result
