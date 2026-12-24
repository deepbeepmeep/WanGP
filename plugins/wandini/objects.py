# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Direct object picking and textured relief. All geometry and image work here runs on CPU."""
from __future__ import annotations

from PIL import Image, ImageChops

from .store import read_image


def automatic_repair(mask):
    """Use the same first choice in the selection hint and the repair job."""
    # A large foreground often casts shadows outside the SAM silhouette.
    area = sum(mask.histogram()[128:]) / (mask.width * mask.height)
    return "ming" if area >= .18 else "turbo"


def pick(store, request):
    """Extract original pixels once. Rebuilding the background is a separate model task."""
    image = read_image(store.asset(request.asset))
    mask = read_image(store.asset(request.mask)).convert("L")
    if mask.size != image.size:
        raise ValueError("The mask must match the source image.")
    alpha = ImageChops.multiply(image.getchannel("A"), mask)
    if not alpha.getbbox():
        raise ValueError("Click a visible part of the subject.")
    image.putalpha(alpha)
    return dict(store.fragment(image), auto_repair=automatic_repair(mask))


def extract_instances(store, image, masks, *, excluded=(), union_only=False):
    """Keep excluded subjects intact, then assign overlaps in selection order."""
    def load_mask(key):
        mask = read_image(store.asset(key)).convert("L")
        if mask.size != image.size:
            raise ValueError("The mask must match the source image.")
        return mask

    protected = None
    for key in dict.fromkeys(excluded):
        mask = load_mask(key)
        protected = mask if protected is None else ImageChops.lighter(protected, mask)
    union = Image.new("L", image.size)
    items = []
    for key in dict.fromkeys(masks):
        mask = load_mask(key)
        if protected is not None:
            mask = ImageChops.subtract(mask, protected)
        if not union_only:
            free = ImageChops.subtract(mask, union)
            if box := free.getbbox():
                cut = image.crop(box)
                cut.putalpha(ImageChops.multiply(cut.getchannel("A"), free.crop(box)))
                if cut.getbbox():
                    part = store.fragment(cut)
                    dx, dy = part.get("frame", (0, 0, 0, 0))[2:]
                    items.append(dict(part, frame=[*image.size, box[0]+dx, box[1]+dy]))
        union = ImageChops.lighter(union, mask)
    if not union.getbbox() or (not union_only and not items):
        raise ValueError("No visible objects in these masks.")
    result = {"mask": store.put(union)["asset"], "items": items}
    if protected is not None and not union_only:
        result["protect"] = store.put(protected)["asset"]
    return result


def relief(image):
    """Inflate both sides of the silhouette, sharing the rim. Project the same photo on each side."""
    import cv2
    import numpy as np
    import torch
    from shared.mesh3d import Mesh, mesh_to_glb

    if not image.getbbox():
        raise ValueError("Choose a visible object.")
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    scale = 160 / max(image.size)
    w, h = (max(3, round(n * scale)) for n in image.size)
    alpha = np.asarray(image.getchannel("A").resize((w, h), Image.Resampling.BILINEAR))
    inside = np.pad((alpha > 145).astype(np.uint8), 1)
    if not inside.any():
        raise ValueError("Choose a more opaque object.")
    depth = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    radius = depth.max()
    z = np.sqrt(depth * (2 * radius - depth)) * .43
    z = cv2.GaussianBlur(z, (9, 9), 2) * inside
    y, x = np.indices(inside.shape, dtype=np.float32)
    uv = np.stack([(x - .5) / w, (y - .5) / h], axis=-1).clip(0, 1)
    xyz = np.stack([x - (w + 1) / 2, (h + 1) / 2 - y, z], axis=-1) / max(w, h)

    front = np.arange(inside.size).reshape(inside.shape)
    back = front.copy()
    back[inside > 0] = front.size + np.arange(int(inside.sum()))
    vertices = np.concatenate((xyz.reshape(-1, 3), xyz[inside > 0] * [1, 1, -1]))
    coords = np.concatenate((uv.reshape(-1, 2), uv[inside > 0]))

    def triangles(grid):
        a, b, c, d = (v.ravel() for v in (grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]))
        return np.vstack((np.stack((a, b, c), 1), np.stack((a, c, d), 1)))
    front_faces = triangles(front)
    keep = inside.ravel()[front_faces].any(axis=1)
    front_faces = front_faces[keep]
    # Relax only the shared outline to remove steps from the pixel grid. Keep interior UVs fixed.
    edge = front_faces[inside.ravel()[front_faces].sum(axis=1) == 1]
    pairs = edge[inside.ravel()[edge] == 0].reshape(-1, 2)
    if len(pairs):
        i, j = np.vstack((pairs, pairs[:, ::-1])).T
        rim, counts = np.unique(i, return_counts=True)
        neighbors = np.zeros_like(vertices)
        for _ in range(4):
            neighbors[rim] = 0
            np.add.at(neighbors, i, vertices[j])
            vertices[rim] = (vertices[rim] + neighbors[rim] / counts[:, None]) * .5
    faces = np.vstack((front_faces, triangles(back)[keep, ::-1]))
    used, indices = np.unique(faces.ravel(), return_inverse=True)
    # The geometry already defines the outline. Extend the nearest opaque texel across
    # the rim so oblique views cannot see through the original feathered alpha.
    texture = np.array(image.convert("RGB"))
    outside = (np.asarray(image.getchannel("A")) < 180).astype(np.uint8)
    if outside.any() and not outside.all():
        _, labels = cv2.distanceTransformWithLabels(outside, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        texture[outside > 0] = texture[outside == 0][labels[outside > 0] - 1]
    mesh = Mesh(torch.from_numpy(vertices[used].astype(np.float32)), torch.from_numpy(indices.reshape(-1, 3).astype(np.int64)),
                uvs=torch.from_numpy(coords[used]), base_color=torch.from_numpy(texture))
    return mesh_to_glb(mesh)


def match_view(path, image):
    """Find the initial view of a textured mesh from the source silhouette and visible colors."""
    import cv2
    import numpy as np
    from shared.mesh3d import glb_to_mesh

    mesh = glb_to_mesh(str(path), device="cpu")
    if mesh.uvs is None or mesh.base_color is None:
        raise ValueError("The chosen template must return a GLB with UVs and a color texture.")
    # Use a small orthographic depth buffer. The full GLB stays untouched for download.
    side = 64
    image = image.crop(image.getbbox())
    pixels = np.asarray(image.resize((side, side), Image.Resampling.BILINEAR))
    mask = pixels[:, :, 3] > 127
    rgb = pixels[:, :, :3].astype(np.float32)
    ratio = image.width / image.height
    vertices = mesh.vertices.numpy()
    if not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Invalid 3D geometry. Try another object.")
    texture = mesh.base_color.numpy()
    u, v = (mesh.uvs.numpy().clip(0, 1) * (np.array(texture.shape[1::-1]) - 1)).round().astype(int).T
    colors = texture[v, u, :3].astype(np.float32)
    # Aim across the object instead of assuming that the GLB's +Z axis faces the input camera.
    x, y, z = vertices.T.copy()
    kernel = np.ones((3, 3), np.uint8)

    def score(yaw, pitch):
        a, b = np.radians([yaw, pitch])
        horizontal = np.cos(a) * x + np.sin(a) * z
        depth = np.cos(a) * z - np.sin(a) * x
        vertical = np.cos(b) * y - np.sin(b) * depth
        depth = np.sin(b) * y + np.cos(b) * depth
        w, h = np.ptp(horizontal), np.ptp(vertical)
        if min(w, h) <= 1e-8:
            return float("inf")
        i = ((horizontal - horizontal.min()) * ((side - 1) / w)).round().astype(int)
        j = ((vertical.max() - vertical) * ((side - 1) / h)).round().astype(int)
        front = np.full(mask.shape, -np.inf)
        np.maximum.at(front, (j, i), depth)
        visible = front[j, i] == depth
        covered = cv2.morphologyEx(np.isfinite(front).astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
        overlap = (covered & mask).sum() / max(1, (covered | mask).sum())
        samples = visible & mask[j, i]
        delta = np.abs(rgb[j[samples], i[samples]] - colors[samples]).mean() if samples.any() else 255
        return 1 - overlap + .4 * abs(np.log(w / h / ratio)) + delta / 510

    coarse = [(yaw, pitch) for yaw in range(-180, 180, 15) for pitch in (-30, 0, 30)]
    yaw, pitch = min(coarse, key=lambda a: score(*a))
    fine = [(yaw + i, pitch + j) for i in (-8, 0, 8) for j in (-16, -8, 0, 8, 16)]
    return min(fine, key=lambda a: score(*a))
