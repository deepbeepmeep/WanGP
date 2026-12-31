# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Walkable paths and camera clearance in the viewer's Y-up coordinates."""
import math

import numpy as np


def _point(values):
    if len(values) != 3 or not all(math.isfinite(x) for x in values):
        raise ValueError("Invalid walk position")
    return list(values)


def _size(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid walk distance")
    return float(value)


def _height(world, origin, distance):
    # Older captures have no depth map. Use the median under the camera,
    # sampling the mapped scene with bounded scratch even for large archives.
    rows = world.root.rows()
    stride = max(1, len(rows) // 262144)
    sample = rows[::stride]
    x, y, z = (sample[:, :3] - np.asarray(origin, dtype=np.float32)).T
    floor = (y < 0) & (x*x + z*z < (.15*y)**2) & (sample[:, 9] >= world.surface_logit)
    if world.sky is not None:
        floor &= ~world.sky[::stride]
    # A capture looking only forward may not contain the ground.
    return float(np.median(-y[floor])) if floor.sum() >= 5 else .3 * distance


def _ground(world, origin, height):
    """Find continuous floor coverage, without extending over the sky or distant, sparse geometry."""
    import cv2

    # Use the same physical scale for near and far cells. Sample density
    # then falls off where a distant view has too little floor detail.
    cell, half = .15 * height, 64
    side = 2 * half + 1
    rows = world.root.rows()
    density = np.zeros(side * side, dtype=np.int32)
    for start in range(0, len(rows), 131072):
        part = slice(start, start + 131072)
        chunk = rows[part]
        below = origin[1] - chunk[:, 1]
        keep = (below >= .65 * height) & (below <= 1.35 * height) & (chunk[:, 9] >= world.surface_logit)
        if world.sky is not None:
            keep &= ~world.sky[part]
        x, z = np.floor((chunk[keep, :3:2] - origin[::2]) / cell + .5).T
        inside = (np.abs(x) <= half) & (np.abs(z) <= half)
        keys = (z[inside] + half) * side + x[inside] + half
        density += np.bincount(keys.astype(np.intp), minlength=density.size)
    density = density.reshape(side, side)
    # Reference the density one camera height away, avoiding the oversampled
    # pole directly under a panorama. Close small holes and inset the rim.
    z, x = np.ogrid[-half:half+1, -half:half+1]
    r2 = x*x + z*z
    near = density[(r2 >= 25) & (r2 <= 64)]
    floor = (density >= max(3, np.median(near) * .04)).astype(np.uint8)
    floor = cv2.morphologyEx(floor, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    floor = cv2.erode(floor, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if not floor[half, half]:
        return None
    _, labels = cv2.connectedComponents(floor, connectivity=4)
    connected = labels == labels[half, half]
    # A small symmetric bitmap shared verbatim by the browser and scripted moves.
    extent = int(np.abs(np.argwhere(connected) - half).max())
    bounds = slice(half - extent, half + extent + 1)
    mask = connected[bounds, bounds].astype(np.uint8) + ord('0')
    return dict(cell=cell, height=height, rows=[row.tobytes().decode("ascii") for row in mask])


def walk_rules(options, world, distance):
    """Resolve optional model rules once, independently of the last saved camera."""
    origin = _point(options["origin"])
    rules = {"origin": origin}
    if "radius" in options:
        rules["radius"] = _size(options["radius"])
        paths = options.get("paths", [])
        if paths:
            if len(paths) > 256:
                raise ValueError("Too many walk paths")
            rules["paths"] = [[_point(a), _point(b)] for a, b in paths]
            rules["path_radius"] = _size(options["path_radius"])
    if "body" in options or options.get("ground"):
        height = options.get("height")
        if height is None:
            height = _height(world, origin, distance)
        height = _size(height)
    if options.get("ground") and "radius" in rules:
        rules["ground"] = _ground(world, origin, height)
    if "body" in options:
        for key in ("body", "head", "drop"):
            rules[key] = _size(options[key] * height)
    return rules


def solid_cells(page, rules, *, sky=None, surface_logit=0.):
    """Sparse occupied cells shared by scripted cameras and the browser.

    The keys pack three signed coordinates into exact 48-bit integers. Float64
    allows a JS Set to read them directly. Ignore isolated floaters, sky and
    translucent helper samples. Never modify the mapped scene.
    """
    rows = page.rows()
    origin = np.asarray(rules["origin"], dtype=np.float64)
    keys = []
    for start in range(0, len(rows), 131072):
        part = slice(start, start + 131072)
        chunk = rows[part]
        keep = chunk[:, 9] >= surface_logit
        if sky is not None:
            keep &= ~sky[part]
        xyz = np.floor((chunk[keep, :3] - origin) / rules["body"] + .5)
        x, y, z = xyz[(np.abs(xyz) < 32768).all(axis=1)].T
        keys.append((x * 65536 + y) * 65536 + z)
    values, counts = np.unique(np.concatenate(keys), return_counts=True)
    return values[counts >= 3].astype("<f8")


class Walk:
    """Stop a scripted camera on the first contact along a straight segment."""
    def __init__(self, world, options, distance):
        rules = walk_rules(options, world, distance)
        self.origin = rules["origin"]
        self.radius = rules.get("radius", math.inf)
        self.ground = rules.get("ground")
        self.cell = rules.get("body", math.inf)
        self.paths = []
        for a, b in rules.get("paths", []):
            axis = np.subtract(b, a)
            self.paths.append((np.asarray(a), axis, float(axis @ axis), rules["path_radius"]))
        self.stride = min(self.radius / 4, rules.get("path_radius", math.inf) / 4, self.cell / 2)
        if self.ground:
            self.stride = min(self.stride, self.ground["cell"] / 2)
        self.grid = set()
        if "body" in rules:
            self.head = rules["head"] / self.cell
            self.drop = rules["drop"] / self.cell
            self.grid.update(solid_cells(world.root, rules, sky=world.sky, surface_logit=world.surface_logit))
            for page in world.pages:
                self.grid.update(solid_cells(page, rules))

    def contains(self, point):
        if math.dist(point, self.origin) <= self.radius:
            return True
        if self.ground and abs(point[1] - self.origin[1]) <= self.ground["height"] * .5:
            rows, cell = self.ground["rows"], self.ground["cell"]
            x, z = (math.floor((point[i] - self.origin[i]) / cell + .5) + len(rows)//2 for i in (0, 2))
            if 0 <= x < len(rows) and 0 <= z < len(rows) and rows[z][x] == "1":
                return True
        for a, axis, length_sq, width in self.paths:
            t = min(1., max(0., float((point - a) @ axis) / length_sq)) if length_sq else 0.
            if math.dist(point, a + axis * t) <= width:
                return True
        return False

    def clear(self, point):
        if not self.contains(point):
            return False
        if not self.grid:
            return True
        x, y, z = ((p - a) / self.cell for p, a in zip(point, self.origin))
        r = max(1., self.head) + .5
        for i in range(math.ceil(x-r), math.floor(x+r)+1):
            for k in range(math.ceil(z-r), math.floor(z+r)+1):
                radial = max(0., abs(x-i)-.5)**2 + max(0., abs(z-k)-.5)**2
                if radial > max(1., self.head**2):
                    continue
                limit = math.sqrt(max(0., self.head**2 - radial)) + .5
                below = max(limit, self.drop + .5) if radial <= 1 else limit
                for j in range(math.ceil(y-below), math.floor(y+limit)+1):
                    if (i * 65536 + j) * 65536 + k in self.grid:
                        return False
        return True

    def stop(self, start, end):
        delta = np.subtract(end, start)
        steps = max(1, math.ceil(math.dist(start, end) / self.stride))
        for i in range(1, steps+1):
            if self.clear(start + delta * (i / steps)):
                continue
            low, high = (i-1) / steps, i / steps
            for _ in range(9):
                mid = (low + high) / 2
                if self.clear(start + delta * mid):
                    low = mid
                else:
                    high = mid
            return (start + delta * low).tolist()
        return end
