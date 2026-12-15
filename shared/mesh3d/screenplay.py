# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""3D screenplays: a film described as data (sets, a cast of figures and objects, shots with their blocking, camera and cuts) and
rendered as mock-up clips: flat-coloured pawns and grey blocks on a faintly gridded floor, for video models that follow a guide
video. The stand-ins mark places, facings and paths and never act: a model copies whatever motion a mock-up shows. One document gives the clips, the parts a model renders one by one (shots packed up to its window, lengths on its grid), the
sentences that describe each shot's camera and blocking, a contact sheet and the checks of what the camera really sees.

Map coordinates, in metres: [x, y] or [x, y, altitude], x to the right and y away from the default front camera (the stage seen from
its audience); internally x, altitude, -y (the renderer's +Z comes to the camera). Angles in degrees, times in seconds from the shot's start."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from .raster import rasterize
from .render import look_at, perspective

FPS = 24
PALETTE = {"red": (0.86, 0.16, 0.14), "blue": (0.13, 0.33, 0.85), "green": (0.14, 0.62, 0.24), "yellow": (0.95, 0.80, 0.10), "orange": (0.96, 0.50, 0.08),
           "purple": (0.55, 0.22, 0.75), "pink": (0.95, 0.42, 0.66), "cyan": (0.10, 0.72, 0.80), "brown": (0.48, 0.30, 0.16), "white": (0.93, 0.93, 0.93),
           "black": (0.10, 0.10, 0.11), "grey": (0.55, 0.55, 0.57), "gray": (0.55, 0.55, 0.57), "tan": (0.76, 0.64, 0.46), "teal": (0.05, 0.50, 0.48)}
FIGURE_COLORS = ("red", "blue", "green", "orange", "purple", "cyan", "pink", "yellow")
PEOPLE = {"person": 1.74, "man": 1.80, "woman": 1.67, "teen": 1.58, "child": 1.20, "robot": 1.75, "giant": 2.60}
ANIMALS = {"animal": 0.60, "dog": 0.55, "cat": 0.28, "horse": 1.55, "cow": 1.35, "wolf": 0.75, "lion": 1.05, "bear": 1.25}
VEHICLES = {"car": (1.8, 1.45, 4.3), "van": (2.0, 2.2, 5.2), "truck": (2.5, 3.2, 8.0), "bus": (2.5, 3.1, 11.0), "motorbike": (0.75, 1.15, 2.1), "bicycle": (0.55, 1.05, 1.8)}
SHAPES = ("box", "sphere", "cylinder", "cone", "tree")
KINDS = (*PEOPLE, *ANIMALS, *VEHICLES, *SHAPES)
FRAMES = {"wide": (0.0, 1.0, 2.3, 28), "full": (0.0, 1.0, 1.3, 35), "medium": (0.46, 1.03, 1.2, 50), "close": (0.78, 1.03, 1.3, 85), "over_shoulder": (0.55, 1.03, 1.25, 50)}  # the span of a subject's height the frame holds, its margin, the lens in mm
SIDES = {"front": 0, "front_left": 40, "left": 90, "back_left": 140, "back": 180, "back_right": -140, "right": -90, "front_right": -40}
HEIGHTS = ("eye", "low", "high", "top", "ground")
TURNS = (0, 25, -25, 50, -50, 75, -75, 100, -100, 130, -130, 160, -160, 180)  # the sides tried, in degrees from the one asked for, when it does not show the subjects
CAMERA_MOVES = ("static", "push_in", "pull_out", "pan", "track", "orbit_left", "orbit_right", "crane_up", "crane_down", "handheld")
MOVES = {"walk": 1.4, "run": 4.2, "drive": 9.0, "fly": 6.0, "slide": 2.0, "jump": 2.5}  # how an actor travels, with the speed above which the check asks for another one or more time
POSES = ("stand", "sit", "sit_ground", "crouch", "kneel", "lie", "wave", "point", "cheer", "carry", "talk", "pick_up", "dance", "fight", "bow", "look_around", "work", "drink")
LIGHT = (-0.38, 0.86, 0.34)  # towards the light, in world axes
WORD_S = 0.4  # the time a spoken word takes
PERSON_PROXY = "pawn"  # what a prompt calls a person's stand-in
SHOWN = 0.0003  # the share of the picture from which a stand-in counts as shown


class ScreenplayError(ValueError):
    """A screenplay that cannot be staged: the message names the entry and what it may hold."""


# ---------------------------------------------------------------------------------------------------------------- geometry
def _rx(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=np.float64)


def _ry(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=np.float64)


def _rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)


def _tr(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def _box(size, center=(0.0, 0.0, 0.0)):
    """Triangles [12, 3, 3] of a box, wound counter-clockwise seen from outside."""
    sx, sy, sz = (value / 2 for value in size)
    c = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)]) + np.asarray(center)
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return np.array([c[[q[i] for i in order]] for q in quads for order in ((0, 1, 2), (0, 2, 3))])


def _cylinder(radius, height, sides=12, axis="y", top=1.0):
    """A cylinder (or a cone with top=0) centred on the origin, along axis."""
    angles = [2 * math.pi * i / sides for i in range(sides + 1)]
    ring = lambda r, y: [np.array([r * math.sin(a), y, r * math.cos(a)]) for a in angles]
    low, high, tris = ring(radius, -height / 2), ring(radius * top, height / 2), []
    for i in range(sides):
        tris += [[low[i], low[i + 1], high[i + 1]], [low[i], high[i + 1], high[i]], [np.array([0, -height / 2, 0]), low[i + 1], low[i]], [np.array([0, height / 2, 0]), high[i], high[i + 1]]]
    tris = np.array(tris)
    return tris if axis == "y" else tris[..., [1, 0, 2]] * np.array([-1, 1, 1]) if axis == "x" else tris[..., [0, 2, 1]] * np.array([1, 1, -1])


def _sphere(radius, rings=6, sides=12):
    tris, point = [], lambda i, j: radius * np.array([math.sin(math.pi * i / rings) * math.sin(2 * math.pi * j / sides), math.cos(math.pi * i / rings), math.sin(math.pi * i / rings) * math.cos(2 * math.pi * j / sides)])
    for i in range(rings):
        for j in range(sides):
            a, b, c, d = point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1)
            tris += ([[a, b, c]] if i < rings - 1 else []) + ([[a, c, d]] if i else [])
    return np.array(tris)


def _shape(kind, size):
    """Triangles of a prop standing on the ground: size [width, height, depth], or one number for all three."""
    w, h, d = (float(size),) * 3 if isinstance(size, (int, float)) else (float(value) for value in size)
    if kind == "sphere":
        return _sphere(w / 2) * np.array([1, h / w, d / w]) + np.array([0, h / 2, 0])
    if kind == "tree":  # a trunk under a round crown: a plain cylinder comes out as a pillar
        trunk = _cylinder(0.07 * w, 0.5 * h, sides=8) + np.array([0, 0.25 * h, 0])
        crown = _sphere(w / 2, rings=5, sides=10) * np.array([1, 0.6 * h / w, d / w]) + np.array([0, 0.7 * h, 0])
        return np.concatenate([trunk, crown])
    if kind in ("cylinder", "cone"):
        return _cylinder(w / 2, h, top=0.0 if kind == "cone" else 1.0) * np.array([1, 1, d / w]) + np.array([0, h / 2, 0])
    return _box((w, h, d), (0, h / 2, 0))


@dataclass
class Body:
    """A rigid or jointed thing: its pieces (triangles in their joint's frame, a tint of the body's colour) and its joints."""
    pieces: list  # (name, parent, pivot in the parent's frame, triangles, tint)
    height: float
    radius: float  # of its footprint

    def matrices(self, root, pose):
        """The world matrix of each piece, for a root matrix and a pose {piece: (rx, ry, rz)}."""
        frames, out = {"root": root}, []
        for name, parent, pivot, _, _ in self.pieces:
            rx, ry, rz = pose.get(name, (0.0, 0.0, 0.0))
            matrix = frames[parent] @ _tr(*pivot)
            if rx or ry or rz:
                matrix = matrix @ _ry(ry) @ _rz(rz) @ _rx(rx)
            frames[name] = matrix
            out.append(matrix)
        return out


def _person(h):
    """A pawn with a person's proportions (a framing is read from them): a flat-sided body as wide as shoulders, a mark on its chest and
    a head with a nose, which say where it stands and where it faces. It has no limbs: a video model copies the motion of whatever a
    mock-up shows, and a jointed figure gives its people a puppet's walk."""
    hip, wide, deep, head = 0.53 * h, 0.13 * h, 0.08 * h, 0.065 * h
    body = _cylinder(1.0, 0.82 * h, sides=14) * np.array([wide, 1, deep]) + np.array([0, 0.41 * h - hip, 0])
    return Body([("pelvis", "root", (0, hip, 0), body, 1.0),
                 ("chest", "pelvis", (0, 0.64 * h - hip, deep), _box((0.12 * h, 0.14 * h, 0.02 * h)), 0.6),
                 ("skull", "pelvis", (0, 0.835 * h + head - hip, 0), _sphere(head, rings=6, sides=12), 1.45),
                 ("nose", "skull", (0, 0, head), _box((0.03 * h, 0.03 * h, 0.04 * h), (0, 0, 0.015 * h)), 0.45)], h, 0.2 * h)


def _animal(h):
    length, pieces = 1.15 * h, []
    add = lambda name, parent, pivot, size, center, tint: pieces.append((name, parent, pivot, _box(size, center), tint))
    add("pelvis", "root", (0, 0.5 * h, 0), (0.34 * h, 0.36 * h, length), (0, 0.18 * h, 0), 1.0)
    add("head", "pelvis", (0, 0.30 * h, 0.5 * length), (0.24 * h, 0.26 * h, 0.34 * h), (0, 0.10 * h, 0.14 * h), 1.3)
    add("nose", "head", (0, 0.06 * h, 0.31 * h), (0.10 * h, 0.09 * h, 0.08 * h), (0, 0, 0.04 * h), 0.45)
    add("tail", "pelvis", (0, 0.30 * h, -0.5 * length), (0.06 * h, 0.06 * h, 0.34 * h), (0, 0, -0.17 * h), 0.8)
    for name, x, z in (("l_arm", 1, 1), ("r_arm", -1, 1), ("l_thigh", 1, -1), ("r_thigh", -1, -1)):
        add(name, "pelvis", (x * 0.12 * h, 0, z * 0.42 * length), (0.10 * h, 0.5 * h, 0.10 * h), (0, -0.25 * h, 0), 0.8)
    return Body(pieces, 0.9 * h, 0.45 * length)


def _vehicle(kind, scale):
    w, h, l = (value * scale for value in VEHICLES[kind])
    r, pieces = 0.23 * min(h, 1.5), []
    if kind in ("motorbike", "bicycle"):
        pieces.append(("pelvis", "root", (0, 0, 0), _box((0.12 * w, 0.35 * h, 0.7 * l), (0, 0.55 * h, 0)), 1.0))
        pieces.append(("head", "pelvis", (0, 0, 0), _box((w, 0.06 * h, 0.06 * l), (0, 0.9 * h, 0.3 * l)), 0.6))
        wheels = [(0, 0.36 * l), (0, -0.36 * l)]
        r = 0.3 * h
    else:
        pieces.append(("pelvis", "root", (0, 0, 0), _box((w, 0.42 * h, l), (0, r + 0.21 * h, 0)), 1.0))
        pieces.append(("head", "pelvis", (0, 0, 0), _box((0.92 * w, 0.42 * h, 0.52 * l), (0, r + 0.63 * h, -0.06 * l)), 1.3))
        pieces.append(("nose", "pelvis", (0, 0, 0), _box((0.8 * w, 0.10 * h, 0.04 * l), (0, r + 0.30 * h, 0.5 * l)), 0.45))  # the front
        wheels = [(x * 0.5 * w, z * 0.32 * l) for x in (-1, 1) for z in (-1, 1)]
    for index, (x, z) in enumerate(wheels):
        pieces.append((f"wheel{index}", "pelvis", (x, r, z), _cylinder(r, 0.22 * min(w, 1.2), sides=10, axis="x"), 0.3))
    return Body(pieces, h, 0.5 * l)


def _body(kind, size):
    if kind in PEOPLE:
        return _person(float(size or PEOPLE[kind]))
    if kind in ANIMALS:
        return _animal(float(size or ANIMALS[kind]))
    if kind in VEHICLES:
        return _vehicle(kind, float(size) if size else 1.0)
    tris = _shape(kind, size or 0.5)
    low, high = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    return Body([("pelvis", "root", (0, 0, 0), tris, 1.0)], float(high[1]), float(max(high[0] - low[0], high[2] - low[2]) / 2))


# ---------------------------------------------------------------------------------------------------------------- poses
DROPS = {"sit": 0.26, "sit_ground": 0.47, "crouch": 0.33, "kneel": 0.26, "lie": 0.46, "pick_up": 0.12, "bow": 0.1}  # how far a pose brings a person's hips down, as a share of the height


def _pose(name, kind):
    """Joint angles (rx, ry, rz per piece) and how far the hips come down (a share of the height) for a pose. A stand-in holds a pose
    and never plays it: steps, gestures and gaits are the film's."""
    if kind in ANIMALS:
        if name in ("sit", "sit_ground"):
            return {"pelvis": (-28, 0, 0), "l_thigh": (-60, 0, 0), "r_thigh": (-60, 0, 0), "l_arm": (28, 0, 0), "r_arm": (28, 0, 0)}, 0.18
        if name == "lie":
            return {"l_arm": (-80, 0, 0), "r_arm": (-80, 0, 0), "l_thigh": (80, 0, 0), "r_thigh": (80, 0, 0)}, 0.42
        return {}, 0.0
    return ({"pelvis": (-90, 0, 0)} if name == "lie" else {}, DROPS.get(name, 0.0)) if kind in PEOPLE else ({}, 0.0)


def _blend(a, b, alpha):
    return {key: tuple(x + (y - x) * alpha for x, y in zip(a.get(key, (0.0, 0.0, 0.0)), b.get(key, (0.0, 0.0, 0.0)))) for key in {*a, *b}}


# ---------------------------------------------------------------------------------------------------------------- the document
@dataclass
class Member:
    id: str
    kind: str
    color: tuple
    color_name: str
    body: Body
    name: str
    look: str = ""
    picture: str = ""
    voice: str = ""

    @property
    def proxy(self):
        """What stands in for it in the mock-up."""
        shape = PERSON_PROXY if self.kind in PEOPLE else "four-legged figure" if self.kind in ANIMALS else "vehicle block" if self.kind in VEHICLES else self.kind
        return f"the {self.color_name} {shape}"


@dataclass
class Shot:
    index: int
    set: str
    frames: int
    camera: dict
    start: dict
    moves: list
    action: str
    lines: list
    sound: str
    first: int = 0  # its first frame in its part
    part: int = 0
    notes: dict = field(default_factory=dict)  # what its staging gave: the camera and blocking sentences, the checks


@dataclass
class Screenplay:
    title: str
    size: tuple
    fps: int
    cast: dict
    sets: dict
    shots: list
    style: str
    music: str
    language: str = "English"
    part_s: float | None = None  # the longest part asked for, when the screenplay sets one


def _need(condition, message):
    if not condition:
        raise ScreenplayError(message)


def _color(value, default):
    value = default if value in (None, "") else value
    if isinstance(value, str) and value.lower() in PALETTE:
        return PALETTE[value.lower()], value.lower()
    if isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        return tuple(int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)), value
    raise ScreenplayError(f"Unknown color {value!r}: use {', '.join(PALETTE)} or #rrggbb.")


def _point(value, where):
    _need(isinstance(value, (list, tuple)) and len(value) in (2, 3) and all(isinstance(v, (int, float)) for v in value), f"{where}: a position is [x, y] or [x, y, altitude] in metres, or a name.")
    return np.array([float(value[0]), float(value[2]) if len(value) == 3 else 0.0, -float(value[1])])


def parse(doc: dict, fps: int = FPS) -> Screenplay:
    """Checks a screenplay document and fills its defaults. Raises ScreenplayError naming the first entry that cannot be staged."""
    _need(isinstance(doc, dict), "The screenplay is an object with cast, sets and shots.")
    size = tuple(int(v) for v in doc.get("size") or (832, 480))
    _need(len(size) == 2 and all(128 <= v <= 1920 and v % 16 == 0 for v in size), "size is [width, height], multiples of 16.")
    cast, used = {}, set()
    _need(isinstance(doc.get("cast"), list) and doc["cast"], "cast lists the figures and objects: [{id, kind, ...}].")
    for index, entry in enumerate(doc["cast"]):
        _need(isinstance(entry, dict) and re.fullmatch(r"[a-z][a-z0-9_]*", str(entry.get("id") or "")), f"cast[{index}]: id is a short lower-case name such as mara or red_car.")
        kind = str(entry.get("kind") or "person").lower()
        _need(kind in KINDS, f"cast {entry['id']}: kind is one of {', '.join(KINDS)}.")
        _need(entry["id"] not in cast, f"cast id {entry['id']} is used twice.")
        default = next((name for name in FIGURE_COLORS if name not in used), "grey")
        color, color_name = _color(entry.get("color"), default)
        used.add(color_name)
        size_value = entry.get("height") if kind in PEOPLE or kind in ANIMALS else entry.get("size")
        cast[entry["id"]] = Member(entry["id"], kind, color, color_name, _body(kind, size_value), str(entry.get("name") or entry["id"].replace("_", " ").title()), str(entry.get("look") or "").strip(),
                                   str(entry.get("picture") or "").strip(), str(entry.get("voice") or "").strip())
    sets = {}
    raw_sets = doc.get("sets") or {"main": {}}
    _need(isinstance(raw_sets, dict) and raw_sets, "sets maps a set name to {description, floor, walls, props, marks}.")
    for name, entry in raw_sets.items():
        entry = entry or {}
        floor = entry.get("floor") or [24, 24]
        _need(isinstance(floor, (list, tuple)) and len(floor) == 2 and all(2 <= float(v) <= 400 for v in floor), f"set {name}: floor is [width, depth] in metres.")
        props, marks = [], {}
        for index, prop in enumerate(entry.get("props") or []):
            _need(isinstance(prop, dict) and prop.get("at") is not None, f"set {name} props[{index}]: needs at.")
            shape = str(prop.get("shape") or "box").lower()
            _need(shape in SHAPES, f"set {name} props[{index}]: shape is one of {', '.join(SHAPES)}.")
            _need(str(prop.get("look") or "").strip(), f"set {name} props[{index}]: needs look, what the block really is (a wooden park bench, an old oak tree).")
            identifier = str(prop.get("id") or f"{name}_prop{index + 1}")
            _need(identifier not in cast and identifier not in marks, f"set {name}: prop id {identifier} is already a cast id or a mark.")
            color, _ = _color(prop.get("color"), "grey")
            tris = _shape(shape, prop.get("size") or 1.0)
            position = _point(prop["at"], f"set {name} prop {identifier}")
            props.append({"id": identifier, "tris": tris, "color": color, "at": position, "turn": float(prop.get("turn") or 0), "radius": float(np.abs(tris[..., [0, 2]]).max()), "height": float(tris[..., 1].max()),
                          "look": str(prop.get("look") or "").strip(), "shape": shape, "span": float(max(np.ptp(tris[..., 0]), np.ptp(tris[..., 2]))), "half": (float(np.abs(tris[..., 0]).max()), float(np.abs(tris[..., 2]).max()))})
            marks[identifier] = position
        for mark, value in (entry.get("marks") or {}).items():
            _need(mark not in cast, f"set {name}: mark {mark} has the name of a cast member.")
            marks[str(mark)] = _point(value, f"set {name} mark {mark}")
        sets[str(name)] = {"description": str(entry.get("description") or "").strip(), "floor": (float(floor[0]), float(floor[1])), "walls": bool(entry.get("walls")), "props": props, "marks": marks,
                           "picture": str(entry.get("picture") or "").strip(), "indoor": bool(entry.get("walls"))}
    shots = []
    _need(isinstance(doc.get("shots"), list) and doc["shots"], "shots lists the shots in order: [{duration_s, camera, start, moves, action}].")
    for index, entry in enumerate(doc["shots"]):
        where = f"shot {index + 1}"
        _need(isinstance(entry, dict), f"{where}: an object.")
        set_name = str(entry.get("set") or (shots[-1].set if shots else next(iter(sets))))
        _need(set_name in sets, f"{where}: unknown set {set_name}; the sets are {', '.join(sets)}.")
        duration = entry.get("duration_s")
        _need(isinstance(duration, (int, float)) and 1 <= duration <= 30, f"{where}: duration_s is between 1 and 30.")
        start = entry.get("start") or {}
        _need(isinstance(start, dict) and start, f"{where}: start names who is in the shot: {{id: {{at, facing, pose}}}}.")
        for who, state in start.items():
            _need(who in cast, f"{where} start: unknown cast id {who}; the cast is {', '.join(cast)}.")
            _need(state is None or isinstance(state, dict), f"{where} start {who}: an object {{at, facing, pose}}.")
            _need((state or {}).get("pose") in (None, *POSES), f"{where} start {who}: pose is one of {', '.join(POSES)}.")
        moves = entry.get("moves") or []
        _need(isinstance(moves, list), f"{where}: moves is a list.")
        for number, move in enumerate(moves):
            here = f"{where} moves[{number}]"
            _need(isinstance(move, dict) and move.get("who") in start, f"{here}: who is one of the shot's start entries ({', '.join(start)}).")
            _need(sum(key in move for key in ("to", "pose", "face", "take", "drop")) == 1, f"{here}: one of to (a place to go), pose, face, take or drop.")
            _need(move.get("how", "walk") in MOVES, f"{here}: how is one of {', '.join(MOVES)}.")
            _need(move.get("pose") in (None, *POSES), f"{here}: pose is one of {', '.join(POSES)}.")
            _need(all(isinstance(move.get(key, 0), (int, float)) and 0 <= move.get(key, 0) <= duration for key in ("from_s", "to_s", "at_s")), f"{here}: from_s, to_s and at_s are seconds within the shot (0 to {duration:g}).")
        camera = entry.get("camera") or {}
        _need(isinstance(camera, dict), f"{where}: camera is an object.")
        _need(camera.get("frame", "full") in FRAMES, f"{where} camera: frame is one of {', '.join(FRAMES)}.")
        _need(camera.get("side", "front") in SIDES, f"{where} camera: side is one of {', '.join(SIDES)}.")
        _need(camera.get("height", "eye") in HEIGHTS, f"{where} camera: height is one of {', '.join(HEIGHTS)}.")
        _need(camera.get("move", "static") in CAMERA_MOVES, f"{where} camera: move is one of {', '.join(CAMERA_MOVES)}.")
        on = camera.get("on") or list(start)
        on = [on] if isinstance(on, str) else list(on)
        _need(all(target in start for target in on), f"{where} camera: on names cast of the shot ({', '.join(start)}).")
        lines = entry.get("lines") or []
        for number, line in enumerate(lines):
            _need(isinstance(line, dict) and line.get("who") in cast and str(line.get("say") or "").strip(), f"{where} lines[{number}]: {{who, say}} with who in the cast.")
            _need(isinstance(line.get("tone", ""), str), f"{where} lines[{number}]: tone is a few words on how the line is said.")
        shots.append(Shot(index + 1, set_name, max(1, round(float(duration) * fps)), {**camera, "on": on}, start, moves, str(entry.get("action") or "").strip(), lines, str(entry.get("sound") or "").strip()))
        shots[-1].notes["new_part"] = bool(entry.get("new_part"))
    for shot in shots:
        for line in shot.lines:
            line.setdefault("language", str(doc.get("language") or "English"))
    part_s = doc.get("part_s")
    _need(part_s is None or isinstance(part_s, (int, float)) and 2 <= part_s <= 60, "part_s is the longest part in seconds, between 2 and 60.")
    return Screenplay(str(doc.get("title") or "Untitled"), size, fps, cast, sets, shots, str(doc.get("style") or "").strip(), str(doc.get("music") or "").strip(), str(doc.get("language") or "English"), part_s)


# ---------------------------------------------------------------------------------------------------------------- parts
def plan_parts(play: Screenplay, max_frames: int = 362, step: int = 17, offset: int = 5, min_frames: int = 73, best_frames: int | None = None) -> list[list[Shot]]:
    """Packs the shots into the parts a model renders one by one: consecutive shots of one set, up to the length the model follows best
    (best_frames, or the screenplay's part_s; one longer shot still makes a part, up to max_frames), each part's length brought to the
    model's grid (step * n + offset) by a few frames of its last shot. Sets every shot's part and first frame."""
    parts, current = [], []
    limit = min(max_frames, round(play.part_s * play.fps) if play.part_s else best_frames or max_frames)
    for shot in play.shots:
        _need(shot.frames <= max_frames, f"shot {shot.index}: {shot.frames / play.fps:g} s is longer than one part ({max_frames / play.fps:.1f} s): cut it in two shots.")
        if current and (shot.set != current[-1].set or shot.notes["new_part"] or sum(s.frames for s in current) + shot.frames > limit):
            parts.append(current)
            current = []
        current.append(shot)
    parts.append(current)
    for number, part in enumerate(parts, 1):
        total = sum(shot.frames for shot in part)
        valid = [frames for frames in range(offset + step * math.ceil(max(0, min_frames - offset) / step), max_frames + 1, step)]
        target = min(valid, key=lambda frames: (abs(frames - total), -frames))
        part[-1].frames = max(1, part[-1].frames + target - total)
        _need(sum(shot.frames for shot in part) == target, f"part {number} is too short to reach {min(valid) / play.fps:.1f} s: lengthen shot {part[-1].index}.")
        first = 0
        for shot in part:
            shot.part, shot.first = number, first
            first += shot.frames
    return parts


# ---------------------------------------------------------------------------------------------------------------- staging
def _yaw_to(origin, target):
    delta = target - origin
    return math.degrees(math.atan2(delta[0], delta[2])) if abs(delta[0]) + abs(delta[2]) > 1e-6 else None


def _turn(current, wanted, limit):
    delta = (wanted - current + 180) % 360 - 180
    return current + max(-limit, min(limit, delta))


def state_drop(state):
    """How far a posed figure's top comes down, as a share of its height (seated, crouched, lying)."""
    return 0.85 if state["pose"] == "lie" else DROPS.get(state["pose"], 0.0)


class Stage:
    """Plays the shots in order: where everything is at each frame (kept from one shot to the next of the same set), then the camera."""

    def __init__(self, play: Screenplay):
        self.play = play
        self.last = {}  # set -> {id: (position, yaw, pose)}
        self.held = {}  # thing -> who carries it, from one shot to the next

    def _place(self, shot, value, where, mover=None):
        """A position from [x, y], a mark, a prop or a cast member (then next to it, on the mover's side)."""
        if isinstance(value, str):
            marks, others = self.play.sets[shot.set]["marks"], self._positions
            _need(value in marks or value in others, f"{where}: {value!r} is not a position, a mark or prop of set {shot.set} ({', '.join(marks) or 'none'}) or someone of the shot.")
            target = (marks[value] if value in marks else others[value]).copy()
            if mover is not None and (value in others or any(prop["id"] == value for prop in self.play.sets[shot.set]["props"])):
                radius = self.play.cast[value].body.radius if value in others else next(prop["radius"] for prop in self.play.sets[shot.set]["props"] if prop["id"] == value)
                away = self._positions[mover] - target
                away[1] = 0
                distance = float(np.linalg.norm(away))
                target = target + (away / distance if distance > 1e-6 else np.array([0.0, 0.0, 1.0])) * (radius + self.play.cast[mover].body.radius + 0.35)
            target[1] = 0 if mover is not None else target[1]
            return target if mover is None else self._outside(self.play.sets[shot.set], target, self.play.cast[mover].body.radius)
        point = _point(value, where)
        return point if mover is None or self.play.cast[mover].kind in SHAPES or point[1] > 0 else self._outside(self.play.sets[shot.set], point, self.play.cast[mover].body.radius)

    def _at_prop(self, prop, member, towards=None):
        """Where something goes when it is put at a prop: a thing on top of it (on the side of who puts it there), a figure or a vehicle
        beside it: behind a table or counter, facing the audience, in front of anything taller."""
        if member.kind in SHAPES:
            offset = np.zeros(3)
            if towards is not None:
                away = (towards - prop["at"])[[0, 2]]
                reach = float(np.linalg.norm(away))
                offset[[0, 2]] = away / reach * min(reach, 0.6 * min(prop["half"])) if reach > 1e-6 else 0
            return prop["at"] + offset + np.array([0, prop["height"], 0])
        side = -1 if prop["height"] <= 1.25 else 1
        return prop["at"] + np.array([0, 0, side * (prop["half"][1] + member.body.radius + 0.2)])

    def _outside(self, scene, point, radius):
        """A position moved out of the props it falls in: by the shortest way to the edge."""
        for prop in scene["props"]:
            dx, dz = point[0] - prop["at"][0], point[2] - prop["at"][2]
            reach_x, reach_z = prop["half"][0] + radius + 0.1, prop["half"][1] + radius + 0.1
            if abs(dx) < reach_x and abs(dz) < reach_z and point[1] < prop["height"] - 0.05:
                point = point.copy()
                if reach_x - abs(dx) < reach_z - abs(dz):
                    point[0] = prop["at"][0] + math.copysign(reach_x, dx if dx else 1)
                else:
                    point[2] = prop["at"][2] + math.copysign(reach_z, dz if dz else 1)
        return point

    def _settle(self, shot, positions):
        """Start positions made possible: figures out of the furniture and apart from each other, things side by side."""
        scene, cast = self.play.sets[shot.set], self.play.cast
        free = [who for who in positions if (shot.start[who] or {}).get("in") is None]
        figures, things = [who for who in free if cast[who].kind not in SHAPES], [who for who in free if cast[who].kind in SHAPES]
        for who in figures:
            positions[who] = self._outside(scene, positions[who], cast[who].body.radius)
        for group, margin in ((figures, 0.25), (things, 0.06)):
            for _ in range(8):
                moved = False
                for index, a in enumerate(group):
                    for b in group[index + 1:]:
                        delta = (positions[b] - positions[a])[[0, 2]]
                        gap, need = float(np.linalg.norm(delta)), cast[a].body.radius + cast[b].body.radius + margin
                        if gap < need and abs(positions[b][1] - positions[a][1]) < 0.5:
                            away = delta / gap if gap > 0.05 else np.array([1.0, 0.0])
                            for way in (away, -away, np.array([away[1], -away[0]]), np.array([-away[1], away[0]])):  # away from the other one, or where the furniture leaves room
                                spot = positions[a] + np.array([way[0], 0, way[1]]) * need
                                spot[1] = positions[b][1]
                                spot = self._outside(scene, spot, cast[b].body.radius) if group is figures else spot
                                if float(np.linalg.norm((spot - positions[a])[[0, 2]])) >= need - 0.02:
                                    break
                            positions[b] = spot
                            moved = True
                if not moved:
                    break

    def _clear(self, shot, eye, target):
        """A camera position brought back inside the walls and out of the props, towards what it looks at."""
        scene, eye = self.play.sets[shot.set], np.array(eye, dtype=np.float64)
        if scene["walls"]:
            w, d = scene["floor"]
            eye[0], eye[2] = min(max(eye[0], -w / 2 + 0.3), w / 2 - 0.3), max(eye[2], -d / 2 + 0.3)
        for _ in range(12):
            inside = [prop for prop in scene["props"] if abs(eye[0] - prop["at"][0]) < prop["half"][0] + 0.2 and abs(eye[2] - prop["at"][2]) < prop["half"][1] + 0.2 and eye[1] < prop["height"] + 0.2]
            if not inside:
                break
            step = target - eye
            reach = float(np.linalg.norm(step))
            if reach < 0.6:
                eye[1] = max(prop["height"] for prop in inside) + 0.35  # over it
                break
            eye = eye + step / reach * 0.3
        return eye

    def play_shot(self, shot: Shot):
        """Per frame: {id: (root matrix, pose, position, yaw, pose name, carried by)} of everything in the shot, and the camera (eye, target, lens)."""
        play, fps = self.play, self.play.fps
        previous = self.last.get(shot.set, {})
        state = {}
        self._positions = {}
        placed_anew = lambda entry: (entry or {}).get("at") is not None or (entry or {}).get("in") is not None
        carried = {thing: holder for thing, holder in self.held.items() if holder in shot.start and not placed_anew(shot.start.get(thing))}  # a cut does not open a hand
        shot.start = {**shot.start, **{thing: shot.start.get(thing) or {} for thing in carried}}
        for who, entry in shot.start.items():
            entry = entry or {}
            if entry.get("at") is None and entry.get("in") is None and who not in carried:
                _need(who in previous, f"shot {shot.index} start {who}: give at, its first position in set {shot.set}.")
                self._positions[who] = previous[who][0].copy()
        props = {prop["id"]: prop for prop in play.sets[shot.set]["props"]}
        for who, entry in shot.start.items():
            entry = entry or {}
            if entry.get("at") is not None:
                self._positions[who] = self._place(shot, entry["at"], f"shot {shot.index} start {who}") if not isinstance(entry["at"], str) or entry["at"] not in shot.start else None
                if isinstance(entry["at"], str) and entry["at"] in props:
                    self._positions[who] = self._at_prop(props[entry["at"]], play.cast[who])
        for who, entry in shot.start.items():  # next to someone placed above
            if self._positions.get(who, 0) is None:
                self._positions[who] = self._positions[(entry or {})["at"]] + np.array([0.9, 0, 0])
        self._settle(shot, self._positions)
        for who, entry in shot.start.items():
            entry = entry or {}
            rider = entry.get("in")
            if rider is not None:
                _need(rider in shot.start and play.cast[rider].kind in VEHICLES, f"shot {shot.index} start {who}: in names a vehicle of the shot.")
                self._positions[who] = self._positions[rider].copy()
            yaw, pose = (previous[who][1], previous[who][2] if previous[who][2] in ("sit", "sit_ground", "crouch", "kneel", "lie") else "stand") if who in previous and entry.get("at") is None else (0.0, "stand")
            state[who] = {"pos": self._positions.get(who), "yaw": yaw, "pose": entry.get("pose") or pose, "face": entry.get("facing"), "inside": rider, "held_by": carried.get(who), "angles": None, "drop": 0.0, "moving": None}
        for thing, holder in carried.items():
            state[thing]["pos"] = self._positions[thing] = state[holder]["pos"].copy()
        for who, entry in shot.start.items():
            facing = (entry or {}).get("facing")
            if facing is not None:
                wanted = _yaw_to(state[who]["pos"], self._place(shot, facing, f"shot {shot.index} start {who} facing"))
                state[who]["yaw"] = state[who]["yaw"] if wanted is None else wanted
        travels, events = {who: [] for who in state}, []
        for number, move in enumerate(shot.moves):
            where = f"shot {shot.index} moves[{number}]"
            if "to" in move:
                start, end = float(move.get("from_s", 0)), float(move.get("to_s", shot.frames / fps))
                _need(end > start, f"{where}: to_s comes after from_s.")
                travels[move["who"]].append({"f0": round(start * fps), "f1": max(round(start * fps) + 1, round(end * fps)), "to": move["to"], "how": move.get("how", "walk"), "where": where, "from": None})
            else:
                events.append((round(float(move.get("at_s", move.get("from_s", 0))) * fps), number, move, where))
        for who, items in travels.items():
            items.sort(key=lambda item: item["f0"])
            _need(all(a["f1"] <= b["f0"] for a, b in zip(items, items[1:])), f"shot {shot.index}: two moves of {who} overlap in time.")
        events.sort(key=lambda item: item[:2])
        frames, speeds = [], {}
        for frame in range(shot.frames):
            while events and events[0][0] <= frame:
                _, _, move, where = events.pop(0)
                actor = state[move["who"]]
                if "pose" in move:
                    actor["pose"] = move["pose"]
                elif "face" in move:
                    actor["face"] = move["face"]
                elif "take" in move:
                    _need(move["take"] in state, f"{where}: take names something of the shot.")
                    state[move["take"]]["held_by"] = move["who"]
                else:
                    _need(move["drop"] in state, f"{where}: drop names something of the shot.")
                    held = state[move["drop"]]
                    near = min(props.values(), key=lambda prop: float(np.linalg.norm((prop["at"] - held["pos"])[[0, 2]])) - prop["radius"], default=None)
                    on_top = near is not None and float(np.linalg.norm((near["at"] - held["pos"])[[0, 2]])) - near["radius"] < 0.9 and near["height"] <= 1.6
                    held["held_by"], held["pos"] = None, self._at_prop(near, play.cast[move["drop"]], towards=actor["pos"]) if on_top else np.array([held["pos"][0], 0.0, held["pos"][2]])
            self._positions = {who: actor["pos"] for who, actor in state.items()}
            for who, actor in state.items():
                member = play.cast[who]
                travel = next((item for item in travels[who] if item["f0"] <= frame < item["f1"]), None)
                actor["moving"] = None
                if actor["inside"] is not None or actor["held_by"] is not None:
                    continue
                if travel is not None:
                    if travel["from"] is None:
                        travel["from"], travel["target"] = actor["pos"].copy(), self._place(shot, travel["to"], travel["where"], mover=who)
                        if travel["how"] in ("fly", "jump") and not isinstance(travel["to"], str):
                            travel["target"][1] = _point(travel["to"], travel["where"])[1]
                        for other, item in state.items():  # stopping short of whoever stands there
                            if other != who and item["held_by"] is None and item["inside"] is None and play.cast[other].kind not in SHAPES and member.kind not in SHAPES:
                                apart, need = travel["target"] - item["pos"], member.body.radius + play.cast[other].body.radius + 0.25
                                apart[1] = 0
                                if float(np.linalg.norm(apart)) < need:
                                    back = travel["from"] - item["pos"]
                                    back[1] = 0
                                    travel["target"] = item["pos"] + back / max(1e-6, float(np.linalg.norm(back))) * need
                        distance = float(np.linalg.norm(travel["target"] - travel["from"]))
                        speeds.setdefault(who, []).append((travel["how"], distance / ((travel["f1"] - travel["f0"]) / fps)))
                    x = (frame + 1 - travel["f0"]) / (travel["f1"] - travel["f0"])
                    eased = x * x * (3 - 2 * x) if travel["how"] in ("walk", "run", "drive") and travel["f1"] - travel["f0"] > fps else x
                    position = travel["from"] + (travel["target"] - travel["from"]) * eased
                    if travel["how"] == "jump":
                        position[1] += 4 * 0.9 * x * (1 - x)
                    step = float(np.linalg.norm((position - actor["pos"])[[0, 2]]))
                    heading = _yaw_to(actor["pos"], position)
                    actor["pos"], actor["moving"] = position, travel["how"]
                    if heading is not None and step > 1e-4:
                        actor["yaw"] = _turn(actor["yaw"], heading, 540 / fps)
                    actor["face"] = None if actor["face"] is not None and frame == travel["f0"] else actor["face"]
                elif actor["face"] is not None:
                    wanted = _yaw_to(actor["pos"], self._place(shot, actor["face"], f"shot {shot.index}: {who} facing"))
                    actor["yaw"] = actor["yaw"] if wanted is None else _turn(actor["yaw"], wanted, 300 / fps)
            placed = {}
            for who, actor in state.items():
                member = play.cast[who]
                if actor["inside"] is not None:
                    actor["pos"], actor["yaw"] = state[actor["inside"]]["pos"].copy(), state[actor["inside"]]["yaw"]
                name = actor["moving"] if actor["moving"] in ("walk", "run") else actor["pose"]
                angles, drop = _pose(name, member.kind)
                alpha = 1.0 if actor["angles"] is None else min(1.0, 1 / (0.3 * fps))
                actor["angles"] = angles if actor["angles"] is None else _blend(actor["angles"], angles, alpha)
                actor["drop"] += (drop - actor["drop"]) * alpha
                placed[who] = name
            out = {}
            for who, actor in state.items():
                member = play.cast[who]
                if actor["held_by"] is not None:
                    holder = state[actor["held_by"]]
                    height = play.cast[actor["held_by"]].body.height
                    root = _tr(*holder["pos"]) @ _ry(holder["yaw"]) @ _tr(-0.14 * height - 0.5 * member.body.radius, max(0.05, (0.46 - holder["drop"]) * height - member.body.height), 0.04 * height)  # at its side, in its hand
                    actor["pos"], actor["yaw"] = root[:3, 3].copy(), holder["yaw"]
                else:
                    root = _tr(*actor["pos"]) @ _ry(actor["yaw"]) @ _tr(0, -actor["drop"] * member.body.height, 0)
                out[who] = {"root": root, "angles": dict(actor["angles"]), "pos": actor["pos"].copy(), "yaw": actor["yaw"], "pose": placed[who], "moving": actor["moving"], "held_by": actor["held_by"],
                            "hidden": actor["inside"] is not None or actor["held_by"] is not None}  # what is carried has no place of its own: the film puts it in its carrier's hand
            frames.append(out)
        self.held = {**{thing: holder for thing, holder in self.held.items() if thing not in state}, **{who: actor["held_by"] for who, actor in state.items() if actor["held_by"] is not None}}
        self.last[shot.set] = {**previous, **{who: (actor["pos"].copy() if actor["held_by"] is None else np.array([actor["pos"][0], 0.0, actor["pos"][2]]), actor["yaw"], actor["pose"]) for who, actor in state.items()}}
        self._positions = {}
        shot.notes["speeds"] = speeds
        return frames, self._camera(shot, frames)

    def _focus(self, shot, frame_state, low, high):
        """The centre of the shot's subjects (the middle of the span of their height the frame holds) and the box around those spans."""
        tallest = max(self.play.cast[who].body.height for who in shot.camera["on"])
        boxes = []
        for who in shot.camera["on"]:
            state, body = frame_state[who], self.play.cast[who].body
            top = state["pos"][1] + body.height * (1 - state_drop(state))
            span = (top - (1 - low) * min(body.height, tallest), top + (high - 1) * body.height) if body.height > 0.6 * tallest else (state["pos"][1], top)
            boxes.append((state["pos"][0] - body.radius, span[0], state["pos"][2] - body.radius, state["pos"][0] + body.radius, span[1], state["pos"][2] + body.radius))
        boxes = np.array(boxes)
        low_corner, high_corner = boxes[:, :3].min(0), boxes[:, 3:].max(0)
        return (low_corner + high_corner) / 2, (low_corner, high_corner)

    def _camera(self, shot, frames):
        """Eye, target and vertical field of view at each frame, from the shot's framing of its subjects or from explicit positions."""
        camera, play = shot.camera, self.play
        low, high, margin, lens = FRAMES[camera.get("frame", "full")]
        lens = float(camera.get("lens_mm") or lens)
        _need(10 <= lens <= 300, f"shot {shot.index} camera: lens_mm is between 10 and 300.")
        fov = math.degrees(2 * math.atan(12 / lens))
        aspect = play.size[0] / play.size[1]
        amount, move = float(camera.get("amount", 1.0)), camera.get("move", "static")
        count = len(frames)
        ease = [0.0 if count == 1 else (lambda x: x * x * (3 - 2 * x))(i / (count - 1)) for i in range(count)]
        if camera.get("from") is not None:
            eye0 = self._free_point(shot, camera["from"], "from")
            eye1 = self._free_point(shot, camera["to"], "to") if camera.get("to") is not None else eye0
            out = []
            for index, state in enumerate(frames):
                self._positions = {who: item["pos"] for who, item in state.items()}
                target = self._look_target(shot, camera.get("look_at"), state)
                out.append((self._clear(shot, eye0 + (eye1 - eye0) * ease[index], target), target, fov))
            return out
        subjects = shot.camera["on"]
        focus = [self._focus(shot, state, low, high) for state in frames]
        centers = [center for center, _ in focus]
        follow = move in ("pan", "track") or (camera.get("frame", "full") in ("medium", "close", "over_shoulder") and float(np.linalg.norm(centers[-1] - centers[0])) > 0.8)
        held = focus[:1] if follow else focus  # a camera that does not follow holds its subjects during the whole shot
        low_corner, high_corner = np.min([box[0] for _, box in held], 0), np.max([box[1] for _, box in held], 0)
        anchor = (low_corner + high_corner) / 2
        half = max(margin * (high_corner[1] - low_corner[1]) / 2, 1.15 * float(np.linalg.norm((high_corner - low_corner)[[0, 2]])) / 2 / aspect)
        distance = max(0.6, half / math.tan(math.radians(fov) / 2))
        first = frames[0]
        if len(subjects) == 1:
            base = first[subjects[0]]["yaw"]
        else:
            a, b = first[subjects[0]]["pos"], first[subjects[-1]]["pos"]
            axis = math.degrees(math.atan2(b[0] - a[0], b[2] - a[2])) if float(np.linalg.norm((b - a)[[0, 2]])) > 1e-3 else 90.0
            base = min((axis + 90, axis - 90), key=lambda angle: -math.cos(math.radians(angle)))  # the side of the pair that faces the audience
        azimuth0 = base + SIDES[camera.get("side", "front")]
        shoulder = None
        if camera.get("frame") == "over_shoulder" and len(subjects) > 1:  # behind the last one's shoulder, looking at the first one's face
            a, b = first[subjects[0]]["pos"], first[subjects[-1]]["pos"]
            near = play.cast[subjects[-1]].body.height
            gap = max(1e-6, float(np.linalg.norm((b - a)[[0, 2]])))
            along = np.array([b[0] - a[0], 0.0, b[2] - a[2]]) / gap
            aside = np.cross(along, (0, 1, 0))
            aside = aside if aside[2] >= 0 else -aside  # the shoulder on the audience's side
            reach = 1.1 * near
            angle = next((value for value in range(5, 80, 5) if value - math.degrees(math.atan2(reach * math.sin(math.radians(value)), gap + reach * math.cos(math.radians(value)))) >= 20), 80)
            shoulder = b + reach * (along * math.cos(math.radians(angle)) + aside * math.sin(math.radians(angle))) + np.array([0, 0.93 * near, 0])
            face = a + np.array([0, 0.86 * play.cast[subjects[0]].body.height, 0])
            anchor = face + (b + np.array([0, 0.8 * near, 0]) - face) * 0.12  # the face a little off centre, the shoulder at the edge
        height = camera.get("height", "eye")

        def place(index, turn=0.0, lift=0.0):
            x = ease[index]
            azimuth = azimuth0 + turn + (45 * amount * x if move == "orbit_left" else -45 * amount * x if move == "orbit_right" else 0)
            d = distance * (1 + 0.5 * amount * ((1 - x) if move == "push_in" else x if move == "pull_out" else 0))  # the framing asked for is the closest one
            target = anchor + (centers[index] - centers[0] if follow else 0)
            direction = np.array([math.sin(math.radians(azimuth)), 0.0, math.cos(math.radians(azimuth))])
            eye = (anchor + (centers[index] - centers[0] if move == "track" else 0)) + direction * d
            if height == "top":
                eye = target + np.array([0.02, max(d, 6.0), 0.02]) + direction * 0.01
            else:
                eye[1] = {"eye": target[1], "low": 0.3, "ground": 0.12, "high": target[1] + 0.55 * d}[height] + lift
            if move in ("crane_up", "crane_down"):
                eye[1] += (2.6 * amount) * (x if move == "crane_up" else 1 - x)
            if move == "handheld":
                eye = eye + 0.035 * np.array([math.sin(1.7 * index / play.fps * 2 * math.pi * 0.31), math.sin(index / play.fps * 2 * math.pi * 0.43 + 1), 0])
            if shoulder is not None:
                eye = shoulder + (shoulder - anchor) / np.linalg.norm(shoulder - anchor) * 0.5 * distance * amount * ((1 - x) if move == "push_in" else x if move == "pull_out" else 0)
            eye[1] = max(0.1, eye[1])
            return eye, target

        turn, lift = 0.0, 0.0
        if shoulder is None and height != "top":  # the side asked for when it shows the subjects, else the nearest side that does, else from higher up
            picks = sorted({0, count // 2, count - 1})
            found = next(((offset, rise) for rise in (0.0, 1.5) for offset in TURNS if all(self._sees(shot, frames[index], *place(index, offset, rise)) for index in picks)), None)
            turn, lift = found or (0.0, 0.0)
        relative = (SIDES[camera.get("side", "front")] + turn + 180) % 360 - 180
        shot.notes["side"] = min(SIDES, key=lambda name: abs((SIDES[name] - relative + 180) % 360 - 180))
        shot.notes["height"] = "high" if lift else height
        out = []
        for index in range(count):
            eye, target = place(index, turn, lift)
            out.append((self._clear(shot, eye, target), target, fov))
        return out

    def _sees(self, shot, state, eye, target):
        """Whether a camera position shows the shot's subjects: inside the walls, outside the furniture and the figures, nothing between it and them."""
        scene, cast = self.play.sets[shot.set], self.play.cast
        if scene["walls"]:
            w, d = scene["floor"]
            if abs(eye[0]) > w / 2 - 0.3 or eye[2] < -d / 2 + 0.3:
                return False
        boxes = [(prop["at"] - np.array([prop["half"][0], 0, prop["half"][1]]), prop["at"] + np.array([prop["half"][0], prop["height"], prop["half"][1]])) for prop in scene["props"]]
        subjects = shot.camera["on"]
        for who, item in state.items():  # the other figures stand in the way like posts
            if who not in subjects and not item["hidden"] and item["held_by"] is None and cast[who].kind not in SHAPES:
                reach = np.array([cast[who].body.radius, 0, cast[who].body.radius])
                boxes.append((item["pos"] - reach, item["pos"] + reach + np.array([0, cast[who].body.height * (1 - state_drop(item)), 0])))
        if any(np.all(eye > low - 0.25) and np.all(eye < high + 0.25) for low, high in boxes):
            return False
        for who in subjects:
            item = state[who]
            if float(np.linalg.norm(item["pos"][[0, 2]] - eye[[0, 2]])) < cast[who].body.radius + 0.35:
                return False
            point = item["pos"] + np.array([0, 0.85 * cast[who].body.height * (1 - state_drop(item)), 0])
            ray = point - eye
            for low, high in boxes:  # the segment from the camera to the subject against each box (slabs)
                near, far = 0.0, 1.0
                for axis in range(3):
                    if abs(ray[axis]) < 1e-9:
                        if not low[axis] <= eye[axis] <= high[axis]:
                            near, far = 1.0, 0.0
                            break
                        continue
                    a, b = (low[axis] - eye[axis]) / ray[axis], (high[axis] - eye[axis]) / ray[axis]
                    near, far = max(near, min(a, b)), min(far, max(a, b))
                if near < far and far > 0.02 and near < 0.97:
                    return False
        return True

    def _free_point(self, shot, value, key):
        if isinstance(value, str):
            return self._place(shot, value, f"shot {shot.index} camera {key}") + np.array([0, 1.6, 0])
        point = _point(value, f"shot {shot.index} camera {key}")
        point[1] = point[1] if len(value) == 3 else 1.6
        return point

    def _look_target(self, shot, value, state):
        if value is None:
            return self._focus(shot, state, 0.0, 1.0)[0]
        if isinstance(value, str) and value in state:
            return state[value]["pos"] + np.array([0, 0.7 * self.play.cast[value].body.height, 0])
        return self._free_point(shot, value, "look_at") - (np.array([0, 0.6, 0]) if isinstance(value, str) else 0)


# ---------------------------------------------------------------------------------------------------------------- rendering
class Renderer:
    """Draws the frames of one set: its floor, walls and props (fixed), then the cast (moved at each frame)."""

    def __init__(self, play: Screenplay, set_name: str, device=None):
        self.play, self.device = play, torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        scene = play.sets[set_name]
        tris, colors, owners = [], [], []
        w, d = scene["floor"]
        tile = 1.0 if max(w, d) <= 40 else 2.0 if max(w, d) <= 100 else 5.0
        nx, nz = max(1, round(w / tile)), max(1, round(d / tile))
        xs, zs = np.linspace(-w / 2, w / 2, nx + 1), np.linspace(-d / 2, d / 2, nz + 1)
        light, dark = ((0.66, 0.66, 0.67), (0.61, 0.61, 0.63)) if not scene["indoor"] else ((0.60, 0.59, 0.58), (0.55, 0.54, 0.53))  # a faint grid: enough to read the ground and the camera's travel
        for i in range(nx):
            for j in range(nz):
                a, b, c, e = (xs[i], 0, zs[j]), (xs[i], 0, zs[j + 1]), (xs[i + 1], 0, zs[j + 1]), (xs[i + 1], 0, zs[j])
                tris += [[a, b, c], [a, c, e]]
                colors += [light if (i + j) % 2 else dark] * 2
        owners += [-1] * len(tris)
        if scene["walls"]:
            for wall in (_box((w, 6.0, 0.15), (0, 3.0, -d / 2 - 0.075)), _box((0.15, 6.0, d), (-w / 2 - 0.075, 3.0, 0)), _box((0.15, 6.0, d), (w / 2 + 0.075, 3.0, 0))):
                tris += list(wall)
                colors += [(0.74, 0.73, 0.71)] * len(wall)
                owners += [-1] * len(wall)
        for index, prop in enumerate(scene["props"]):  # each prop told apart in the picture of who shows where: -10 - its index (floor and walls stay -1)
            placed = (np.concatenate([prop["tris"], np.ones((*prop["tris"].shape[:2], 1))], -1) @ (_tr(*prop["at"]) @ _ry(prop["turn"])).T)[..., :3]
            tris += list(placed)
            colors += [prop["color"]] * len(placed)
            owners += [-10 - index] * len(placed)
        self.static = len(tris)
        self.members, self.piece_slices, piece = list(play.cast), {}, 0
        piece_of = [0] * len(tris)  # piece 0: the set, never moved
        for index, who in enumerate(self.members):
            member, first = play.cast[who], piece + 1
            for name, _, _, piece_tris, tint in member.body.pieces:
                piece += 1
                tris += list(piece_tris)
                colors += [tuple(min(1.0, value * tint) if tint <= 1 else value + (1 - value) * (tint - 1) for value in member.color)] * len(piece_tris)
                owners += [index] * len(piece_tris)
                piece_of += [piece] * len(piece_tris)
            piece += 1  # its shadow, a dark disc on the ground
            disc = _cylinder(max(0.25, member.body.radius * 1.25), 0.012, sides=12) + np.array([0, 0.008, 0])
            tris += list(disc)
            colors += [(0.30, 0.30, 0.32)] * len(disc)
            owners += [-1] * len(disc)
            piece_of += [piece] * len(disc)
            self.piece_slices[who] = (first, piece)
        self.pieces = piece + 1
        to = lambda value, dtype: torch.tensor(np.asarray(value), dtype=dtype, device=self.device)
        self.local = to(np.asarray(tris, dtype=np.float32).reshape(-1, 3), torch.float32)  # [3T, 3]
        self.piece_of = to(np.repeat(piece_of, 3), torch.long)
        self.colors = to(np.asarray(colors, dtype=np.float32) ** 2.2, torch.float32)  # linear light
        self.owners = to(owners, torch.long)
        self.faces = torch.arange(len(self.local), device=self.device).view(-1, 3)
        self.background = (0.80, 0.84, 0.90) if not scene["indoor"] else (0.46, 0.46, 0.48)

    def matrices(self, frame_state):
        """The piece matrices [pieces, 4, 4] of one frame: identity for the set, each member's pieces, its shadow under it."""
        out = np.tile(np.eye(4), (self.pieces, 1, 1))
        hide = _tr(0, -500, 0)
        for who in self.members:
            first, shadow = self.piece_slices[who]
            state = frame_state.get(who)
            if state is None or state["hidden"]:
                out[first:shadow + 1] = hide
                continue
            out[first:shadow] = self.play.cast[who].body.matrices(state["root"], state["angles"])
            out[shadow] = _tr(state["pos"][0], 0, state["pos"][2]) if state["held_by"] is None else hide
        return out

    def draw(self, matrices, cameras, size=None, supersample=2):
        """Frames [B, H, W, 3] uint8 and who each pixel shows [B, H, W] (cast index, -1 the set, -2 nothing), for piece matrices
        [B, pieces, 4, 4] and cameras [(eye, target, fov)]."""
        width, height = size or self.play.size
        matrices = torch.tensor(np.asarray(matrices), dtype=torch.float32, device=self.device)
        per_vertex = matrices[:, self.piece_of]  # [B, 3T, 4, 4]
        world = torch.einsum("bvij,vj->bvi", per_vertex[..., :3, :3], self.local) + per_vertex[..., :3, 3]
        eye = torch.tensor(np.array([camera[0] for camera in cameras]), dtype=torch.float32, device=self.device)
        target = torch.tensor(np.array([camera[1] for camera in cameras]), dtype=torch.float32, device=self.device)
        view = torch.stack([look_at(e, t) for e, t in zip(eye, target)])
        projection = torch.stack([perspective(camera[2], width / height, 0.05, 400.0, device=self.device) for camera in cameras])
        seen = torch.cat([world, torch.ones_like(world[..., :1])], -1) @ view.transpose(1, 2)
        clip = seen @ projection.transpose(1, 2)
        clip[..., 1].neg_()
        face_id, _, _ = rasterize(clip, self.faces, (height * supersample, width * supersample))
        corners = world.view(len(world), -1, 3, 3)
        normal = F.normalize(torch.linalg.cross(corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0]), dim=-1)
        shade = 0.42 + 0.58 * (normal @ F.normalize(torch.tensor(LIGHT, dtype=torch.float32, device=self.device), dim=0)).clamp_min(0)
        depth = -seen.view(len(world), -1, 3, 4)[..., 2].mean(-1)
        haze = ((depth - 12) / 90).clamp(0, 0.55)[..., None]
        background = torch.tensor(self.background, dtype=torch.float32, device=self.device) ** 2.2
        face_rgb = (self.colors[None] * shade[..., None]) * (1 - haze) + background * haze
        hit = face_id >= 0
        index = face_id.clamp_min(0).long()
        pixels = torch.where(hit[..., None], torch.gather(face_rgb, 1, index.view(len(world), -1, 1).expand(-1, -1, 3)).view(*face_id.shape, 3), background)
        owner = torch.where(hit, self.owners[index], torch.full_like(index, -2))
        if supersample > 1:
            pixels = F.avg_pool2d(pixels.permute(0, 3, 1, 2), supersample).permute(0, 2, 3, 1)
            owner = owner[:, ::supersample, ::supersample]
        return (pixels.clamp(0, 1) ** (1 / 2.2) * 255).round().byte().cpu().numpy(), owner.cpu().numpy()


def _screen(point, camera, aspect):
    """Where a world point falls: x and y in -1..1 of the frame (x right, y up) and its distance in front of the camera."""
    eye, target, fov = camera
    forward = (target - eye) / max(1e-9, np.linalg.norm(target - eye))
    right = np.cross(forward, (0, 1, 0))
    right = right / max(1e-9, np.linalg.norm(right))
    up = np.cross(right, forward)
    delta = point - eye
    z = float(delta @ forward)
    scale = math.tan(math.radians(fov) / 2) * max(z, 1e-6)
    return float(delta @ right) / (scale * aspect), float(delta @ up) / scale, z


THIRDS = lambda x: "off-screen left" if x < -1.05 else "off-screen right" if x > 1.05 else "left" if x < -0.33 else "right" if x > 0.33 else "centre"
POSE_WORDS = {"stand": "stands", "sit": "sits", "sit_ground": "sits on the ground", "crouch": "crouches", "kneel": "kneels", "lie": "lies down", "wave": "waves", "point": "points ahead", "cheer": "raises both arms",
              "carry": "carries something", "talk": "speaks", "pick_up": "bends down to pick something up", "dance": "dances", "fight": "throws punches", "bow": "bows",
              "look_around": "looks around", "work": "works with both hands", "drink": "drinks"}
MOVE_WORDS = {"walk": "walks", "run": "runs", "drive": "drives", "fly": "flies", "slide": "slides", "jump": "jumps"}
CAMERA_WORDS = {"static": "the camera holds still", "push_in": "the camera pushes in slowly", "pull_out": "the camera pulls back slowly", "pan": "the camera pans to follow", "track": "the camera tracks alongside",
                "orbit_left": "the camera arcs to the left around the subject", "orbit_right": "the camera arcs to the right around the subject", "crane_up": "the camera cranes up", "crane_down": "the camera cranes down",
                "handheld": "handheld camera with a slight shake"}
FRAME_WORDS = {"wide": "Wide shot", "full": "Full shot", "medium": "Medium shot", "close": "Close-up", "over_shoulder": "Over-the-shoulder shot"}
HEIGHT_WORDS = {"eye": "at eye level", "low": "from a low angle", "ground": "from ground level", "high": "from a high angle", "top": "from directly above"}


def _describe(play, shot, frames, cameras, seen):
    """The camera sentence and one blocking sentence per cast member the shot shows (seen), with {id} where a member is named, from
    what the staging really gives: where each one is in the frame at the start and at the end."""
    camera, aspect = shot.camera, play.size[0] / play.size[1]
    names = " and ".join("{%s}" % who for who in camera["on"])
    if camera.get("from") is not None:
        text = f"The camera looks at {names}" + (" while it travels" if camera.get("to") is not None else ", holding still")
    else:
        side = shot.notes.get("side", camera.get("side", "front")).replace("_", "-")
        text = f"{FRAME_WORDS[camera.get('frame', 'full')]} of {names}, seen from the {side} {HEIGHT_WORDS[shot.notes.get('height', camera.get('height', 'eye'))]}; {CAMERA_WORDS[camera.get('move', 'static')]}"
    blocking = []
    for who in seen:
        first, last, member = frames[0][who], frames[-1][who], play.cast[who]
        if first["held_by"] is not None and last["held_by"] is not None:
            blocking.append("{%s} is carried by {%s} during the whole shot" % (who, first["held_by"]))
            continue
        if first["hidden"] and first["held_by"] is None:
            blocking.append("{%s} is inside {%s}" % (who, (shot.start[who] or {})["in"]))
            continue
        share = 0.6 * member.body.height
        ax, _, az = _screen(first["pos"] + np.array([0, share, 0]), cameras[0], aspect)
        bx, _, bz = _screen(last["pos"] + np.array([0, share, 0]), cameras[-1], aspect)
        out_first, out_last = abs(ax) > 1.05 or az <= 0, abs(bx) > 1.05 or bz <= 0
        if out_first and out_last:  # only a part of it, at an edge
            blocking.append("{%s} is partly in view at the %s edge of the frame" % (who, "left" if (ax if az > 0 else bx) < 0 else "right"))
            continue
        if out_first != out_last and first["held_by"] is None and last["held_by"] is None:
            blocking.append(("{%s} comes into view at the %s of the frame" % (who, THIRDS(bx))) if out_first else ("{%s} leaves the frame on the %s" % (who, "left" if bx < 0 else "right")))
            continue
        depth = lambda z: "foreground" if z < 3.2 else "middle distance" if z < 9 else "background"
        travelled = float(np.linalg.norm(last["pos"] - first["pos"]))
        moving = next((state[who]["moving"] for state in frames if state[who]["moving"]), None)
        if moving and travelled > 0.4:
            start_place, end_place = THIRDS(ax), THIRDS(bx)
            where = f"from the {start_place} to the {end_place} of the frame" if start_place != end_place else "towards the camera" if bz < az - 0.8 else "away from the camera" if bz > az + 0.8 else f"at the {end_place} of the frame"
            ending = "" if last["pose"] in ("stand", "walk", "run", "carry") else f", then {POSE_WORDS[last['pose']]}"
            blocking.append("{%s} %s %s%s" % (who, MOVE_WORDS[moving], where, ending))
        else:
            poses = [pose for pose in dict.fromkeys(state[who]["pose"] for state in frames) if pose in POSE_WORDS and pose != "carry"]  # what is carried says so itself
            verbs = " then ".join(POSE_WORDS[pose] for pose in poses[:3]) or "stands" if member.kind in PEOPLE or member.kind in ANIMALS else "is"
            blocking.append("{%s} %s at the %s of the frame, in the %s" % (who, verbs, THIRDS(ax), depth(az)))
        if last["held_by"] is not None and first["held_by"] is None:
            blocking[-1] = "{%s} is picked up by {%s}" % (who, last["held_by"])
        elif first["held_by"] is not None:
            blocking[-1] = "{%s} is carried by {%s}, who then lets go of it" % (who, first["held_by"])
    return text, blocking


def _checks(play, shot, frames, cameras, owners, alone):
    """Warnings about what the camera really shows of a shot: subjects cut by the frame, hidden or tiny, moves too fast, lines too long."""
    warnings, aspect, total = [], play.size[0] / play.size[1], owners[0].size
    index_of = {who: index for index, who in enumerate(play.cast)}
    for who in dict.fromkeys([*shot.camera["on"], *(line["who"] for line in shot.lines if line["who"] in shot.start)]):
        if frames[0][who]["hidden"]:
            continue
        seen = [float((picture == index_of[who]).sum()) / total for picture in owners]
        free = [float(picture[who]) / total for picture in alone]
        picks = sorted({0, len(frames) // 2, len(frames) - 1})
        inside = []
        for pick in picks:
            points = [_screen(frames[pick][who]["pos"] + np.array([0, share * play.cast[who].body.height * (1 - state_drop(frames[pick][who])), 0]), cameras[pick], aspect) for share in (0.6, 0.92)]
            inside.append(any(z > 0 and abs(x) <= 1.0 and abs(y) <= 1.0 for x, y, z in points))
        if not any(inside) and who not in shot.camera["on"]:
            warnings.append(f"{who} speaks but is never in the frame: put {who} in the camera's on, or give the line to a shot that shows {who}.")
        elif not any(inside):
            warnings.append(f"{who} is out of the frame during the whole shot: aim the camera at it (on) or move it.")
        elif not all(inside):
            when = ("start", "middle", "end")[inside.index(False)] if len(inside) == 3 else "part"
            warnings.append(f"{who} is out of the frame at the {when} of the shot.")
        elif min(s / max(f, 1e-9) for s, f in zip(seen, free)) < 0.45:
            warnings.append(f"{who} is mostly hidden behind something for part of the shot: move the camera, {who} or what hides it.")
        elif max(free) < (0.0006 if shot.camera.get("frame") == "wide" else 0.004) and who in shot.camera["on"] and play.cast[who].kind not in SHAPES:
            warnings.append(f"{who} is tiny in the frame ({max(free) * 100:.1f} % of it): use a closer frame or put the camera nearer.")
    for who, items in shot.notes.get("speeds", {}).items():
        for how, speed in items:
            limit = MOVES[how] * (1.6 if how in ("walk", "run") else 3.0)
            if speed > limit and play.cast[who].kind not in VEHICLES and play.cast[who].kind not in SHAPES:  # a thrown ball is fast
                warnings.append(f"{who} {MOVE_WORDS[how]} at {speed:.1f} m/s: give the move more time, a shorter way or a faster how.")
    present = [who for who in shot.start if not frames[0][who]["hidden"] and play.cast[who].kind not in SHAPES]  # things are touched, kicked and carried
    for a_index, a in enumerate(present):
        for b in present[a_index + 1:]:
            gap = min(float(np.linalg.norm((state[a]["pos"] - state[b]["pos"])[[0, 2]])) for state in frames if state[a]["held_by"] is None and state[b]["held_by"] is None) if all(frames[0][x]["held_by"] is None for x in (a, b)) else 9
            if gap < 0.6 * (play.cast[a].body.radius + play.cast[b].body.radius):
                warnings.append(f"{a} and {b} pass through each other: keep them apart.")
    words = sum(len(str(line["say"]).split()) for line in shot.lines)
    if words * WORD_S > shot.frames / play.fps:
        warnings.append(f"its lines ({words} words, about {words * WORD_S:.0f} s) do not fit in {shot.frames / play.fps:.1f} s: shorten them or lengthen the shot.")
    return warnings


def stage(play: Screenplay, parts: list[list[Shot]], only_parts=None, device=None, chunk: int = 12, progress=None):
    """Plays every shot and yields, part by part, (part number, shots, frames): frames is an iterator of PIL images of the part's
    mock-up clip when the part is asked for (only_parts: numbers, default all), else None. Each shot's notes receive its camera and
    blocking sentences, its checks and three pictures (start, middle, end)."""
    live, renderers = Stage(play), {}
    done, total = 0, sum(shot.frames for part in parts for shot in part if only_parts is None or shot.part in only_parts)
    for number, part in enumerate(parts, 1):
        wanted = only_parts is None or number in only_parts
        played = []
        for shot in part:
            frames, cameras = live.play_shot(shot)
            played.append((shot, frames, cameras))
            if not wanted:
                continue
            renderer = renderers.setdefault(shot.set, Renderer(play, shot.set, device))
            picks = sorted({0, len(frames) // 2, len(frames) - 1})
            thumb = (play.size[0] // 32 * 8, play.size[1] // 32 * 8)
            images, owners = renderer.draw([renderer.matrices(frames[i]) for i in picks], [cameras[i] for i in picks], thumb, supersample=2)
            alone = []
            for i in picks:  # each subject drawn without the others: what the frame would show of it with nothing in front
                counts = {}
                for who in shot.start:
                    solo = {who: frames[i][who]} if not frames[i][who]["hidden"] else {}
                    counts[who] = int((renderer.draw([renderer.matrices(solo)], [cameras[i]], thumb, supersample=1)[1] == list(play.cast).index(who)).sum()) if solo else 0
                alone.append(counts)
            share = {who: max(float((picture == index).mean()) for picture in owners) for index, who in enumerate(play.cast) if who in shot.start}
            framed = lambda who: share[who] >= SHOWN and any(z > 0 and abs(x) <= 1.05 for x, _, z in (_screen(frames[i][who]["pos"] + np.array([0, 0.6 * play.cast[who].body.height, 0]), cameras[i], play.size[0] / play.size[1]) for i in (0, -1)))
            bearer = lambda who: frames[0][who]["held_by"] or (shot.start[who] or {}).get("in")  # who carries it, or what it rides
            seen = [who for who in shot.start if share[who] >= SHOWN or bearer(who) is not None and framed(bearer(who))]  # in the picture, or with a bearer the frame holds
            camera_text, blocking = _describe(play, shot, frames, cameras, seen)
            middle, scene = owners[len(owners) // 2], play.sets[shot.set]
            shown = sorted(((float((middle == -10 - index).mean()), index) for index, prop in enumerate(scene["props"]) if prop["look"]), reverse=True)
            for area, index in shown[:3]:  # what the larger grey blocks of the frame really are, and where they stand in it
                if area >= 0.004:
                    prop = scene["props"][index]
                    x, _, z = _screen(prop["at"] + np.array([0, prop["height"] / 2, 0]), cameras[picks[len(picks) // 2]], play.size[0] / play.size[1])
                    blocking.append(f"{prop['look'][0].upper() + prop['look'][1:].rstrip('.')} stands at the {THIRDS(max(-1.0, min(1.0, x)))} of the frame, in the {'foreground' if z < 3.2 else 'middle distance' if z < 9 else 'background'}")
            shot.notes["props"] = [index for index in range(len(scene["props"])) if max(float((picture == -10 - index).mean()) for picture in owners) >= SHOWN]  # the blocks its frame holds
            shot.notes.update(seen=seen, drawn=[who for who in seen if share[who] >= SHOWN], camera=camera_text, blocking=blocking, warnings=_checks(play, shot, frames, cameras, list(owners), alone), pictures=[Image.fromarray(image) for image in images])

        def clip(played=played):
            nonlocal done
            for shot, frames, cameras in played:
                renderer = renderers[shot.set]
                for start in range(0, len(frames), chunk):
                    images, _ = renderer.draw([renderer.matrices(state) for state in frames[start:start + chunk]], cameras[start:start + chunk])
                    done += len(images)
                    if progress is not None:
                        progress(done, total)
                    yield from (Image.fromarray(image) for image in images)

        yield number, part, clip() if wanted else None


def contact_sheet(play: Screenplay, parts: list[list[Shot]]) -> Image.Image:
    """One picture of the staged shots: start, middle and end of each, with its part, time in the part and length."""
    shots = [shot for part in parts for shot in part if shot.notes.get("pictures")]
    width, height = shots[0].notes["pictures"][0].size
    label, gap = 18, 4
    sheet = Image.new("RGB", (3 * width + 4 * gap, len(shots) * (height + label + gap) + gap), (24, 24, 26))
    draw = ImageDraw.Draw(sheet)
    for row, shot in enumerate(shots):
        top = gap + row * (height + label + gap)
        start = shot.first / play.fps
        draw.text((gap, top + 3), f"Shot {shot.index}  -  part {shot.part}  -  {int(start // 60):02d}:{start % 60:06.3f}  -  {shot.frames / play.fps:.1f} s  -  start / middle / end", fill=(235, 235, 235))
        pictures = shot.notes["pictures"]
        for column in range(3):
            sheet.paste(pictures[min(column, len(pictures) - 1)], (gap + column * (width + gap), top + label))
    return sheet


def timestamp(frame: int, fps: int) -> str:
    seconds = frame / fps
    return f"{int(seconds // 60):02d}:{seconds % 60:06.3f}"


def part_brief(play: Screenplay, shots: list[Shot], max_pictures: int = 9, max_voices: int = 3) -> dict:
    """What the prompt of a staged part is written from, whatever the model: its subjects (the cast of its shots, each with what stands
    in for it in the mock-up, nothing when the mock-up never draws it (carried, or put down out of the frame), its picture and voice when the model has room for them), its set and its shots (cut time in the part, camera
    and blocking sentences naming the cast as {id}, the action, the lines and the sounds)."""
    present = [who for who in play.cast if any(who in shot.notes["seen"] for shot in shots)]  # what the part shows: a stand-in out of every frame would be put somewhere by the model
    pictured = [who for who in present if play.cast[who].picture][:max_pictures]
    speakers = list(dict.fromkeys(line["who"] for shot in shots for line in shot.lines))
    voiced = [who for who in speakers if play.cast[who].voice and who in present][:min(max_voices, max(1, len(pictured)))] if pictured else []
    scene = play.sets[shots[0].set]
    return {"title": play.title, "style": play.style, "music": play.music, "frames": sum(shot.frames for shot in shots), "fps": play.fps,
            "set": {"description": scene["description"], "walls": scene["walls"], "picture": scene["picture"] if len(pictured) < max_pictures else "",
                    "props": [{"look": prop["look"], "proxy": f"the grey {prop['shape'] if prop['shape'] != 'box' else 'block'}{' shape' if prop['shape'] == 'tree' else ''} {prop['span']:.1f} m wide and {prop['height']:.1f} m high"} for index, prop in enumerate(scene["props"]) if prop["look"] and any(index in shot.notes["props"] for shot in shots)]},  # a block the part never shows would be put somewhere by the model
            "subjects": [{"id": who, "name": play.cast[who].name, "look": play.cast[who].look, "proxy": play.cast[who].proxy if any(who in shot.notes["drawn"] for shot in shots) else "", "picture": play.cast[who].picture if who in pictured else "",
                          "voice": play.cast[who].voice if who in voiced else ""} for who in present],
            "shots": [{"index": shot.index, "at": None if number == 0 else timestamp(shot.first, play.fps), "seconds": shot.frames / play.fps, "camera": shot.notes.get("camera", ""), "blocking": shot.notes.get("blocking", []),
                       "action": shot.action, "lines": [{**line, "name": play.cast[line["who"]].name} for line in shot.lines], "sound": shot.sound} for number, shot in enumerate(shots)]}
