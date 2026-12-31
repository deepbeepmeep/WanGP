# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A saved world contains the Gaussian scene, a camera path and the Worlds gallery's manifest and posters."""
from dataclasses import asdict
import io
import json
import math
import uuid
import zipfile

from PIL import Image

from shared.utils.phase_progress import check_abort
from .mundus_handler import FPS, SIZE
from .patches import Pose

FORMAT = "mundus-splats-v1"
ORIGIN = Pose((0., 0., 0.), 0., 0.)


def new_world(model_type, description, seed, distance):
    return {"model_type": model_type, "format": FORMAT, "width": SIZE, "height": SIZE, "fps": FPS,
            "seed": seed, "distance": distance, "camera": asdict(ORIGIN), "segments": [],
            "world": {"description": description, "segments": []}}


def camera(manifest):
    if manifest.get("format") != FORMAT or manifest.get("fps") != FPS:
        raise ValueError("Select a Gaussian world created by Mundus.")
    data = manifest["camera"]
    return Pose.parse(data, manifest["distance"], data["position"])


def keyframe(pose, frames):
    return [frames, *pose.position, pose.yaw, pose.pitch]


def append(manifest, poses, instruction="", keys=""):
    """Pose durations count frames after the previous pose. Avoid repeating a boundary frame at a join."""
    if not poses:
        return
    frames = sum(p[0] for p in poses)
    manifest["segments"].append({"video_frames": frames, "instruction": instruction, "path": poses})
    segments = manifest["world"]["segments"]
    segments.append({"visual_description_long": "" if segments else manifest["world"]["description"],
                     "camera": {"keys": keys}, "instruction": instruction})
    _, x, y, z, yaw, pitch = poses[-1]
    manifest["camera"] = asdict(Pose((x, y, z), yaw, pitch))


def scripted(start, move, distance, frames, *, walk=None):
    keys = set(move["keys"])
    forward = ("w" in keys) - ("s" in keys)
    right = ("d" in keys) - ("a" in keys)
    speed = .12 * distance / (FPS * max(1., math.hypot(forward, right)))
    turn = (("left" in keys) - ("right" in keys)) * .45 / FPS
    tilt = (("up" in keys) - ("down" in keys)) * .4 / FPS
    poses = []
    x, y, z = start.position
    yaw, pitch = start.yaw, start.pitch
    for first in range(0, frames, 4):
        count = min(4, frames-first)
        yaw += turn*count
        pitch = min(1.55, max(-1.55, pitch + tilt*count))
        target_x = x + speed * count * (right * math.cos(yaw) - forward * math.sin(yaw))
        target_z = z - speed * count * (right * math.sin(yaw) + forward * math.cos(yaw))
        if walk is not None and (forward or right):
            x, y, z = walk.stop((x, y, z), (target_x, y, target_z))
        else:
            x, z = target_x, target_z
        poses.append(keyframe(Pose((x, y, z), yaw, pitch), count))
    return poses


def interpolate(start, segments):
    a = keyframe(start, 0)
    for segment in segments:
        total = 0
        for b in segment["path"]:
            n, *values = b
            if type(n) is not int or not 1 <= n <= FPS * 30 or len(values) != 5 or not all(math.isfinite(x) for x in values):
                raise ValueError("Invalid Mundus trajectory")
            for i in range(1, n+1):
                x, y, z, yaw, pitch = (u + (v-u)*i/n for u, v in zip(a[1:], values))
                yield Pose((x, y, z), yaw, pitch)
            total += n
            a = b
        if total != segment["video_frames"]:
            raise ValueError("Invalid Mundus segment length")


def build(manifest, world, pixels):
    image = Image.fromarray(pixels)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("manifest.json", json.dumps(dict(manifest, world_id=uuid.uuid4().hex), allow_nan=False))
        if world.backing is not None:
            archive.writestr("panorama.jpg", world.backing.jpeg)
            archive.writestr("shell.bin", world.backing.rows.tobytes())
        for filename, size in (("poster.jpg", SIZE), ("thumbnail.jpg", 320)):
            image.thumbnail((size, size), Image.Resampling.LANCZOS)
            with archive.open(filename, "w") as output:
                image.save(output, "JPEG", quality=94)
        with archive.open("scene.ply", "w", force_zip64=True) as output:
            world.write(output, check_abort)
    return data.getvalue()
