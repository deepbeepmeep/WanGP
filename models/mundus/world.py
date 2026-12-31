# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""WanGP Worlds. The browser renders the continuous walk. Only new surfaces and video exports use inference."""
import copy
from pathlib import Path
import math
import queue
import tempfile
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F
from mmgp import runtime
from tqdm import tqdm

from shared.mesh3d import gaussians
from shared.mesh3d.splat_world import SplatWorld
from shared.utils.phase_progress import check_abort, generation_progress, set_phase_status
from shared.utils.world_exploration import EXPLORE_PROMPT, exploration_for
from shared.utils.world_instructions import split_instructions
from shared.utils.world_outputs import read_manifest

from . import patches, world_file
from .mundus_handler import CONTROLS, FPS, PREVIEW_STEPS, QUALITY, SIZE, VIDEO_HEIGHT, VIDEO_WIDTH, VIEW_QUALITY, navigation
from .pipeline import Pipeline
from .prediction import Plan
from .progressive import Progressive, bind_world, find_view
from .session import Session


def _fill_gaps(view):
    """Resolve missing opacity using only the current frame, as in the splat viewer."""
    # Keep premultiplied RGB and coverage together, so empty pixels contribute
    # no colour. Each coarser scale fills the transparency left by finer ones.
    levels = [torch.cat((view.layers[:3], view.alpha[None]))]
    while max(levels[-1].shape[-2:]) > 1:
        levels.append(F.avg_pool2d(levels[-1], 2, ceil_mode=True))
    filled = levels.pop()
    while levels:
        fine = levels.pop()
        nearby = F.interpolate(filled[None], size=fine.shape[-2:], mode="bilinear", align_corners=False)[0]
        filled = fine.addcmul_(nearby, 1 - fine[3:])
    return filled[:3].div_(filled[3:].clamp_min(1e-8)).clamp_(0, 1)


def render(world, pose, width=SIZE, height=SIZE):
    check_abort()
    scene = world.scene(pose.position, check_abort, display=True)
    device = scene["means"].device
    # Close surfaces can cover several tiles during a walk. Keep their wider footprint
    # for the poster and video while the gap detector still uses its conservative mask.
    rotation = pose.rotation(device)
    # Keep the square view in the middle and expose more of the world along the long axis.
    focal = min(width, height) / (2 * math.tan(math.radians(35)))
    view = gaussians.render(scene, scene["means"].new_tensor(pose.position), rotation, (width, height),
                            focal=focal, max_radius=24 if min(width, height) <= SIZE else 32)
    rgb = _fill_gaps(view) if world.backing is not None else view.rgb
    return rgb.mul(255).round_().byte().permute(1, 2, 0).contiguous().cpu().numpy()


def movie(world, start, segments, left=None, *, width=SIZE, height=SIZE):
    set_phase_status("Rendering Camera Path")
    total = sum(segment["video_frames"] for segment in segments)
    if type(total) is not int or not 0 < total <= sum(len(s["path"]) for s in segments) * FPS * 30:
        raise ValueError("Invalid Mundus replay length")
    # A long walk can have hours of history. Keep short clips in RAM and page the gallery's
    # contiguous replay buffer through a temporary file until the shared encoder is done.
    shape = (total, height, width, 3)
    if math.prod(shape) > 512 << 20:
        with tempfile.TemporaryFile() as staging:
            frames = np.memmap(staging, dtype=np.uint8, mode="w+", shape=shape)
    else:
        frames = np.empty(shape, dtype=np.uint8)
    for i, pose in enumerate(tqdm(world_file.interpolate(start, segments), total=total, desc="Rendering Camera Path")):
        if left is not None and left.is_set():
            return None
        frames[i] = render(world, pose, width, height)
    return frames


class CameraTracker(Session):
    """The same predictor as the PLY workflow, driven by the shared viewer's camera channel."""
    STILL_SECONDS = .65

    def __init__(self, world, manifest, distance):
        super().__init__(world.path, distance, world=world)
        self.camera = world_file.camera(manifest)
        # Preserve overlap with the actual view even at the viewer's boost speed.
        self.predictor.max_travel = .28
        self.check_stop = False
        self.poses = []
        self.previous_time = None
        self.steps = None
        self.quiet_since = monotonic()
        self.previews = {}  # page -> original capture pose. No image or device tensor is retained.
        self.refining = None
        self.interrupted = False
        self.revisions = 0

    @staticmethod
    def frame(pose, now, previous):
        elapsed = now-previous if previous is not None else .15
        return world_file.keyframe(pose, max(1, round(FPS*min(.5, elapsed))))

    def request(self, data):
        now = float(data["time"])
        if not math.isfinite(now):
            raise ValueError("Invalid camera time")
        with self.condition:
            if "steps" in data:
                if type(data["steps"]) is not int or data["steps"] not in dict(VIEW_QUALITY):
                    raise ValueError("Invalid Mundus viewer step count")
                self.steps = data["steps"]
            old = self.camera
            super().request(data)
            if not data.get("auto") or not data.get("track"):
                self.check_stop = False
            elif old != self.camera:
                self.check_stop = True
            if old != self.camera:
                self.quiet_since = monotonic()
                if self.refining is not None:
                    self.interrupted = True
                self.poses.append((now, self.frame(self.camera, now, self.previous_time)))
            # A slow browser can deliver an entire short walk in one sample.
            # Like the walk made while the model loaded, check the fresh view
            # once without extrapolating a stale velocity.
            jumped = ((self.previous_time is None or now - self.previous_time > .9)
                      and math.dist(old.position, self.camera.position) > .05 * self.distance)
            self.previous_time = now
            if ((data.get("resuming") or jumped) and data.get("auto") and self.poses and self.pending is None
                    and math.hypot(*self.camera.position) > .05 * self.distance
                    and not self.predictor.close(self.last_target, self.camera)):
                self.queued = Plan(self.camera, self.camera, 0.)
                self.pending = self.camera
                self.condition.notify_all()

    def take_plan(self):
        with self.condition:
            if (self.check_stop and self.pending is None and not self.busy
                    and monotonic() - self.quiet_since >= .35):
                self.check_stop = False
                if (not self.closing and not self.full and math.hypot(*self.camera.position) > .05 * self.distance
                        and not self.predictor.close(self.last_target, self.camera)):
                    self.queued = Plan(self.camera, self.camera, 0.)
                    self.pending = self.camera
            return super().take_plan()

    def preview(self, page, pose):
        with self.condition:
            self.previews[page] = pose
            # Give the viewer time to display the preview and send a fresh camera
            # sample even when the first completion took longer than the pause.
            self.quiet_since = monotonic()

    def take_refinement(self):
        with self.condition:
            if (not self.previews or self.busy or self.pending is not None
                    or monotonic() - self.quiet_since < self.STILL_SECONDS):
                return None
            for idx in self.world.nearby(self.camera.position):
                if idx in self.previews:
                    pose = self.previews[idx]
                    self.busy, self.interrupted = True, False
                    self.current, self.refining = None, idx
                    return Plan(pose, pose, 0.)
            return None

    def redirected(self):
        with self.condition:
            if self.refining is not None:
                return self.interrupted or self.pending is not None
            return super().redirected()

    def finish_refinement(self, page, message):
        with self.condition:
            if page is not None:
                self.revisions += 1
            elif self.redirected():
                # Resume from the original view after the next pause.
                self.refining, self.busy = None, False
                self.message = "Refinement Paused"
                return
            else:
                # A failed alignment must not erase the preview or retry forever.
                message = "Keeping Preview. " + message
            self.previews.pop(self.refining)
            self.refining, self.busy = None, False
            self.message = message

    def state(self):
        with self.condition:
            state = super().state()
            state["revisions"] = self.revisions
            state["refine_pending"] = self.check_stop or any(i in self.previews for i in state["pages"])
            return state

    def snapshot(self, manifest, sample=None):
        result = copy.deepcopy(manifest)
        with self.condition:
            poses = list(self.poses)
        if sample is not None:
            # A save or replay can wait behind a completion while the user keeps moving.
            now = float(sample["time"])
            if not math.isfinite(now):
                raise ValueError("Invalid snapshot time")
            while poses and poses[-1][0] > now:
                poses.pop()
            old = world_file.camera(manifest)
            if poses:
                _, x, y, z, yaw, pitch = poses[-1][1]
                old = patches.Pose((x, y, z), yaw, pitch)
            pose = patches.Pose.parse(sample, self.distance, old.position)
            if pose != old:
                poses.append((now, self.frame(pose, now, poses[-1][0] if poses else None)))
        path = [frame for _, frame in poses]
        world_file.append(result, path)
        return result, len(path)


class Completion:
    def __init__(self, pipeline, world, manifest, steps, callback, tile=0):
        self.model, self.world = pipeline, world
        self.manifest, self.callback, self.tile = manifest, callback, tile
        if steps not in dict(VIEW_QUALITY):
            raise ValueError("Invalid Mundus completion step count")
        self.steps = steps
        self.conditioning = None
        self.origin = patches.OriginDepth(world.base)

    def extend(self, plan, tracker=None, exploration=None):
        refine = tracker.refining if tracker is not None else None
        steps = (tracker.steps if tracker else None) or self.steps
        if refine is not None:
            steps = 4

        def status(title, live_only=False):
            if refine is not None:
                title = "Refining Preview - " + title
            if not live_only:
                set_phase_status(title)
            if tracker:
                tracker.status(title)

        def redirected():
            return exploration is not None and (exploration.left.is_set() or tracker.redirected())

        status("Looking Ahead" if plan.lead else "Finding Hidden Surfaces")
        try:
            advance = .28 * tracker.distance if tracker is not None and plan.manual else 0.
            pose, _, frame, _ = find_view(self.world, plan, SIZE, before=refine, advance=advance)
        except ValueError as exc:
            return None, str(exc)
        if self.conditioning is None:
            status("Encoding Scene Prompt")
            self.conditioning = self.model.fill.prepare_prompt(self.manifest["world"]["description"], frame.rgb.device)
        # A refined layer uses the same viewpoint and noise as the preview, even
        # if other regions have been added since then.
        index = len(self.world.pages) if refine is None else refine
        seed = (int(self.manifest["seed"]) + index) % (1 << 63)
        if redirected():
            return None, "Changing Direction"
        try:
            rgb = self.model.fill.paint(self.model, frame.rgb, frame.mask, self.conditioning, steps, seed,
                                        self.tile, self.callback, status, redirected if tracker else None,
                                        cancel_late=refine is not None)
        except ValueError as exc:
            if refine is not None:
                return None, str(exc)
            if tracker is not None and steps == PREVIEW_STEPS:
                return None, f"Preview Failed. {exc}. Try 4 Steps."
            raise
        check_abort()
        if rgb is None or redirected():
            return None, "Changing Direction"
        status("Aligning New Geometry")
        try:
            layer, _ = patches.build(frame, rgb, self.model.depth, self.origin, status=status)
        except ValueError as exc:
            return None, str(exc)
        check_abort()
        count = len(layer["means"])
        if not count:
            return None, "No compatible new surface. Try a nearby viewpoint."
        if refine is not None:
            if redirected():
                return None, "Changing Direction"
            self.world.replace(refine, layer)
            return refine, f"Refined {count:,} Splats"
        page = self.world.append(pose.position, layer)
        ahead = plan.manual and pose != plan.source
        if steps == PREVIEW_STEPS and tracker is not None:
            tracker.preview(page, pose)
            return page, "Preview Ahead - Walk Forward" if ahead else "Preview Ready - Pause to Refine"
        if ahead:
            return page, f"Added {count:,} Splats Ahead - Walk Forward"
        return page, f"Added {count:,} splats"


class WorldModel:
    @generation_progress
    @torch.inference_mode()
    def generate(self, input_prompt, seed, frame_num, original_input_ref_images=None, input_custom=None, model_mode=None,
                 custom_settings=None, world_output=None, VAE_tile_size=0, callback=None, set_progress_status=None,
                 width=VIDEO_WIDTH, height=VIDEO_HEIGHT, **kwargs):
        prompt = (input_prompt or "").strip()
        if input_custom and prompt == EXPLORE_PROMPT:
            return self.explore(input_custom, callback=callback, width=width, height=height)
        description, moves = split_instructions(prompt, CONTROLS)
        if not moves:
            moves = [dict(keys=[], text="", seconds=frame_num / FPS)]
        with tempfile.TemporaryDirectory(prefix="mundus-") as tmp:
            manifest = None
            panorama = None
            coverage = {"paths": []}
            scene = Path(tmp) / "scene.ply"
            if isinstance(self, Progressive):
                if not input_custom:
                    raise ValueError("Choose a Mundus world or a Gaussian PLY.")
                if str(input_custom).lower().endswith(".wgpworld"):
                    manifest = read_manifest(input_custom)
                    world_file.camera(manifest)
                scene = Path(input_custom)
            else:
                panorama = self.make_panorama(description, original_input_ref_images, seed, model_mode, VAE_tile_size, callback)
                splats = self.make_scene(panorama, description, model_mode, VAE_tile_size, callback, custom_settings, coverage=coverage)
                scene.write_bytes(patches.serialize(splats))
                del splats
            with SplatWorld(scene) as world:
                distance = bind_world(world, runtime.execution_device(self.depth))
                set_phase_status("Building Panorama Background")
                world.prepare_backing(panorama, check_abort)
                if manifest is None:
                    manifest = world_file.new_world(self.world_type, description or "A continuation of the visible scene", seed, distance)
                    manifest["coverage"] = coverage
                else:
                    manifest.update(model_type=self.world_type, seed=seed)
                    if description:
                        manifest["world"]["description"] = description
                start = world_file.camera(manifest)
                first = len(manifest["segments"])
                completion = None
                walk = None
                if isinstance(self, Progressive):
                    steps = int((custom_settings or {}).get("fill_steps", 4))
                    if steps not in dict(QUALITY):
                        raise ValueError("Choose a supported step count for a scripted move.")
                    completion = Completion(self, world, manifest, steps, callback, VAE_tile_size or 0)
                elif any(set(move["keys"]).intersection("wasd") for move in moves):
                    from shared.mesh3d.navigation import Walk
                    set_phase_status("Checking Camera Clearance")
                    walk = Walk(world, navigation(manifest, self.world_type), distance)
                for move in moves:
                    check_abort()
                    seconds = move["seconds"] if move["seconds"] is not None else 1.
                    if not 0 < seconds <= 30:
                        raise ValueError("Invalid Mundus move duration")
                    source = world_file.camera(manifest)
                    poses = world_file.scripted(source, move, distance, max(1, round(seconds*FPS)), walk=walk)
                    world_file.append(manifest, poses, move["text"], "+".join(move["keys"]))
                    if completion:
                        # Keep a long scripted move anchored to the last area, with a new view every two seconds.
                        for pose in [*poses[11:-1:12], poses[-1]]:
                            target = patches.Pose(tuple(pose[1:4]), *pose[4:])
                            _, message = completion.extend(Plan(source, target, 2.))
                            tqdm.write("Mundus - " + message)
                            source = target
                if (world_output or "world") == "world":
                    frames = render(world, world_file.camera(manifest))[None]
                else:
                    frames = movie(world, start, manifest["segments"][first:], width=width, height=height)
                # WanGP accepts uint8 video. Keep the memory-mapped buffer for long HD clips.
                result = {"x": torch.from_numpy(frames).permute(3, 0, 1, 2)}
                if world_output != "video":
                    set_phase_status("Saving World")
                    poster = frames[-1] if frames.shape[1:3] == (SIZE, SIZE) else render(world, world_file.camera(manifest))
                    result["side_files"] = {".wgpworld": world_file.build(manifest, world, poster)}
                return result


class InitialWorld(WorldModel, Pipeline):
    """Panorama, Fast and Dev only run during initial scene creation."""


class ProgressiveWorld(WorldModel, Progressive):
    @generation_progress
    @torch.inference_mode()
    def explore(self, world_path, callback=None, *, width=SIZE, height=SIZE):
        exploration = exploration_for(world_path)
        if exploration is None:
            return
        stream = exploration.scene
        try:
            if stream is None:
                raise ValueError("Open this world through the Worlds gallery.")
            manifest = read_manifest(world_path)
            with stream.world as world:
                distance = bind_world(world, runtime.execution_device(self.depth))
                world.prepare_backing(checkpoint=check_abort)
                tracker = CameraTracker(world, manifest, distance)
                completion = Completion(self, world, manifest, stream.steps, callback)
                stream.attach(tracker)
                exploration.publish("ready")
                waiting = False
                while not exploration.left.is_set() and monotonic() - stream.last_seen < 120:
                    check_abort()
                    if not waiting:
                        set_phase_status("Exploring World - Waiting for a Move")
                        waiting = True
                    try:
                        request = exploration.next_request(0)
                    except queue.Empty:
                        plan = tracker.take_plan()
                        if plan is not None:
                            waiting = False
                            started = monotonic()
                            page, message = completion.extend(plan, tracker, exploration)
                            tracker.publish(page, message, duration=monotonic()-started)
                        elif (plan := tracker.take_refinement()) is not None:
                            waiting = False
                            page, message = completion.extend(plan, tracker, exploration)
                            tracker.finish_refinement(page, message)
                        else:
                            # Wake immediately on a predicted view or an Extend Here
                            # click. The timeout services saves, leave and idle work.
                            with tracker.condition:
                                tracker.condition.wait_for(lambda: tracker.pending is not None, timeout=.08)
                        continue
                    if request is None:
                        break
                    waiting = False
                    saved, count = tracker.snapshot(manifest, request.get("sample"))
                    if "save" in request:
                        set_phase_status("Saving World")
                        data = world_file.build(saved, world, render(world, world_file.camera(saved)))
                        exploration.publish("saved", data=data, moves=count)
                        del data
                    elif "render" in request:
                        frames = movie(world, world_file.ORIGIN, saved["segments"], exploration.left, width=width, height=height)
                        if frames is None:
                            break
                        exploration.publish("rendered", frames=frames, fps=FPS, record=request["render"], moves=count)
                        del frames
        finally:
            if stream is not None:
                stream.tracker = None
                stream.world.base = None
            exploration.publish("ended")
