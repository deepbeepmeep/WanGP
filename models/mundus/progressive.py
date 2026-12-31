# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A WanGP job serves one live viewer, or completes a single view for unattended use."""
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from mmgp import offload, runtime
import torch
from tqdm import tqdm

from shared.utils.phase_progress import check_abort, generation_progress, set_phase_status
from shared.mesh3d.splat_world import SplatWorld

from . import patches, settings
from .fill import Fill
from .moge3 import MoGe3
from .pipeline import export
from .prediction import Plan
from .session import Session


def bind_world(world, device):
    set_phase_status("Reading Gaussian Scene")
    scene = patches.read_scene(world.base_source(), device)
    distance = float(scene["means"][::min(512, max(len(scene["means"]) // 4096, 1))].norm(dim=1).median())
    if not distance > .001:
        raise ValueError("The scene has no usable depth at its origin.")
    world.bind(scene, distance)
    return distance


def find_view(world, plan, size, *, before=None, advance=0.):
    for pose, fraction in plan.candidates():
        check_abort()
        try:
            frame = patches.render(world.scene(pose.position, check_abort, before=before), pose, size)
        except ValueError as exc:
            reason = str(exc)
            continue
        missing = float(frame.holes.float().mean())
        if advance and plan.manual and missing < .001:
            # At the opening view there is usually nothing to complete. Probe
            # one short step ahead, limited by the nearest central surfaces.
            middle = frame.anchors[size*3//8:size*5//8, size*3//8:size*5//8]
            samples = middle[middle.isfinite()]
            if samples.numel() >= 128:
                travel = min(advance, .45 * float(samples.kthvalue(max(1, len(samples)//5)).values))
                eye = frame.center - travel * frame.rotation[:, 2]
                ahead = patches.Pose(tuple(eye.tolist()), pose.yaw, pose.pitch)
                try:
                    return find_view(world, Plan(pose, ahead, 0.), size, before=before)
                except ValueError:
                    pass  # The click can still fill a small gap in the current view.
        if missing < .001:
            reason = "Already covered. Move further or turn towards a gap."
        elif missing > .75 or float(frame.mask.float().mean()) > .9 or (frame.anchors.isfinite() & ~frame.mask).sum() < 128:
            reason = "Keep more of the existing scene in view."
        else:
            return pose, fraction, frame, missing
        del frame
    raise ValueError(reason)


class Progressive:
    def __init__(self, filenames, model_type, architecture, text_encoder_filename, save_quantized):
        if not settings.PROGRESSIVE_ENABLED:
            raise RuntimeError(settings.PROGRESSIVE_DISABLED)
        self._interrupt = False
        self.fill = Fill(filenames[0], text_encoder_filename, model_type, save_quantized)
        self.transformer = self.model = self.fill.transformer
        self.vae = self.fill.vae
        with torch.device("meta"):
            depth = MoGe3().bfloat16()
        offload.load_model_data(depth, filenames[1], default_dtype=None)
        depth._convertWeightsFloatTo = None
        self.depth = depth.eval().requires_grad_(False)
        # The two local checkpoints already include their packed weights and scales.
        # The text encoder runs once, before the repeated fill / decode / depth passes.
        self.repeated_bytes = sum(Path(file).stat().st_size for file in filenames[:2])
        self.repeated_bytes += sum(p.nbytes for p in self.vae.parameters())

    def pipe(self):
        pipe = {"transformer": self.transformer, "text_encoder": self.fill.encoder, "vae": self.vae, "depth": self.depth}
        # Leave room for the scene, activations, CUDA graphs and the browser. MMGP
        # still controls the amount kept resident under each profile and preload.
        if not torch.cuda.is_available() or runtime.free_vram() < self.repeated_bytes + (3 << 30):
            return pipe
        repeated = ("transformer", "vae", "depth")
        return {"pipe": pipe, "coTenantsMap": {k: [m for m in repeated if m != k] for k in repeated}}

    @generation_progress
    @torch.inference_mode()
    def generate(self, input_prompt, input_custom, seed, model_mode=None, custom_settings=None, VAE_tile_size=0,
                 callback=None, set_progress_status=None, **kwargs):
        options = custom_settings or {}
        size, steps = int(options.get("patch_size", 512)), int(options.get("fill_steps", 8))
        predictive_steps = int(options.get("predictive_steps", 4)) or steps
        if size not in (512, 768, 1024) or steps not in (8, 12, 16) or predictive_steps not in (4, 6, steps):
            raise ValueError("Unsupported Mundus patch size or denoising step count.")
        if not input_custom or not (input_prompt or "").strip():
            raise ValueError("Choose a Mundus PLY and describe the scene.")
        with SplatWorld(input_custom) as world:
            return self._walk(world, input_prompt, seed, model_mode, size, steps, predictive_steps, VAE_tile_size, callback)

    def _walk(self, world, input_prompt, seed, model_mode, size, steps, predictive_steps, VAE_tile_size, callback):
        distance = bind_world(world, runtime.execution_device(self.depth))
        scene = world.base
        origin = patches.OriginDepth(scene)
        history = []
        redirected = 0
        live = model_mode == "live"
        with Session(world.path, distance, world=world) if live else nullcontext() as session:
            def status(title, live_only=False):
                if not live_only:
                    set_phase_status(title)
                if session:
                    session.status(title)

            # Overlap text encoding with the browser's scene load and reuse it across views.
            status("Encoding Scene Prompt")
            conditioning = self.fill.prepare_prompt(input_prompt, scene["means"].device)
            if session:
                session.status("Walk to a New View")
            while True:
                if session:
                    set_phase_status("Exploring Mundus - Finish in the Live Viewer to Save")
                    pose = session.next()
                    if pose is None:
                        break
                    plan = session.current
                else:
                    pose = patches.Pose((0., 0., -.32 * distance), 0., 0.)
                    plan = Plan(pose, pose, 0., manual=True)
                check_abort()
                started = perf_counter()
                status("Looking Ahead" if plan.lead else "Finding Hidden Surfaces")
                try:
                    pose, fraction, frame, missing = find_view(world, plan, size)
                except ValueError as exc:
                    if not session:
                        raise
                    session.publish(None, str(exc))
                    continue
                render_done = perf_counter()
                step_seed = (int(seed) + len(history)) % (1 << 63)
                count_steps = steps if plan.manual else predictive_steps
                rgb = self.fill.paint(self, frame.rgb, frame.mask, conditioning, count_steps, step_seed,
                                      VAE_tile_size or 0, callback, status, session.redirected if session else None)
                check_abort()
                if rgb is None:
                    del frame
                    redirected += 1
                    session.publish(None, "Changing Direction")
                    continue
                status("Aligning New Geometry")
                paint_done = perf_counter()
                try:
                    addition, fit = patches.build(frame, rgb, self.depth, origin, status=status)
                    if len(addition["means"]) == 0:
                        raise ValueError("No compatible new surface. Try a nearby viewpoint.")
                except ValueError as exc:
                    if not session:
                        raise
                    session.publish(None, str(exc))
                    continue
                finally:
                    del frame, rgb
                check_abort()
                status("Adding New Surfaces")
                count = len(addition["means"])
                page = world.append(pose.position, addition)
                del addition
                duration = perf_counter() - started
                history.append(dict(camera=asdict(pose), source=asdict(plan.source), lead=plan.lead*fraction, page=page,
                                    viewer_seconds=plan.issued, steps=count_steps,
                                    seed=step_seed, splats=count, missing_fraction=missing, fit=fit,
                                    render_seconds=render_done-started, fill_seconds=paint_done-render_done, seconds=duration))
                tqdm.write(f"Mundus - Added {count:,} Splats in {duration:.2f} s (Fill {paint_done-render_done:.2f} s)")
                if session is None:
                    break
                session.publish(page, f"Added {count:,} splats in {duration:.1f} s", duration=duration)
            check_abort()
        data = {"size": size, "steps": steps, "views": history, "redirected": redirected,
                "streaming": {"pages": len(world.pages), "loads": world.loads, "evictions": world.evictions, "peak_splats": world.peak}}
        return export(world.scene((0., 0., 0.), check_abort), {"_extensions.json": json.dumps(data, indent=2).encode()}, world=world)
