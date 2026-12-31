# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Build the complete Dev scene before opening it for exploration."""
from dataclasses import replace
from functools import cached_property
from time import perf_counter

import torch
from torch import nn
from torch.nn.functional import normalize
from tqdm import tqdm

from shared.mesh3d.splats import splats_opencv_to_gltf
from shared.utils.phase_progress import check_abort, progress_context, set_phase_status
from .common import MIN_OPACITY
from .completion import Completer
from .depth.sky.moge import MogeSkyModel
from .depth.stage import DepthStage
from .difix import DifixRefiner
from .found.founder import found_scene
from .generate.constants import DIFIX_SEED
from .generate.flux import FluxFillInpainter
from .iteration import Iteration, Step
from .nav.directions import NoViableDirectionError
from .nav.geom import InvalidNavigationError
from .nav.parallax import camera_height
from .nav.planner import Planner
from .nav.step import founder_relative_offset, inside_founder_envelope
from .train.constants import SIZE_LIMIT
from .train.reach import shell_within_reach
from .train.shell import disocclusion_shell
from .train.sweep import World as SweepWorld, opacity_mask, sweep_views
from .train.trainer import train_world

class DevRuntime:
    """Request-scoped conditioning. MMGP owns all model residency."""
    def __init__(self, owner, prompt, device, tile, callback, resident):
        self.owner, self.description, self.device = owner, prompt, device
        self.resident = resident
        self.painter = FluxFillInpainter(owner, tile, callback)

    @cached_property
    def prompt(self):
        return self.owner.fill.prepare_prompt(self.description, self.device)

    def flux(self):
        return self.painter

    def depth(self):
        return DepthStage(self.owner.depth)

    def sky(self):
        return MogeSkyModel(self.owner.depth)

    def guided(self):
        return DifixRefiner(self.owner.difix_ref, self.owner.difix_ref_vae)

    def noref(self):
        return DifixRefiner(self.owner.difix, self.owner.difix_vae)

    def native(self):
        return DifixRefiner(self.owner.difix, self.owner.difix_vae, timestep=99)


@torch.inference_mode(False)
@torch.no_grad()
def complete(owner, geometry, prompt, tile, callback, *, iterations, resident, coverage=None):
    runtime = DevRuntime(owner, prompt, geometry.rgb.device, tile, callback, resident)
    set_phase_status("Preparing Initial Surface Points")
    check_abort()
    corpus = found_scene(replace(geometry, sky_mask=geometry.sky_mask | ~geometry.mask))
    scale = corpus.founder.scale
    world = train_world(corpus, base=True)
    set_phase_status("Planning Camera Moves")
    try:
        planner = Planner.create(corpus.founder.radial, world)
    except NoViableDirectionError:
        tqdm.write("Mundus Dev found no safe camera move. Keeping the fitted initial scene.")
        return _metric_splats(world, scale)
    iteration = Iteration(Completer(runtime, geometry, corpus), planner.frame)
    if coverage is not None:
        coverage["height"] = camera_height(planner.radial) / scale

    def bind():
        planner.renderer.splats = world

    moves = 0
    while moves < iterations:
        check_abort()
        set_phase_status("Planning Camera Moves")
        decision = planner.decide(bind, iterations - moves)
        planner.renderer.splats = nn.ParameterDict()
        if decision is None:
            break
        direction, tz, anchor = decision["direction"], decision["tz"], planner.anchor(decision)
        if not inside_founder_envelope(direction, tz, planner.frame, anchor):
            distance = founder_relative_offset(direction, tz, planner.frame, anchor).norm()
            raise InvalidNavigationError(f"Camera displacement {float(distance):.6f} exceeds the founder envelope")
        started = perf_counter()
        step = Step(moves + 1, direction, tz, anchor)
        with progress_context(f"Completing View {step.index}/{iterations}") as contextual:
            runtime.painter.callback = contextual or callback
            set_phase_status("Rendering Hidden Surfaces")
            rendered = iteration.render(world, step)
            del world
            check_abort()
            iteration.augment(rendered, step)
            del rendered
            world = train_world(corpus)
        planner.apply(decision)
        if coverage is not None:
            # These are absolute, founder-relative poses. A side passage starts
            # on its own trunk, never at the end of the last completed move.
            origin = anchor or [0., 0., 0.]
            target = founder_relative_offset(direction, tz, planner.frame, anchor).tolist()
            coverage["paths"].append([_viewer_point(point, scale) for point in (origin, target)])
        moves += 1
        tqdm.write(f"Mundus Dev completed view {moves}/{iterations} ({direction}) in {perf_counter()-started:.1f} s")

    del iteration
    if moves:
        check_abort()
        set_phase_status("Refining Views Along the Camera Path")
        sweep = SweepWorld.of(world, MIN_OPACITY)
        del world
        difix = runtime.noref()
        with difix.perspective():
            corpus.extend(sweep_views(sweep, corpus.views, lambda img, i: difix.refine_view(img, DIFIX_SEED + i),
                                      camera_height(planner.radial)))
        del sweep
        world = train_world(corpus, final=True)
        views = corpus.views
        del corpus
        check_abort()
        set_phase_status("Filling Remaining Surface Gaps")
        world, added = disocclusion_shell(world, views)
        check_abort()
        world = shell_within_reach(world, added, views)
    return _metric_splats(world, scale)


def _viewer_point(point, scale):
    """Same metric OpenCV to glTF conversion as the exported splats."""
    x, y, z = point
    return [x / scale, -y / scale, -z / scale]


def _metric_splats(world, scale):
    means, sizes = world["means"], world["scales"].exp()
    keep = opacity_mask(world, MIN_OPACITY) & (sizes.amax(-1) <= SIZE_LIMIT * means.norm(dim=-1))
    return splats_opencv_to_gltf(dict(
        means=means[keep] / scale, scales=sizes[keep] / scale,
        rotations=normalize(world["quats"][keep], dim=-1),
        opacities=world["opacities"][keep].sigmoid().reshape(-1),
        sh_dc=world["sh0"][keep, 0], sh_rest=None, sh_degree=0))
