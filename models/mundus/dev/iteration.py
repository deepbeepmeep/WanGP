# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""One move of the walk: render from the new position, complete the panorama, add it to the training data."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from models.mundus.dev.completion import Completer, parked
from models.mundus.dev.depth import TrustedFaces, estimate_depth
from models.mundus.dev.generate.erp import erp_to_faces
from models.mundus.dev.render.cubemap import CubemapRenderer
from models.mundus.dev.render.faces import CUBE_FACES
from models.mundus.dev.render.frame import WalkDirection, WalkFrame
from models.mundus.dev.render.types import RenderBundle, RenderedPanorama
from models.mundus.dev.train.emit import build_iteration_views
from models.mundus.dev.train.layers import FacePaths


@dataclass(frozen=True, slots=True)
class Step:
    """A camera move: its number, direction, distance and the point it starts from."""

    index: int
    direction: WalkDirection
    tz: float
    anchor: list[float] | None


@dataclass(frozen=True, slots=True)
class RenderedStep:
    """What the splats show from the new position."""

    bundles: list[RenderBundle]
    known: RenderedPanorama


class Iteration:
    """Runs the moves of a walk."""

    def __init__(self, completer: Completer, frame: WalkFrame) -> None:
        self.completer, self.frame = completer, frame
        self.face_batch = None if completer.runtime.resident else 1

    def render(self, world: nn.ParameterDict, step: Step) -> RenderedStep:
        """Render the six faces and the panorama from the new position, in smaller batches when memory runs out."""
        renderer = CubemapRenderer(splats=world, frame=self.frame)
        resolution = self.completer.panorama.height
        while True:
            try:
                rendered = renderer.render_faces(
                    list(CUBE_FACES),
                    step.direction,
                    step.tz,
                    resolution,
                    anchor=step.anchor,
                    max_batch=self.face_batch,
                )
                known = renderer.render_panorama(
                    step.direction,
                    step.tz,
                    resolution,
                    resolution,
                    step.anchor,
                    self.face_batch or len(CUBE_FACES),
                ).cpu()
                return RenderedStep([rendered[face.name] for face in CUBE_FACES], known)
            except torch.OutOfMemoryError:
                batch = self.face_batch or len(CUBE_FACES)
                if batch == 1:
                    raise
                self.face_batch = max(1, batch // 2)
            torch.cuda.empty_cache()

    def augment(self, rendered: RenderedStep, step: Step) -> None:
        """Complete the panorama and add its views and points to the training data."""
        bundles = rendered.bundles
        runtime, corpus = self.completer.runtime, self.completer.corpus
        with parked(corpus, enabled=not runtime.resident):
            completion = self.completer(bundles, rendered.known, self.frame)
            device = completion.image.device
            generated = torch.from_numpy(np.stack(completion.masks)).to(device)
            depth = estimate_depth(
                completion.image,
                completion.sky,
                generated,
                TrustedFaces.of(bundles, device),
                runtime.depth(),
                device=device,
            )
        faces = erp_to_faces(bundles, completion.image)
        paths = {
            face.name: FacePaths(bundle, faces[index], completion.masks[index], completion.islands[index])
            for index, (face, bundle) in enumerate(zip(CUBE_FACES, bundles, strict=True))
        }
        tag = f"iter{step.index:02d}_{step.direction}"
        corpus.add(build_iteration_views(paths, depth, iter_tag=tag))
