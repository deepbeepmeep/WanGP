# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Gradio file transport for a continuous camera in a paged Gaussian world."""
import math
from pathlib import Path
import tempfile
import threading
from time import monotonic

from shared.mesh3d.splat_world import SplatWorld
from .strip_gallery import gradio_file_url


class SplatStream:
    """One reader per gallery exploration. Immutable PLY pages are served by WanGP itself."""
    def __init__(self, path, folder, manifest, steps, navigation=None):
        self.steps = steps
        self.lock = threading.Lock()
        self.tracker = None
        self.before_ready = []
        self.resuming = False
        self.last_seen = monotonic()
        self.distance = float(manifest["distance"])
        self.camera = manifest["camera"]
        if not math.isfinite(self.distance) or self.distance <= 0:
            raise ValueError("Invalid scene scale")
        folder.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=folder, prefix="scene-", ignore_cleanup_errors=True)
        self.folder = Path(self.temp.name)
        if Path(path).suffix.lower() != ".wgpworld":
            raise ValueError("Expected a world file")
        self.world = SplatWorld(path, cache_dir=self.folder)
        self.world.bind(None, self.distance)
        self.world.prepare_backing()
        self.staged = set()
        self.previous = set()
        base = self.folder / "base.ply"
        with base.open("xb") as output:
            self.world.write_base(output)
        self.initial = {"url": gradio_file_url(str(base)), "camera": {**self.camera, "distance": self.distance}, "loading": bool(steps)}
        if navigation:
            from shared.mesh3d.navigation import walk_rules
            rules = self.initial["navigation"] = walk_rules(navigation, self.world, self.distance)
            if "body" in rules:
                rules["grid"] = self._grid_url(base, self.world.root, sky=self.world.sky, surface_logit=self.world.surface_logit)
        # A capture includes foreground objects. Showing it behind the splats
        # would give them a second, stationary silhouette through every gap.
        self.initial["fillGaps"] = self.world.backing is not None

    def _grid_url(self, path, page, **kwargs):
        from shared.mesh3d.navigation import solid_cells
        grid = path.with_suffix(".bin")
        if not grid.exists():
            cells = solid_cells(page, self.initial["navigation"], **kwargs)
            grid.write_bytes(cells.tobytes())
        return gradio_file_url(str(grid))

    def attach(self, tracker):
        # Preserve the walk made during startup for Save and Replay, without queuing stale predictions.
        with self.lock:
            for sample in self.before_ready:
                tracker.request(sample)
            self.resuming = bool(self.before_ready)
            self.before_ready.clear()
            self.tracker = tracker

    def update(self, sample):
        with self.lock:
            self.last_seen = monotonic()
            tracker = self.tracker
            if tracker is not None:
                tracker.request(dict(sample, resuming=self.resuming))
                self.resuming = False
                state = tracker.state()
                ids = state.pop("pages")
            else:
                position = sample["position"]
                if len(position) != 3 or not all(math.isfinite(x) for x in position):
                    raise ValueError("Invalid viewpoint")
                ids = self.world.nearby(position)
                state = {"message": "", "count": 0, "loading": bool(self.steps)}
                if self.steps:
                    self.before_ready.append(dict(sample, track=True, auto=False))
            pages = []
            if self.world.backing is not None:
                serial, visible = self.world.shell(ids)
                if visible.any():
                    key = f"shell-{serial}"
                    path = self.folder / f"region-{key}.ply"
                    if not path.exists():
                        path.write_bytes(self.world.shell_payload(visible))
                    self.staged.add(key)
                    pages.append({"id": key, "url": gradio_file_url(str(path))})
            for index in ids:
                # The viewer keeps the old mesh until the new immutable URL has loaded.
                with self.world.lock:
                    revision = self.world.pages[index].revision
                    key = f"{index}-{revision}" if revision else index
                    path = self.folder / f"region-{key}.ply"
                    if not path.exists():
                        path.write_bytes(self.world.payload(index))
                    page = {"id": key, "url": gradio_file_url(str(path))}
                    if "grid" in self.initial.get("navigation", {}):
                        page["grid"] = self._grid_url(path, self.world.pages[index])
                self.staged.add(key)
                pages.append(page)
            # Keep the previous set during a handoff. The scene archive remains authoritative.
            current = {page["id"] for page in pages}
            for index in self.staged.difference(current, self.previous):
                try:
                    (self.folder / f"region-{index}.ply").unlink(missing_ok=True)
                    (self.folder / f"region-{index}.bin").unlink(missing_ok=True)
                    self.staged.remove(index)
                except PermissionError:
                    pass  # a Windows file response can still have it open
            self.previous = current
            return {**state, "pages": pages}

    def expire_when_idle(self, exploration):
        # Walk Only and a job still waiting for the GPU have no generation thread to close an abandoned tab.
        def watch():
            while not exploration.left.wait(60):
                if monotonic() - self.last_seen > 180:
                    exploration.leave()
                    break
        threading.Thread(target=watch, daemon=True).start()
