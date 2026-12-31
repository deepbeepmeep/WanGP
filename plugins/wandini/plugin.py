# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The WanDini canvas is served by WanGP. Model work stays in WanGP's web session."""
import filecmp
import re
import threading
from functools import cached_property
from pathlib import Path

import gradio as gr
from shared.utils.plugins import WAN2GPPlugin, WorkspaceSession

from . import intelligence
from .store import Store

ICON = """<svg viewBox="0 0 24 24" fill="none" stroke="var(--body-text-color, currentColor)" stroke-width="1.7"
    stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="m3 17.5 9.5-9.5 3.5 3.5L6.5 21a1 1 0 0 1-1.4 0L3 18.9a1 1 0 0 1 0-1.4ZM9.5 11l3.5 3.5"/>
    <path d="M18.5 1v8M14.5 5h8M5 3v5M2.5 5.5h5M18.5 15v6m-3-3h6"/>
</svg>"""


class WanDiniPlugin(WAN2GPPlugin):
    deepy_workspace_icon = "🪄"

    def __init__(self):
        super().__init__()
        self.name = "WanDini"
        self.version = "1.0.0"
        self._selection_lock = threading.Lock()
        self._tab_active = True

    def on_tab_select(self, state):
        with self._selection_lock:
            self._tab_active = True

    def on_tab_deselect(self, state):
        from shared.utils.process_locks import force_release_GPU_resident

        with self._selection_lock:
            self._tab_active = False
            force_release_GPU_resident(state, "wandini")

    def release_selection_gpu(self, client):
        from preprocessing.sam3 import masks
        from shared.utils.process_locks import main_generation_running

        # A tab switch can finish before the selection job. A paused generation
        # also resumes without making a fresh request for the GPU.
        with self._selection_lock:
            if self._tab_active and not main_generation_running(self.state.value):
                client.release_gpu("wandini", "WanDini", on_take=masks.suspend)
            else:
                try:
                    masks.suspend()
                finally:
                    client.release_gpu("wandini", "WanDini")

    def setup_ui(self):
        self.request_component("state")
        self.request_global("args")
        self.request_global("server_config")
        self.request_global("get_model_def")
        self.add_tab("wandini", "WanDini", self.create_ui, icon=ICON)
        self.register_web_app("/wandini", self.create_web_app)
        self.register_workspace_provider(self.owns_workspace, self.prepare_workspace_delete, icon=self.deepy_workspace_icon,
                                         picker_svg=(Path(__file__).parent / "web" / "wand.svg").read_text(encoding="utf-8"),
                                         legacy_icon=self.legacy_workspace_icon, history_sessions=self.history_sessions)
        self.register_deepy_toolbox("Read WanDini projects and propose reversible image and typography edits for review.",
                                   guide="Use projects then document. Submit changes with propose. The user reviews them in WanDini. " + intelligence.GUIDE)
        self.register_deepy_action(self.projects, uses_gpu=False)
        self.register_deepy_action(self.document, uses_gpu=False, example={"project": "PROJECT_ID"})
        self.register_deepy_action(self.propose, uses_gpu=False, parameters={"changes": {"type": "array", "items": intelligence.Change.model_json_schema()}},
                                   example={"project": "PROJECT_ID", "revision": 1, "changes": [{"layer": 1, "name": "Move left", "x": 0.3}]})
        # This bridge only validates the attachment. ctx.call applies the inspector's
        # own vision policy, so don't suspend Deepy for a generic GPU tool as well.
        self.register_deepy_action(self.inspect, uses_gpu=False, listed=False, scripts=False, private=True)

    @cached_property
    def store(self):
        return Store(Path(self.args.settings or "settings").resolve() / "wandini", lambda: self.deepy)

    def owns_workspace(self, folder):
        return (folder.name == "media" and folder.parent.parent == self.store.root.resolve()
                and bool(re.fullmatch("[a-f0-9]{32}", folder.parent.name)))

    @staticmethod
    def history_sessions(folders):
        for folder in folders:
            project = folder.parent
            if (project / "current.json").is_file():
                for directory in (project / "sessions").glob("*"):
                    if re.fullmatch("[a-f0-9]{32}", directory.name):
                        yield WorkspaceSession(folder, directory, "#" + project.name)

    def legacy_workspace_icon(self, folder, icon):
        # A previous gallery may still be visible without a corresponding WanDini project.
        if icon not in (None, "🎨", self.deepy_workspace_icon):
            return False
        root = self.store.root.with_name("layers")
        return (folder in (root / "workspace", self.store.root / "workspace") or
                folder.name == "media" and folder.parent.parent == root and bool(re.fullmatch("[a-f0-9]{32}", folder.parent.name)))

    def prepare_workspace_delete(self, folder):
        project = folder.parent.name
        if not (self.store.folder(project) / "current.json").is_file():
            return "The image is already gone. Only its workspace will be removed.", [], None
        record = self.store.get(project)
        revision = record["revision"]
        warning = f'The WanDini image “{record["doc"]["title"]}”, its layers, versions and workspace media will move to the trash.'
        return warning, [project, revision], lambda: self.jobs.delete_project(project, revision)

    @cached_property
    def jobs(self):
        from .jobs import Jobs
        return Jobs(self)

    def create_web_app(self):
        from .api import create_app
        # Older installations used a single gallery, independent of the image workspaces.
        legacy = self.store.root / "workspace"
        if legacy.is_dir():
            self.deepy.ensure_workspace(self.name, legacy, create=False)
        return create_app(self)

    def create_ui(self):
        gr.HTML('<div class="wangp-addon-web-view"><iframe data-src="./wandini/?embedded=1" title="WanDini" '
                'allow="fullscreen; clipboard-write; clipboard-read" style="border:0;width:100%;height:calc(100dvh - 150px);background:#15171b"></iframe></div>', padding=False)

    def projects(self, ctx):
        """List saved WanDini project IDs, names, revisions and layer counts."""
        return {"projects": self.store.index()}

    def document(self, ctx, project: str):
        """Read a project and its editable properties in stacking order. Use layer numbers to propose changes."""
        return intelligence.describe(self.store.get(project))

    def propose(self, ctx, project: str, revision: int, changes: list[dict]):
        """Send an edit plan to WanDini for review at this revision. Nothing is applied automatically."""
        record = self.store.get(project)
        if record["revision"] != revision:
            raise ValueError("The canvas changed. Read document again.")
        proposal = intelligence.validate_plan(record, changes)
        self.jobs.propose(record, proposal)
        return {"review": "Open the project in WanDini to preview the changes.", "count": len(proposal)}

    def inspect(self, ctx, media_id: str):
        """Inspect the composition attached to this request. Supply the visual gallery ID."""
        job = self.jobs.inspecting
        if not job or not media_id.startswith("visual:") or not filecmp.cmp(ctx.resolve(media_id), self.store.asset(job.preview), shallow=False):
            raise ValueError("Use the preview attached to the current WanDini request.")
        job.check()
        if not job.visual_report:
            question = job.question or "In up to 100 words describe the visible subjects, their positions, colors, lettering and space available for text."
            result = ctx.call("wangp_toolbox", {"action": "inspect_media", "arguments": {"media_inputs": [{"media_id": media_id}], "question": question}})
            job.check()
            job.visual_report = str((result.get("result") or result).get("answer") or "").strip()[:3000]
            if not job.visual_report:
                raise ValueError("The visual inspector returned no description.")
            job.update("Planning Edits")
        report = {"status": "done", "visual_report": job.visual_report}
        if job.edit_context is not None:
            report["editing_task"] = job.edit_context
        return report
