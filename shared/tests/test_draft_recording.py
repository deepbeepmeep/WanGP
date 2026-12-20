# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""CPU checks of the production publishing closure without importing the inference app."""
import ast
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from shared.api import WanGPSession, store_api_output_artifact
from shared.api_webui import WebUIQueueProbe
from shared.utils import workspace_storage
from shared.utils.gallery_sources import GALLERY_SOURCES, VIDEO
from shared.utils.media_recording import record_file_metadata


SOURCE = ast.parse((Path(__file__).resolve().parents[2] / "wgp.py").read_text(encoding="utf-8"))


def compile_function(name, namespace):
    node = next(n for n in ast.walk(SOURCE) if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<wgp publishing>", "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("mode", [None, "create", "preview", "finalize"])
@pytest.mark.parametrize("host_kind", ["shared", "plain_interactive", "headless", "headless_workspace"])
def test_publishing_routes_only_interactive_previews(tmp_path, mode, host_kind):
    gen = {key: [] for source in GALLERY_SOURCES for key in (source.files_key, source.settings_key)}
    state = {"gen": gen}  # Also exercise a plain dict with a registered interactive host.
    session = SimpleNamespace(_state=state)
    counts = WanGPSession._gallery_counts(session)
    old = tmp_path / "old.mp4"
    old.write_bytes(b"old gallery media")
    old_json = old.with_suffix(".json")
    old_json.write_text("old metadata")
    gen[VIDEO.files_key].append(str(old))
    gen[VIDEO.settings_key].append({"old": True})
    counts[VIDEO.id] += 1
    gen["last_gallery_source"] = "audio"
    events = []
    output = tmp_path / "output.mp4"

    class InteractiveHost:
        _state = state

    host = InteractiveHost() if host_kind == "plain_interactive" else None
    if host_kind == "headless_workspace":
        host = workspace_storage.HeadlessWorkspaceHost.__new__(workspace_storage.HeadlessWorkspaceHost)
        host._state = state
    if host:
        workspace_storage.register_host(host)

    def publish(path):
        assert Path(path).read_bytes() == b"new media"
        assert output.with_suffix(".json").is_file()
        events.append("publish")
        return None

    def queue(target):
        return {s.id: (target[s.files_key], target[s.settings_key]) for s in GALLERY_SOURCES}

    namespace = dict(
        shared_record_file_metadata=record_file_metadata, get_processed_queue=queue,
        server_config={"metadata_type": "json"}, lock=None, verbose_level=0,
        notifications=SimpleNamespace(record_generation=lambda *a, **k: events.append("notification")),
        write_output=lambda: output.write_bytes(b"new media"), video_path=str(output),
        configs={"client_id": "job"}, record_kwargs={}, side_files=None,
        output_video_frames=None, sample=None, output_new_audio_data=None, flashvsr_continue_cache=None,
        is_image=False, audio_only=False, video_file=object(), gen=gen, state=state,
        service_for=lambda s: object() if host_kind == "shared" else None,
        workspace_storage=workspace_storage, HybridService=InteractiveHost,
        process_side_files=lambda *a, **k: {}, api_return_side_files=False,
        draft=SimpleNamespace(mode=mode, id="draft-id", store=SimpleNamespace(workspace="assigned-workspace"), publish=publish) if mode else None,
        task={}, time=time, api_return_video_uint8=False, api_return_audio=False,
        return_flashvsr_continue_cache=False, mesh_outputs=False, world_only=False,
        output_audio_sampling_rate=None, output_fps=24, sample_is_hdr=False,
        store_api_output_artifact=store_api_output_artifact, client_id="job",
        send_cmd=lambda *args: events.append(args),
    )
    compile_function("record_file_metadata", namespace)
    started = time.time_ns()
    compile_function("record_output", namespace)()
    hidden = mode in ("create", "preview") and host_kind in ("shared", "plain_interactive")
    assert gen[VIDEO.files_key] == [str(old)] + ([] if hidden else [str(output)])
    assert gen["last_gallery_source"] == ("audio" if hidden else "video")
    assert WanGPSession._collect_outputs(session, counts) == ([] if hidden else [str(output.resolve())])
    assert output.read_bytes() == b"new media"
    assert json.loads(output.with_suffix(".json").read_text())["client_id"] == "job"
    assert "notification" in events
    assert events[-1] == (("output", {"record_gallery": False}) if hidden else ("output",))
    if mode:
        assert gen["api_output_artifacts"]["job"]["path"] == str(output)
        assert gen["draft_revision"][:3] == ("assigned-workspace", "draft-id", mode)
        assert gen["draft_revision"][3] >= started
        if hidden:
            # The real WebUI API probe must recover the path without a gallery entry.
            session._root = tmp_path
            session._workspace_gallery = lambda: gen
            session._peek_output_artifact = lambda key: WanGPSession._peek_output_artifact(session, key)
            session._consume_output_artifact = lambda key: WanGPSession._consume_output_artifact(session, key)
            probe = SimpleNamespace(
                _client_ids=["job"], _outputs_by_client_id={}, _errors_by_client_id={},
                _artifacts_by_client_id={}, _missing_output_since={},
                _logged_missing_output_client_ids=set(), _gen=gen, _session=session,
                _wgp=SimpleNamespace(get_processed_queue=queue),
                _find_outputs_for_client=lambda *a: [], _publish=lambda *a: None,
            )
            WebUIQueueProbe._check_outputs(probe, [])
            assert probe._outputs_by_client_id["job"] == [str(output.resolve())]
            assert probe._artifacts_by_client_id["job"].path == str(output.resolve())
    else:
        assert "draft_revision" not in gen
    assert old.read_bytes() == b"old gallery media"
    assert old_json.read_text() == "old metadata"


def test_metadata_only_does_not_replace_or_delete_gallery_files(tmp_path):
    old = tmp_path / "old.mp4"
    old.write_bytes(b"keep")
    old.with_suffix(".json").write_text("keep metadata")
    output = tmp_path / "preview.mp4"
    output.write_bytes(b"preview")
    gen = {"last_gallery_source": "audio"}
    record_file_metadata(str(output), {}, False, False, gen,
                         get_processed_queue=lambda _: pytest.fail("gallery accessed"),
                         metadata_choice="json", replaced_file=str(old), record_gallery=False)
    assert gen == {"last_gallery_source": "audio"}
    assert old.read_bytes() == b"keep"
    assert old.with_suffix(".json").read_text() == "keep metadata"
    assert "creation_timestamp" in json.loads(output.with_suffix(".json").read_text())


@pytest.mark.parametrize("data,background,expected", [
    ({"record_gallery": False}, False, False), (None, False, True), (None, True, False),
])
def test_output_refresh_signal(data, background, expected):
    handler = next(n for n in ast.walk(SOURCE) if isinstance(n, ast.If)
                   and isinstance(n.test, ast.Compare)
                   and isinstance(n.test.left, ast.Name) and n.test.left.id == "cmd"
                   and isinstance(n.test.comparators[0], ast.Constant)
                   and n.test.comparators[0].value == "output")
    assignment = next(n for n in handler.body if isinstance(n, ast.Assign)
                      and isinstance(n.targets[0], ast.Subscript)
                      and n.targets[0].slice.value == "refresh_tab")
    gen = {"api_active_queue_task": {"workspace_background": background}}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), "<output event>", "exec"), {"gen": gen, "data": data})
    assert gen["refresh_tab"] is expected
