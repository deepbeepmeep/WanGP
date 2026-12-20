# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Exercise the real job boundary and public artifact contract without a GPU."""
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from shared.api import GeneratedArtifact, WanGPSession, build_api_output_artifact_payload
from shared.drafts import service
from shared.drafts.contract import DraftError
from shared.drafts.store import DraftStore


MODEL = "ltx2_25_22B_distilled"
TASK = dict(model_type=MODEL, resolution="1280x704", guidance_phases=2, video_length=121,
            force_fps="24", draft_mode="create", prompt="original", seed=-1)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("WAN_GP_DRAFT_MODELS", MODEL)
    return DraftStore(tmp_path / "private", "workspace", "owner")


def test_ordinary_generation_does_not_open_cache():
    @service.generation(lambda _: pytest.fail("ordinary task opened a store"), [])
    def generate(task, send_cmd, **settings):
        assert service.current() is None
        return settings

    assert generate({}, None, seed=3) == {"seed": 3}


@pytest.mark.parametrize("model", sorted(service.LTX))
def test_default_capability_is_limited_to_qualified_preset(monkeypatch, model):
    monkeypatch.delenv("WAN_GP_DRAFT_MODELS", raising=False)
    assert service.capability(model)["routes"] == ["text_8_2"]
    for steps in (2, 3):
        assert service.plan(dict(TASK, model_type=model, num_inference_steps2=steps)).preview_resolution == "640x352"
    with pytest.raises(DraftError, match="untiled"):
        service.plan(dict(TASK, model_type=model, video_prompt_type="~"))


@pytest.mark.parametrize("model", sorted(service.H3))
def test_h3_drafts_enabled_without_environment_flag(monkeypatch, model):
    monkeypatch.delenv("WAN_GP_DRAFT_MODELS", raising=False)
    capability = service.capability(model)
    assert capability["enabled"] and capability["experimental"]
    assert not capability["supported"]
    assert service.plan(dict(TASK, model_type=model, num_inference_steps=20, video_length=124)).eligible


@pytest.mark.parametrize("unsupported", [
    dict(image_mode=1), dict(batch_size=2), dict(video_source="video.mp4"),
    dict(guidance_phases=1), dict(draft_id="conflict"), dict(model_type="other"),
    dict(sliding_window_size=41), dict(resolution="1920x1080"), dict(delivery_crop="1920x1080"),
])
def test_reject_before_sampling(store, unsupported):
    with pytest.raises(DraftError, match="draft_unsupported"):
        service.plan({**TASK, **unsupported})


def test_stage_commit_replay_and_failure(store, tmp_path):
    weights = tmp_path / "model"
    weights.write_bytes(b"test weights")
    output = tmp_path / "out.mp4"
    calls = []

    @service.generation(lambda _: store, ["image_start"])
    def generate(task, send_cmd, **settings):
        ctx = service.current()
        calls.append(ctx.mode)
        ctx.dispatch(prompt="enhanced", alt_prompt="", seed=42, fps=24, frames=121,
                     size=(704, 1280), files=[weights], identity={"adapter": 1}, windows=1)
        if ctx.mode == "create":
            ctx.stage({"raw": torch.tensor([42.])}, {})
            with pytest.raises(DraftError, match="draft_busy"):
                store.delete(ctx.id)
        else:
            assert settings["seed"] == 42 and settings["prompt"] == "enhanced"
            assert settings.get("image_start") is None
            assert ctx.restore()[0]["raw"].item() == 42
        if task.get("fail"):
            raise RuntimeError("decode failed")
        output.write_bytes(b"video")
        return ctx.publish(output)

    with pytest.raises(RuntimeError):
        generate({"fail": True}, None, **TASK, state={})
    assert service.current() is None
    assert not any(info.can_finalize for info in store.list())
    pending, = store.list()
    assert pending.status == "pending"
    recovered = generate({}, None, draft_mode="preview", draft_id=pending.id, state={})
    assert recovered.id == pending.id and recovered.can_finalize
    info = generate({}, None, **TASK, state={}, image_start=object())
    assert info.can_finalize
    output.unlink()
    request = dict(draft_mode="finalize", draft_id=info.id)
    with pytest.raises(DraftError, match="locked"):
        service.reserve(store, dict(request, seed=10))
    with pytest.raises(RuntimeError):
        generate({"fail": True}, None, **request, state={})
    assert store.get(info.id).can_finalize
    generate({}, None, **request, state={})
    assert store.get(info.id).final_paths == (str(output),)
    weights.write_bytes(b"different")
    with pytest.raises(DraftError, match="draft_asset_changed"):
        generate({}, None, **request, state={})
    assert calls == ["create", "preview", "create", "finalize", "finalize"]


def test_model_changed_since_load(tmp_path):
    model = tmp_path / "loaded"
    model.write_bytes(b"loaded checkpoint")
    loaded = service.file_identities([model])
    model.write_bytes(b"different checkpoint")
    with pytest.raises(DraftError, match="draft_asset_changed"):
        service.fingerprint(loaded)


@pytest.mark.parametrize("source", sorted(service.H3))
@pytest.mark.parametrize("style", ["precise", "creative"])
def test_h3_style_is_resolved_from_locked_recipe(source, style, tmp_path):
    from models.minimax_h3.draft_styles import LORAS

    precise = style == "precise"
    target = source.replace("fl2va", "ref2va") if precise else source
    settings = dict(TASK, model_type=source, video_length=124, video_prompt_type="~",
                    activated_loras=["original"], sample_solver="ralston", seed=42)
    original = settings.copy()
    recipe = dict(settings=settings, model_type=source, target_resolution="1280x704")
    lease = SimpleNamespace(recipe=recipe)
    request = service.request("saved", draft_style=style)
    params = service.resolve(lease, service.intent(request))
    assert service.resolve(lease, service.intent(params)) == params
    assert params["model_type"] == target and params["sample_solver"] == "euler"
    assert params["video_prompt_type"] == "" and params["seed"] == 42
    assert params["flow_shift"] == (12 if precise else 6)
    assert params["num_inference_steps2"] == (2 if precise else 3)
    assert params["loras_multipliers"] == ("0;1 0;1 0;1|" if precise else "0;1|")
    assert [p.split("/")[-1] for p in params["activated_loras"]] == list(LORAS[style])
    assert settings == original

    def component(name):
        path = tmp_path / name
        path.write_bytes(name.encode())
        return str(path)

    fl, ref = component("MiniMax-H3-FL2VA_int8.safetensors"), component("MiniMax-H3-Ref2VA_int8.safetensors")
    shared, old = component("vae"), component("original")
    recipe["assets"] = service.fingerprint([fl if "fl2va" in source else ref, shared, old])
    recipe["identity"] = dict(model=source, loras=[old], attention="sdpa")
    adapters = [component(name) for name in LORAS[style]]
    files = [fl if "fl2va" in target else ref, shared, *adapters]
    identity = dict(model=target, loras=adapters, attention="sdpa")
    ctx = service.Execution(None, params, lease, [])
    args = dict(prompt="original", alt_prompt="", seed=42, fps=24, frames=124,
                size=(704, 1280), windows=1, files=files)
    ctx.dispatch(identity=identity, **args)
    for change in (dict(model="other"), dict(loras=[old]), dict(attention="different")):
        with pytest.raises(DraftError, match="draft_incompatible"):
            ctx.dispatch(identity={**identity, **change}, **args)
    with pytest.raises(DraftError, match="draft_incompatible"):
        ctx.dispatch(identity=identity, **dict(args, files=[p for p in files if p != shared]))


def test_only_h3_finals_accept_style():
    h3 = dict(TASK, model_type="minimax_h3_fl2va", draft_style="precise")
    for task in (h3, dict(h3, draft_mode="preview", draft_id="id"),
                 dict(h3, draft_mode="finalize", draft_id="id", draft_style="unknown"),
                 dict(TASK, draft_mode="finalize", draft_id="id", draft_style="creative")):
        with pytest.raises(DraftError, match="Precise or Creative"):
            service.plan(task)


def test_background_queue_preserves_authorized_workspace_and_agent(store, tmp_path):
    recipe = dict(TASK, target_resolution="1280x704", preview_resolution="640x352", settings=TASK)
    draft_id = store.stage(recipe, {"video": torch.ones(1)}, {})
    path = tmp_path / "video.mp4"
    path.write_bytes(b"video")
    store.publish(draft_id, path)
    task = dict(id=12, params=dict(draft_mode="finalize", draft_id=draft_id), workspace_id="A", mcp_agent_id="agent")

    def lookup(state, workspace):
        assert state["view"] == "B" and workspace == "A"
        return store

    queued = service.queued_resume(task, {"view": "B"}, lookup,
                                   lambda id, params, plugins: dict(id=id, params=params))
    assert queued["workspace_id"] == "A" and queued["mcp_agent_id"] == "agent"
    with pytest.raises(DraftError, match="draft_busy"):
        store.delete(draft_id)
    queued.release()
    store.delete(draft_id)


def test_metadata_without_media_and_webui_path_replacement(store, tmp_path):
    info = store.stage(dict(TASK, target_resolution="1280x704", preview_resolution="640x352"),
                       {"x": torch.ones(2)}, {})
    draft = store.get(info)
    payload = build_api_output_artifact_payload("client", "clip.mp4", "video", None, None, 48000, 24,
                                                draft=asdict(draft), side_files={"note": b"text"})
    artifact = replace(GeneratedArtifact.from_payload(payload), path=str(tmp_path / "clip.mp4"))
    assert artifact.draft == draft and artifact.video_tensor_uint8 is None
    assert artifact.side_files == {"note": b"text"}
    assert WanGPSession._make_generation_error("draft_missing: unavailable").code == "draft_missing"
    assert "private" not in repr(payload)


def test_session_normalizes_id_before_model_lookup(store, monkeypatch):
    session = WanGPSession()
    monkeypatch.setattr(session, "_ensure_runtime", lambda: SimpleNamespace(module=None))
    task = session._normalize_task(service.request("opaque", return_media=True), task_index=1)
    assert task["params"]["draft_id"] == "opaque"
    assert task["plugin_data"]["api"]["return_media"]
    assert "model_type" not in task["params"]
    monkeypatch.setattr(session, "_draft_store", lambda: store)
    result = session.submit_draft_final("opaque").result()
    assert not result.success and result.errors[0].code == "draft_missing"
