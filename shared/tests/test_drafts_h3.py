# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Synthetic CPU execution of H3's real generation body, without inference imports or weights."""
import ast
import copy
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from models.minimax_h3.drafts import restore, snapshot
from shared.drafts.contract import DraftError

ROOT = Path(__file__).resolve().parents[2]
TREE = ast.parse((ROOT / "models/minimax_h3/pipeline.py").read_text(encoding="utf-8"))


class Context:
    mode = "create"

    def stage(self, tensors, metadata):
        json.dumps(metadata, allow_nan=False)
        self.tensors, self.metadata = tensors, metadata

    def restore(self):
        return self.tensors, self.metadata


def _runtime():
    ns = dict(torch=torch, np=np, F=F, math=math, os=os, Image=Image,
              __package__="models.minimax_h3", H3_PHASE_2_NOISE_LEVEL_START_DEFAULT=0.8)
    # Load the actual constants and pure pipeline helpers, but no inference imports.
    nodes = [copy.deepcopy(node) for node in TREE.body if isinstance(node, (ast.Assign, ast.FunctionDef))
             and not (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets))]
    generate = copy.deepcopy(next(n for n in ast.walk(TREE) if isinstance(n, ast.FunctionDef) and n.name == "generate"))
    generate.decorator_list = []
    prepare = copy.deepcopy(next(n for n in ast.walk(TREE) if isinstance(n, ast.FunctionDef) and n.name == "_prepare_condition_rows"))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes + [generate, prepare], type_ignores=[])), "<H3 synthetic>", "exec"), ns)
    ns.update(
        H3_REGENERATE_IC_LORA="ic", H3_REGENERATE_LORA="regenerate", H3_HYPERFLOW_LORA="hyperflow",
        H3_REGENERATE_IC_TASK="IC task", H3_DIALOGUE_GENERATION=False,
        H3_CONTROL_LATENT_CONTINUATION=False, H3_AUDIO_REFINEMENT_SETTING="audio_refinement",
        H3_IMAGE_MODEL="image", HYPERFLOW_VIDEO_SHIFT=12, HYPERFLOW_STEPS=(6,),
        PIKA_SOLVER="pika", DMAD_SOLVER="dmad", LCM_SOLVER="lcm", DWD_TWO_PHASE={},
        REFERENCE_LORA=False, VISUAL_COND_TIMESTEP=0.9,
        anyflow2_body_steps=lambda *a: None, h3_grouped_masking_enabled=lambda *a: False,
        normalize_frame_count=lambda n, *a: max(5, math.ceil((n - 5) / 17) * 17 + 5),
        normalize_overlap=lambda n, *a: (n, None),
        normalize_self_refiner_plan=lambda *a, **k: ([], None),
        offload=SimpleNamespace(set_step_no_for_lora=lambda *a: None),
        update_loras_slists=lambda *a, **k: None, tqdm=lambda it, **k: it,
        convert_video_tensor_to_uint8_chunked=lambda x: x.add(1).mul(127.5).clamp(0,255).byte(),
        pack_audio=lambda x: x.permute(0, 3, 2, 1).reshape(-1, 32),
        unpack_audio=lambda x: x.reshape(1, -1, 2, 32).permute(0, 3, 2, 1),
        patchify_video=lambda x, patch: x.permute(0, 2, 3, 4, 1).reshape(-1, 24),
        LATENTS_MEAN=[0.1] * 24, LATENTS_STD=[0.9] * 24,
        reference_video_frame_limit=lambda count, fps: 360,
    )
    return ns


class Transformer:
    endpoint_gate = cache = pdd_num_steps = dwd_head = None
    control_layers = step_heads = False

    def __init__(self):
        self.patch_size = (1, 1, 1)
        self.calls = []
        self.conditions = []
        self.sigmas = []
        self.adapters = []
        self.hyperflow = []

    def preprocess_text_embeds(self, context):
        return context

    def __call__(self, video, audio, *args, **kwargs):
        assert not self.resume or self.upscales, "phase-one sampling on resume"
        self.calls.append((video.clone(), audio.clone()))
        self.sigmas.append(float(args[0]))
        self.adapters.append(copy.deepcopy(getattr(self, "_loras_scaling", {})))
        payload = args[-1]
        self.hyperflow.append(payload.get("hyperflow_lora"))
        self.conditions.append({key: None if payload.get(key) is None else payload[key].clone()
                                for key in ("cond_video_rows", "cond_audio_rows")})
        return video.mul(0.03).add(0.01), audio.mul(0.02)


class Pipeline:
    world = image_model = fixed_prompt = remake_mode = None
    audio_only = source_edit = h3_image = ptd = recycle_latents = False
    _phase_2_loras = None
    _interrupt = False
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self, ns, reference=False, resume=False):
        self.ns, self.reference_mode, self.resume = ns, reference, resume
        self.transformer = Transformer()
        self.prompts = []
        self.upscales = []
        self.video_references = []
        self.image_references = []
        self.transformer.resume = resume
        self.transformer.upscales = self.upscales
        self.vae = SimpleNamespace(upsampling=False, _model_dtype=torch.float32, decode=self.decode)
        self.audio_vae = SimpleNamespace(decode=lambda a: a[:, :2, 0].repeat_interleave(800, -1))
        self.generate = ns["generate"].__get__(self)
        self._prepare_condition_rows = ns["_prepare_condition_rows"].__get__(self)

    def _use_shared_components(self): pass
    def _use_transformer(self): pass
    def _check_abort(self): pass
    def _set_interrupt_state(self): pass
    def _configure_tiling(self, size): pass
    def _compresses_references(self, *args): return None
    def _reference_lora_name(self): return ""
    def _hyperflow_lora_offsets(self, *args): return None

    def _waveform(self, *args):
        assert not self.resume, "phase-one audio preparation on resume"
        return None

    def _prepare_audio_references(self, sources):
        assert not self.resume, "phase-one references on resume"
        return [torch.ones(1,32,2,3) for source in sources if source is not None]

    def _add_audio_reference(self, source, presentation, latents, refs):
        latents.append(source)
        refs.append({"kind": "audio", "ref_audio_t": source.shape[-1]})
        presentation.append({"type": "audio"})

    def _encode_prompt(self, prompt, presentation):
        assert not self.resume or self.upscales, "phase-one prompt encoding on resume"
        self.prompts.append(prompt)
        return torch.zeros(1), None

    def _early_stop_requested(self): return False

    def latent_upscaler(self, video, scale, target_size, **kwargs):
        self.upscales.append(video.clone())
        return F.interpolate(video, size=target_size, mode="nearest")

    def decode(self, video, rounding):
        frames = F.interpolate(video[:, :3], size=(5, video.shape[-2]*16, video.shape[-1]*16), mode="nearest")
        return frames.add(1).mul(127.5).clamp(0,255).byte()

    def _add_image_condition(self, video, frame, presentation, latents, keyframes, **kwargs):
        latents.append(torch.full((1,24,1,video.shape[-2]//16,video.shape[-1]//16), float(video.mean())))
        keyframes.append({"anchor": kwargs.get("anchor") or "first", "latent_frame_count": 1})
        presentation.append({"type": "image"})

    def _add_image_reference(self, image, width, height, size, presentation, latents, refs):
        self.image_references.append(image)
        latents.append(torch.ones(1,24,1,height//16,width//16))
        refs.append({"kind": "image"})
        presentation.append({"type": "image"})

    def _add_video_reference(self, video, soundtrack, fps, presentation, latents, audios, refs, latent=None):
        latent = torch.ones(1,24,2,video.shape[-2]//16,video.shape[-1]//16) if latent is None else latent
        self.video_references.append(latent.clone())
        latents.append(latent)
        refs.append(dict(kind="video", latent_t=latent.shape[2], latent_h=latent.shape[3], latent_w=latent.shape[4], ref_audio_t=0))
        presentation.append({"type": "video"})


@pytest.mark.parametrize("route", ["fl", "ref", "ic", "regenerate"])
@pytest.mark.parametrize("tiled", [False, True])
def test_cold_resume_matches_uninterrupted_and_preview(route, tiled):
    ns = _runtime()
    settings = dict(input_prompt="scene", frame_num=5, height=64, width=64, sampling_steps=2,
                    sampling_steps2=3, seed=123, guide_phases=2, video_prompt_type="~" if tiled else "")
    if route in ("ic", "regenerate"):
        settings.update(loras_selected=[route], loras_slists={"phase1":[0.0], "phase2":[1.0], "shared":[False]})
    inputs = dict(image_start=torch.zeros(3,1,64,64), image_end=torch.ones(3,1,64,64))
    if route == "ref":
        settings["video_prompt_type"] += "V-"
        settings["audio_prompt_type"] = "A"
        inputs.update(input_frames=torch.full((3,5,64,64), 0.3), audio_guide="removed.wav")
    if route in ("ref", "ic"):
        inputs["input_ref_images"] = [Image.new("RGB", (64,64), "red")]
    baseline = Pipeline(ns, route in ("ref", "ic"))
    expected = baseline.generate(**settings, **inputs)
    draft = Pipeline(ns, route in ("ref", "ic"))
    context = Context()
    preview = draft.generate(**settings, **inputs, draft_context=context)
    assert len(draft.transformer.calls) == 2
    assert len(draft.prompts) == 1
    assert not draft.upscales
    assert preview["overridden_inputs"]["resolution"] == "32x32"
    raw = restore(context)
    assert raw["video"].dtype == torch.float32
    assert raw["audio"].shape[-1] == round(5 / 24 * 40) + 5
    # Fresh runtime, no source files/images, and no phase-one helper calls allowed.
    context.mode = "finalize"
    final = Pipeline(ns, route in ("ref", "ic"), resume=True)
    actual = final.generate(**settings, draft_context=context)
    assert len(final.prompts) == 1
    assert len(final.transformer.calls) == (12 if tiled else 3)
    assert torch.equal(final.upscales[0], baseline.upscales[0])
    for (v, a), (ev, ea) in zip(final.transformer.calls, baseline.transformer.calls[2:]):
        assert torch.equal(v, ev)
        assert torch.equal(a, ea)
    for actual_rows, expected_rows in zip(final.transformer.conditions, baseline.transformer.conditions[2:]):
        for key in actual_rows:
            if expected_rows[key] is None:
                assert actual_rows[key] is None
            else:
                assert torch.equal(actual_rows[key], expected_rows[key])
    assert torch.equal(expected["x"], actual["x"])
    assert np.array_equal(expected["audio"], actual["audio"])
    assert np.array_equal(preview["audio"], actual["audio"])
    context.mode = "preview"
    decoder = Pipeline(ns, route in ("ref", "ic"), resume=True)
    again = decoder.generate(**settings, draft_context=context)
    assert not decoder.transformer.calls and not decoder.prompts and not decoder.upscales
    assert torch.equal(again["x"], preview["x"])
    assert np.array_equal(again["audio"], preview["audio"])


def test_snapshot_is_independent_and_bad_checkpoint_raises_shared_error():
    context = Context()
    source = torch.ones(1,24,2,2,2, dtype=torch.bfloat16)
    tensors, metadata = snapshot({"video": source})
    source.zero_()
    assert tensors["tensor_0"].sum() > 0
    assert tensors["tensor_0"].dtype == torch.bfloat16
    context.stage(tensors, metadata)
    with pytest.raises(DraftError) as error:
        restore(context)
    assert error.value.code == "draft_corrupt"


def test_unsupported_route_fails_before_any_model_work():
    model = Pipeline(_runtime())
    with pytest.raises(DraftError) as error:
        model.generate("scene", guide_phases=1, draft_context=Context())
    assert error.value.code == "draft_unsupported"
    assert not model.transformer.calls


@pytest.mark.parametrize("source", ["fl2va", "ref2va"])
@pytest.mark.parametrize("suffix", ["", "_pruned"])
@pytest.mark.parametrize("style", ["precise", "creative"])
def test_styled_restore_uses_runtime_schedule_and_active_loras(source, suffix, style):
    from shared.utils.loras_mutipliers import update_loras_slists

    ns = _runtime()
    settings = dict(input_prompt="scene", frame_num=5, height=64, width=64,
                    sampling_steps=2, sampling_steps2=3, seed=123, guide_phases=2,
                    shift=9, video_prompt_type="~")
    context = Context()
    inputs = dict(image_start=torch.zeros(3, 1, 64, 64), image_end=torch.ones(3, 1, 64, 64))
    if source == "ref2va":
        inputs["input_ref_images"] = [Image.new("RGB", (64, 64), "red")]
    preview = Pipeline(ns, source == "ref2va").generate(**settings, **inputs, draft_context=context)
    saved = restore(context)
    context.mode, context.style = "finalize", style
    context.reservation = SimpleNamespace(recipe={"model_type": f"minimax_h3_{source}{suffix}"})
    precise = style == "precise"
    names = ["hyperflow", "ic", "lms_sharp"] if precise else ["lightx2v_v1.3"]
    sigmas = [0.696852, 0.468753] if precise else [0.9035, 0.8041535, 0.6046848]
    schedule = dict(phase1=[0.0] * len(names), phase2=[1.0] * len(names),
                    phase3=[0.0] * len(names), shared=[False] * len(names))
    # Exercise production schedule expansion and mmgp adapter activation, on CPU only.
    ns["update_loras_slists"] = update_loras_slists
    from mmgp import offload
    ns["offload"].set_step_no_for_lora = offload.set_step_no_for_lora
    final = Pipeline(ns, precise or source == "ref2va", resume=True)
    if precise:
        final._hyperflow_lora_offsets = lambda path: {"offsets": True}
    settings.update(shift=12 if precise else 6, custom_sigmas=[None, sigmas],
                    loras_selected=names, loras_slists=schedule)
    actual = final.generate(**settings, draft_context=context)
    assert final.transformer.sigmas == pytest.approx(sigmas)
    assert final.transformer._loras_active_adapters == [str(i) for i in range(len(names))]
    assert final.transformer.adapters == [{str(i): [1.0] * len(sigmas) for i in range(len(names))}] * len(sigmas)
    assert final.transformer._lora_step_no == len(sigmas) - 1
    assert np.array_equal(actual["audio"], preview["audio"])
    assert actual["x"].shape[-2:] == (64, 64)
    if precise:
        assert final.prompts == ["IC task\n\nScene description: scene"]
        assert final.transformer.conditions[0]["cond_video_rows"] is not None
        assert torch.equal(final.video_references[0], saved["video"])
        assert final.transformer.hyperflow == [({"offsets": True}, 1.0)] * len(sigmas)
    else:
        assert final.prompts == ["scene"]
        assert final.transformer.hyperflow == [None] * len(sigmas)
        assert len(final.image_references) == (1 if source == "ref2va" else 0)
        if source == "ref2va":
            assert np.array_equal(np.array(final.image_references[0]), np.array(inputs["input_ref_images"][0]))
    assert torch.equal(restore(context)["video"], saved["video"])


@pytest.mark.parametrize("style,source,target", [
    ("", "fl2va", True), ("creative", "fl2va", True),
    ("precise", "ref2va", False), ("precise", "unknown", True),
    ("unknown", "fl2va", False),
])
def test_restore_rejects_unapproved_route_switch(style, source, target):
    context = Context()
    Pipeline(_runtime(), source == "ref2va").generate(
        "scene", frame_num=5, height=64, width=64, sampling_steps=2,
        guide_phases=2, draft_context=context)
    context.mode, context.style = "finalize", style
    context.reservation = SimpleNamespace(recipe={"model_type": f"minimax_h3_{source}"})
    with pytest.raises(DraftError) as error:
        restore(context, reference_mode=target)
    assert error.value.code == ("draft_unsupported" if style == "unknown" else "draft_incompatible")
