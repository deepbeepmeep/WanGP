# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""CPU tests execute the production entrypoints with synthetic model operations.

AST loading avoids importing GPU-only model/offload dependencies or loading weights.
"""
import ast
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterator

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
PIPELINES = ROOT / "models/ltx2/ltx_pipelines"


def load_adapter():
    import sys
    name = "_ltx_draft_adapter_test"
    spec = importlib.util.spec_from_file_location(name, PIPELINES / "drafts.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module._audio_types = lambda: {}
    return module


class Context:
    def __init__(self, mode, payload=None):
        self.mode, self.payload = mode, payload
        self.staged = False

    def stage(self, tensors, metadata):
        assert all(t.device.type == "cpu" for t in tensors.values())
        self.payload = ({k: v.clone() for k, v in tensors.items()}, copy.deepcopy(metadata))
        self.staged = True

    def restore(self):
        return copy.deepcopy(self.payload)


def pipeline(family, monkeypatch):
    adapter = load_adapter()
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(adapter, "prepare_images", lambda entries, *args: list(entries or []))
    monkeypatch.setattr(adapter, "image_conditionings", lambda entries, *args, **kw: list(entries))
    filename = "distilled.py" if family == "distilled" else "ti2vid_two_stages.py"
    tree = ast.parse((PIPELINES / filename).read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in {"DistilledPipeline", "TI2VidTwoStagesPipeline"})
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")

    def denoise(**kw):
        shape = kw["output_shape"]
        events.append(("denoise", shape.height, shape.width))
        video = kw.get("initial_video_latent")
        if video is not None:
            events.append(("refine", kw["sigmas"].tolist(), kw["freeze_audio"], float(kw["audio_noise_scale"])))
        if video is None:
            video = torch.zeros(1, 1, (shape.frames - 1) // 8 + 1, shape.height // 32, shape.width // 32)
        video = video + torch.rand(video.shape, generator=kw["noiser"].generator)
        audio = kw.get("initial_audio_latent")
        audio = torch.zeros(1, 1, 2, 1) if audio is None else audio.clone()
        audio += torch.rand(audio.shape, generator=kw["noiser"].generator) * kw.get("audio_noise_scale", 1)
        states = SimpleNamespace(latent=video), SimpleNamespace(latent=audio)
        return kw["denoising_loop_fn"](kw["sigmas"], *states, kw["stepper"])

    def decode(latents, decoder, tiling, **kw):
        events.append(("decode", kw["expected_height"], kw["expected_width"]))
        value = latents[0].sum().item()
        value += torch.rand((), generator=kw.get("generator")).item()
        return torch.tensor(value)

    def upsample(**kw):
        events.append(("upsample",))
        return kw["latent"].repeat_interleave(2, -1).repeat_interleave(2, -2)

    def model(*args):
        events.append(("model", *args))
        return SimpleNamespace(tokenizer=None)

    def loop(**kw):
        events.append(("pass", kw["pass_no"]))
        return kw["video_state"], kw["audio_state"]

    env = {
        "torch": torch, "drafts": adapter, "SimpleNamespace": SimpleNamespace,
        "Callable": Callable, "Iterator": Iterator,
        "TilingConfig": object, "LatentState": object, "DiffusionStepProtocol": object,
        "VideoLatentTools": object, "VideoPixelShape": lambda **kw: SimpleNamespace(**kw),
        "GaussianNoiser": lambda generator: SimpleNamespace(generator=generator),
        "EulerDiffusionStep": object, "EulerAncestralDiffusionStep": object,
        "Res2sDiffusionStep": object, "CFGGuider": lambda scale: None,
        "CFGStarRescalingGuider": lambda scale: None, "LtxAPGGuider": lambda scale: None,
        "LTX2Scheduler": lambda: SimpleNamespace(execute=lambda **kw: torch.tensor([1., 0.])),
        "assert_resolution": lambda **kw: None, "cleanup_memory": lambda: None,
        "bind_interrupt_check": lambda *args: None,
        "resolve_text_connectors": lambda *args: (None, None, None),
        "encode_prompt_relay": lambda *args, **kw: None, "parse_prompt_relay": lambda prompt: None,
        "build_editanything_reference_conditioning": lambda *args, **kw: ([], None, None),
        "image_conditionings_by_replacing_latent": lambda **kw: kw["images"],
        "image_conditionings_by_adding_guiding_latent": lambda **kw: kw["images"],
        "prepare_mask_injection": lambda **kw: None,
        "denoise_audio_video": denoise, "euler_denoising_loop": loop,
        "guider_denoising_func": lambda *args, **kw: None,
        "simple_denoising_func": lambda **kw: None,
        "upsample_video": upsample, "vae_decode_video_to_tensor": decode,
        "vae_decode_audio": lambda latent, *args: latent.clone(),
        "DISTILLED_SIGMA_VALUES": [1., 0.], "STAGE_2_DISTILLED_SIGMA_VALUES": [.5, 0.],
        "DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES": [.5, 0.],
        "LTX23_USE_DISTILLED_8_STEPS_STAGE_2_SIGMAS": False,
        "DEFAULT_NEGATIVE_PROMPT": "", "_env_flag": lambda *args: False,
        "_align_seq_len": lambda context, length: context,
        "_BENCH_TRANSFORMER_ENV": "", "_TransformerBenchWrapper": lambda model, **kw: model,
    }
    ast_module = ast.Module(body=[method], type_ignores=[])
    exec(compile(ast_module, str(PIPELINES / filename), "exec"), env)
    instance = SimpleNamespace(
        device="cpu", pipeline_components=SimpleNamespace(), text_encoder_cache=SimpleNamespace(
            encode=lambda *args, **kw: [(torch.ones(1, 2, 3), torch.ones(1, 2, 3)) for _ in args[1]]
        ), _get_model=model, _get_stage_model=model, _joyai_echo=None,
        _joyai_echo_reference_conditionings=lambda *args: ([], [], None),
    )
    kwargs = dict(prompt="shot", seed=17, height=64, width=128, num_frames=9, frame_rate=24., images=[])
    if family == "dev":
        kwargs.update(negative_prompt="", num_inference_steps=2, cfg_guidance_scale=4.)
    def run(context=None, **overrides):
        args = dict(kwargs, **overrides)
        if context is not None:
            args["draft_context"] = context
        return env["__call__"](instance, **args)
    return run, events, adapter


@pytest.mark.parametrize("family", ["dev", "distilled"])
def test_cold_resume_refines_video_only_and_preview_is_low(family, monkeypatch):
    run, events, _ = pipeline(family, monkeypatch)
    torch.manual_seed(123)
    run()
    assert ("refine", [.5, 0.], False, .5) in events
    assert [e for e in events if e[0] == "pass"] == [("pass", 1), ("pass", 2)]
    events.clear()
    context = Context("create")
    torch.manual_seed(123)
    preview = run(context)
    assert context.staged
    assert [e for e in events if e[0] == "pass"] == [("pass", 1)]
    assert ("decode", 32, 64) in events
    assert not any(e[0] == "upsample" for e in events)
    # A new model adapter, cache and RNG instances emulate a restarted worker.
    resumed, events, _ = pipeline(family, monkeypatch)
    actual = resumed(Context("finalize", context.payload))
    assert ("refine", pytest.approx([.6, .3, 0.]), True, 0.) in events
    assert torch.equal(preview[1], actual[1])
    assert [e for e in events if e[0] == "pass"] == [("pass", 2)]
    assert not any(e[0] == "model" and "text_encoder" in e for e in events)
    events.clear()
    redecoded = resumed(Context("preview", context.payload))
    assert torch.equal(preview[0], redecoded[0])
    assert torch.equal(preview[1], redecoded[1])
    assert not any(e[0] in {"pass", "upsample", "denoise"} for e in events)


@pytest.mark.parametrize("family", ["dev", "distilled"])
def test_legacy_single_phase_retains_full_geometry(family, monkeypatch):
    run, events, _ = pipeline(family, monkeypatch)
    run(skip_stage_2=True)
    assert ("pass", 0) in events
    assert ("decode", 64, 128) in events
    assert not any(e[0] == "upsample" for e in events)


@pytest.mark.parametrize("family", ["dev", "distilled"])
def test_unsupported_state_rejected_before_model_work(family, monkeypatch):
    from shared.drafts.contract import DraftError
    run, events, _ = pipeline(family, monkeypatch)
    with pytest.raises(DraftError, match="draft_unsupported"):
        run(Context("create"), masking_source={})
    assert not events


def test_restore_rejects_recipe_mismatch_and_payload_corruption():
    from shared.drafts.contract import DraftError
    adapter = load_adapter()
    generator = torch.Generator().manual_seed(7)
    ctx = Context("create")
    adapter.stage(ctx, "dev", (64, 128, 9, 24.), {
        "video": torch.zeros(1, 1, 2, 1, 2), "audio": torch.zeros(1, 1, 2, 1),
        "images": [], "guides": [], "audio_conditionings": None, "audio_identity_guidance_scale": 0.,
        "v_context_p": torch.ones(1, 2, 3), "a_context_p": torch.ones(1, 2, 3),
    }, {"noise": generator})
    generator_state = generator.get_state().clone()
    torch.rand(3, generator=generator)
    adapter.restore(Context("finalize", ctx.payload), "dev", (64, 128, 9, 24.), "cpu", {"noise": generator})
    assert torch.equal(generator_state, generator.get_state())
    with pytest.raises(DraftError, match="draft_incompatible"):
        adapter.restore(Context("finalize", ctx.payload), "distilled", (64, 128, 9, 24.), "cpu", {"noise": generator})
    tensors, metadata = copy.deepcopy(ctx.payload)
    del tensors["tensor_0"]
    with pytest.raises(DraftError, match="draft_corrupt"):
        adapter.restore(Context("finalize", (tensors, metadata)), "dev", (64, 128, 9, 24.), "cpu", {"noise": generator})


@pytest.mark.parametrize("family", ["dev", "distilled"])
def test_finalize_keeps_conditioning_and_replaces_custom_stage_two_sigmas(family, monkeypatch):
    run, events, _ = pipeline(family, monkeypatch)
    options = dict(
        images=[torch.tensor(2.)], guiding_images_stage2=[torch.tensor(3.)],
        audio_identity_guidance_scale=2., custom_sigmas=[[.9, .4], [.3, .1]],
    )
    if family == "distilled":
        options.update(NAG_scale=2., use_ancestral_sampler=True)
    torch.manual_seed(123)
    expected = run(**options)
    assert ("refine", pytest.approx([.3, .1, 0.]), True, 0.) in events
    ctx = Context("create")
    torch.manual_seed(123)
    run(ctx, **options)
    resumed, events, _ = pipeline(family, monkeypatch)
    # No image inputs are present in this new call.
    actual = resumed(Context("finalize", ctx.payload), **{k: v for k, v in options.items() if k not in {"images", "guiding_images_stage2", "audio_identity_guidance_scale"}})
    assert ("refine", pytest.approx([.6, .3, 0.]), True, 0.) in events
    assert torch.equal(expected[0], actual[0])
    assert torch.equal(expected[1], actual[1])
    assert [e for e in events if e[0] == "pass"] == [("pass", 2)]


@pytest.mark.parametrize("family", ["dev", "distilled"])
@pytest.mark.parametrize("mode", ["finalize", "preview"])
def test_wrapper_restored_job_bypasses_attachment_preparation(family, mode):
    import math
    from contextlib import nullcontext
    adapter = load_adapter()
    tree = ast.parse((ROOT / "models/ltx2/ltx2.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LTX2")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "generate")
    method.body = [n for n in method.body if not (
        isinstance(n, ast.ImportFrom) and n.module == "ltx_pipelines"
    )]
    calls = []

    class Dev:
        def __call__(self, **kw):
            calls.append(kw)
            h, w = kw["height"], kw["width"]
            if mode == "preview":
                h, w = h // 2, w // 2
            return torch.zeros(9, h, w, 3), torch.zeros(2, 9)

    def collect(video, **kw):
        assert tuple(video.shape[:3]) == (kw["expected_frames"], kw["expected_height"], kw["expected_width"])
        return video.permute(3, 0, 1, 2)

    env = dict(
        torch=torch, math=math, drafts=adapter, nullcontext=nullcontext,
        generation_progress=lambda function: function,
        VIDEO_PROMPT_HDR_OUTPUT_FLAG="hdr", TI2VidTwoStagesPipeline=Dev,
        _is_editanything_model=lambda model: False,
        _build_tiling_config=lambda *args: None,
        DEFAULT_NEGATIVE_PROMPT="", LTX2_ID_LORA_AUDIO_CFG_SCALE=4.,
        LTX2_INPAINTING_LAPLACIAN_BLEND=False, LTX2_OUTPAINTING_LAPLACIAN_BLEND=False,
        _collect_video_chunks=collect, AUDIO_SAMPLE_RATE=24000,
    )
    if family == "distilled":
        env["TI2VidTwoStagesPipeline"] = type("OtherDev", (), {})
    exec(compile(ast.Module(body=[method], type_ignores=[]), "ltx2_wrapper", "exec"), env)
    instance = SimpleNamespace(
        _interrupt=False, base_model_type="ltx2_25_22B",
        model_def={"ltx2_pipeline": "distilled" if family == "distilled" else "two_stage"},
        pipeline=Dev(), vae=SimpleNamespace(tile_latents=None),
        vocoder=SimpleNamespace(output_sampling_rate=24000),
    )
    context = Context(mode)
    result = env["generate"](instance, "saved prompt", frame_num=9, height=64, width=128, draft_context=context)
    expected = (32, 64) if mode == "preview" else (64, 128)
    assert tuple(result["x"].shape[-2:]) == expected
    assert calls[0]["draft_context"] is context
    assert calls[0]["images"] == []
    assert calls[0]["audio_conditionings"] is None
    if mode == "preview":
        assert result["overridden_inputs"]["resolution"] == "64x32"
    else:
        assert result["overridden_inputs"]["num_inference_steps2"] == 2
