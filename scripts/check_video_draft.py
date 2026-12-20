# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Run as a module in separate processes for baseline, create and finalize."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

from shared.api import WanGPSession


def describe(tensor):
    if tensor is None:
        return None
    import torch
    raw = torch.as_tensor(tensor).detach().cpu().contiguous()
    return dict(shape=list(raw.shape), dtype=str(raw.dtype),
                sha256=hashlib.sha256(memoryview(raw.view(torch.uint8).numpy())).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baseline", "create", "finalize"])
    parser.add_argument("directory", type=Path, help="Private directory for reports and draft ID")
    parser.add_argument("--resolution", default="1280x704")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    session = WanGPSession(config_path=args.config, cli_args=["--offline", "--profile", "4"]).ensure_ready()
    from models.ltx2.ltx_pipelines import distilled
    import torch

    settings = dict(model_type="ltx2_25_22B_distilled", guidance_phases=2, num_inference_steps=8,
                    seed=42, video_length=121, force_fps=24, resolution=args.resolution,
                    prompt="A blue train crosses a stone viaduct. The camera pans right.",
                    _api={"return_media": True})
    original = distilled.denoise_audio_video
    report = {"passes": {}}

    def trace(**kwargs):
        phase = "high" if "initial_video_latent" in kwargs else "low"
        if phase in report["passes"] or (args.mode, phase) in (("create", "high"), ("finalize", "low")):
            raise AssertionError(f"Unexpected {phase} denoise in {args.mode}")
        start = time.perf_counter()
        inputs = [describe(kwargs.get(f"initial_{kind}_latent")) for kind in ("video", "audio")]
        if args.mode == "finalize":
            torch.testing.assert_close(kwargs["sigmas"].cpu(), torch.tensor([0.60, 0.30, 0.0]))
            assert kwargs["freeze_audio"] and kwargs["audio_noise_scale"] == 0
        states = original(**kwargs)
        outputs = [describe(state.latent) for state in states]
        report["passes"][phase] = dict(steps=len(kwargs["sigmas"]) - 1, inputs=inputs, outputs=outputs)
        report[phase + "_seconds"] = time.perf_counter() - start
        return states

    start = time.perf_counter()
    with patch.object(distilled, "denoise_audio_video", trace):
        if args.mode == "finalize":
            draft = json.loads((directory / "create.json").read_text())
            job = session.submit_draft_final(draft["id"], return_media=True)
        else:
            settings["draft_mode"] = "create" if args.mode == "create" else "off"
            job = session.submit_task(settings)
        result = job.result()
    if not result.success:
        raise RuntimeError(result.errors)
    artifact, = result.artifacts
    report.update(seconds=time.perf_counter() - start, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                  frames=describe(artifact.video_tensor_uint8), pcm=describe(artifact.audio_tensor),
                  fps=artifact.fps, sample_rate=artifact.audio_sampling_rate)
    if artifact.draft:
        report.update(id=artifact.draft.id, cache_bytes=artifact.draft.cache_bytes)
    (directory / f"{args.mode}.json").write_text(json.dumps(report, indent=2))
    expected = {"low": 8, "high": 3}
    if args.mode != "baseline":
        del expected["high" if args.mode == "create" else "low"]
        baseline = json.loads((directory / "baseline.json").read_text())
        if args.mode == "create":
            assert baseline["passes"]["low"] == report["passes"]["low"]
        else:
            expected["high"] = 2
            assert artifact.source_draft_id == draft["id"]
            assert report["passes"]["high"]["inputs"] == baseline["passes"]["high"]["inputs"]
            assert report["frames"]["shape"] == baseline["frames"]["shape"]
            for key in ("pcm", "fps", "sample_rate"):
                assert report[key] == draft[key], key
    assert {k: v["steps"] for k, v in report["passes"].items()} == expected
    print(f"Verified {args.mode} in {report['seconds']:.1f}s")


if __name__ == "__main__":
    main()
