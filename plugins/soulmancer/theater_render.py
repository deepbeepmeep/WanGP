# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Rebuild a Theater draft from the original voice tracks and timed model instructions."""
import json
import math
import shutil
from pathlib import Path

import numpy as np

from .recorder import TAIL_SECONDS


def save_opening(run, caption, first):
    # Speech, frame times and the run seed are already kept by Recorder. Only Draft needs
    # the exact captions and reference numbers the model actually consumed.
    folder = run.session.session_dir / "recordings" / run.run_id
    folder.mkdir(parents=True, exist_ok=True)
    if first:
        (folder / "opening.jpg").write_bytes(first)
    run.recipe = folder / "directions.jsonl"
    run.session.store._write_json(folder / "opening.json", dict(
        actor=run.session.cast_ids.index(run.avatar["id"]) + 1, caption=caption,
        identity=bool(run.resume), references=[Path(path).name for path, _, _ in run.look]))


def save_direction(run, read, batches):
    references = {ref: Path(run.reference_files[ref][0]).name
                  for batch in batches for instruction in batch for ref in instruction.get("refs", ())}
    with run.recipe.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(read=read, batches=batches, references=references)) + "\n")


def _replay(service, run, end, folder, size, config, progress, cancel, *, solo):
    """Keep the original audio index. Only the export reads the new picture track."""
    import cv2
    from PIL import Image
    from shared.utils import live_stream
    from .engine import (AVATAR_RATE, HEAD_SECONDS, CHUNK_SECONDS, CHUNK_FRAMES, video_kv_cache, render_plan,
                         idle_cache_modes)

    opening = service.store._read_json(run.folder / "opening.json")
    if not opening or run.meta["rate"] != AVATAR_RATE or run.meta.get("seed") is None:
        raise ValueError("This draft is missing its original rendering instructions.")
    root = run.folder.parent.parent
    portrait = root / f"source-{opening['actor']}"
    first = run.folder / "opening.jpg"
    if not first.exists():
        first = portrait
    directions = {}
    for event in service.store._read_lines(run.folder / "directions.jsonl"):
        directions.setdefault(event["read"], []).append(event)

    # Rebuild silence as well as speech. An interrupted or rewound take ends at
    # the last retained clip, even if its recording contains further lines.
    count = max(1, math.ceil((end - HEAD_SECONDS) / CHUNK_SECONDS - 1e-4))
    audio = np.zeros(count * round(CHUNK_SECONDS * AVATAR_RATE), np.float32)
    for t, samples in run.speech(0, end):
        offset = round((t - HEAD_SECONDS) * AVATAR_RATE)
        part = audio[offset:offset+len(samples)]
        part[:] = samples[:len(part)] / 32767.

    def image(name):
        with Image.open(root / Path(name).name) as ref:
            return ref.convert("RGB")

    refs = [image(name) for name in opening["references"]]
    positions = {i: i for i in range(1, len(refs)+1)}
    frames = []
    output = folder / (run.folder.name + ".bin")
    server = service.render_config
    resolution, upscale = render_plan(config, server)
    feed, placeholder = live_stream.create_feed(rate=AVATAR_RATE, channels=2, lead=None)

    # Rebuild the causal history from zero, but expose the same settled first
    # picture as the draft. Earlier timestamps include the portrait transition.
    first_kept = run.times[0]

    def pixels(batch, times):
        for frame, stamp in zip(batch, times):
            if cancel.is_set():
                break
            if stamp + 1e-4 < first_kept:
                continue
            ok, jpeg = cv2.imencode(".jpg", frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 96])
            if not ok:
                raise RuntimeError("Could not encode the Ultra picture track.")
            frames.append((stamp, data.tell(), jpeg.nbytes))
            data.write(jpeg)

    def listener(index, taken, speech):
        if cancel.is_set():
            feed.finish()
            return
        if not index:
            feed.stream.viewer_paces = True
            feed.stream.on_pixels = pixels
        for event in directions.get(index, ()):
            for ref, name in event["references"].items():
                if int(ref) not in positions:
                    positions[int(ref)] = feed.stream.add_references([image(name)])[0]
            for batch in event["batches"]:
                for instruction in batch:
                    instruction["refs"] = [positions[ref] for ref in instruction.get("refs", ())]
                feed.stream.instruct(batch)
        progress(index / count)

    try:
        feed.listener = listener
        feed.push(audio)  # single reads so instructions take effect on the recorded chunk
        with output.open("wb") as data:
            service.face.generate(str(first), placeholder, opening["caption"], resolution, run.meta["seed"],
                                  1 + count * CHUNK_FRAMES, video_kv_cache(config, server), upscale, idle_cache_modes(config, server),
                                  size=size, solo=solo, references=refs, dlss_stabilize=config.get("dlss_stabilize", True),
                                  identity_portrait=str(portrait) if opening["identity"] else None)
    finally:
        feed.close()
    if not cancel.is_set():
        if not frames or frames[-1][0] + 1 / run.meta["fps"] + .001 < end:
            raise RuntimeError("The Ultra render ended before the last recorded frame.")
        run.frames = frames
        run.times = [stamp for stamp, _, _ in frames]
        run.data = output.open("rb")


def render_play(service, conversation, segments, temp, progress, cancel):
    from .engine import avatar_weights, face_spec, render_plan, OWN_MODELS
    from .face import GUEST_PROFILE
    from .store import PDD_WEIGHTS
    from .theater import generate_media, media_workshop
    folder = service.store.conversation_dir(conversation)
    if any(segment["kind"] == "still" for segment in segments):
        raise ValueError("A line is missing its recording. Retake it before rendering in Ultra.")
    ends = {}
    for segment in segments:
        if segment["kind"] == "line":
            run = segment["run"]
            end = min(run.times[-1] + 1 / run.meta["fps"], segment["end"])
            if not segment["interrupted"]:
                tail = run.tail(segment["to"] - TAIL_SECONDS, segment["next"])
                if tail:
                    end = max(end, run.times[tail[-1]] + 1 / run.meta["fps"])
            ends[run] = max(ends.get(run, 0), end)
    if not ends or cancel.is_set():
        return
    config = dict(service.store.config(), upscaling="dlss2", resolution="720p")
    server = service.render_config
    weights = avatar_weights(config, server)
    config["weights"] = PDD_WEIGHTS.get(weights, weights)
    spec = face_spec(config, server)
    resolution = render_plan(config, server)[0]
    sources = [folder / f"source-{i+1}" for i in range(len(service.store.conversation_info(conversation)["cast"]))]
    if not all(path.is_file() for path in sources):
        raise ValueError("The draft is missing an original cast portrait.")
    solo = len(sources) == 1
    size = min((service.face.size(str(path), resolution, spec[0], solo=solo) for path in sources), key=lambda s: s[1] / s[0])
    total = sum(ends.values())
    if shutil.disk_usage(temp).free < total * size[0] * size[1] * 16:
        raise ValueError("Not enough disk space for the Ultra picture tracks.")
    for segment in segments:
        for item in segment.get("items", ()):
            if item.get("cutaway") and item.get("original") and item["kind"] == "video":
                if cancel.is_set():
                    return
                progress(0, "Rendering Full-Size Cutaway")
                workshop = media_workshop(service.plugin.deepy, service.store, conversation, {item["original"]["model_type"]})
                path = generate_media(workshop, item["original"], "video", "the original video template", cancel.is_set)
                if cancel.is_set():
                    return
                item["path"] = str(path)
    progress(0, "Loading Ultra Renderer")
    service.plugin.deepy.acquire_gpu("soulmancer_export", "Studio Export")
    try:
        if cancel.is_set():
            return
        service.plugin.hold_main_profile(GUEST_PROFILE, keep=OWN_MODELS)
        service.release_models()
        service.face.load(*spec)
        done = 0.
        for index, (run, end) in enumerate(ends.items(), 1):
            if cancel.is_set():
                return

            def update(fraction):
                progress(.85 * (done + fraction * end) / total, f"Rendering Ultra Video {index}/{len(ends)}")

            _replay(service, run, end, Path(temp), size, config, update, cancel, solo=solo)
            done += end
    finally:
        try:
            service.face.release()
            service.plugin.hold_main_profile(None)
        finally:
            service.plugin.deepy.release_gpu("soulmancer_export", "Studio Export")
            service.publish({"type": "transformer", "loaded": False})
