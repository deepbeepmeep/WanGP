# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Interactive exploration of a world of the Worlds gallery, server side. The gallery's full screen explorer exchanges JSON through
hidden request/response textboxes. Queued moves use separate pairs so encoders can finish concurrently:
- {"action": "start", "path", "seconds", "steps", "memory"}: remembers the viewer's Move, Quality and Memory choices in wgp_config.json
  ("world_explorer", per world model architecture) when they changed, and queues an exploration task for the world (its model and resolution
  from the world's manifest, the task settings from the model's menus),
  or, while a generation runs, explores at once by taking the GPU from it (the generation pauses until the viewer leaves), and answers
  once the world is ready ({"action": "ready"}), which takes the model loading when it is not loaded;
- {"action": "move", "path", "keys", "text", "seconds", "steps", "memory", "seq"}: one move (held keys as "w+left", key names of the world
  model's explorer controls, such as "jump" for game worlds; optional text event,
  denoising steps, history frames seen), answered with the URL of its clip and the move's GPU statistics ({"action": "clip", "url",
  "stats"}); when async_clip is requested, an earlier "generated" acknowledgement for the same seq lets the viewer queue more
  actions as soon as CPU frames exist, while the move worker encodes and writes the playback clip;
- {"action": "retire", "path", "viewer", "through"}: the moves the player has replaced, safe to remove from this viewer's temporary clips;
- {"action": "leave", "path"}: ends the exploration (and its task); the world restarts from its stored state next time;
- {"action": "render", "path", "record"}: the whole video explored so far (the world's own video, then the moves), recorded as a new
  video of the Video gallery (record true) or as a clip to replay ({"action": "rendered", "url", "recorded": its file name});
- {"action": "save", "path"}: the world as explored so far (its own segments, then the moves) saved as a new world of the Worlds gallery,
  to explore or continue later ({"action": "saved", "recorded": its file name}); the gallery shows it once the viewer leaves (refreshing
  it now would replace the viewer);
- {"action": "stats", "path"}: the whole GPU's VRAM use and load and the RAM ({"action": "stats", "stats"}), requested when statistics open
  and when the world becomes ready. Move responses also include updated statistics.
- With menus "viewer": "splat", ready carries a scene URL and camera. Camera samples use a separate unqueued channel and receive
  the nearby region URLs. A zero-step choice walks existing geometry without starting a model.
  An optional "navigation" dictionary enables shared walk controls. Supply an "origin" in viewer coordinates, a "radius" for
  local exploration and optionally "paths" as pairs of endpoints with a common "path_radius". Set "ground" to True to
  include connected, well-sampled ground near the original floor level and walk horizontally regardless of pitch.
  For splat collisions supply
  "head" and "body" radii and a vertical "drop" as fractions of camera "height" above the ground (estimated when omitted).
  Each rule is independent. Omit the radius or the body dimensions to offer only one control.
An exploration ends with {"action": "ended"} when its task stops (aborted from the queue); a request that fails answers
{"action": "error", "message"}.
The explorer is the same for every world model; what differs comes from the world's model handler, whose query_world_explorer(base model
type, manifest, memory) every world model (model def "world_outputs") implements. For the memory profile its worlds use (memory: {"profile",
"preload": whether that profile or the VRAM Preload setting keeps blocks in VRAM}) it gives {"controls": the names of the shared explorer
controls its model understands (shared.utils.world_instructions.CONTROLS: the keys the explorer captures, its help, whether it offers text
events), "seconds": [(value, label, frames)], "steps": [(value, label)] (one choice: no Quality menu), "memory": [(value, video seconds,
needs)] (value in the frames unit of "seconds"), "memory_title", "defaults": {"seconds", "steps", "memory"}, "task": settings of the
exploration task, optionally "queue_moves": True (the keys pressed while a move is generated make the next moves, in order)}.
An optional "start_setting" is a model dropdown definition, or a list of them. The viewer offers their choices before Explore, initially
from task.custom_settings or each setting's default. Queued tasks and borrowed sessions receive the chosen values in custom_settings."""
import json
import shutil
import threading
import traceback
import zipfile
from pathlib import Path

import imageio.v3 as iio

from shared.gradio.strip_gallery import gradio_file_url
from shared.utils.gallery_sources import WORLD

CLIP_FOLDER = ".world_exploration"  # in the outputs folder: the clips of the current explorations, removed when they end
MENUS = ("seconds", "steps", "memory")  # the viewer's Move, Quality and Memory menus
_config = {"config": None, "save": None, "model_def_of": None, "handler_of": None, "memory_profile_of": None}  # wgp_config.json, how to save a
# change of it, the model defs and handlers, the memory profile of a model's worlds (bind)
_START_TIMEOUT, _MOVE_TIMEOUT = 3600, 1800  # seconds: model loading or a busy queue can delay the start
_jobs, _clips, _saved = {}, {}, set()  # world path -> task, owned temporary clip paths; worlds whose saved world the gallery shows at leave
_clip_lock = threading.Lock()


def world_model_available(manifest):
    """Whether WanGP knows the model of a world: a world made by a model since removed or disabled can be watched, not explored."""
    return _config["model_def_of"](manifest["model_type"]) is not None


def explorer_menus(manifest):
    """The controls and menus of a world's explorer, from the world's model handler (query_world_explorer) for the memory profile its
    worlds use, with that profile ("memory_profile")."""
    model_type = manifest["model_type"]
    memory, architecture = _config["memory_profile_of"](model_type), _config["model_def_of"](model_type)["architecture"]
    return {**_config["handler_of"](model_type).query_world_explorer(architecture, manifest, memory), "memory_profile": memory}


def _saved_choices():
    """wgp_config.json "world_explorer": the last choices per world model architecture."""
    saved = (_config["config"] or {}).get("world_explorer") or {}
    return {key: value for key, value in saved.items() if isinstance(value, dict)}


def explorer_choices(manifest, menus=None):
    """The Move, Quality and Memory choices the viewer opens with for a world: those of the last exploration of a world of the same model
    architecture, where they still are menu choices, else the model's defaults."""
    menus = menus or explorer_menus(manifest)
    saved = _saved_choices().get(_config["model_def_of"](manifest["model_type"])["architecture"], {})
    return {key: saved[key] if saved.get(key) in [choice[0] for choice in menus[key]] else menus["defaults"][key] for key in MENUS}


def _remember_choices(request, manifest):
    menus = explorer_menus(manifest)
    choices = {key: request.get(key) for key in MENUS}  # the browser's values: kept only when they are menu choices
    choices = {key: next((choice[0] for choice in menus[key] if choice[0] == float(value or 0)), None) for key, value in choices.items()}
    if _config["save"] is not None and None not in choices.values() and choices != explorer_choices(manifest, menus):
        _config["save"]({**_saved_choices(), _config["model_def_of"](manifest["model_type"])["architecture"]: choices})


def _manifest(path):
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read("manifest.json"))


def _submit(state, settings):
    from shared.api import WanGPSession
    from shared.deepy.hybrid import service_for
    service = service_for(state)
    session = WanGPSession(webui_state=service._state, console_output=False, console_isatty=False, webui_append=True)
    session._gradio_webui_context = {"load_queue": service.load_inline_queue}
    return session.submit_task(settings)


def _wait(exploration, kinds, timeout, job=None, seq=None):
    """The next event of kinds (seq: of that move only); with the exploration's queued task (job), an error event when the task ends
    without one."""
    waited = 0.0
    while waited < timeout and not exploration.left.is_set():
        finished = job is not None and job.done  # SessionJob.done: a property
        event = exploration.next_event(0.5, seq, kinds=kinds)
        waited += 0.5
        if event is not None and event["type"] in kinds:
            return event
        if finished:
            errors = job.result().errors
            message = next((str(error).strip() for error in errors if str(error).strip()), "The exploration task ended before the world was ready.")
            return {"type": "error", "message": message}
    return None


def _remove_clips(path, exploration, through=None):
    with _clip_lock:
        files = _clips.get(path, {})
        remove = [clip for clip, (token, move) in files.items() if token == exploration.token
                  and (through is None or (move is not None and move <= through))]
    finished = []
    for clip in remove:
        try:
            Path(clip).unlink(missing_ok=True)
        except OSError:
            if through is not None:
                continue  # a Windows reader still holds the file; retry on the next handoff or leave
        finished.append(clip)
    with _clip_lock:
        for clip in finished:
            files.pop(clip, None)
        if not files and _clips.get(path) is files:
            _clips.pop(path)


def retire_clips(value):
    """An acknowledgement from the player after switching clips. Only its own completed move files are eligible."""
    from shared.utils.world_exploration import exploration_for
    data = json.loads(value)
    path, viewer, through = data["path"], data["viewer"], data["through"]
    exploration = exploration_for(path)
    if viewer and exploration is not None and exploration.viewer == viewer and type(through) is int and through > 0:
        _remove_clips(path, exploration, through)


def _write_clip(exploration, path, outputs_folder, suffix, event, move=None):
    if exploration.left.is_set():
        return None
    folder = Path(outputs_folder) / CLIP_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    clip = folder / f"{exploration.token}_{suffix}.mp4"
    partial = clip.with_suffix(".part.mp4")
    try:
        iio.imwrite(partial, event["frames"], fps=event["fps"], codec="libx264", quality=8)
        with _clip_lock:
            if exploration.left.is_set():
                return None
            partial.replace(clip)
            _clips.setdefault(path, {})[str(clip)] = (exploration.token, move)
        return gradio_file_url(str(clip))
    finally:
        partial.unlink(missing_ok=True)


def _explore_now(explore_now, state, model_type, exploration):
    try:
        explore_now(state, model_type, exploration.world_path)
    finally:
        exploration.publish("ended")  # also when the model could not start (its own end message comes first otherwise)


def move_responses(request, outputs_folder):
    """Yield a queued move's generation acknowledgement, then its clip once the MP4 is complete."""
    from shared.utils.world_exploration import exploration_for
    path, seq = request["path"], request.get("seq")
    exploration = exploration_for(path)
    if exploration is None or (request.get("viewer") is not None and exploration.viewer != request["viewer"]):
        yield {"action": "ended", "path": path}
        return
    keys = request.get("keys") or ""
    async_clip = seq is not None and request.get("async_clip")
    exploration.move({"keys": keys} if keys else None, request.get("text") or "", float(request["seconds"]),
                     int(request["steps"]), int(request["memory"]), seq, ordered=async_clip)
    event = _wait(exploration, ("clip", "ended"), _MOVE_TIMEOUT, seq=seq)
    if event is None or event["type"] == "ended":
        yield {"action": "ended", "path": path}
        return
    if async_clip:
        yield {"action": "generated", "path": path, "seq": seq}
    index = next(exploration.clip_numbers) if seq is None else seq
    stats = event.get("stats")
    url = _write_clip(exploration, path, outputs_folder, f"{index:04d}", event, move=index)
    del event  # release the decoded CPU frames before Gradio sends the final response
    yield {"action": "clip" if url else "ended", "path": path, "url": url, "stats": stats, "seq": seq, "clip_id": index}


def handle_request(state, request, outputs_folder, explore_now=None):
    from shared.utils.world_exploration import EXPLORE_PROMPT, exploration_for, open_exploration, start_settings
    request = json.loads(request)
    action, path = request["action"], request["path"]
    if action == "move":
        return json.dumps(list(move_responses(request, outputs_folder))[-1])
    if action == "stats":
        from shared.utils.stats import live_stats
        return json.dumps({"action": "stats", "path": path, "stats": live_stats()})
    if action == "start":
        manifest = _manifest(path)
        if not world_model_available(manifest):  # a page opened before the model was removed
            return json.dumps({"action": "error", "path": path, "message": f"the model of this world ({manifest['model_type']}) is not available"})
        _remember_choices(request, manifest)
        menus = explorer_menus(manifest)
        task = dict(menus["task"])
        settings = start_settings(menus)
        values = request.get("start_settings") or ({settings[0]["id"]: request["start_setting"]} if settings and "start_setting" in request else {})
        for setting in settings:
            if setting["id"] in values:
                value = values[setting["id"]]
                if value not in [choice for _, choice in setting["choices"]]:
                    raise ValueError(f"Invalid {setting['name']} choice.")
                task["custom_settings"] = {**task.get("custom_settings", {}), setting["id"]: value}
        previous = exploration_for(path)
        exploration = open_exploration(path, request.get("viewer"), task.get("custom_settings"))
        if previous is not None:
            _remove_clips(path, previous)
        if menus.get("viewer") == "splat":
            from .splat_stream import SplatStream
            try:
                steps = int(request.get("steps", menus["defaults"]["steps"]))
                if steps not in [value for value, _ in menus["steps"]]:
                    raise ValueError("Invalid exploration quality")
                exploration.scene = SplatStream(path, Path(outputs_folder) / CLIP_FOLDER, manifest, steps, menus.get("navigation"))
                exploration.scene.expire_when_idle(exploration)
                if not steps:
                    return json.dumps({"action": "ready", "path": path, "scene": exploration.scene.initial})
            except Exception:
                exploration.leave()
                raise
        settings = {"model_type": manifest["model_type"], "prompt": EXPLORE_PROMPT, "custom_guide": path, "resolution": f"{manifest['width']}x{manifest['height']}",
                    "guidance_scale": 1.0, "seed": 0, "multi_prompts_gen_type": "FG", **task}
        state["gen"]["last_gallery_source"] = WORLD.id  # the task records no output: the Worlds gallery stays shown when it ends
        from shared.utils.process_locks import main_generation_running
        try:
            if explore_now is not None and main_generation_running(state):  # not behind the running generation: it pauses meanwhile
                # A world's exploration task can use a different model from the one that built its initial scene.
                threading.Thread(target=_explore_now, args=(explore_now, state, settings["model_type"], exploration), daemon=True).start()
            else:
                _jobs[path] = _submit(state, settings)
        except Exception:
            exploration.leave()
            raise
        if exploration.scene is not None:
            # The spatial directory is usable while the model is queued or loading. The camera channel carries readiness.
            return json.dumps({"action": "ready", "path": path, "scene": exploration.scene.initial})
        event = _wait(exploration, ("ready", "ended"), _START_TIMEOUT, _jobs.get(path))
        if event is not None and event["type"] == "error":
            exploration.leave()
            return json.dumps({"action": "error", "path": path, "message": event["message"]})
        return json.dumps({"action": event["type"] if event else "ended", "path": path})
    exploration = exploration_for(path)
    if exploration is not None and request.get("viewer") is not None and request["viewer"] != exploration.viewer:
        return json.dumps({"action": "ended", "path": path})
    if action == "leave":
        if path in _saved:  # the worlds saved while exploring: the gallery shows them now
            _saved.discard(path)
            from shared.deepy.hybrid import service_for
            service_for(state).host_changed()
        if exploration is not None:
            exploration.leave()
            _remove_clips(path, exploration)
        _jobs.pop(path, None)
        return json.dumps({"action": "left", "path": path})
    if exploration is None or (exploration.scene is not None and not exploration.scene.steps):
        return json.dumps({"action": "ended", "path": path})
    sample = request.get("sample") if exploration.scene is not None else None
    if action == "render":
        exploration.render(bool(request.get("record")), sample)
        event = _wait(exploration, ("rendered", "ended"), _MOVE_TIMEOUT)
        if event is None or event["type"] == "ended":
            return json.dumps({"action": "ended", "path": path})
        if event["record"]:
            from shared.deepy.hybrid import service_for
            from shared.gradio.gallery_snapshots import add_exploration_video
            output = add_exploration_video(service_for(state), path, event["frames"], event["fps"], event["moves"])
            return json.dumps({"action": "rendered", "path": path, "url": gradio_file_url(str(output)), "recorded": output.name})
        url = _write_clip(exploration, path, outputs_folder, f"replay_{event['moves']:04d}", event)
        return json.dumps({"action": "rendered" if url else "ended", "path": path, "url": url})
    if action == "save":
        exploration.save(sample)
        event = _wait(exploration, ("saved", "ended"), _MOVE_TIMEOUT)
        if event is None or event["type"] == "ended":
            return json.dumps({"action": "ended", "path": path})
        from shared.deepy.hybrid import service_for
        from shared.gradio.gallery_snapshots import add_exploration_world
        output = add_exploration_world(service_for(state), path, event["data"], event["moves"])
        _saved.add(path)
        return json.dumps({"action": "saved", "path": path, "recorded": output.name})
    raise ValueError(f"Unknown world explorer action: {action}")


def camera_response(value):
    """Keep pose updates independent of slow generation, save and replay requests."""
    from shared.utils.world_exploration import exploration_for
    data = json.loads(value)
    reply = {key: data[key] for key in ("path", "viewer", "request")}
    exploration = exploration_for(reply["path"])
    scene = exploration.scene if exploration is not None and exploration.viewer == reply["viewer"] else None
    if scene is None or exploration.left.is_set():
        return json.dumps(dict(reply, action="ended"))
    try:
        if scene.steps and scene.tracker is None:
            job = _jobs.get(reply["path"])
            if job is not None and job.done:
                errors = job.result().errors
                if errors:
                    return json.dumps(dict(reply, action="error", message=str(errors[0])))
                return json.dumps(dict(reply, action="ended"))
            if exploration.next_event(0, kinds=("ended",)) is not None:
                return json.dumps(dict(reply, action="ended"))
        return json.dumps(dict(reply, action="camera", **scene.update(data["sample"])))
    except Exception as exc:
        return json.dumps(dict(reply, action="error", message=str(exc)))


def clear_clip_folder(outputs_folder):
    """Removes the clips left by explorations of a previous run."""
    shutil.rmtree(Path(outputs_folder) / CLIP_FOLDER, ignore_errors=True)


def bind(state, outputs_folder_of, model_def_of, handler_of, explore_now=None, config=None, save_choices=None, memory_profile_of=None):
    """The request / response textboxes of the Worlds gallery explorer (outputs_folder_of(state): the folder of its clips; model_def_of(model_type):
    a model's definition; handler_of(model_type): its handler, whose query_world_explorer gives the controls and menus of its worlds;
    explore_now(state, model_type, world_path): serves an exploration
    outside the queue, taking the GPU from a running generation; config: wgp_config.json, save_choices(choices): saves the viewer's choices
    in it; memory_profile_of(model_type): the memory profile of a model's worlds, {"profile", "preload"})."""
    _config.update(config=config, save=save_choices, model_def_of=model_def_of, handler_of=handler_of, memory_profile_of=memory_profile_of)
    import gradio as gr
    request = gr.Textbox(visible=False, elem_id="wangp_world_request")
    response = gr.Textbox(visible=False, elem_id="wangp_world_response")
    retired = gr.Textbox(visible=False, elem_id="wangp_world_retired")
    retired.input(retire_clips, inputs=[retired], outputs=[], queue=False, trigger_mode="always_last", show_progress="hidden", api_name=False)
    # each request runs on its own (a leave must not wait for a move being generated)
    def answer(state_value, value):
        payload = json.loads(value)
        try:
            result = json.loads(handle_request(state_value, value, outputs_folder_of(state_value), explore_now))
        except Exception as exc:  # the viewer shows the error instead of waiting for an answer that never comes
            traceback.print_exc()
            result = {"action": "error", "path": payload["path"], "message": str(exc) or exc.__class__.__name__}
        if result["action"] == "left":
            return gr.skip()  # the viewer has left; keep a freshly reopened viewer's control response
        return json.dumps({**result, "viewer": payload.get("viewer"), "request": payload.get("request")})

    def answer_move(state_value, value):
        payload = json.loads(value)
        try:
            for result in move_responses(payload, outputs_folder_of(state_value)):
                yield json.dumps({**result, "viewer": payload["viewer"]})
        except Exception as exc:
            traceback.print_exc()
            yield json.dumps({"action": "error", "path": payload["path"], "viewer": payload["viewer"], "message": str(exc) or exc.__class__.__name__})

    deliver = "(value) => { if (window.WangpWorld) window.WangpWorld.onResponse(value); }"
    camera = gr.Textbox(visible=False, elem_id="wangp_world_camera")
    camera_reply = gr.Textbox(visible=False, elem_id="wangp_world_camera_reply")
    camera.input(camera_response, inputs=[camera], outputs=[camera_reply], queue=False, show_progress="hidden", api_name=False)
    camera_reply.change(fn=None, inputs=[camera_reply], outputs=None, js=deliver, queue=False, trigger_mode="multiple")
    request.input(answer, inputs=[state, request], outputs=[response],
                  queue=True, concurrency_limit=None, trigger_mode="multiple", show_progress="hidden", api_name=False)
    response.change(fn=None, inputs=[response], outputs=None, js=deliver, queue=False, trigger_mode="multiple")
    # Each outstanding move owns its response textbox until its clip is delivered. Two encoders finishing together otherwise
    # overwrite a shared textbox before the first response is read in the browser, losing a clip and stalling playback.
    for index in range(3):
        move = gr.Textbox(visible=False, elem_id=f"wangp_world_move_{index}")
        result = gr.Textbox(visible=False)
        move.input(answer_move, inputs=[state, move], outputs=[result], queue=True, concurrency_limit=None,
                   trigger_mode="multiple", show_progress="hidden", api_name=False)
        result.change(fn=None, inputs=[result], outputs=None, js=deliver, queue=False, trigger_mode="multiple")
