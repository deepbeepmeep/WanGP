---
name: 3d-screenplay
description: "Use only when the user asks for a 3D screenplay, a 3D mock-up or a previz-driven film: a video of several shots whose blocking, camera moves and cuts are staged in 3D first, with a recurring cast kept by their pictures and voices."
---

# A film from a 3D screenplay

You write one document, the 3D screenplay: the sets, the cast and every shot (who is where, who moves, what the camera does). `render_3d_screenplay` stages it as mock-up clips and returns, for each part of the film, the settings that film it: the prompt, the guide video and the references are made for you. Do not write those prompts yourself.

## Steps

1. Plan the story as shots of 4 to 8 s; a one-minute film is 10 to 12 shots. Keep the same few characters and objects all along.
2. Make one picture per character and per important object with `gen_image` (whole body or whole object, facing the camera, plain background), and one voice sample per speaking character with `gen_speech_from_description` (a neutral sentence of 8 to 12 s, never a line of the film; its template's prompt guidance says where the words and the voice description go). Queue them in one `wangp_generate` call.
3. Write the screenplay with `write_text` to `@documents/screenplay.json`.
4. `wangp_toolbox` `render_3d_screenplay` with `screenplay` = `@file("@documents/screenplay.json")`.
5. Fix what `warnings` name with `edit` on the file and stage again, until none is left: the stage already checks what each camera shows. `contact_sheet_media_id` is a picture of every shot (start, middle, end), to look at with `inspect_media` only when a warning is unclear.
6. Film: `wangp_generate(settings=[...])` with every part's `settings` as returned, unchanged.
7. Check each result once with `inspect_video`. For a bad part, change its shots, stage again with `parts=[n]` and film that part again.
8. `merge_videos` joins the parts in order: that is the film.

## Format

```json
{"title": "Late Again", "style": "cinematic live-action film, night interior, warm lamps", "language": "English",
 "cast": [{"id": "mara", "name": "Mara", "kind": "woman", "color": "red", "look": "Mara, a pilot in her thirties with short black hair and an orange flight suit", "picture": "<image id>", "voice": "<audio id>"},
          {"id": "bolt", "name": "Bolt", "kind": "robot", "height": 1.3, "color": "blue", "look": "Bolt, a small boxy maintenance robot", "picture": "<image id>", "voice": "<audio id>"},
          {"id": "crate", "name": "the crate", "kind": "box", "size": [0.5, 0.4, 0.4], "color": "yellow", "look": "a dented yellow metal crate", "picture": "<image id>"}],
 "sets": {"hangar": {"description": "inside a large aircraft hangar at night: polished concrete floor, corrugated steel walls, warm hanging lamps", "floor": [30, 20], "walls": true,
                     "props": [{"id": "bench", "shape": "box", "size": [2, 0.9, 0.8], "at": [5, -1], "look": "a steel workbench covered with tools"}], "marks": {"door": [-12, -4]}}},
 "shots": [
  {"set": "hangar", "duration_s": 6, "camera": {"frame": "wide", "on": ["mara", "bolt"], "move": "push_in"},
   "start": {"mara": {"at": "door", "facing": "bench"}, "bolt": {"at": [4, -2.5], "facing": "bench", "pose": "work"}, "crate": {"at": [6.5, -2.2]}},
   "moves": [{"who": "mara", "to": [1.5, -3], "from_s": 0.5, "to_s": 5.5, "how": "run"}, {"who": "bolt", "face": "mara", "at_s": 3}, {"who": "bolt", "pose": "wave", "at_s": 3.5}],
   "action": "Mara hurries in from the door while Bolt turns from the bench and waves.", "lines": [{"who": "bolt", "say": "You're late again.", "tone": "dry, teasing"}], "sound": "echoing footsteps, a generator hum"},
  {"duration_s": 4, "camera": {"frame": "medium", "on": "mara", "side": "front_left"},
   "start": {"mara": {"facing": "bolt"}, "bolt": {}, "crate": {}},
   "action": "Mara catches her breath and grins.", "lines": [{"who": "mara", "say": "The tower held me on the ground.", "tone": "out of breath, amused"}]}]}
```

- **Positions** are `[x, y]` in metres on the floor seen from above, the floor centred on `[0, 0]`: x to the right, y away from the audience. A place is also a mark, a prop or a cast id: a mover stops next to it, an object put `at` a prop lies on it, a person put `at` a prop stands at it. `size` `[width, height]` of the film is optional.
- **sets**: `description` names the place, its floor, its walls or horizon and its light: the mock-up shows none of them. `floor` is `[width, depth]`; `walls` true for an interior. `props` are the fixed furniture, buildings and plants (`shape` box, sphere, cylinder, cone or tree, `size` `[width, height, depth]`, `at`), each with a `look` saying what it really is; `marks` name positions.
- **cast** `kind`: man, woman, person, teen, child, robot, giant (`height`); dog, cat, horse, cow, wolf, lion, bear, animal; car, van, truck, bus, motorbike, bicycle; box, sphere, cylinder, cone (`size`). Each gets its own `color`: red, blue, green, orange, purple, cyan, pink, yellow. `name` is the word your `action` texts use for it; `look` describes it once.
- **start** names everyone and everything in the shot. `{}` keeps where it was at the end of the previous shot of the same set; otherwise `at`, and optionally `facing` (a place), `pose`, or `in` (a vehicle it rides). An object someone carries stays in that hand from shot to shot until a `drop`; leave out of `start` what has left the story.
- **moves**, each with `who`: `to` (a place) with `from_s`, `to_s` and `how` (walk, run, drive, fly, slide, jump); `pose` with `at_s`; `face` (a place or someone) with `at_s`; `take` or `drop` (an object of the cast: it is carried from then on, or put down where the carrier stands) with `at_s`. Poses: stand, sit, sit_ground, crouch, kneel, lie, wave, point, cheer, carry, talk, pick_up, dance, fight, bow, look_around, work, drink.
- **camera** `frame`: wide (the place), full (whole body), medium (waist up), close (face), over_shoulder (`on`: [the one seen, the one whose shoulder]). `on`: who it frames. `side`: front, front_left, left, back_left, back, back_right, right, front_right (around one subject: from where it faces; around several: front is the audience's side). `height`: eye, low, high, top, ground. `move`: static, push_in, pull_out, pan, track, orbit_left, orbit_right, crane_up, crane_down, handheld. A free camera instead: `from` and `look_at` (places or ids), optionally `to`.
- **action**: one or two sentences of what is seen: how people move and act, their gestures and emotions. The mock-up shows them as pawns that only mark a place and a path, so the acting is written here. **lines**: the words spoken in the shot, about 2.5 words per second, by cast of the shot, each with a `tone`: a few words on how it is said. **sound**: its ambience.

## Rules

- The film is made part by part: a part is one shot, or two short ones, which is what follows the staging best. Only when the user asks for longer parts, set the top-level `"part_s"` (up to 15): consecutive shots of one set are then filmed together up to that length, cuts included.
- Speakers are on screen, framed medium or close; one or two lines per shot.
- Frame what matters: a subject too small or hidden comes back as a warning.
- Leave `music` out: a score differs in each part. Add one over the finished film if asked.
