# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The H3 Ref2VA prompt of a staged part of a 3D screenplay (shared.mesh3d.screenplay.part_brief): the mock-up clip is <Video 1>, which
gives camera, positions, timing and cuts; the cast's pictures and voices give identity, and the model the acting."""
import re

MOCKUP_GUIDE = {"max_frames": 362, "best_frames": 175, "frame_step": 17, "frame_offset": 5, "min_frames": 107, "max_pictures": 9, "max_voices": 3}  # what a part may hold; a shot or two per part is followed best
VIDEO = ("<Video 1> is an untextured 3D mock-up of the target video: flat-coloured stand-ins and grey blocks on a bare gridded floor. It supplies the camera movement and framing, "
         "the positions, facing and paths of the subjects, the timing of the action and the cuts. Its stand-ins are rigid markers that slide over the floor: they say where a subject is "
         "and where it goes, never how its body moves. In the target video every subject is alive: people walk with a natural gait, shift their weight, gesture and act with their "
         "face and body as the description says. Its colours, shapes and floor never appear in the target video: every stand-in is replaced completely by its subject, and the grey "
         "blocks, walls and floor by the real setting with its materials and textures.")


def mockup_task(part: dict, settings: dict | None = None) -> dict:
    """The generation settings of a part: its prompt, the order of its reference pictures and voices, and the input modes. settings: the
    template's; one that takes the mock-up as an aligned guide (a LoRA trained with it, "2" in its video_prompt_type) gets the prompt
    such LoRAs expect: the guide is not shown to the prompt encoder and has no number."""
    aligned = "2" in ((settings or {}).get("video_prompt_type") or "")
    subjects = part["subjects"]
    label = {subject["id"]: f"<Subject {index}>" for index, subject in enumerate(subjects, 1)}
    pictures = [subject["picture"] for subject in subjects if subject["picture"]] + ([part["set"]["picture"]] if part["set"]["picture"] else [])
    voices = [subject["voice"] for subject in subjects if subject["voice"]]
    picture_of = {subject["id"]: index for index, subject in enumerate((s for s in subjects if s["picture"]), 1)}
    audio_of = {subject["id"]: index for index, subject in enumerate((s for s in subjects if s["voice"]), 1)}
    fill = lambda text: re.sub(r"\{(\w+)\}", lambda match: label.get(match.group(1), match.group(1)), text)

    def named(text):  # the cast's names in the action become their labels
        for subject in sorted(subjects, key=lambda item: -len(item["name"])):
            text = re.sub(rf"(?<![\w<]){re.escape(subject['name'])}(?![\w>])", label[subject["id"]], text, flags=re.IGNORECASE)
        return text

    sentence = lambda text: text if not text or text.rstrip().endswith((".", "!", "?")) else text.rstrip() + "."
    definitions, retention = [], []
    shots_of = lambda who: ", ".join(f"[Shot {number}]" for number, shot in enumerate(part["shots"], 1) if "{%s}" % who in shot["camera"] + " ".join(shot["blocking"])) or "[Shot 1]"
    for subject in subjects:
        look = subject["look"] or subject["name"]
        source = f" as shown in <Picture {picture_of[subject['id']]}>" if subject["id"] in picture_of else ""
        stand_in = f"In <Video 1>, {subject['proxy']} stands in for {label[subject['id']]}." if subject["proxy"] else "<Video 1> does not show it: the description of each shot says where it is."
        definitions.append(f"{label[subject['id']]} is {look.rstrip('.')}{',' if source else ''}{source}. {stand_in}")
        if source:
            retention.append(f"{label[subject['id']]} (appears in {shots_of(subject['id'])}): fully_preserved - identity and appearance{source}; "
                             + ("its place, facing and path come from the stand-in, its body movement and acting are its own." if subject["proxy"] else "its place comes from the description of each shot."))
    setting = None
    if part["set"]["description"] or part["set"]["picture"]:
        setting = f"<Subject {len(subjects) + 1}>"
        source = f" as shown in <Picture {len(picture_of) + 1}>" if part["set"]["picture"] else ""
        blocks = "; ".join(f"{prop['proxy']} is {prop['look'].rstrip('.')}" for prop in part["set"].get("props", ()))
        shown = ["the gridded floor"] + ["the plain walls"] * part["set"]["walls"] + ["the grey blocks"] * bool(blocks)  # only what this part's mock-up holds: a block it names and does not show appears in the film
        definitions.append(f"{setting} is the setting: {(part['set']['description'] or 'the place').rstrip('.')}{',' if source else ''}{source}. In <Video 1>, {', '.join(shown[:-1])}{' and ' if shown[:-1] else ''}{shown[-1]} "
                           + ("stand" if shown[:-1] else "stands") + " in for it" + (f": {blocks}." if blocks else "."))
        if source:
            retention.append(f"{setting} (appears in every shot): fully_preserved - the place and its light{source}.")
    definitions.append(VIDEO)
    last = len(part["shots"])
    retention.append(f"<Video 1> (guides {'[Shot 1]' if last == 1 else f'[Shot 1] to [Shot {last}]'}): attribute_transfer - camera movement, framing, positions, paths, timing and cuts transfer; "
                     "its flat colours, plain blocks, gridded floor and the stiffness of its stand-ins do not.")
    for subject in subjects:
        if subject["id"] in audio_of:
            definitions.append(f"<Audio {audio_of[subject['id']]}> supplies the voice of {label[subject['id']]}: its timbre only, neither its words nor its delivery.")
            retention.append(f"<Audio {audio_of[subject['id']]}> (heard when {label[subject['id']]} speaks): reference - the timbre of the voice; every line is acted with the emotion of its shot.")
    cast_names = ", ".join(label[subject["id"]] for subject in subjects[:6])
    tags = "reference generation + audio reference" if voices else "reference generation"
    summary = f"[{tags}] {cast_names}{f' in {setting}' if setting else ''}, filmed shot by shot with the camera, the positions and the timing of <Video 1>, every stand-in replaced by its subject, alive and acting naturally."
    style = (part["style"] or "a realistic live-action film").rstrip(".")
    described = [f"The target video is {style[0].lower() + style[1:]}." + (f" Every shot shows {setting} with its real floor, walls, objects and light." if setting else "")]
    sounds = []
    for number, shot in enumerate(part["shots"], 1):
        pieces = [f"[Shot {number}]" + (f" At {shot['at']}, cut." if shot["at"] else ""), sentence(fill(shot["camera"])), *(sentence(fill(line)) for line in shot["blocking"]), sentence(named(shot["action"]))]
        for line in shot["lines"]:
            speaker = line["who"]
            manner = ", ".join(([f"in the voice referenced from <Audio {audio_of[speaker]}>"] if speaker in audio_of else []) + ([line["tone"].strip().rstrip(".,")] if line.get("tone") else []))
            voice = f", {manner}," if manner else ""
            who = label[speaker] if speaker in label else f"Off screen, {line.get('name') or speaker}"  # someone of the film who is not in this part
            pieces.append(f"{who}{voice} says (S{list(label).index(speaker) + 1 if speaker in label else len(label) + 1}) <d>[{line.get('language') or 'English'}] {str(line['say']).strip()}</d>")
        described.append(" ".join(piece for piece in pieces if piece))
        if shot["sound"]:
            sounds.append(shot["sound"].rstrip("."))
    spoken = any(shot["lines"] for shot in part["shots"])
    prompt = "\n".join(["subject_definitions:", *definitions, "summary:", summary, "retention_analysis:", *retention, "detailed_description:", " ".join(described),
                        "overall_soundscape: " + ("; ".join(dict.fromkeys(sounds)) or "Natural ambience of the setting, with footsteps and movement matching the action") + ("." if spoken else ", clear and present in the foreground of the mix."),
                        "non_diegetic_music: " + (part["music"] or "N/A")])
    if aligned:
        prompt = prompt.replace("In <Video 1>, ", "In the guide video, ").replace("<Video 1> is an untextured 3D mock-up of the target video", "The guide video is an untextured 3D mock-up of the target video, followed frame by frame")
        prompt = "motion_transfer: " + re.sub(r"\n<Video 1> \(guides[^\n]*", "", prompt).replace("<Video 1>", "the guide video")
    return {"prompt": prompt, "image_refs": pictures, "audio_guides": voices, "video_prompt_type": ("IVU" if pictures else "VU") + ("2" if aligned else ""), "audio_prompt_type": "ABD"[:len(voices)] if len(voices) != 1 else "A"}
