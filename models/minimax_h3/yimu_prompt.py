# Adapted from YiMu-v1 generate_prompt.py, Apache-2.0 (see YIMU_NOTICE and YIMU_LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Local direction and native YiMu shot plans."""
import json
import re

FRAMES = 17
FPS = 24
WINDOW = 10
MAX_CHUNKS = 85
LANGUAGE = re.compile(r"^\[([^\W\d_][\w .-]*)\]\s*")

INFOS = """### YiMu Talking Avatar
Supply one **reference image** of the speaker and scene, plus a **voice sample**. Up to the first 15 seconds of the sample set the timbre. The words come from the prompt. Use a clear recording of one person.

- **Main Image Ref** follows the image proportions. **Reference Image** uses the chosen output dimensions.
- Set the duration in 17-frame increments (about 0.71 seconds). Speech, gestures and silent pauses share that timeline. Start with a short clip at 832×480. The original size is 1344×768.
- **History** keeps up to seven seconds of recent motion and sound. RAM streams it with each layer. Auto uses spare VRAM first. Shortening it saves RAM and transfer time but can weaken continuity. INT8 is recommended. INT4 saves more memory at some risk to quality.
- **Reference Detail** controls how large a copy of the input is encoded. Original detail can use considerably more memory.
"""
PROMPT_INFOS = """### Direct the Speaker
Write actions in the third person and put the words to speak in double quotes. Separate successive beats with a spaced slash on one line. An action without quotes is silent. The beats share the selected duration equally.

> smiles at the camera. "Glad you came." / looks down and opens the box. / looks up. "What do you think?"

Use a leading language tag for other languages, for example [French] waves. "Bonjour !" English and Mandarin are detected by default. Allow roughly two English words per 17 frames. For precise timing use a compact YiMu plan with one entry per 17 frames or the original JSON array of captions. The number of entries must match the selected length. The words, including spaces, must concatenate to the script."""
DEEPY = """One visible speaker, one voice sample (first 15 s for timbre). Use image_refs with video_prompt_type I or KI (first image aspect), audio_guide with audio_prompt_type A. Joint video and speech at 24 fps. video_length is a multiple of 17, up to 1445. Start at 832x480. Four steps per chunk. Keep CFG at 1 and disable extra accelerators and prompt expansion. custom_settings defaults to yimu_placement=ram, yimu_precision=int8 and yimu_window=10. For less RAM use q4 or a shorter history (1 to 10 chunks)."""
DEEPY_PROMPT = """Single line, optional [language], then third-person actions with exact dialogue in double quotes. Separate equal-duration beats with ' / '. Unquoted actions are silent. Example: [English] smiles. "Hello there." / nods silently. Allow about two words per 17 frames. For per-chunk control, use compact JSON with person, scene, language, script, chunks (one {action, words} per 17 frames, words concatenate exactly to script)."""


def _directions(prompt, count):
    tag = LANGUAGE.match(prompt)
    if tag:
        prompt = prompt[tag.end():]
    beats = re.split(r"\s+/\s+", prompt)
    if len(beats) > count:
        raise ValueError(f"YiMu needs at least {len(beats) * FRAMES} frames for {len(beats)} beats.")
    chunks = []
    for i, beat in enumerate(beats):
        parts = re.split('[“”"]', beat)
        if len(parts) not in (1, 3) or not beat.strip():
            raise ValueError('Use one action with optional "dialogue" per beat. Separate beats with a spaced slash.')
        action = " ".join(part.strip() for part in parts[::2] if part.strip()) or "looks toward the viewer."
        words = parts[1].strip() if len(parts) == 3 else ""
        units = re.findall(r"[\u3400-\u9fff][，。！？、：；…]*\s*|[^\s\u3400-\u9fff]+(?:\s+[?.!…:;,]+)*\s*", words)
        length = round((i+1)*count/len(beats)) - round(i*count/len(beats))
        spoken = min(length, len(units))
        for j in range(length):
            line = "".join(units[round(j*len(units)/spoken):round((j+1)*len(units)/spoken)]) if j < spoken else ""
            if line and j == 0 and chunks and not re.search(r"[\u3400-\u9fff]", line):
                line = " " + line
            chunks.append({"action": action, "words": line})
    script = "".join(c["words"] for c in chunks)
    return {"person": "Keep the speaker's face, hair and clothing.", "scene": "Keep the setting, camera and lighting.",
            "language": tag[1] if tag else "Chinese" if re.search(r"[\u3400-\u9fff]", script) else "English",
            "script": script, "chunks": chunks}


def captions(prompt, count):
    if not 1 <= count <= MAX_CHUNKS:
        raise ValueError(f"YiMu supports 1 to {MAX_CHUNKS} chunks.")
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Provide actions or quoted dialogue for YiMu.")
    if prompt.startswith("{") or (prompt.startswith("[") and not LANGUAGE.match(prompt)):
        plan = json.loads(prompt)
    else:
        plan = _directions(prompt, count)
    if isinstance(plan, list):
        if len(plan) != count or not all(isinstance(s, str) and s.strip() for s in plan):
            raise ValueError(f"YiMu needs {count} nonempty captions for {count * FRAMES} frames.")
        return plan
    chunks = plan.get("chunks")
    if not isinstance(chunks, list) or len(chunks) != count:
        raise ValueError(f"YiMu needs {count} chunks for {count * FRAMES} frames.")
    if any(not isinstance(c, dict) or not isinstance(c.get("words"), str) for c in chunks):
        raise ValueError("Each YiMu chunk needs action and words strings. Use empty words for silence.")
    words = [c["words"] for c in chunks]
    if "".join(words) != plan.get("script") or any(w and not w.strip() for w in words):
        raise ValueError("Chunk words must reproduce the script exactly, including spaces and punctuation.")
    fields = [plan.get("person"), plan.get("scene"), *(c.get("action") for c in chunks)]
    if plan["script"]:
        fields.append(plan.get("language"))
    if not all(isinstance(s, str) and s.strip() for s in fields) or any("<d>" in s or "</d>" in s for s in fields + words):
        raise ValueError("Provide person, scene, actions and spoken language without dialogue markup.")
    person, scene = fields[:2]
    shared = f"""subject_definitions:
<Subject 1> is the person in <Picture 1>. {person}
<Subject 2> is the environment in <Picture 1>. {scene}
<Audio 1> is the voice-timbre reference for <Subject 1> (S1).

summary:
[reference generation + audio reference] <Subject 1> acts in <Subject 2> using <Audio 1> as the voice-timbre reference.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - {person}
<Subject 2> (appears in [Shot 1]): fully_preserved - {scene}
<Audio 1>: reference - preserve the vocal timbre of <Subject 1>."""
    prompts = []
    for i, (chunk, line) in enumerate(zip(chunks, words)):
        minutes, ms = divmod(round(i * FRAMES * 1000 / FPS), 60000)
        start = f"{minutes:02d}:{ms // 1000:02d}.{ms % 1000:03d}"
        detail = f"[Shot 1] At {start}, <Subject 1> (S1) {chunk['action']}"
        if line:
            context = "".join(words[max(0, i-1):i+2]).strip()
            detail += (f" <Subject 1> (S1) speaks with the voice timbre referenced from <Audio 1>: "
                       f"{context}(context) <d>[{plan['language']}]{line}</d>(current).")
        else:
            detail += " The subject remains silent with lips closed."
        prompts.append(f"{shared}\n\ndetailed_description:\n{detail}\n\noverall_soundscape:\nN/A\n\nnon_diegetic_music:\nN/A")
    return prompts


def model_definition(base):
    # Reuse the pruned H3 loader and component choices. Only the single-pass AV workflow is applicable.
    result = {key: base[key] for key in ("dtype", "device_explicit", "cuda_graphs", "uint8_guides", "tiny_vae_architecture",
                                          "size", "block_size", "vae_block_size", "text_encoder_folder", "text_encoder_URLs",
                                          "system_configs", "system_configs2", "qkv_splitting", "qkv_layout")}
    result.update({
        "accelerated": "native", "profiles_dir": [], "preset_profiles_dir": [],
        "fps": FPS, "frames_minimum": FRAMES, "frames_steps": FRAMES, "frames_offset": 0, "frames_selection_maximum": MAX_CHUNKS * FRAMES,
        "sliding_window": False, "video_continuation": False, "v2i_switch_supported": False, "image_prompt_types_allowed": "T",
        "guidance_max_phases": 1, "lock_guidance_phases": True, "visible_phases": 0, "lora_multiplier_phases": 1,
        "inference_steps": False, "lock_inference_steps": True, "flow_shift": False, "no_negative_prompt": True,
        "sample_solvers": [("YiMu (4 Steps per Chunk)", "yimu")], "multimedia_generation": True, "returns_audio": True,
        "image_ref_choices": {"choices": [("Main Image Ref (Use Image Proportions)", "KI"), ("Reference Image", "I")],
                              "letters_filter": "KI", "default": "I", "label": "Avatar Image"},
        "reference_image_enabled": True, "fit_into_canvas_image_refs": 0, "return_image_refs_tensor": False,
        "one_image_ref_only": True, "one_image_ref_needed": True, "no_background_removal": True,
        "any_image_refs_relative_size": False, "capability_overrides": {"text_to_video": False},
        "any_audio_prompt": True, "audio_prompt_choices": True, "reference_audio_enabled": True, "audio_reference_max_total_duration": 15,
        "audio_guide_label": "Voice Sample", "audio_prompt_type_sources": {
            "selection": ["A"], "labels": {"A": "Voice Reference"}, "letters_filter": "A", "default": "A", "label": "Voice"},
        "video_length_not_limited_by_audio": True,
        "custom_settings": [
            {"id": "yimu_placement", "name": "History Placement", "label": "History Placement", "type": "dropdown",
             "default": "ram", "choices": [("RAM (Lowest VRAM)", "ram"), ("Auto (Use Spare VRAM)", "auto")]},
            {"id": "yimu_precision", "name": "History Precision", "label": "History Precision", "type": "dropdown",
             "default": "int8", "choices": [("INT8", "int8"), ("INT4 (Lowest RAM)", "q4"), ("BF16 (Original)", "bf16")]},
            {"id": "yimu_window", "name": "History", "label": "History Length in Chunks", "type": "dropdown",
             "choices": [(f"{n} ({n * FRAMES / FPS:.1f} s)", str(n)) for n in range(1, WINDOW + 1)], "default": str(WINDOW),
             "info": "Each chunk covers 0.71 seconds. Reduce this if system RAM is limited."},
            {"id": "yimu_reference", "name": "Reference Detail", "label": "Reference Detail", "type": "dropdown",
             "default": "output", "choices": [("Match Output Pixel Budget", "output"), ("Original (2048 Short Edge)", "original")]},
        ],
        "infos": INFOS, "prompt_infos": PROMPT_INFOS, "deepy_infos": DEEPY, "deepy_prompt_infos": DEEPY_PROMPT,
    })
    return result


def validate(inputs):
    if inputs["video_prompt_type"] not in ("I", "KI") or len(inputs["image_refs"] or []) != 1:
        return "YiMu requires exactly one reference image."
    if inputs["audio_prompt_type"] != "A" or not inputs["audio_guide"]:
        return "YiMu requires one voice sample."
    if inputs["video_length"] < FRAMES or inputs["video_length"] % FRAMES:
        return "YiMu video length must be a multiple of 17 frames."
    if inputs["num_inference_steps"] != 4 or inputs.get("skip_steps_cache_type") or inputs.get("custom_sigmas"):
        return "YiMu requires its four-step schedule with No Skipping."
    settings = inputs.get("custom_settings") or {}
    if str(settings.get("yimu_window", WINDOW)) not in {str(n) for n in range(1, WINDOW + 1)}:
        return f"YiMu history must span 1 to {WINDOW} chunks."
    if settings.get("yimu_placement", "ram") not in ("ram", "auto"):
        return "Choose RAM or Auto for history placement."
    if settings.get("yimu_precision", "int8") not in ("int8", "q4", "bf16"):
        return "Choose INT8, INT4 or BF16 for history precision."
    if settings.get("yimu_reference", "output") not in ("output", "original"):
        return "Choose the output pixel budget or original reference detail."
    try:
        captions(inputs["prompt"], inputs["video_length"] // FRAMES)
    except ValueError as exc:
        return str(exc)
