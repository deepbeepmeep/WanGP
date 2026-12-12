# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Built-in discovery and song generation settings for ACE Music V1 Flash."""
from pathlib import Path

from shared.utils import files_locator as fl
from .prompt_enhancers import CHOICES, LYRICS, MUSIC_STYLE
from .sources import SOURCES, plan_fields, read_score, resolve_source, validate_request

ARCH = "ace_music_v1_flash"
REPO = "DeepBeepMeep/TTS"
LM_FOLDER = "ACE_Music_Flash_LM"
DECODER = "ACE_Music_Flash_Decoder_bf16.safetensors"
ASSETS = [DECODER, "tokenizer.json", "LICENSE", "LICENSE-APACHE-2.0.txt", "NOTICE"]
PROMPT = """[Verse 1 - Close Alto, Fingerpicked Guitar]
We drew a map across the table
With a coffee ring for Rome
You marked the rivers with a pencil
I marked the road that led us home

[Chorus - Two-Part Harmony]
Fold it twice and keep it close
Take the train where no one knows
Every corner, every crease
Holds a little piece of peace

[Verse 2 - Brushed Snare, Upright Bass]
We took the long way by the station
Just to hear the engines start
You could name each constellation
I knew all the stops by heart

[Final Chorus - Full Band, Two-Part Harmony]
Fold it twice and keep it close
Take the train where no one knows
Every corner, every crease
Holds a little piece of peace

[Outro - Guitar Alone]"""
STYLE = "English folk pop, intimate female alto over a fingerpicked acoustic guitar, brushed snare and upright bass. Two voices meet in close harmony on the chorus. The band fills out for the final refrain, then a single guitar closes the song. Warm, dry mix, 94 BPM."

INFOS = """[ACE Music](https://acemusic.ai) creates a new 48 kHz stereo performance. Start with **Music Style** and either singable lyrics or `[Instrumental]`.

**Enhance** is optional. For a new song, put a story in Lyrics and a rough sound in Music Style, then choose **Refine Theme then Write Lyrics**. To build the arrangement around the words, choose **Write Lyrics then Refine Theme**. **Refine Musical Theme Only** keeps your lyrics. You can edit the results before generation.

**Song Planning** runs inside Flash during generation. It can expand Music Style into a detailed arrangement or keep your wording. Choose **Keep Music Style** to use an enhanced theme as written. Both modes infer missing BPM, key, meter, vocal language and length. To guide a waltz, try **BPM** 96, **Key** D minor and **Meter** 3/4. The planner uses the meter numerator. Your entries take precedence over the score header. The console shows the resulting plan.

Leave **Target Duration** blank to let Flash choose a length from your lyrics and style. Set it in seconds to request a specific length within **Maximum Song Duration**. Either way the song can finish early.

- **Generate ABC Score** plans melody and harmony before producing audio. **Direct Generation** skips notation and usually starts the audio stage sooner.
- **Use ABC Score** takes a UTF-8 `.abc` file with a key header and complete bars. **Use Score from Audio** transcribes the music with [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) (CC BY-NC 4.0). Transcription may miss notes. Supply lyrics separately. The score guides the music and carries no recorded voice.
- **Save Composition** can export the song plan, ABC notation or MIDI. The notation guides the performance and can differ from what you hear. Direct generation has no score.

Start with **AB3** and 16 acoustic steps per window. **Euler** offers the project's first-order sampler. Raising temperature increases variation. Lower top-k or top-p to narrow the choice of musical tokens. Early stop finishes the song from the codes already generated. See the [Flash license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) before deployment or redistribution."""

PROMPT_INFOS = """Write the words to sing in **Lyrics**, one line per phrase. Use bracketed section headings and repeat any chorus you want sung twice. Leave lyrics empty or enter `[Instrumental]` for music without words.

```
[Verse 1 - Close Alto, Fingerpicked Guitar]
We drew a map across the table
With a coffee ring for Rome

[Chorus - Two-Part Harmony]
Fold it twice and keep it close
Take the train where no one knows
```

Use short arrangement cues after a dash. Write out recurring choruses, put backing lines in parentheses and give solos a tag with no sung lines. Tag-only lyrics produce instrumental music.

In **Music Style**, describe what the listener hears. Start with a genre, voice and leading instruments, then describe the mood, build and mix. Try *English folk pop, intimate alto, brushed drums, fingerpicked guitar, 94 BPM* or *Instrumental jazz waltz in D minor, muted trumpet and upright bass*. An English sound description with lyrics in the desired singing language works well. Keep both fields within 4,096 characters combined. ABC notation belongs in the score file. See the [Flash prompting guide](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/PROMPTING.md)."""

DEEPY_INFOS = """Generate a 48 kHz stereo song. Set `audio_prompt_type` to `0` for generated ABC, `2` for direct composition, `1` for a UTF-8 .abc file in `custom_guide`, or `A` for SheetSage2 transcription of `audio_guide` (CC BY-NC 4.0). Audio supplies notation only. Supply lyrics separately. Set `custom_settings.save_score` to 0 for no companions, 1 for ABC, 2 for the plan plus available ABC and MIDI, or 3 for the plan alone. Start with `duration_seconds=120` (cap 1–600), `num_inference_steps=16` (minimum 2), `temperature=1`, `top_k=100`, `top_p=0.95`. Lower temperature for less variation. Use fixed guidance 1."""
DEEPY_PROMPT_INFOS = """Put singable lines under [Verse 1 - Close Alto] and [Chorus - Full Band] in `prompt`, repeating the chorus in full. Use [Instrumental] for wordless music. Supply required `alt_prompt` such as “English folk pop, close female alto, fingerpicked guitar, 94 BPM”. Keep the fields within 4096 characters combined. Preserve line breaks with `multi_prompts_gen_type=FG`.

Leave `prompt_enhancer` off unless requested. `B2O,B1` refines the musical theme then writes lyrics from the brief and new theme. `T1,B2O` writes lyrics first then adapts the theme. `B2O` only updates Music Style, `B1` writes lyrics with style context and `T1` uses only the brief.

Use `model_mode=0` to refine the style during planning or `1` to preserve the caption. Optional `custom_settings` entries `bpm` (up to 300), `keyscale` (D minor), `timesignature` (3/4 or 3) and `target_duration` (seconds, capped at `duration_seconds`) override score metadata and automatic decisions. Empty fields are inferred. Audio can end earlier."""


class family_handler:
    @staticmethod
    def query_supported_types():
        return [ARCH]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "tts"

    @staticmethod
    def query_family_infos():
        return {"music": (2195, "Music"), "tts": (2200, "TTS")}

    @staticmethod
    def get_lora_dir(base_model_type):
        return ARCH

    @staticmethod
    def query_model_def(base_model_type, model_def):
        from models.help_shared import merge_help, specialities
        definition = {
            "group": "music", "audio_only": True, "image_outputs": False, "sliding_window": False,
            "supports_early_stop": True, "device_explicit": True, "enabled_audio_lora": True,
            "guidance_max_phases": 0, "no_negative_prompt": True, "inference_steps": True,
            "sample_solvers": [("AB3", "ab3"), ("Euler", "euler")],
            "temperature": True, "top_k_slider": True, "top_p_slider": True, "embedded_guidance": False,
            "image_prompt_types_allowed": "", "profiles_dir": [ARCH], "compile": False,
            "lm_decoder": True, "prompt_class": "Lyrics", "prompt_optional": True,
            "text_encoder_folder": LM_FOLDER,
            "text_encoder_URLs": [f"https://huggingface.co/{REPO}/resolve/main/{LM_FOLDER}/{LM_FOLDER}_{p}.safetensors"
                                  for p in ("bf16", "int8_convrot")],
            "prompt_enhancer_button_label": "Enhance",
            "prompt_enhancer_def": {"selection": list(CHOICES), "default": "", "labels": CHOICES},
            "text_prompt_enhancer_instructions1": LYRICS, "text_prompt_enhancer_max_tokens1": 2048,
            "text_prompt_enhancer_instructions2": MUSIC_STYLE, "text_prompt_enhancer_max_tokens2": 512,
            "alt_prompt_inherits_prompt_paragraphs": True,
            "alt_prompt": {"label": "Music Style", "placeholder": "Genre, language, instruments, mood, voice and tempo", "lines": 3},
            "model_modes": {"label": "Song Planning", "default": 0,
                            "choices": [("Refine Music Style and Fill Missing Fields", 0), ("Keep Music Style and Fill Missing Fields", 1)]},
            "any_audio_prompt": True, "audio_prompt_choices": True, "audio_guide_label": "Song to Transcribe",
            "audio_prompt_type_sources": {"selection": list(SOURCES), "labels": SOURCES, "default": "0",
                                          "label": "Composition Source", "letters_filter": "012A",
                                          "custom_flags": {k: v for k, v in SOURCES.items() if k.isdigit()}},
            "custom_guide": {"id": "custom_guide", "name": "ABC Score", "label": "ABC Score (.abc)", "type": "file",
                             "default": None, "required": True, "file_types": [".abc"], "audio_prompt_type": "1"},
            "custom_settings": [
                {"id": "bpm", "name": "BPM", "label": "BPM (Blank for Auto)", "type": "float"},
                {"id": "keyscale", "name": "Key", "label": "Key (C Major, F# Minor)", "type": "text", "default": ""},
                {"id": "timesignature", "name": "Meter", "label": "Meter (3/4, 4/4, 6/8)", "type": "text", "default": ""},
                {"id": "target_duration", "name": "Target Duration", "label": "Target Duration (Seconds, Blank for Auto)", "type": "float"},
                {"id": "save_score", "name": "Save Composition", "label": "Save Composition", "type": "dropdown",
                 "choices": [("Off", 0), ("Song Plan", 3), ("ABC Score", 1), ("Song Plan, ABC and MIDI", 2)], "default": 0},
            ],
            "duration_slider": {"label": "Maximum Song Duration (seconds)", "name": "Maximum Song Duration",
                                "min": 1, "max": 600, "increment": 1, "default": 120},
            "infos": INFOS, "prompt_infos": PROMPT_INFOS, "deepy_infos": DEEPY_INFOS, "deepy_prompt_infos": DEEPY_PROMPT_INFOS,
        }
        return merge_help(definition, {"specialities": specialities("music generation")})

    @staticmethod
    def resolve_runtime_model_def(model_def, runtime_context):
        return dict(model_def, llm_cpu_compute=runtime_context.get("llm_cpu_compute", "auto"))

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        return {"repoId": REPO, "sourceFolderList": ["ace_music", LM_FOLDER], "fileList": [ASSETS, ["tokenizer.json"]]}

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, dtype=None, text_encoder_filename=None,
                   save_quantized=False, lm_features=None, **kwargs):
        from .pipeline import Pipeline
        acoustic, = model_filename
        assets = {name: fl.locate_file("ace_music/" + name) for name in ASSETS}
        lm_tokens = fl.locate_file(LM_FOLDER + "/tokenizer.json")
        pipeline = Pipeline(text_encoder_filename, acoustic, assets[DECODER], lm_tokens, assets["tokenizer.json"], lm_features)
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(pipeline.transformer, model_type, acoustic, dtype, str(Path(__file__).with_name(ARCH + ".json")), submodel_no=1)
        cpu = model_def.get("llm_cpu_compute", "auto")
        return pipeline, {
            "pipe": {"text_encoder": pipeline.text_encoder, "transformer": pipeline.transformer, "vae": pipeline.vae},
            "cudaGraphs": ["text_encoder"] if lm_features.graphs else False,
            "cpuCompute": ["text_encoder"] if cpu != "off" else False, "cpuComputeForce": cpu == "on",
        }

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        ui_defaults.update({"prompt": PROMPT, "alt_prompt": STYLE, "audio_prompt_type": "0", "duration_seconds": 120,
                            "video_length": 0, "num_inference_steps": 16, "sample_solver": "ab3", "guidance_scale": 1.0, "temperature": 1.0,
                            "top_k": 100, "top_p": .95, "model_mode": 0, "custom_guide": None, "custom_settings": {"save_score": 0},
                            "prompt_enhancer": "", "negative_prompt": "", "repeat_generation": 1, "multi_prompts_gen_type": "FG"})

    @staticmethod
    def fix_settings(base_model_type, settings_version, model_def, ui_defaults):
        ui_defaults["guidance_scale"] = 1.0
        if not ui_defaults.get("sample_solver"):
            ui_defaults["sample_solver"] = "ab3"

    @staticmethod
    def validate_generative_prompt(base_model_type, model_def, inputs, one_prompt):
        try:
            source = resolve_source(inputs.get("audio_prompt_type"))
            path = inputs.get("custom_guide")
            validate_request(source, one_prompt or "", inputs.get("alt_prompt") or "", inputs["duration_seconds"],
                             inputs["num_inference_steps"], path, inputs.get("audio_guide"))
            plan_fields(inputs["alt_prompt"], inputs.get("model_mode", 0), inputs.get("custom_settings"), inputs["duration_seconds"])
            if source == "1":
                read_score(path)
        except ValueError as exc:
            return str(exc)
