# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from pathlib import Path

from shared.utils import files_locator as fl
from shared.utils.hf import build_hf_url
from . import help
from .edit_instruction import parse_edit

EDIT = "dots_tts_edit"
MF = "dots_tts_mf"
REPO = "DeepBeepMeep/TTS"
FOLDER = "dots_tts"
ENCODER = "dots_tts_qwen2_5"


def assets(architecture):
    return ["audio_vae.safetensors", "speaker.safetensors", architecture.removeprefix("dots_tts_") + "_stats.safetensors"]


def recording_mode(audio_prompt_type):
    # The shared noise removal option can accompany either input mode.
    return (audio_prompt_type or "").replace("V", "")


class family_handler:
    @staticmethod
    def query_supported_types():
        return [EDIT, MF]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "tts"

    @staticmethod
    def query_family_infos():
        return {"tts": (2200, "TTS")}

    @staticmethod
    def get_lora_dir(base_model_type):
        return base_model_type

    @staticmethod
    def resolve_runtime_model_def(model_def, runtime_context):
        return dict(model_def, llm_cpu_compute=runtime_context.get("llm_cpu_compute", "auto"))

    @staticmethod
    def query_model_def(base_model_type, model_def):
        from models.help_shared import specialities
        edit = base_model_type == EDIT
        modes = {"A1": "Edit Recording", "A": "Clone Voice"} if edit else {"A": "Clone Voice"}
        capabilities = specialities("voice cloning")
        enhancers = {"T": "Write Speech"}
        if edit:
            editing, = specialities("audio editing")
            editing["aliases"].extend(["emotion editing", "prosody editing", "speech editing"])
            editing["description"] = "Tag words in a source transcript to change the speech, timing or emotion."
            capabilities.append(editing)
            enhancers.update({"T1": "Tag an Edit from Text", "T1W": "Tag an Edit with Source Transcription"})
        return {
            "group": "tts", "audio_only": True, "image_outputs": False, "sliding_window": False,
            "specialities": capabilities,
            "enabled_audio_lora": True, "device_explicit": True, "dtype": "bf16", "auto_quantize": False, "lm_decoder": True,
            "profiles_dir": [base_model_type], "compile": False, "cuda_graphs": ["transformer", "text_encoder"],
            "supports_early_stop": True, "temperature": False, "no_negative_prompt": True,
            "inference_steps": edit, "guidance_max_phases": int(edit), "embedded_guidance": False,
            "text_encoder_folder": ENCODER,
            "text_encoder_URLs": [build_hf_url(REPO, ENCODER, f"{base_model_type}_lm_{suffix}.safetensors")
                                  for suffix in ("bf16", "int8_convrot")],
            "image_prompt_types_allowed": "", "any_audio_prompt": True, "audio_prompt_choices": True,
            "audio_prompt_type_sources": {"selection": list(modes), "labels": modes, "label": "Recording Mode",
                                          "default": next(iter(modes)), "letters_filter": "A1"},
            "audio_guide_label": "Recording to Edit or Clone" if edit else "Voice Reference",
            "custom_settings": [{"id": "reference_transcript", "type": "text", "label": "Reference Transcript (optional)",
                                 "name": "Reference Transcript", "default": "", "audio_prompt_type_not": "1"}],
            "duration_slider": {"label": "Maximum Speech Duration (seconds)", "name": "Maximum Speech Duration",
                                "min": 1, "max": 80, "increment": 1, "default": 20},
            "prompt_class": "Speech", "preserve_empty_prompt_lines": True,
            "prompt_enhancer_def": {"selection": list(enhancers), "labels": enhancers, "default": "", "letters_filter": "T1W"},
            "prompt_enhancer_button_label": "Refine" if edit else "Write",
            "text_prompt_enhancer_instructions": help.WRITE, "text_prompt_enhancer_max_tokens": 1024,
            **({"text_prompt_enhancer_instructions1": help.REFINE, "text_prompt_enhancer_max_tokens1": 2048} if edit else {}),
            "infos": (help.EDIT if edit else "") + help.SPEECH,
            "prompt_infos": help.TAGS if edit else help.SCRIPT,
            "deepy_infos": help.AGENT_EDIT if edit else help.AGENT,
            "deepy_prompt_infos": help.TAGS if edit else help.SCRIPT,
        }

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        return [{"repoId": REPO, "sourceFolderList": [FOLDER, ENCODER],
                 "fileList": [assets(base_model_type), ["tokenizer.json"]]}]

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, text_encoder_filename=None,
                   lm_features=None, save_quantized=False, **kwargs):
        import torch
        from .pipeline import DotsPipeline
        paths = [fl.locate_file(str(Path(FOLDER) / file)) for file in assets(base_model_type)]
        tokenizer = fl.locate_file(str(Path(ENCODER) / "tokenizer.json"))
        weights, = model_filename
        pipeline = DotsPipeline(weights, text_encoder_filename, *paths, tokenizer, base_model_type == MF, lm_features)
        if save_quantized:
            from wgp import save_quantized_model
            config = "mf_config.json" if base_model_type == MF else "config.json"
            save_quantized_model(pipeline.transformer, model_type, weights, torch.bfloat16,
                                 str(Path(__file__).with_name(config)), convrot_prefixes=("",))
        cpu = model_def.get("llm_cpu_compute", "auto")
        return pipeline, {
            "pipe": {"transformer": pipeline.transformer, "text_encoder": pipeline.text_encoder,
                     "vae": pipeline.vae, "speaker_encoder": pipeline.speaker_encoder},
            "coTenantsMap": {"text_encoder": ["transformer"], "transformer": ["text_encoder"]},
            "cudaGraphs": ["transformer", "text_encoder"] if lm_features.graphs else False,
            "cpuCompute": ["text_encoder"] if cpu != "off" else False, "cpuComputeForce": cpu == "on",
        }

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        edit = base_model_type == EDIT
        ui_defaults.update(prompt='We meet on <sub targ="Thursday">Tuesday</sub>.' if edit else "The train to London leaves at nine.",
                           audio_prompt_type="A1" if edit else "A", duration_seconds=20, num_inference_steps=10 if edit else 4,
                           guidance_scale=1.2 if edit else 0., prompt_enhancer="", repeat_generation=1,
                           video_length=0, multi_prompts_gen_type="FG")

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        if not inputs.get("audio_guide"):
            return "Supply a recording to edit or a voice reference for cloning."
        if recording_mode(inputs.get("audio_prompt_type")) not in model_def["audio_prompt_type_sources"]["selection"]:
            return "Choose a supported recording mode."
        if base_model_type == EDIT and not 1 <= inputs.get("num_inference_steps", 10) <= 32:
            return "Choose between 1 and 32 flow steps."

    @staticmethod
    def validate_generative_prompt(base_model_type, model_def, inputs, one_prompt):
        if recording_mode(inputs.get("audio_prompt_type")) == "A1" and "1" not in (inputs.get("prompt_enhancer") or ""):
            try:
                parse_edit(one_prompt)
            except ValueError as exc:
                return str(exc)
