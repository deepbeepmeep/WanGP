from __future__ import annotations

from postprocessing import spatial_upsamplers as api
from .runtime import DEPTH_RESOLUTION_DIVISORS, MOTION_VECTOR_METHODS, NR_MODES, USE_DEPTH_GUIDE, NeuralRenderStream, OpeningNeuralRenderStream, configure_depth_estimator, neural_render, release_flow_model, stream_motion, unavailable_reason, validate_nr_dimensions


class DLSS5SpatialUpsampler(api.SimpleScaleSuffixMixin):
    METHOD = "dlss5"
    DEPTH_RESOLUTION_CHOICES = [("Full Res", "full"), ("Half Res (default)", "half"), ("Quarter Res", "quarter")]
    MOTION_VECTOR_CHOICES = [("Automatic (Default)", "original"), ("Standard DIS", "standard"), ("RAFT (Higher Quality)", "raft")]
    batch_image_inputs = True

    def __init__(self, server_config=None, files_locator=None):
        self.server_config = server_config
        if server_config is not None:
            configure_depth_estimator(server_config)

    @classmethod
    def default_config(cls):
        return {"depth_resolution": "half", "motion_vector": "original"}

    @classmethod
    def normalize_config_section(cls, config):
        config = {**cls.default_config(), **dict(config or {})}
        depth_resolution = str(config["depth_resolution"]).strip().lower()
        motion_vector = str(config["motion_vector"]).strip().lower()
        return {
            "depth_resolution": depth_resolution if depth_resolution in DEPTH_RESOLUTION_DIVISORS else "half",
            "motion_vector": motion_vector if motion_vector in MOTION_VECTOR_METHODS else "original",
        }

    def config(self):
        return api.read_config_section(self.server_config, self)

    def query_checkpoint_inventory(self):
        from preprocessing.processors import depth_checkpoint_inventory, query_preprocessor_download_def

        if USE_DEPTH_GUIDE:
            for entry in depth_checkpoint_inventory():
                yield {"name": "DLSS 5", "variant": f"{entry['name']} {entry['variant']}", "download_defs": entry["download_defs"]}
        yield {"name": "DLSS 5", "variant": "RAFT Optical Flow", "download_defs": [query_preprocessor_download_def("flow")]}

    def query_download_defs(self, enabled_only=True):
        from preprocessing.processors import query_preprocessor_download_def

        definitions = [query_preprocessor_download_def("depth", self.server_config)] if USE_DEPTH_GUIDE else []
        if self.config()["motion_vector"] == "raft":
            definitions.append(query_preprocessor_download_def("flow", self.server_config))
        return definitions

    def download(self, process_files, *, send_cmd=None, status_text=None, gen=None, **_kwargs):
        from shared.utils.download import process_files_def_if_needed

        return process_files_def_if_needed(self.query_download_defs(), send_cmd=send_cmd, status_text=status_text or "Downloading DLSS 5 Model Files", gen=gen, process_files=process_files)

    @property
    def status(self):
        return api.PROCESSOR_STATUS_DISABLED if self.reason_disabled else api.PROCESSOR_STATUS_ENABLED

    @property
    def reason_disabled(self):
        return unavailable_reason(temporal=False)

    def create_config_ui(self, gr, config, *, lock_config=False):
        with gr.Group():
            with gr.Row():
                depth_resolution = gr.Dropdown(choices=self.DEPTH_RESOLUTION_CHOICES, value=config["depth_resolution"], label="DLSS 5 Depth Resolution Precision", info="Run depth extraction at the render resolution, or resize each frame to half/quarter width and height for lower latency and memory use.", interactive=not lock_config)
                motion_vector = gr.Dropdown(choices=self.MOTION_VECTOR_CHOICES, value=config["motion_vector"], label="DLSS 5 Motion Vector",
                                            info="Automatic uses Fast DIS when both DLSS stages run on a live camera. The smaller motion grid can miss fine movement. Standard DIS keeps the original motion estimates. RAFT favors quality.",
                                            interactive=not lock_config)
        return [("depth_resolution", depth_resolution), ("motion_vector", motion_vector)]

    @classmethod
    def query_upsampler_def(cls):
        reason = unavailable_reason(temporal=False)
        label = "DLSS 5 Neural Rendering" + (f" ({reason})" if reason else "")
        return {
            "name": "DLSS 5 Neural Rendering",
            "realtime": True,
            "upsampler_types": (api.UPSAMPLER_TYPE_POSTPROCESSING,),
            "media": ("video", "image"),
            "profile": api.UPSAMPLER_PROFILE_VIDEO,
            "config_key": "dlss5",
            "pos": 10_000,
            "method_pos": {cls.METHOD: 10_000},
            "methods": [(label, cls.METHOD)],
            "multipliers": {cls.METHOD: tuple(NR_MODES)},
            "default_spatial_upsampling": "dlss5*1",
            "postprocessing_category": api.POSTPROCESSING_CATEGORY_UPSAMPLER,
            "description": "DLSS 5 Neural Rendering. At x1 it refines at native resolution; higher modes refine and upscale. Requires Windows and a compatible NVIDIA RTX GPU. WSL can use the Windows worker through Windows interoperability; this is not native Linux Neural Rendering.",
            "method_parameters": {cls.METHOD: [
                {"name": "dlss_strength", "setting": "intensity", "type": "number", "component": "slider", "ui": (api.PARAMETER_UI_POSTPROCESSING, api.PARAMETER_UI_LATE_POSTPROCESSING, api.PARAMETER_UI_MEDIA_FLOW), "required": False, "default": 1.0, "minimum": 0.0, "maximum": 2.0, "step": 0.05, "label": "DLSS 5 NR Intensity", "description": "Controls the native Neural Rendering intensity. 1 is the native default; values up to 2 strengthen the effect."},
            ]},
        }

    def query_chunking(self, spatial_upsampling):
        """How a long video goes through this upsampler a chunk at a time (postprocessing.chunking)."""
        from postprocessing.system_upsampler_handler import DLSS5_HANDLER
        return DLSS5_HANDLER

    def validate_upsampling(self, spatial_upsampling, image_mode):
        split = self.split_value(spatial_upsampling)
        if split is None or split[1] not in NR_MODES:
            return f"Unknown DLSS 5 Neural Rendering mode: {spatial_upsampling}"
        reason = unavailable_reason(temporal=False)
        return f"DLSS 5 Neural Rendering is unavailable: {reason}. See docs/DLSS5.md." if reason else ""

    def validate_request(self, value, context):
        size = context.input_size()
        if size is None:
            return ""
        _, scale = self.split_value(value)
        return validate_nr_dimensions(*size, scale)

    def upscale(self, sample, spatial_upsampling, *, still_image=False, intensity=1.0, abort_callback=None, progress_callback=None, **kwargs):
        error = self.validate_upsampling(spatial_upsampling, int(still_image))
        if error:
            raise RuntimeError(error)
        config = self.config()
        output = neural_render(sample, self.split_value(spatial_upsampling)[1], still_image=still_image, depth_resolution=config["depth_resolution"], motion_vector=config["motion_vector"], intensity=intensity, abort_callback=abort_callback, progress_callback=progress_callback)
        return output, None

    def open_stream(self, spatial_upsampling, width, height, fps, parameter_values=None):
        """A stream of frames a model renders through DLSS 5 itself, a chunk at a time (postprocessing.model_upsampling)."""
        scale = self.split_value(spatial_upsampling)[1]
        error = self.validate_upsampling(spatial_upsampling, 0) or validate_nr_dimensions(width, height, scale)
        if error:
            raise RuntimeError(error)
        config = self.config()
        # (a live stream: no depth model beside the model making the frames, whose VRAM plan it would upset)
        parameters = parameter_values or {}
        background = parameters.get("prepare_during_opening") and config["motion_vector"] != "raft"
        stream = OpeningNeuralRenderStream if background else NeuralRenderStream
        return stream(width, height, scale, depth_resolution=config["depth_resolution"], motion_vector=stream_motion(config, parameters),
                      intensity=float(parameters.get("intensity", 1.0)), estimate_depth=False, stabilize=bool(parameters.get("stabilize", False)))

    def release_vram(self):
        release_flow_model()
