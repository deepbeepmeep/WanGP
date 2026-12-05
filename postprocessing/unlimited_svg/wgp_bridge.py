# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Unlimited-SVG as an image post-processor (category "vectorizer"): the image redrawn as SVG at the image's size, saved as the output (default),
as an image of the drawing with the drawing beside it, or as the image alone. Previews show the drawing as far as it is written."""
import os

import numpy as np
import torch

from postprocessing.spatial_upsamplers import POSTPROCESSING_CATEGORY_VECTORIZER, PARAMETER_UI_LATE_POSTPROCESSING, PARAMETER_UI_MEDIA_FLOW, PARAMETER_UI_POSTPROCESSING, \
    SimpleScaleSuffixMixin, UPSAMPLER_PROFILE_IMAGE, UPSAMPLER_TYPE_POSTPROCESSING
from shared.utils import offload_registry
from shared.utils.download import process_files_def_if_needed

from . import ASSET_FILES, ASSET_FOLDER, EXPERTS_FILE, LM_FILE, LM_INT8_FILE, REPO_ID, VISION_FILE

METHOD = "unlimited_svg"
NAME = "Unlimited-SVG"
STYLES = {"exact": 0.0, "artistic": 0.6}  # sampling temperature: greedy for diagrams, logos and text; sampled strokes for photos (the release's advice)
MAX_TOKENS = 30000
OUTPUT_FORMATS = ("svg", "png_svg", "png")
_ALL = (PARAMETER_UI_POSTPROCESSING, PARAMETER_UI_LATE_POSTPROCESSING, PARAMETER_UI_MEDIA_FLOW)


class UnlimitedSVGBridge(SimpleScaleSuffixMixin):
    def __init__(self, server_config=None, files_locator=None):
        self.server_config = server_config or {}
        self.locator = files_locator
        self.pipeline = self.offloadobj = self.loaded = None

    def query_upsampler_def(self):
        return {
            "name": NAME,
            "upsampler_types": (UPSAMPLER_TYPE_POSTPROCESSING,),
            "media": ("image",),
            "profile": UPSAMPLER_PROFILE_IMAGE,
            "pos": 20_000,  # after the upsamplers and refiners
            "methods": [(NAME + " Vectorizer", METHOD)],
            "vae_methods": [],
            "default_spatial_upsampling": METHOD,
            "postprocessing_category": POSTPROCESSING_CATEGORY_VECTORIZER,
            "progress_label": "Vectorizing",
            "preview_interval": 1.0,
            "side_files": True,
            "description": "Redraws the image as an editable SVG drawing (shapes, strokes, gradients and text as vectors). Best on logos, icons, diagrams, charts and "
                           "illustrations; photos become stylized drawings. A drawing takes from seconds for a simple logo to a few minutes for a detailed picture.",
            "method_parameters": {METHOD: [
                {"name": "unlimited_svg_style", "setting": "style", "type": "string", "component": "dropdown", "ui": _ALL, "required": False, "default": "exact",
                 "choices": [("Exact (Logos, Diagrams, Text)", "exact"), ("Artistic (Photos, Paintings)", "artistic")], "enum": list(STYLES), "label": "Drawing Style",
                 "description": "Exact: precise geometry and text. Artistic: varied strokes, better on photos."},
                {"name": "unlimited_svg_output", "setting": "output_format", "type": "string", "component": "dropdown", "ui": _ALL, "required": False, "default": "svg",
                 "choices": [("SVG", "svg"), ("PNG + SVG File", "png_svg"), ("PNG Only", "png")], "enum": list(OUTPUT_FORMATS), "label": "Output",
                 "description": "What is saved: the SVG drawing, its PNG image with the SVG beside it, or the PNG only."},
                {"name": "unlimited_svg_max_tokens", "setting": "max_tokens", "type": "integer", "component": "slider", "ui": _ALL, "required": False, "default": MAX_TOKENS,
                 "minimum": 2048, "maximum": MAX_TOKENS, "step": 1024, "label": "Maximum Drawing Length (Tokens)",
                 "description": "Longest drawing written; detailed pictures need more. A drawing cut here is closed as it stands."},
            ]},
        }

    def enabled(self):
        return True

    def validate_upsampling(self, value, image_mode):
        return "" if self.split_value(value) is not None else f"Unsupported {NAME} value"

    def _lm_file(self):
        quantized = self.server_config.get("transformer_quantization", "int8") == "int8"
        return LM_INT8_FILE if quantized else LM_FILE

    def _defs(self, lm_file):
        return [{"repoId": REPO_ID, "sourceFolderList": [ASSET_FOLDER], "fileList": [[lm_file, EXPERTS_FILE, VISION_FILE, *ASSET_FILES]]}]

    def query_download_def(self, enabled_only=True, spatial_upsampling=None):
        return self._defs(self._lm_file())

    def query_checkpoint_inventory(self):
        return [{"name": NAME, "variant": variant, "download_defs": self._defs(lm_file)} for variant, lm_file in (("bf16", LM_FILE), ("int8_convrot", LM_INT8_FILE))]

    def download(self, process_files, send_cmd=None, status_text=None, spatial_upsampling=None, gen=None, **kwargs):
        return process_files_def_if_needed(self.query_download_def(), process_files=process_files, send_cmd=send_cmd, status_text=status_text, gen=gen)

    def load_upsampler(self, spatial_upsampling, *, process_files, init_pipe, **kwargs):
        from mmgp import offload
        from shared.deepy.config import get_deepy_config_value
        from shared.llm_engines.lmgp.vllm_support import resolve_lm_features
        from .pipeline import UnlimitedSVG
        self.download(process_files, gen=kwargs.get("gen"))
        locate = lambda name: self.locator.locate_file(os.path.join(ASSET_FOLDER, name))
        files = (locate(self._lm_file()), locate(EXPERTS_FILE), locate(VISION_FILE))
        if self.loaded == files:
            return
        self.release_vram()
        lm_features = resolve_lm_features()
        self.pipeline = UnlimitedSVG(list(files[:2]), files[2], os.path.dirname(locate("config.json")), lm_features)
        pipe = {"transformer": self.pipeline.transformer, "vision": self.pipeline.vision}
        options = {}
        profile = init_pipe(pipe, options, 0)
        cpu_compute = get_deepy_config_value("llm_cpu_compute", "auto")
        options.update(cudaGraphs=["transformer"] if lm_features.graphs else False, cpuCompute=["transformer"] if cpu_compute != "off" else False, cpuComputeForce=cpu_compute == "on")
        # each image runs the encoder then the decoder: kept in VRAM together (4.2 GB) rather than swapped at every image
        options.setdefault("coTenantsMap", {}).update({"transformer": ["vision"], "vision": ["transformer"]})
        # every token reads the dense decoder and six experts of each layer: streamed (the Minimum post-processor usage) they crossed the bus at
        # each token, 20 tok/s against 560 resident. The decoder's budget is its size, its experts filling what its blocks leave; the encoder,
        # run once per image, is loaded whole. MMGP still releases the preload under VRAM pressure.
        options["budgets"].update(transformer=sum(os.path.getsize(path) for path in files[:2]) // (1 << 20) + 1, vision=0)
        options["preloadExperts"] = True
        self.offloadobj = offload.profile(pipe, profile_no=profile, quantizeTransformer=False, convertWeightsFloatTo=torch.bfloat16, verboseLevel=-1, **options)
        self.loaded = files
        offload_registry.register_offloadobj(NAME, self.offloadobj, self.release_vram)

    def upscale(self, sample, spatial_upsampling, *, seed=0, style="exact", output_format="svg", max_tokens=MAX_TOKENS, abort_callback=None, progress_callback=None,
                preview_callback=None, side_files=None, **kwargs):
        from PIL import Image
        from postprocessing.preview import SvgPreview
        from shared.utils.side_files import MAIN_MEDIA
        from .pipeline import drawing_so_far, rasterize
        frame = sample[:, 0]
        if frame.dtype != torch.uint8:
            frame = frame.float().add(1).mul(127.5).round().clamp(0, 255).to(torch.uint8)
        image = Image.fromarray(frame[:3].permute(1, 2, 0).cpu().numpy())
        size, max_tokens = image.size, int(max_tokens)
        if progress_callback is not None:
            progress_callback("Encoding Image")

        def on_text(raw_text, token_count):
            if progress_callback is not None:
                progress_callback("Drawing SVG", token_count, max_tokens, "tokens")
            if preview_callback is not None and preview_callback.due() and (drawing := drawing_so_far(raw_text, size, pen=True)) is not None:
                preview_callback(SvgPreview(drawing))  # the browser draws it: closing and framing the markup costs a few milliseconds

        result = self.pipeline.generate(image, temperature=STYLES[style], max_new_tokens=max_tokens, seed=seed, on_text=on_text, abort_fn=abort_callback)
        if result is None:
            return None, None
        svg = result["svg"] or drawing_so_far(result["raw_text"], size)
        if svg is None:
            raise RuntimeError(f"{NAME} wrote no SVG drawing for this image")
        if result["looped"]:
            print(f"[{NAME}] The drawing started repeating itself: resumed with sampling where the repetition began, "
                  + ("then finished" if result["finished"] else "its open elements closed at the end") + f" ({result['tokens']} tokens)")
        elif result["truncated"]:
            print(f"[{NAME}] The drawing reached {max_tokens} tokens: its open elements were closed")
        if side_files is not None and output_format == "svg":
            side_files[MAIN_MEDIA] = (".svg", svg.encode("utf-8"))  # the drawing is the output; the raster below feeds any later processing
        elif side_files is not None and output_format == "png_svg":
            side_files[".svg"] = svg.encode("utf-8")
        raster = torch.from_numpy(np.asarray(rasterize(svg, size)).copy()).permute(2, 0, 1).unsqueeze(1)
        return raster, None

    def release_vram(self):
        if self.pipeline is not None:
            self.pipeline.release()
        if self.offloadobj is not None:
            offload_registry.unregister_offloadobj(NAME, self.offloadobj)
            self.offloadobj.release()
        self.pipeline = self.offloadobj = self.loaded = None
