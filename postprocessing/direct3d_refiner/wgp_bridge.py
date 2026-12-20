# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Direct3D-V3 as a 3D Refiner of meshes (spatial slot, media 3d): it adds the detail of the object image to a coarse mesh, in the mesh's
own frame, with WanGP's direct3d_v3 model type (models/direct3d_v3). During a generation the image is the generation's reference; in late
post-processing the user supplies it."""

from __future__ import annotations

from typing import Any

from postprocessing.mesh3d_models import ModelRuntime
from postprocessing.spatial_upsamplers import (PARAMETER_UI_LATE_POSTPROCESSING, PARAMETER_UI_POSTPROCESSING, POSTPROCESSING_CATEGORY_REFINER, SimpleScaleSuffixMixin,
                                               UPSAMPLER_PROFILE_3D, UPSAMPLER_PROFILE_IMAGE, UPSAMPLER_TYPE_POSTPROCESSING)
from shared.utils.mesh_postprocessing import pipeline_callbacks, reference_image as object_image

METHOD = "direct3d_v3"
MODEL_TYPE = "direct3d_v3"
NAME = "Direct3D-V3"
STEPS, GUIDANCE, MAX_TOKENS = 15, 4.0, 180000
_BOTH = (PARAMETER_UI_POSTPROCESSING, PARAMETER_UI_LATE_POSTPROCESSING)


class Direct3DRefinerBridge(SimpleScaleSuffixMixin):
    def query_checkpoint_inventory(self):
        return [{"model_types": [MODEL_TYPE]}]

    def __init__(self, server_config: dict[str, Any] | None = None, files_locator=None):
        self.runtime = ModelRuntime(NAME, MODEL_TYPE)

    @classmethod
    def query_upsampler_def(cls) -> dict[str, Any]:
        return {
            "name": NAME,
            "upsampler_types": (UPSAMPLER_TYPE_POSTPROCESSING,),
            "media": (UPSAMPLER_PROFILE_3D,),
            "profile": UPSAMPLER_PROFILE_IMAGE,
            "config_key": "direct3d_refiner",
            "pos": 61,
            "methods": [("Direct3D-V3 Refiner", METHOD)],
            "vae_methods": [],
            "default_spatial_upsampling": METHOD,
            "postprocessing_category": POSTPROCESSING_CATEGORY_REFINER,
            "progress_label": "Refining Geometry",
            "description": "Adds the fine geometric detail of the object image (engravings, ornaments, armour trims, sharp edges) to a coarse mesh, keeping "
                           "its position, orientation and scale. It replaces the geometry, so the result is untextured: add a Texturer to paint it.",
            "media_descriptions": {UPSAMPLER_PROFILE_3D: "Direct3D-V3 refines the mesh in stages up to the chosen level: 1024 suits most objects, 1536 adds finer "
                                                         "relief at several times the time. The mesh and the image must show the same object, facing the same way."},
            "method_parameters": {METHOD: [
                {"name": "direct3d_level", "setting": "level", "type": "integer", "component": "dropdown", "ui": _BOTH, "required": False, "default": 1024,
                 "choices": [("512 (Fast)", 512), ("1024 (Recommended)", 1024), ("1536 (Finest, Slowest)", 1536)], "enum": [512, 1024, 1536],
                 "label": "Refinement Level", "description": "Grid of the last refinement stage: higher levels add finer detail and take several times longer."},
                {"name": "direct3d_max_faces", "setting": "max_faces", "type": "integer", "component": "slider", "ui": _BOTH, "required": False, "default": 0,
                 "minimum": 0, "maximum": 5000000, "step": 100000, "label": "Refined Max Faces (0 = 4M)",
                 "description": "Face count the refined mesh is reduced to; 0 selects 4 million faces."},
                {"name": "reference_images", "setting": "reference_image", "type": "array", "component": "images", "ui": (PARAMETER_UI_LATE_POSTPROCESSING,), "required": True,
                 "default": [], "label": "Object Image", "description": "Picture of the object the mesh represents (its first image is used; a transparent background is best).",
                 "multiple": True, "media_type": "image"},
            ]},
        }

    def enabled(self) -> bool:
        return True

    def validate_upsampling(self, spatial_upsampling, image_mode: int) -> str:
        split = self.split_value(spatial_upsampling)
        return "" if split is not None and split[0] == METHOD else "Invalid Direct3D-V3 Refiner selection"

    def supports_loaded_model(self, spatial_upsampling, context, **_kwargs) -> bool:
        return context.base_model_type == MODEL_TYPE

    def upscale(self, mesh, spatial_upsampling, *, loaded_model_context=None, reference_image=None, level=1024, max_faces=0, seed=0, abort_callback=None,
                progress_callback=None, **_kwargs):
        image = object_image(reference_image)
        if image is None:
            raise ValueError("The Direct3D-V3 Refiner needs the Object Image of the mesh")
        model = self.runtime.model(loaded_model_context)
        callback, set_status = pipeline_callbacks(model, abort_callback, progress_callback)
        return self.runtime.run(model.refine_mesh, mesh, image, int(level), int(max_faces), STEPS, GUIDANCE, int(seed), MAX_TOKENS, callback=callback,
                                set_progress_status=set_status)

    def release_vram(self) -> None:
        self.runtime.release()


__all__ = ["Direct3DRefinerBridge"]
