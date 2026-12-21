# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from postprocessing.supratex.texturer import SupraTexTexturer


class FLiToTexturer(SupraTexTexturer):
    name = "FLiTo Texture"
    method = model_type = "flito_texture"
    position = 40
    description = ("Projects experimental PBR maps from FLiTo onto the mesh. Use a matching pose and orientation. "
                   "Colors may drift where the shapes differ. For non-commercial scientific research only.")
    reference_help = "One picture of the same object. Only the first picture is used."

    def supports_loaded_model(self, temporal_upsampling, context, **kwargs):
        # The one-step mesh pipeline already owns the same generator and all material decoders.
        return context.base_model_type == self.model_type or (
            context.base_model_type == "flito" and context.model.steps == 1 and context.model.output == "pbr"
        )
