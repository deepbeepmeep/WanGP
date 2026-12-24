"""SAM3 preprocessing wrapper."""

from shared.startup_imports import lazy_exports

__all__ = ["build_sam3_image_model", "build_sam3_predictor", "run_sam3_video"]

# Import the model code and torchvision detection ops only on first use.
__getattr__ = lazy_exports(__name__, {"build_sam3_image_model": ".model_builder", "build_sam3_predictor": ".model_builder", "run_sam3_video": ".preprocessor"})
