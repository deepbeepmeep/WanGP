LTX2_OUTPAINTING_METHOD = 1
LTX2_INPAINTING_LAPLACIAN_BLEND = True
LTX2_OUTPAINTING_LAPLACIAN_BLEND = True
LTX2_INPAINTING_SANITIZE_LAPLACIAN_SOURCE = True
LTX2_INPAINTING_PREPROCESS_MASK_DILATION = 5
LTX2_INPAINTING_LAPLACIAN_MASK_LOW_RES_DILATION = 6
LTX2_OUTPAINTING_LAPLACIAN_MASK_LOW_RES_DILATION = 6
LTX2_LAPLACIAN_BLEND_MASK_LOW_RES_LONG_SIDE = 64
LTX2_PAD_MASKED_CONTROL_VIDEO_TAIL = True
LTX2_MASKED_CONTROL_VIDEO_PAD_RGB = (102, 255, 0)


def use_stage_one_outpaint_guide(base_model_type, model_def, new_outpainting):
    # Refinement already receives the blended result. Repeating the green-padded guide tints the new pixels.
    return new_outpainting and base_model_type == "ltx2_25_22B" and model_def.get("ltx2_pipeline") == "distilled"


def resolve_outpainting_method(custom_settings=None) -> int:
    method = (custom_settings or {}).get("ltx2_outpainting_method")
    return int(method) if method in (1, 2, "1", "2") else LTX2_OUTPAINTING_METHOD
