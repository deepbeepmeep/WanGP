"""Full MAGI-2. Single-GPU adaptation for WanGP of SandAI-org/MAGI-2 at bb7cae9.
See LICENSE and NOTICE here for the full model. The Preview and Refiner releases have their own license.
"""
from typing import NamedTuple

S4_SOLVER = "euler_ab2_10"
S4_STEPS = 10

SCALE_MODULE = "magi2_full_int4_convrot_scales_dbm.safetensors"
NVFP4_SCALE_MODULE = "magi2_full_nvfp4_two_term_scales_dbm.safetensors"
W4A8_SCALE_MODULE = "magi2_full_w4a8_convrot_scales_dbm.safetensors"
QTIP2_SCALE_MODULE = "magi2_full_qtip2_w4a8_scales_dbm.safetensors"


class SingleFileModule(NamedTuple):
    size: int
    header_sha256: str  # Safetensors JSON header without its length prefix.
    filename: str
    weight_count: int


# Different packed codes require a separate calibration, even for the same dense layout.
SINGLE_FILE_MODULES = {
    "magi2_qtip_2bit.safetensors": SingleFileModule(
        137270249600, "2a5af7de92d69591099099e9728f1c5962320a8c410a5cf582bdafac96cf0218", QTIP2_SCALE_MODULE, 304,
    ),
}
SCALE_MODULES = {
    "MAGI-2-INT4-ConvRot": SCALE_MODULE,
    "MAGI-2-NVFP4": NVFP4_SCALE_MODULE,
    "MAGI-2-W4A8-ConvRot": W4A8_SCALE_MODULE,
}
