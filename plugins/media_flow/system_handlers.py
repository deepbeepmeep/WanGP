# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

from typing import Any


def get_system_handler(name: str | None) -> Any:
    name = str(name or "").strip().lower()
    if name == "flashvsr":
        from postprocessing.flashvsr.process_handler import HANDLER
        return HANDLER
    if name == "seedvr2":
        from postprocessing.seedvr2.process_handler import HANDLER
        return HANDLER
    if name == "relayvsr":
        from postprocessing.relayvsr.process_handler import HANDLER
        return HANDLER
    if name == "pid":
        from postprocessing.pid.process_handler import HANDLER
        return HANDLER
    if name == "coz":
        from postprocessing.chain_of_zoom.process_handler import HANDLER
        return HANDLER
    if name == "taomate_refvsr":
        from models.minimax_h3.refvsr_bridge import HANDLER
        return HANDLER
    if name == "h3_face_refiner":
        from postprocessing.h3_face_refiner.wgp_bridge import HANDLER
        return HANDLER
    if name == "ltx2_upsampler":
        from postprocessing.ltx2_upsampler.process_handler import HANDLER
        return HANDLER
    if name == "ltx2_refiner":
        from postprocessing.ltx2_upsampler.process_handler import REFINER_HANDLER
        return REFINER_HANDLER
    if name == "unlimited_svg":
        from postprocessing.system_upsampler_handler import UNLIMITED_SVG_HANDLER
        return UNLIMITED_SVG_HANDLER
    if name in ("obssplat", "obssplat_t"):
        from postprocessing.obssplat.handlers import SPATIAL_CHUNKS, TEMPORAL_CHUNKS
        return SPATIAL_CHUNKS if name == "obssplat" else TEMPORAL_CHUNKS
    if name in ("rife", "dlssg", "dlss5", "kandinsky_imagesr", "kandinsky_imagesr_flash"):
        from postprocessing.system_upsampler_handler import DLSS5_HANDLER, DLSSG_HANDLER, KANDINSKY_IMAGESR_FLASH_HANDLER, KANDINSKY_IMAGESR_HANDLER, RIFE_HANDLER
        return {
            "rife": RIFE_HANDLER,
            "dlssg": DLSSG_HANDLER,
            "dlss5": DLSS5_HANDLER,
            "kandinsky_imagesr": KANDINSKY_IMAGESR_HANDLER,
            "kandinsky_imagesr_flash": KANDINSKY_IMAGESR_FLASH_HANDLER,
        }[name]
    return None
