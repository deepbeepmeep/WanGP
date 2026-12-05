# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Windows charges the memory of an integrated NVIDIA GPU (RTX Spark: memory the firmware sets aside for the GPU, not Windows RAM) to its
commit limit, RAM + paging file. With a paging file smaller than the GPU's memory, GPU and pinned allocations fail with out-of-memory errors
while memory is still free: checked once, at the first offload profile, and reported in the console."""
import ctypes
import os
from ctypes import wintypes

import torch
from tqdm import tqdm

MARGIN = 8 << 30  # commit beyond the GPU's own memory: Windows and the programs above their RAM
_checked = False


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD), *[(name, ctypes.c_ulonglong) for name in ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended")]]


def _dedicated_memory(properties):
    """The GPU's own memory (NVML's total; CUDA's total adds the shared system memory Windows lends it), None without NVML."""
    try:
        import pynvml
    except ImportError:
        return None
    bus = f"{properties.pci_domain_id:08X}:{properties.pci_bus_id:02X}:{properties.pci_device_id:02X}.0"
    try:
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByPciBusId(bus)).total
    except pynvml.NVMLError:
        return None


def check_paging_file(device=None):
    global _checked
    if _checked or os.name != "nt" or not torch.cuda.is_available():
        return
    _checked = True
    properties = torch.cuda.get_device_properties(device)
    dedicated = _dedicated_memory(properties) if properties.is_integrated else None
    if not dedicated:
        return
    status = _MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) or status.total_page >= status.total_phys + dedicated + MARGIN:
        return
    gb = lambda value: f"{value / 2**30:.0f} GB"
    tqdm.write(f"\033[91m[MMGP] Windows' paging file is too small for this integrated GPU ({properties.name}): its {gb(dedicated)} count against Windows' "
               f"commit limit, now {gb(status.total_page)} with {gb(status.total_phys)} of RAM. Set a paging file of at least {-(-(dedicated + MARGIN) // 2**30)} GB "
               "(System > About > Advanced system settings > Performance > Settings > Advanced > Virtual memory), or models can fail to load with "
               "out-of-memory errors while memory is still free.\033[0m")