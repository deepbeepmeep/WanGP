"""Bounded host probes and conservative hardware-profile selection."""

import csv
import io
import json
from pathlib import Path
import platform
import re
import subprocess
import os

from .catalog import os_key


def profile_for_device(device):
    vendor = device["vendor"]
    if vendor == "NVIDIA":
        capability = device.get("compute_capability")
        if capability is not None:
            return {"6.1": "GTX_10", "7.5": "RTX_20", "8.0": "RTX_30", "8.6": "RTX_30", "8.9": "RTX_40", "12.0": "RTX_50", "12.1": "RTX_50"}.get(capability)
        return None
    if vendor == "AMD":
        return "AMD" if re.fullmatch(r"gfx[0-9a-f]+", device.get("architecture", "")) else None
    if vendor == "APPLE":
        return "MPS" if device.get("architecture") == "arm64" else None
    return None


def profile_for_name(name, vendor):
    """Compatibility recommendation for the legacy CLI's name-only probe."""
    if len(name.strip().splitlines()) != 1:
        return None
    if vendor == "NVIDIA":
        match = re.search(r"\b(?:GEFORCE\s+)?RTX\s+(20|30|40|50)\d{2}\b", name.upper())
        if match:
            return "RTX_" + match[1]
        if re.search(r"\bRTX\s+SPARK\b", name.upper()):
            return "RTX_50"
        if re.search(r"\bGTX\s+10\d{2}\b", name.upper()):
            return "GTX_10"
    if vendor == "APPLE" and re.search(r"\bAPPLE M\d", name.upper()):
        return "MPS"
    if vendor == "AMD":
        return "AMD"
    return None


def parse_nvidia(text):
    devices = []
    for row in csv.reader(io.StringIO(text)):
        if not row:
            continue
        if len(row) != 6:
            raise ValueError("Unexpected nvidia-smi GPU inventory fields")
        index, uuid, bus, name, memory, capability = (value.strip() for value in row)
        if not uuid.startswith("GPU-"):
            continue  # accelerators without CUDA, such as the NPU of RTX Spark laptops (DLA-..., no memory or compute capability)
        devices.append({"id": uuid, "index": int(index), "pci_bus": bus, "name": name, "vendor": "NVIDIA", "memory_bytes": int(float(memory) * 1024**2), "memory_kind": "dedicated", "compute_capability": capability if re.fullmatch(r"\d+\.\d+", capability) else None})
    return devices


def parse_amd(text):
    devices, is_gpu, board = [], False, ""
    for line in text.splitlines():
        key, _, value = line.strip().partition(":")
        value = value.strip()
        if key == "Device Type":
            is_gpu, board = "CL_DEVICE_TYPE_GPU" in value, ""
        elif is_gpu and key == "Board name":
            board = value
        elif is_gpu and key == "Name" and re.fullmatch(r"gfx[0-9a-f]+", value):
            devices.append({"id": f"amd-probe-{len(devices)}", "index": len(devices), "stable_id": False, "name": board or value, "vendor": "AMD", "architecture": value, "memory_bytes": None, "memory_kind": "unknown"})
            is_gpu = False
    return devices


def parse_kfd(nodes="/sys/class/kfd/kfd/topology/nodes", drm="/sys/class/drm"):
    """AMD GPUs listed by the amdgpu kernel driver, for Linux systems without OpenCL's tools."""
    devices = []
    for node in sorted(Path(nodes).glob("[0-9]*"), key=lambda path: int(path.name)):
        try:
            properties = dict(parts for parts in (line.split() for line in (node / "properties").read_text(encoding="ascii").splitlines()) if len(parts) == 2)
        except OSError:
            continue
        version = int(properties.get("gfx_target_version", "0"))
        if not version or properties.get("vendor_id") != "4098":
            continue
        architecture = f"gfx{version // 10000}{version // 100 % 100}{version % 100:x}"
        integrated = int(properties.get("cpu_cores_count", "0")) > 0
        try:
            memory = None if integrated else int((Path(drm) / f"renderD{properties['drm_render_minor']}" / "device" / "mem_info_vram_total").read_text(encoding="ascii"))
        except (KeyError, OSError, ValueError):
            memory = None
        # KFD node IDs also count CPUs. HIP_VISIBLE_DEVICES counts the GPUs alone.
        devices.append({"id": f"amd-kfd-{node.name}", "index": len(devices), "stable_id": False, "name": f"AMD GPU ({architecture})", "vendor": "AMD", "architecture": architecture, "memory_bytes": memory, "memory_kind": "dedicated" if memory else "unknown"})
    return devices


PAGING_MARGIN = 8 << 30  # commit beyond the GPU's own memory: Windows and the programs above their RAM


def pci_address(text):
    """(domain, bus, device, function) of a PCI bus ID, whatever its domain width (nvidia-smi: 8 digits, CUDA: 4)."""
    domain, bus, rest = text.split(":")
    device, function = rest.split(".")
    return tuple(int(value, 16) for value in (domain, bus, device, function))


def cuda_integrated_buses():
    """PCI addresses of the integrated NVIDIA GPUs, as the CUDA driver reports them (Windows); empty without a CUDA driver."""
    import ctypes
    try:
        driver = ctypes.WinDLL("nvcuda.dll")
    except OSError:
        return set()
    count, device, integrated, buses = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), set()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)):
        return buses
    for index in range(count.value):
        bus = ctypes.create_string_buffer(64)
        if not (driver.cuDeviceGet(ctypes.byref(device), index) or driver.cuDeviceGetAttribute(ctypes.byref(integrated), 18, device)  # CU_DEVICE_ATTRIBUTE_INTEGRATED
                or driver.cuDeviceGetPCIBusId(bus, 64, device)) and integrated.value:
            buses.add(pci_address(bus.value.decode()))
    return buses


def paging_notices(devices, ram_bytes, commit_bytes):
    """Windows charges the memory of an integrated GPU (RTX Spark: memory set aside for the GPU, not Windows RAM) to its commit limit, RAM
    + paging file: with a paging file smaller than the GPU's memory, allocations fail while memory is still free."""
    notices = []
    for device in devices:
        if device.get("integrated") and device["memory_bytes"] and commit_bytes < ram_bytes + device["memory_bytes"] + PAGING_MARGIN:
            gb = lambda value: f"{value / 2**30:.0f} GB"
            notices.append(f"Windows' paging file is too small for {device['name']}: the {gb(device['memory_bytes'])} of this integrated GPU count against "
                           f"Windows' commit limit, now {gb(commit_bytes)} with {gb(ram_bytes)} of RAM. Set a paging file of at least "
                           f"{-(-(device['memory_bytes'] + PAGING_MARGIN) // 2**30)} GB (System > About > Advanced system settings > Performance > Settings > "
                           "Advanced > Virtual memory), or models can fail to load with out-of-memory errors while memory is still free.")
    return notices


def detect_hardware(timeout=8):
    devices, errors = [], []

    def probe(label, command):
        try:
            return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, check=True, **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {})).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append({"probe": label, "error": str(exc)})
            return None

    system = os_key()
    if system == "macos":
        text = probe("apple_gpu", ["system_profiler", "SPDisplaysDataType", "-json"])
        if text is not None:
            try:
                for index, entry in enumerate(json.loads(text).get("SPDisplaysDataType", [])):
                    name = entry.get("sppci_model", entry.get("_name", "Unknown"))
                    devices.append({"id": f"apple-probe-{index}", "stable_id": False, "name": name, "vendor": "APPLE" if name.startswith("Apple") else "UNKNOWN", "architecture": platform.machine(), "memory_bytes": None, "memory_kind": "unified" if name.startswith("Apple") else "unknown"})
            except (TypeError, ValueError) as exc:
                errors.append({"probe": "apple_gpu", "error": str(exc)})
    else:
        text = probe("nvidia", ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name,memory.total,compute_cap", "--format=csv,noheader,nounits"])
        if text is not None:
            try:
                devices.extend(parse_nvidia(text))
            except ValueError as exc:
                errors.append({"probe": "nvidia", "error": str(exc)})
        text = probe("amd", ["clinfo"])
        if text is not None:
            devices.extend(parse_amd(text))
        if system == "linux" and not any(device["vendor"] == "AMD" for device in devices):
            devices.extend(parse_kfd())
        if system == "win":
            text = probe("display_adapters", ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID | ConvertTo-Json -Compress"])
            if text and text.strip():
                try:
                    entries = json.loads(text)
                    for entry in entries if isinstance(entries, list) else [entries]:
                        name = entry["Name"]
                        if any(device["name"] == name for device in devices):
                            continue
                        vendor = next((vendor for needle, vendor in (("NVIDIA", "NVIDIA"), ("AMD", "AMD"), ("Radeon", "AMD"), ("Intel", "INTEL")) if needle in name), "UNKNOWN")
                        if vendor in ("NVIDIA", "AMD") and any(device["vendor"] == vendor for device in devices):
                            continue
                        devices.append({"id": entry["PNPDeviceID"], "name": name, "vendor": vendor, "memory_bytes": None, "memory_kind": "unknown"})
                except (KeyError, TypeError, ValueError) as exc:
                    errors.append({"probe": "display_adapters", "error": str(exc)})
    if system == "win":
        buses = cuda_integrated_buses()
        for device in devices:
            if device.get("pci_bus"):
                device["integrated"] = pci_address(device["pci_bus"]) in buses
    ram_bytes = commit_bytes = None
    try:
        if system == "win":
            import ctypes
            from ctypes import wintypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD), *[(name, ctypes.c_ulonglong) for name in ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended")]]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                raise OSError("GlobalMemoryStatusEx failed")
            ram_bytes, commit_bytes = status.total_phys, status.total_page
        elif system == "linux":
            ram_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        else:
            text = probe("host_memory", ["sysctl", "-n", "hw.memsize"])
            ram_bytes = int(text.strip()) if text is not None else None
    except (OSError, ValueError) as exc:
        errors.append({"probe": "host_memory", "error": str(exc)})
    for device in devices:
        device["profile"] = profile_for_device(device)
    notices = paging_notices(devices, ram_bytes, commit_bytes) if commit_bytes else []
    return {"platform": system, "machine": platform.machine(), "ram_bytes": ram_bytes, "devices": devices, "probe_errors": errors, "notices": notices}


def select_device(inventory, identity=None):
    devices = inventory["devices"]
    if identity is not None:
        matches = [device for device in devices if device["id"] == identity]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous device ID: {identity}")
        return matches[0]
    if len(devices) != 1:
        raise ValueError("Select an explicit device ID or hardware profile; hardware detection is empty or ambiguous")
    return devices[0]
