"""Read-only environment inventory. No serial numbers, user names or hostname collected."""
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone


def _run(args: list[str], timeout: int = 25) -> str | None:
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _maybe_int(value: str | None) -> int | None:
    try:
        return int(value) if value else None
    except ValueError:
        return None


def _memory_vm_stat(text: str | None) -> dict:
    if not text:
        return {}
    match = re.search(r"page size of (\d+) bytes", text)
    page_size = int(match.group(1)) if match else 16384
    counters = {}
    for line in text.splitlines():
        m = re.match(r"^Pages (free|inactive|speculative|active|wired down|occupied by compressor):\s*([\d.]+)", line.strip())
        if m:
            counters[m.group(1)] = int(float(m.group(2).replace('.', '')))
    # This is NOT a reliable promise of allocatable GPU memory.
    estimate = sum(counters.get(k, 0) for k in ("free", "inactive", "speculative")) * page_size
    return {"page_size_bytes": page_size, "pages": counters,
            "free_plus_inactive_plus_speculative_estimate_bytes": estimate,
            "note": "Estimate only; not actual allocatable GPU RAM. Check memory pressure and swap under load."}


def inventory() -> dict:
    root = Path.cwd()
    total, used, free = shutil.disk_usage(root)
    mac = sys.platform == "darwin"
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": sys.platform,
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "device_is_target_mac": mac and platform.machine() == "arm64",
        "logical_cpu_count": os.cpu_count(),
        "disk_for_project_bytes": {"total": total, "used": used, "free": free},
        "unified_memory_bytes": None,
        "apple_chip": None,
        "gpu_cores": None,
        "macos_version": None,
        "memory_estimate": {},
        "pytorch": {},
        "mlx_lm_installed": False,
        "limitations": ["This inventory measures only the machine executing it; it cannot remotely inspect your Mac."]
    }
    if mac:
        summary["unified_memory_bytes"] = _maybe_int(_run(["sysctl", "-n", "hw.memsize"]))
        summary["macos_version"] = _run(["sw_vers", "-productVersion"])
        summary["memory_estimate"] = _memory_vm_stat(_run(["vm_stat"]))
        profiler = _run(["system_profiler", "SPHardwareDataType", "-json"])
        if profiler:
            try:
                hw = json.loads(profiler).get("SPHardwareDataType", [{}])[0]
                summary["apple_chip"] = hw.get("chip_type") or hw.get("cpu_type")
                summary["cpu_cores_profiler"] = hw.get("number_processors") or hw.get("total_number_cores")
            except (ValueError, TypeError, IndexError, AttributeError):
                pass
        display = _run(["system_profiler", "SPDisplaysDataType", "-json"])
        if display:
            try:
                data = json.loads(display).get("SPDisplaysDataType", [])
                cores = [item.get("spdisplays_num_cores") for item in data if isinstance(item, dict)]
                summary["gpu_cores"] = next((c for c in cores if c), None)
            except (ValueError, TypeError, AttributeError):
                pass
    try:
        import importlib.metadata as md
        summary["mlx_lm_installed"] = True if md.version("mlx-lm") else False
    except (ImportError, Exception):
        pass
    try:
        import torch
        summary["pytorch"] = {"version": torch.__version__, "mps_available": bool(torch.backends.mps.is_available()),
                              "cuda_available": bool(torch.cuda.is_available())}
    except ImportError:
        summary["pytorch"] = {"installed": False}
    return summary


def save_inventory(output: str | Path) -> dict:
    report = inventory()
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
