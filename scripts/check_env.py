#!/usr/bin/env python
"""Environment probe.  Runs anywhere: stdlib only, never crashes on missing
optional dependencies, and writes a machine-readable report.

    python scripts/check_env.py [--out logs/env_report.json]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _run(cmd: list[str], timeout: int = 8) -> str | None:
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            check=False, encoding="utf-8", errors="replace",
        )
        text = (out.stdout or "") + (out.stderr or "")
        return text.strip() or None
    except Exception:
        return None


def cpu_count() -> int:
    return os.cpu_count() or 0


def total_ram_gb() -> float | None:
    try:
        if sys.platform.startswith("win"):
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / 1024 ** 3, 1)
            return None
        page = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        return round(page * pages / 1024 ** 3, 1)
    except Exception:
        return None


def disk_free_gb(path: Path) -> float | None:
    try:
        return round(shutil.disk_usage(str(path)).free / 1024 ** 3, 1)
    except Exception:
        return None


def detect_gpu() -> dict:
    gpus: list[dict] = []
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                gpus.append({
                    "backend": "cuda",
                    "index": i,
                    "name": props.name,
                    "vram_gb": round(props.total_memory / 1024 ** 3, 1),
                })
    except Exception:
        pass

    if not gpus:
        smi = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                    "--format=csv,noheader,nounits"])
        if smi:
            for line in smi.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    try:
                        vram = round(float(parts[2]) / 1024, 1)
                    except ValueError:
                        vram = None
                    gpus.append({"backend": "nvidia-smi", "index": parts[0],
                                 "name": parts[1], "vram_gb": vram})

    npus: list[dict] = []
    try:
        import torch  # type: ignore

        if not hasattr(torch, "npu"):
            try:
                import torch_npu  # type: ignore  # noqa: F401
            except Exception:
                pass
        if hasattr(torch, "npu") and torch.npu.is_available():
            for i in range(torch.npu.device_count()):
                props = torch.npu.get_device_properties(i)
                npus.append({
                    "backend": "npu",
                    "index": i,
                    "name": getattr(props, "name", "Ascend"),
                    "vram_gb": round(props.total_memory / 1024 ** 3, 1),
                })
    except Exception:
        pass

    npu = _run(["npu-smi", "info", "-t", "board", "-i", "0"])
    return {
        "gpus": gpus,
        "npus": npus,
        "has_npu": bool(npus) or npu is not None,
        "npu_smi_excerpt": (npu or "")[:400] if npu else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
    }


def check_packages() -> dict:
    wanted = [
        "torch", "torch_npu", "transformers", "sentence_transformers", "accelerate",
        "fitz", "numpy", "pandas", "yaml", "datasets", "pytest",
    ]
    found: dict[str, str | None] = {}
    for mod in wanted:
        try:
            m = __import__(mod)
            found[mod] = getattr(m, "__version__", "installed")
        except Exception:
            found[mod] = None
    return found


def check_network(hosts: list[tuple[str, int]]) -> dict:
    """Probe real HTTPS, not just TCP.

    A sandbox may allow the TCP handshake and then reset TLS, which naively
    looks like "reachable".  We therefore attempt HTTPS first and fall back to
    TCP only to classify the failure.
    """
    import urllib.request

    result = {}
    for host, port in hosts:
        try:
            req = urllib.request.Request(
                f"https://{host}/", method="HEAD",
                headers={"User-Agent": "LongDocQA-env-probe/0.1"},
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                result[host] = f"ok http {resp.status}"
            continue
        except Exception as exc:  # noqa: BLE001
            https_err = exc
        try:
            with socket.create_connection((host, port), timeout=4):
                result[host] = f"tcp_ok_tls_fail ({type(https_err).__name__})"
        except Exception as exc:  # noqa: BLE001
            result[host] = f"unreachable ({type(exc).__name__})"
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/env_report.json")
    ap.add_argument("--skip-network", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent.parent
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
            "in_virtualenv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
        },
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "cpu_count": cpu_count(),
        "ram_gb": total_ram_gb(),
        "disk_free_gb_workspace": disk_free_gb(here),
        "packages": check_packages(),
        "accelerators": detect_gpu(),
    }
    if not args.skip_network:
        report["network"] = check_network([
            ("github.com", 443),
            ("huggingface.co", 443),
            ("hf-mirror.com", 443),
            ("modelscope.cn", 443),
            ("pypi.org", 443),
        ])

    out = here / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 66)
    print("LongDocQA environment report")
    print("=" * 66)
    print(f"python      : {report['python']['version']}  ({report['python']['executable']})")
    print(f"os / arch   : {report['os']['system']} {report['os']['release']} / {report['os']['machine']}")
    print(f"cpu / ram   : {report['cpu_count']} cores / {report['ram_gb']} GB")
    print(f"disk free   : {report['disk_free_gb_workspace']} GB")
    acc = report["accelerators"]
    if acc["gpus"]:
        for g in acc["gpus"]:
            print(f"gpu         : [{g['index']}] {g['name']}  {g['vram_gb']} GB  ({g['backend']})")
    else:
        print("gpu         : none detected")
    if acc.get("npus"):
        for n in acc["npus"]:
            print(f"npu         : [{n['index']}] {n['name']}  {n['vram_gb']} GB  (torch.npu)")
    elif acc["has_npu"]:
        print("npu         : npu-smi detected (Ascend); torch.npu unavailable")
    else:
        print("npu         : none detected")
    missing = [k for k, v in report["packages"].items() if v is None]
    print(f"packages    : {sum(v is not None for v in report['packages'].values())}"
          f"/{len(report['packages'])} present")
    if missing:
        print(f"  missing   : {', '.join(missing)}")
    if "network" in report:
        bad = [k for k, v in report["network"].items() if not v.startswith("ok")]
        print(f"network     : {len(report['network']) - len(bad)}/{len(report['network'])} reachable over HTTPS")
        for k, v in report["network"].items():
            if not v.startswith("ok"):
                print(f"  {k:<22}: {v}")
    print(f"\nwritten -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
