"""Synchronised timers, VRAM stats, environment capture and the GPU pre-flight check."""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import numpy as np


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def cuda_sync() -> None:
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


@dataclass
class Timed:
    seconds: float = 0.0


@contextmanager
def timed() -> Iterator[Timed]:
    """Wall-clock timer with ``cuda.synchronize()`` before start and after stop."""
    t = Timed()
    cuda_sync()
    t0 = time.perf_counter()
    try:
        yield t
    finally:
        cuda_sync()
        t.seconds = time.perf_counter() - t0


def percentiles(values_s: Sequence[float]) -> dict[str, float]:
    """p50/p95/mean/max/n in milliseconds from per-call seconds."""
    if not len(values_s):
        return {"n": 0}
    a = np.asarray(values_s, dtype=np.float64) * 1000.0
    return {"n": int(a.size), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "mean_ms": float(a.mean()),
            "max_ms": float(a.max())}


def reset_peak_vram() -> None:
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_vram_bytes() -> int | None:
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return None


def nvidia_smi_snapshot() -> dict[str, Any]:
    """Per-GPU name/driver/memory plus the raw compute-apps listing. Empty dict if unavailable."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        gpus = subprocess.run(
            [exe, "--query-gpu=index,name,driver_version,memory.total,memory.used,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True).stdout.strip().splitlines()
        apps = subprocess.run(
            [exe, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except (subprocess.SubprocessError, OSError):
        return {}
    out = []
    for line in gpus:
        i, name, drv, tot, used, free = [x.strip() for x in line.split(",")]
        out.append({"index": int(i), "name": name, "driver": drv, "total_mib": int(tot),
                    "used_mib": int(used), "free_mib": int(free)})
    return {"gpus": out, "compute_apps": apps}


class PreflightError(RuntimeError):
    pass


def preflight_vram(required_gib: float, headroom_gib: float = 4.0, *, strict: bool = True,
                   snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
    """Abort (strict) if free VRAM < model size + headroom. Returns the snapshot for protocol.json."""
    snap = snapshot if snapshot is not None else nvidia_smi_snapshot()
    if not snap.get("gpus"):
        raise PreflightError("no GPU visible (nvidia-smi missing or failed); "
                             "run with --allow-cpu only for smoke tests")
    free_gib = snap["gpus"][0]["free_mib"] / 1024
    need = required_gib + headroom_gib
    if free_gib < need:
        msg = (f"free VRAM {free_gib:.1f} GiB < required {need:.1f} GiB "
               f"({required_gib:.1f} model + {headroom_gib:.1f} headroom). Another process holds the GPU "
               f"(e.g. Ollama keeping models resident): stop it first. apps={snap.get('compute_apps')}")
        if strict:
            raise PreflightError(msg)
        print("WARNING:", msg, file=sys.stderr)
    return snap


def capture_environment() -> dict[str, Any]:
    """Library / hardware versions for protocol.json. Missing libraries are recorded as null."""
    from importlib import metadata

    def ver(pkg: str) -> str | None:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    env: dict[str, Any] = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "libs": {p: ver(p) for p in ("torch", "transformers", "sentence-transformers", "peft",
                                       "huggingface-hub", "flash-attn", "numpy", "scipy",
                                       "pytrec-eval-terrier", "accelerate")},
    }
    torch = _torch()
    if torch is not None:
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            env["device_name"] = torch.cuda.get_device_name(0)
            env["device_capability"] = list(torch.cuda.get_device_capability(0))
    env["nvidia_smi"] = nvidia_smi_snapshot()
    return env
