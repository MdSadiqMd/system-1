"""The ONLY module with OS- or accelerator-specific code (program.md §3.0).

Everything else asks this module about the platform: accelerator kind, memory,
binaries, device strings, and how to enforce a per-process memory cap.
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import psutil
import yaml

from extractor import config

log = logging.getLogger(__name__)

GIB = 1024**3
# ponytail: a constant, since the §0 config has no Mac margin key; raise it if the monitor
# ever sees the Mac run out of free memory while a job holds a reservation.
MAC_OS_HEADROOM_GB = 2.0
# Paths outside WORKER_ROOT that the audit only stats (§13b.2); the list lives in config.
AUDIT_CONFIG = config.REPO_ROOT / "configs" / "audit.yaml"
BINARIES = ("claude", "nvidia-smi", "rsync", "ssh", "tmux", "zstd", "uv", "caffeinate")
# Query used both locally and over ssh to read actually-free VRAM and per-PID usage.
NVSMI_GPU_QUERY = (
    "nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader,nounits"
)
NVSMI_APPS_QUERY = "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits"
# One sample of per-process GPU activity (the `sm` column, in %).
NVSMI_ACTIVITY_QUERY = "nvidia-smi pmon -c 1 -s u"


@dataclass
class HwInfo:
    """Snapshot of the machine this process runs on."""

    machine: str
    os: str
    arch: str
    accelerator: str  # "cuda" | "mps" | "cpu"
    backend: str  # e.g. "linux-cuda-vllm", "macos-mps-mlx", "cpu"
    accel_total_gb: float
    accel_free_gb: float
    ram_total_gb: float
    cpu_count: int
    disk_free_gb: float
    binaries: dict[str, str | None] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def os_name() -> str:
    """'linux', 'darwin', or other `sys.platform` value."""
    return "darwin" if sys.platform == "darwin" else sys.platform


def detect_machine_name() -> str:
    """Host name recorded with every result row."""
    return platform.node()


def is_mac() -> bool:
    """True on macOS."""
    return os_name() == "darwin"


def accelerator() -> str:
    """Detect the accelerator without importing torch when it is absent."""
    if config.load().PLATFORM == "linux-cuda":
        return "cuda"
    if config.load().PLATFORM == "macos-mps":
        return "mps"
    if shutil.which("nvidia-smi") and not is_mac():
        return "cuda"
    if is_mac() and platform.machine() == "arm64":
        return "mps"
    return "cpu"


def has_cuda() -> bool:
    """True if this machine's accelerator is an NVIDIA GPU."""
    return accelerator() == "cuda"


def backend() -> str:
    """Name of the inference backend available here; recorded in every results row."""
    acc = accelerator()
    if acc == "cuda":
        return "linux-cuda-vllm" if _has_module("vllm") else "linux-cuda-torch"
    if acc == "mps":
        return "macos-mps-mlx" if _has_module("mlx") else "macos-mps-torch"
    return "cpu"


def is_reference_backend() -> bool:
    """True if results from this machine count as REFERENCE_BACKEND numbers."""
    return backend() == config.load().REFERENCE_BACKEND


def torch_device() -> str:
    """Device string for torch on this machine."""
    return {"cuda": "cuda", "mps": "mps"}.get(accelerator(), "cpu")


def _nvsmi_text(query: str) -> str:
    out = subprocess.run(query.split(), capture_output=True, text=True, check=True, timeout=30)
    return out.stdout


def _nvsmi(query: str) -> list[list[str]]:
    return [
        [c.strip() for c in line.split(",")] for line in _nvsmi_text(query).strip().splitlines()
    ]


def parse_gpu_query(text: str) -> tuple[float, float, float]:
    """(total, used, free) GB from NVSMI_GPU_QUERY output (first GPU)."""
    total, used, free = (float(x) / 1024 for x in text.strip().splitlines()[0].split(","))
    return total, used, free


def parse_apps_query(text: str) -> dict[int, float]:
    """{pid: used GB} from NVSMI_APPS_QUERY output."""
    usage: dict[int, float] = {}
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            usage[int(parts[0])] = float(parts[1]) / 1024 if parts[1].isdigit() else 0.0
    return usage


def parse_activity_query(text: str) -> dict[int, float]:
    """{pid: GPU utilisation in %} from NVSMI_ACTIVITY_QUERY output; `-` (no activity) is 0."""
    activity: dict[int, float] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[1].isdigit():
            activity[int(parts[1])] = float(parts[3]) if parts[3].isdigit() else 0.0
    return activity


def accel_memory_gb() -> tuple[float, float]:
    """(total, actually free) accelerator memory in GB.

    On Apple Silicon memory is unified, so "free" is the OS's available RAM.
    """
    acc = accelerator()
    if acc == "cuda":
        rows = _nvsmi(NVSMI_GPU_QUERY)
        total, _used, free = (float(x) / 1024 for x in rows[0])
        return total, free
    vm = psutil.virtual_memory()
    if acc == "mps":
        return vm.total / GIB, vm.available / GIB
    return 0.0, 0.0


def _with_children(pids: set[int]) -> set[int]:
    """The live PIDs among `pids`, plus all their descendants."""
    alive = set()
    for pid in pids:
        try:
            p = psutil.Process(pid)
            alive.add(pid)
            alive.update(c.pid for c in p.children(recursive=True))
        except psutil.Error:
            continue
    return alive


def accel_activity_by_pids(pids: set[int]) -> float | None:
    """Summed GPU utilisation (%) of the given PIDs and their children, from one sample.

    None where the platform reports no per-process figure (Apple Silicon, CPU only).
    """
    if accelerator() != "cuda":
        return None
    try:
        activity = parse_activity_query(_nvsmi_text(NVSMI_ACTIVITY_QUERY))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        # No reading is not "active": the caller then judges idleness by progress alone.
        log.warning("GPU activity query failed", exc_info=True)
        return None
    return sum(pct for pid, pct in activity.items() if pid in _with_children(pids))


def accel_used_by_pids(pids: set[int], *, children: bool = True) -> float:
    """Accelerator GB used by the given PIDs (and, unless `children` is False, their children)."""
    alive = _with_children(pids) if children else pids
    if accelerator() == "cuda":
        usage = parse_apps_query("\n".join(",".join(r) for r in _nvsmi(NVSMI_APPS_QUERY)))
        return sum(gb for pid, gb in usage.items() if pid in alive)
    # Unified memory: a process's accelerator memory is its own memory, i.e. its physical
    # footprint (anonymous memory plus Metal buffers). The resident set is only the
    # fallback: it also counts mapped file pages, which the OS reclaims at will (a model
    # file read during conversion showed up as 4 GiB there).
    total = 0.0
    for pid in alive:
        try:
            rss = psutil.Process(pid).memory_info().rss
        except psutil.Error:
            continue
        total += (_phys_footprint(pid) or rss) / GIB
    return total


class _RusageInfoV0(ctypes.Structure):
    """`struct rusage_info_v0` of macOS <sys/resource.h>."""

    _fields_ = (
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
    )


def _phys_footprint(pid: int) -> int:
    """Bytes of physical footprint of one of our processes (what Activity Monitor shows as
    Memory); 0 off macOS or if the process is gone."""
    if not is_mac():
        return 0
    info = _RusageInfoV0()
    libc = ctypes.CDLL(None, use_errno=True)
    return info.ri_phys_footprint if libc.proc_pid_rusage(pid, 0, ctypes.byref(info)) == 0 else 0


def allocator_gb() -> float:
    """GB held by this process's MPS and MLX allocators (0.0 off Apple Silicon)."""
    if accelerator() != "mps":
        return 0.0
    total = 0.0
    if _has_module("torch"):
        import torch

        total += torch.mps.current_allocated_memory() / GIB
    if _has_module("mlx"):
        import mlx.core as mx

        total += mx.get_active_memory() / GIB
    return total


def peak_allocator_gb() -> float:
    """Peak GB this process's accelerator allocator has held (0.0 without an accelerator).

    Unlike a sampled reading it misses nothing between samples: it is the real peak of
    everything the framework allocated in this process.
    """
    acc = accelerator()
    if acc == "cuda" and _has_module("torch"):
        import torch

        return torch.cuda.max_memory_reserved() / GIB
    if acc == "mps" and _has_module("mlx"):
        import mlx.core as mx

        return mx.get_peak_memory() / GIB
    return 0.0


def reset_peak_allocator() -> None:
    """Start a new measuring period for `peak_allocator_gb` (CUDA only; elsewhere a no-op)."""
    if accelerator() == "cuda" and _has_module("torch"):
        import torch

        torch.cuda.reset_peak_memory_stats()


def outside_mtimes() -> dict[str, float]:
    """mtime of each cache directory of the machine's owner that we must never write (§3.4)."""
    return {
        f"~/{rel}": (Path.home() / rel).stat().st_mtime
        for rel in yaml.safe_load(AUDIT_CONFIG.read_text())["outside_cache_dirs"]
        if (Path.home() / rel).exists()
    }


def system_tmp_files_open_by(pids: set[int]) -> list[str]:
    """Files under the system temp directory that the given processes hold open."""
    found: list[str] = []
    system_tmp = yaml.safe_load(AUDIT_CONFIG.read_text())["system_tmp"]
    for pid in pids:
        try:
            procs = [psutil.Process(pid), *psutil.Process(pid).children(recursive=True)]
            for p in procs:
                found += [f.path for f in p.open_files() if f.path.startswith(system_tmp)]
        except psutil.Error:
            continue
    return sorted(set(found))


def accel_free_margin_gb() -> float:
    """Accelerator memory that must stay actually free after a new reservation.

    Linux: the configured margin for the other users (§3.4). Mac: room for macOS and the
    apps, because unified memory is shared with them (§3.0).
    """
    return MAC_OS_HEADROOM_GB if is_mac() else config.load().LINUX_GPU_FREE_MARGIN_GB


def gpu_cap_gb(long_context: bool = False) -> float:
    """Hard cap for all of our accelerator work on this machine (§3.1). On Linux,
    `long_context=True` gives the size limit of one >=128K-token job inside that cap."""
    cfg = config.load()
    if is_mac():
        return cfg.MAC_GPU_CAP_GB
    return cfg.LINUX_GPU_LONGCTX_CAP_GB if long_context else cfg.LINUX_GPU_CAP_GB


# Thermal/power guard (human, 2026-12-09, §13b.5 J burst addendum): clocks_event_reasons bits
# HW slowdown, SW thermal and HW thermal slowdown; a temperature margin under this refuses.
THROTTLE_BITS = {0x8: "HW slowdown", 0x20: "SW thermal slowdown", 0x40: "HW thermal slowdown"}
THERMAL_SLOWDOWN = 0x20 | 0x40
# New reservations need this tlimit margin; an eval of at most EVAL_BESIDE_TRAINING_GB needs only
# EVAL_MIN_TLIMIT_C (delegated decision, 2026-12-09: the card is power-capped, so a second light
# job shares the 600 W and adds little heat; the driver protects it at margin 0).
# 24 GB, not the decision's 20: a 9B eval needs 16.7 GB weights + 2.7 overhead + KV (heat follows
# power, not memory).
MIN_TLIMIT_C, EVAL_MIN_TLIMIT_C, EVAL_BESIDE_TRAINING_GB = 15.0, 5.0, 24.0
NVSMI_THERMAL_QUERY = (
    "nvidia-smi --query-gpu=temperature.gpu.tlimit,clocks_event_reasons.active "
    "--format=csv,noheader,nounits"
)


def _thermal_fields(text: str) -> tuple[float | None, int]:
    margin, bits = (c.strip() for c in text.strip().splitlines()[0].split(","))
    return (None if "N/A" in margin else float(margin)), int(bits, 16)


def parse_thermal(text: str, min_margin: float = MIN_TLIMIT_C) -> list[str]:
    """Reasons to refuse a new reservation from NVSMI_THERMAL_QUERY output ([] = none)."""
    margin, bits = _thermal_fields(text)
    reasons = [name for bit, name in THROTTLE_BITS.items() if bits & bit]
    if margin is not None and margin < min_margin:
        reasons.append(f"temperature margin {margin:g} C < {min_margin:g} C")
    return reasons


# Training-loop pacing (delegated decision, 2026-12-09): pause between optimizer steps only when
# the tlimit margin is below PACE_BELOW_C or a thermal-slowdown bit is set, until the margin is
# back at PACE_RESUME_C with no such bit. Any training sits at a 4-5 C margin, so a higher
# threshold would pause it most of the time.
PACE_BELOW_C, PACE_RESUME_C, PACE_POLL_S = 3.0, 5.0, 5.0


def thermal_reading() -> tuple[float | None, int] | None:
    """(tlimit margin C, clocks_event_reasons bits) of GPU 0; None off Linux or if unreadable."""
    if is_mac() or not shutil.which("nvidia-smi"):
        return None
    try:
        return _thermal_fields(_nvsmi_text(NVSMI_THERMAL_QUERY))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def thermal_pause(
    read: Callable[[], tuple[float | None, int] | None] = thermal_reading,
    sleep: Callable[[float], None] | None = None,
) -> float:
    """Seconds paused between optimizer steps under the pacing rule above (0 = no pause)."""
    import time

    def hot(r: tuple[float | None, int] | None, below: float) -> bool:
        if r is None:
            return False
        return bool(r[1] & THERMAL_SLOWDOWN) or (r[0] is not None and r[0] < below)

    sleep = sleep or time.sleep
    reading, waited = read(), 0.0
    if not hot(reading, PACE_BELOW_C):
        return 0.0
    while hot(reading, PACE_RESUME_C):
        sleep(PACE_POLL_S)
        waited += PACE_POLL_S
        reading = read()
    log.warning("thermal pacing: paused %.0f s (reading now %s)", waited, reading)
    return waited


def gpu_guard(
    min_margin: float = MIN_TLIMIT_C, ours: frozenset[int] = frozenset()
) -> tuple[bool, list[str]]:
    """(someone else's process is on the GPU, thermal/power reasons to refuse), read now.

    Linux only; elsewhere (False, []). Ours are the pids in `ours` (the ledger's), this process
    and their children; every other GPU process is someone else's. The account name cannot tell:
    people share one login on the worker (2026-12-10: a server and a backend, 58 GB)."""
    if is_mac() or not shutil.which("nvidia-smi"):
        return False, []
    mine = _with_children({*ours, os.getpid()})
    others = any(pid not in mine for pid in parse_apps_query(_nvsmi_text(NVSMI_APPS_QUERY)))
    return others, parse_thermal(_nvsmi_text(NVSMI_THERMAL_QUERY), min_margin)


def gpu_burst_cap_gb() -> float:
    """Temporary cap on our combined reservations while no other user is on the GPU (Linux)."""
    cfg = config.load()
    return cfg.MAC_GPU_CAP_GB if is_mac() else cfg.LINUX_GPU_BURST_CAP_GB


def session_transcripts() -> list[Path]:
    """Claude Code's transcripts of this project's sessions on this machine: JSONL files that
    record every shell command the agent ran here. (Not credential files.)

    Controller only: on the shared worker the home directory is not ours to read (§3.3).
    """
    if not is_mac():
        return []
    project = re.sub(r"[^A-Za-z0-9]", "-", str(config.REPO_ROOT))
    base = Path.home() / yaml.safe_load(AUDIT_CONFIG.read_text())["session_transcripts"]
    return sorted((base / project).glob("*.jsonl"))


def ram_cap_gb() -> float:
    """Cap on the resident memory of all our job processes on this machine. On the Mac
    memory is unified, so it is the GPU cap (§3.1); on Linux the RAM cap (§3.4)."""
    cfg = config.load()
    return cfg.MAC_GPU_CAP_GB if is_mac() else cfg.LINUX_RAM_CAP_GB


def disk_limits() -> tuple[float, float]:
    """(size budget of the job root, free space the filesystem must keep) in GB (§3.3, §3.4).
    The Mac owns its disk: no budget for the root, only the floor."""
    cfg = config.load()
    if is_mac():
        return math.inf, cfg.MAC_DISK_MIN_FREE_GB
    return cfg.LINUX_DISK_BUDGET_GB, cfg.LINUX_DISK_MIN_FREE_GB


def apply_memory_cap(reserved_gb: float) -> None:
    """Enforce `reserved_gb` inside this process with the backend's own limit."""
    acc = accelerator()
    total, _free = accel_memory_gb()
    if total <= 0:
        return
    frac = min(1.0, reserved_gb / total)
    if acc == "cuda" and _has_module("torch"):
        import torch

        torch.cuda.set_per_process_memory_fraction(frac)
    elif acc == "mps":
        if _has_module("torch"):
            import torch

            torch.mps.set_per_process_memory_fraction(frac)
        if _has_module("mlx"):
            import mlx.core as mx

            mx.set_memory_limit(int(reserved_gb * GIB))
    log.info("memory cap applied: %.1f GB (fraction %.3f)", reserved_gb, frac)


def vllm_memory_utilization(reserved_gb: float) -> float:
    """vLLM `gpu_memory_utilization` for a reservation of `reserved_gb`."""
    total, _ = accel_memory_gb()
    return round(reserved_gb / total, 4)


def disk_free_gb(where: str | None = None) -> float:
    """Free disk space in GB at `where` (default: the repo's filesystem)."""
    return shutil.disk_usage(where or config.REPO_ROOT).free / GIB


def binaries() -> dict[str, str | None]:
    """Locations of the external programs we call, found on PATH (None if missing)."""
    return {b: shutil.which(b) for b in BINARIES}


def binary(name: str) -> str:
    """Path of an external binary, or a clear error if it is not installed here."""
    found = shutil.which(name)
    if not found:
        raise FileNotFoundError(f"required binary not found on PATH: {name}")
    return found


def versions() -> dict[str, str]:
    """Library and platform versions for env.txt."""
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("torch", "vllm", "mlx", "mlx_lm", "transformers", "peft", "jsonschema"):
        if _has_module(mod):
            try:
                from importlib.metadata import version

                out[mod] = version(mod.replace("_", "-"))
            except Exception:
                out[mod] = "unknown"
    if accelerator() == "cuda":
        try:
            drv = _nvsmi("nvidia-smi --query-gpu=driver_version,name --format=csv,noheader")
            out["driver"], out["gpu"] = drv[0][0], drv[0][1]
        except (subprocess.SubprocessError, OSError, IndexError):
            pass
        if _has_module("torch"):
            import torch

            out["cuda"] = str(torch.version.cuda)
    if is_mac():
        out["macos"] = platform.mac_ver()[0]
    return out


def detect() -> HwInfo:
    """Full hardware snapshot."""
    total, free = accel_memory_gb()
    return HwInfo(
        machine=detect_machine_name(),
        os=os_name(),
        arch=platform.machine(),
        accelerator=accelerator(),
        backend=backend(),
        accel_total_gb=round(total, 2),
        accel_free_gb=round(free, 2),
        ram_total_gb=round(psutil.virtual_memory().total / GIB, 2),
        cpu_count=os.cpu_count() or 1,
        disk_free_gb=round(disk_free_gb(), 2),
        binaries=binaries(),
        versions=versions(),
    )


CAPABILITIES = {
    "batched_eval": {"cuda": "vLLM (pinned)", "mps": "MLX-LM / transformers on MPS"},
    "c2_serving_check": {"cuda": "yes", "mps": "PENDING-REFERENCE"},
    "sob_fidelity_e2e": {"cuda": "yes", "mps": "PENDING-REFERENCE"},
    "latency_numbers": {"cuda": "yes", "mps": "PENDING-REFERENCE"},
    "lora_training": {"cuda": "PEFT + bitsandbytes", "mps": "MLX-LM LoRA"},
    "long_context_training_128k": {"cuda": "measure", "mps": "probably impractical; measure"},
    "interp_tools": {"cuda": "yes", "mps": "mostly (PYTORCH_ENABLE_MPS_FALLBACK=1)"},
}


def doctor_report() -> dict:
    """Everything `extractor doctor` prints."""
    info = detect()
    acc = info.accelerator
    caps = {k: v.get(acc, "unavailable") for k, v in CAPABILITIES.items()}
    pending = [k for k, v in caps.items() if v == "PENDING-REFERENCE"]
    return {
        "hw": asdict(info),
        "reference_backend": config.load().REFERENCE_BACKEND,
        "is_reference": info.backend == config.load().REFERENCE_BACKEND,
        "gpu_cap_gb": gpu_cap_gb(),
        "capabilities": caps,
        "pending_reference": pending,
        "command": "uv run extractor doctor",
        "t": time.time(),
    }


def doctor_json() -> str:
    """`doctor_report()` as indented JSON."""
    return json.dumps(doctor_report(), indent=2)
