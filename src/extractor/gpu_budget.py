"""File-locked per-machine GPU ledger and usage monitor (program.md §3.1).

Usage:
    with reserve(14.0, job="eval-qwen3-8b"):
        hw.apply_memory_cap(14.0); ...

Every reserve/release is appended to `ledger_history.jsonl` with the running total,
so `extractor verify` can prove the cap was never exceeded.
"""

from __future__ import annotations

import atexit
import contextlib
import getpass
import json
import logging
import os
import signal
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil
from filelock import FileLock

from extractor import config, hw

log = logging.getLogger(__name__)


def ledger_dir() -> Path:
    """Directory of this machine's GPU ledger files (created on first use)."""
    d = config.path("cache") / "gpu"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ledger_path() -> Path:
    return ledger_dir() / ".gpu_ledger.json"


def _history_path() -> Path:
    return ledger_dir() / "ledger_history.jsonl"


def kill_log_path() -> Path:
    """File where the monitor logs every job of ours that it stopped."""
    return ledger_dir() / "kill_log.jsonl"


@dataclass
class Reservation:
    """One job's claim on accelerator memory."""

    job: str
    pid: int
    pid_create_time: float
    gb: float
    long_context: bool
    started: float


def _lock() -> FileLock:
    return FileLock(str(_ledger_path()) + ".lock", timeout=60)


def _read() -> list[Reservation]:
    p = _ledger_path()
    if not p.exists():
        return []
    return [Reservation(**r) for r in json.loads(p.read_text() or "[]")]


def _write(entries: list[Reservation]) -> None:
    tmp = _ledger_path().with_suffix(".tmp")
    tmp.write_text(json.dumps([asdict(e) for e in entries], indent=1))
    tmp.replace(_ledger_path())


def own_process(pid: int, create_time: float) -> psutil.Process | None:
    """The process, but only if it is ours: this pid, this start time, this owner (§3.4).

    Every stop or signal we send goes through here, so a reused pid or another user's
    process is never touched.
    """
    try:
        proc = psutil.Process(pid)
        ours = abs(proc.create_time() - create_time) < 1.0 and proc.username() == getpass.getuser()
    except psutil.Error:
        return None
    return proc if ours else None


def _alive(r: Reservation) -> bool:
    return own_process(r.pid, r.pid_create_time) is not None


def _history(event: str, r: Reservation, entries: list[Reservation]) -> None:
    total = sum(e.gb for e in entries)
    row = {
        "t": time.time(),
        "event": event,
        "job": r.job,
        "pid": r.pid,
        "gb": r.gb,
        "long_context": r.long_context,
        "total_gb": total,
        "cap_gb": cap_for(entries),
        "machine": hw.detect_machine_name(),
    }
    with _history_path().open("a") as f:
        f.write(json.dumps(row) + "\n")


def cap_for(entries: list[Reservation]) -> float:
    """Cap on the sum of a set of reservations (§3.1): one combined cap for all our jobs, long
    or not (§13b.5 J). A long-context job's own size is capped in `try_reserve`."""
    del entries  # one cap for any mix since 2026-12-09; kept so history rows record it per set
    return hw.gpu_cap_gb()


def reclaim_stale() -> list[Reservation]:
    """Drop reservations whose process is gone. Returns what was reclaimed."""
    with _lock():
        entries = _read()
        live = [e for e in entries if _alive(e)]
        dead = [e for e in entries if not _alive(e)]
        for d in dead:
            _history("reclaim", d, live)
        if dead:
            _write(live)
        return dead


def try_reserve(gb: float, job: str, long_context: bool = False) -> Reservation | None:
    """Reserve now if the cap and the actually-free accelerator memory + margin allow."""
    if long_context and gb > hw.gpu_cap_gb(long_context=True):
        raise ValueError(f"{gb} GB > long-context job cap {hw.gpu_cap_gb(long_context=True)} GB")
    me = psutil.Process(os.getpid())
    r = Reservation(job, me.pid, me.create_time(), gb, long_context, time.time())
    # Checked at every reservation (human, 2026-12-09): thermal/power trouble refuses any new
    # reservation; the burst cap applies only while no other user's process is on the GPU.
    # Running jobs are never touched; only new launches wait. A light eval (vLLM job of at most
    # hw.EVAL_BESIDE_TRAINING_GB) may start beside a training at the lower margin; latency runs
    # never do, their p50 must come from a quiet GPU. A second training beside a running one
    # also needs only the lower margin (human, 2026-12-09 22:25): the card already sits on its
    # 600 W cap with one training, so a second splits that power rather than adding heat.
    light = (
        (job.startswith("vllm_") or job.startswith("merge_adapter"))
        and "latency" not in job
        and gb <= hw.EVAL_BESIDE_TRAINING_GB
    )
    running = current()
    beside = job.startswith("lora_train") and any(e.job.startswith("lora_train") for e in running)
    margin = hw.EVAL_MIN_TLIMIT_C if light or beside else hw.MIN_TLIMIT_C
    others, hot = hw.gpu_guard(margin, frozenset(e.pid for e in running))
    if hot:
        log.warning(
            "reservation refused by the thermal/power guard for %s: %s", job, "; ".join(hot)
        )
        return None
    with _lock():
        entries = [e for e in _read() if _alive(e)]
        if long_context and any(e.long_context for e in entries):
            return None
        proposed = [*entries, r]
        cap = cap_for(proposed) if others else max(cap_for(proposed), hw.gpu_burst_cap_gb())
        if sum(e.gb for e in proposed) > cap:
            return None
        total, measured = hw.accel_memory_gb()
        # A job admitted a moment ago has not loaded yet: what it reserved is not free either.
        free = measured - sum(max(0.0, e.gb - hw.accel_used_by_pids({e.pid})) for e in entries)
        if total > 0 and free < gb + hw.accel_free_margin_gb():
            log.info("not enough actually-free memory: free=%.1f need=%.1f+margin", free, gb)
            return None
        _write(proposed)
        _history("reserve", r, proposed)
    return r


def release(r: Reservation) -> None:
    """Drop this process's reservation for `job` and log the new total."""
    with _lock():
        entries = [e for e in _read() if not (e.pid == r.pid and e.job == r.job)]
        _write(entries)
        _history("release", r, entries)


@contextlib.contextmanager
def reserve(
    gb: float,
    job: str,
    long_context: bool = False,
    poll_s: float = 30.0,
    max_wait_s: float | None = None,
) -> Iterator[Reservation]:
    """Block (with backoff) until `gb` fits, hold it for the body, release on any exit."""
    waited = 0.0
    delay = min(poll_s, 5.0)
    while (r := try_reserve(gb, job, long_context)) is None:
        if max_wait_s is not None and waited >= max_wait_s:
            raise TimeoutError(f"could not reserve {gb} GB for {job} within {max_wait_s}s")
        reclaim_stale()
        time.sleep(delay)
        waited += delay
        delay = min(delay * 2, poll_s * 4)
    atexit.register(release, r)
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

    def _on_signal(signum: int, _frame: object) -> None:
        release(r)
        raise SystemExit(128 + signum)

    for s in old:
        signal.signal(s, _on_signal)
    try:
        yield r
    finally:
        release(r)
        # One usage sample at the end of every reservation: a job shorter than the polling
        # interval is then on record, and the time until the next job is not read as a gap.
        monitor_once()
        atexit.unregister(release)
        for s, h in old.items():
            signal.signal(s, h)


@contextlib.contextmanager
def parent_reserve() -> Iterator[Reservation]:
    """For a helper process a job starts (a server): run the block only while the parent
    holds a live reservation in the ledger. The parent's `reserve` covers this process's
    accelerator use; without it, nothing may touch the accelerator."""
    held = [r for r in current() if r.pid == os.getppid()]
    if not held:
        raise PermissionError("the parent process holds no GPU reservation in the ledger")
    yield held[0]


def current() -> list[Reservation]:
    """Live reservations on this machine (stale ones reclaimed first)."""
    with _lock():
        return [e for e in _read() if _alive(e)]


def monitor_once() -> dict:
    """Measure our real usage; if it exceeds the cap, kill our newest job and log it."""
    entries = current()
    used = hw.accel_used_by_pids({e.pid for e in entries}) if entries else 0.0
    # Same rule as try_reserve: a burst admitted while no other user is on the GPU must not be
    # killed by the plain cap (2026-12-09: an admitted 46+24 GB set was killed at 57 GB > 55).
    others = hw.gpu_guard(ours=frozenset(e.pid for e in entries))[0]
    cap = cap_for(entries) if others else max(cap_for(entries), hw.gpu_burst_cap_gb())
    snap = {"t": time.time(), "used_gb": round(used, 2), "cap_gb": cap, "jobs": len(entries)}
    if entries and used > cap:
        newest = max(entries, key=lambda e: e.started)
        with kill_log_path().open("a") as f:
            f.write(json.dumps({**snap, "killed_job": newest.job, "pid": newest.pid}) + "\n")
        log.error("over cap (%.1f > %.1f): killing own job %s", used, cap, newest.job)
        proc = own_process(newest.pid, newest.pid_create_time)
        with contextlib.suppress(psutil.Error):
            if proc is not None:
                proc.terminate()
    with (ledger_dir() / "usage.jsonl").open("a") as f:
        f.write(json.dumps(snap) + "\n")
    return snap


def monitor_loop(interval_s: float = 30.0) -> None:
    """Poll usage forever (run detached alongside GPU jobs)."""
    while True:
        monitor_once()
        reclaim_stale()
        time.sleep(interval_s)


def history_violations() -> list[dict]:
    """Ledger rows where the running total exceeded the applicable cap."""
    p = _history_path()
    if not p.exists():
        return []
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return [r for r in rows if r["total_gb"] > r["cap_gb"] + 1e-9]
