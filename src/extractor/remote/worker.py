"""Runs where the job runs (the Linux worker, or the controller for a local job): execute
one job spec with pidfile, heartbeat and status (§3.4).

python -m extractor.remote.worker run jobs/<job_id>/spec.json    (run again = resume)
python -m extractor.remote.worker overview
python -m extractor.remote.worker bundle <job_id>
python -m extractor.remote.worker stop <job_id>
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib
import json
import logging
import os
import shutil
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

from extractor import config, gpu_budget, hw
from extractor.remote import janitor, jobs, sync

log = logging.getLogger(__name__)
HEARTBEAT_S = 30.0
# §10.3 asks for the actual peak: our GPU memory is read this often between heartbeats.
# ponytail: `hw.py` starts one query process per sample; use NVML bindings if that ever costs.
PEAK_SAMPLE_S = 1.0
LOG_TAIL_BYTES = 200_000
ROOT_SIZE_EVERY = 20  # heartbeats between (slow) WORKER_ROOT size measurements
# §3.4: a process of ours that holds accelerator memory while idle this long is stopped.
IDLE_LIMIT_S = 600.0
# kind -> "module:function(spec, in_dir, out_dir, progress)"
KINDS = {
    "vllm_generate": "extractor.infer.vllm_offline:run",
    "lora_train": "extractor.train.lora:run",
    "merge_adapter": "extractor.train.merge:run",
    "gold_loss": "extractor.interp.gold_loss:run",
    "logit_lens": "extractor.interp.lens:run",
    "list_probe": "extractor.interp.list_probe:run",
    "json_probe": "extractor.interp.json_probe:run",
    "vllm_serve": "extractor.infer.latency:run",
}
# Kinds that run on the controller (`remote/local.py`), not on the Linux worker.
# None while Mac/MLX work is deferred (program.md §13b.5 F); the MLX kind is in `parked/mlx/`.
LOCAL_KINDS: frozenset[str] = frozenset()
Progress = Callable[[dict[str, Any]], None]


def _write_json(path: Path, data: dict[str, Any]) -> None:
    # The heartbeat thread and the job both write status.json: a shared temporary name let one
    # rename the other's file away and ended exp013 at row 11552 (2026-12-10). `dict` copies the
    # keys in one step, so a key added meanwhile cannot break the dump.
    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(dict(data), indent=1))
    tmp.replace(path)


def _tree_rss_gb(pid: int) -> float:
    try:
        me = psutil.Process(pid)
        procs = [me, *me.children(recursive=True)]
    except psutil.Error:
        return 0.0
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            continue
    return total / hw.GIB


def resource_snapshot(root_gb: float | None = None) -> dict[str, Any]:
    """What the controller logs for every Linux check: VRAM, RAM, disk."""
    total, free = hw.accel_memory_gb()
    entries = gpu_budget.current()
    used = janitor.usage() if root_gb is None else None
    pids = {e.pid for e in entries}
    return {
        "machine": hw.detect_machine_name(),
        "vram_total_gb": round(total, 2),
        "vram_free_gb": round(free, 2),
        "our_vram_gb": round(hw.accel_used_by_pids(pids), 2),
        "our_reserved_gb": sum(e.gb for e in entries),
        "our_long_context": [e.long_context for e in entries],
        "our_rss_gb": round(sum(_tree_rss_gb(e.pid) for e in entries), 2),
        "root_gb": used["root_gb"] if used else root_gb,
        "models_on_disk": janitor.models_on_disk(),
        "fs_free_gb": round(hw.disk_free_gb(str(janitor.worker_root())), 2),
        "ram_available_gb": round(psutil.virtual_memory().available / hw.GIB, 2),
        "outside_mtimes": hw.outside_mtimes(),
        "outside_tmp_open": hw.system_tmp_files_open_by(pids),
    }


def _or_none(query: Callable[[], Any]) -> Any:
    """A GPU or driver query that must not stop the heartbeat: None when it raises."""
    try:
        return query()
    except Exception:
        log.exception("heartbeat query failed")
        return None


class _Heartbeat(threading.Thread):
    """Updates status.json, runs the GPU monitor, and enforces the RAM cap and the idle
    limit every 30 s."""

    def __init__(self, job_dir: Path, status: dict[str, Any], reserved_gb: float) -> None:
        super().__init__(daemon=True)
        self.job_dir = job_dir
        self.status = status
        self.reserved_gb = reserved_gb
        self.stop_event = threading.Event()
        self.root_gb = janitor.usage()["root_gb"]
        self.used_gb = 0.0  # this job's accelerator memory at the last 1 s sample
        self.active_t = time.time()  # last time the job held no memory or showed GPU activity

    def stop_own_job(self, reason: str, error: str) -> None:
        """End this job from inside: final status, a kill-log row, then the process tree."""
        self.status.update(state="failed", error=error)
        _write_json(self.job_dir / "status.json", self.status)
        log.error("stopping own job (%s): %s", reason, error)
        row = {"killed_job": self.status["job_id"], "pid": self.status["pid"], "reason": reason}
        with gpu_budget.kill_log_path().open("a") as f:
            f.write(json.dumps({"t": time.time(), **row}) + "\n")
        for child in psutil.Process().children(recursive=True):
            child.terminate()
        for r in gpu_budget.current():
            if r.pid == self.status["pid"]:
                gpu_budget.release(r)
        os._exit(3)

    def idle_s(self, activity: float | None) -> float:
        """Seconds this job has held accelerator memory with no GPU activity and no progress.

        Without an activity reading (`activity` is None: Apple Silicon, or a failed query)
        idleness is judged by progress alone. Memory held is this job's sampled GPU memory
        on CUDA; on unified memory it is what this process's allocator holds.
        """
        held = self.used_gb if hw.has_cuda() else hw.allocator_gb()
        now = time.time()
        if held <= 0 or (activity or 0.0) > 0:
            self.active_t = now
        return now - max(self.active_t, self.status["progress_t"])

    def beat(self, n: int) -> None:
        # The caps come first and use no GPU query: a failing driver must not switch them off.
        if n % ROOT_SIZE_EVERY == 0:
            self.root_gb = janitor.usage()["root_gb"]
        rss = round(sum(_tree_rss_gb(e.pid) for e in gpu_budget.current()), 2)
        if rss > hw.ram_cap_gb() or self.root_gb > hw.disk_limits()[0]:
            self.status.update(heartbeat=time.time())
            caps = f"RSS {rss} GB, WORKER_ROOT {self.root_gb} GB"
            self.stop_own_job("resource cap", f"resource cap exceeded: {caps}")
        activity = _or_none(lambda: hw.accel_activity_by_pids({self.status["pid"]}))
        watch = {
            "job_vram_gb": self.used_gb,
            "gpu_activity_pct": activity,
            "idle_s": round(self.idle_s(activity), 1),
        }
        self.status.update(heartbeat=time.time(), **watch)
        if watch["idle_s"] > IDLE_LIMIT_S:
            self.stop_own_job("idle", f"held accelerator memory while idle: {watch}")
        _or_none(gpu_budget.monitor_once)
        snap = _or_none(lambda: resource_snapshot(self.root_gb))
        if snap is not None:
            self.status["snapshot"] = snap
            row = {"t": time.time(), "job": self.status["job_id"], **snap, **watch}
            with (janitor.worker_root() / "logs" / "snapshots.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
        # `peak_vram_gb` is this job's own peak (the 1 s samples of `sample_peak`); the
        # snapshot's `our_vram_gb` sums all of our jobs and must not leak into it.
        _write_json(self.job_dir / "status.json", self.status)

    def sample_peak(self) -> None:
        """One 1 s sample of this job's accelerator memory; a new peak is written at once."""
        used = self.used_gb = round(hw.accel_used_by_pids({self.status["pid"]}), 2)
        if used > self.status.get("peak_vram_gb", 0.0):
            self.status["peak_vram_gb"] = used
            _write_json(self.job_dir / "status.json", self.status)
        # Above its own reservation: run the cap monitor now, not at the next 30 s beat. It
        # kills our newest job if all our processes together are over the machine's cap.
        if used > self.reserved_gb:
            log.error("job uses %.2f GB, reserved %.2f GB", used, self.reserved_gb)
            gpu_budget.monitor_once()

    def run(self) -> None:
        n, last = 0, 0.0  # the first beat comes with the first sample, not after 30 s
        while not self.stop_event.wait(PEAK_SAMPLE_S):
            _or_none(self.sample_peak)
            if time.time() - last >= HEARTBEAT_S:
                n, last = n + 1, time.time()
                _or_none(functools.partial(self.beat, n))


def _resolve(kind: str) -> Callable[..., None]:
    module, func = KINDS[kind].split(":")
    return getattr(importlib.import_module(module), func)


def validated(kind: str, params: dict[str, Any]) -> dict[str, Any]:
    """`params` checked against the job kind's `Params` model: a missing or unknown key raises."""
    model = importlib.import_module(KINDS[kind].split(":")[0]).Params
    return model.model_validate(params).model_dump(mode="json")


def _previous_status(job_dir: Path) -> dict[str, Any]:
    path = job_dir / "status.json"
    return json.loads(path.read_text()) if path.exists() else {}


def run_job(spec_path: Path, dry_run: bool = False) -> int:
    """Verify hashes, then run the job with pidfile + heartbeat. Exit code 0 on success.

    Running the same spec again resumes it: the attempt counter goes up and the job kind
    picks up its own checkpoints from the job directory. `dry_run` stops after the gates.
    """
    job_dir = spec_path.resolve().parent
    spec = jobs.load_spec(spec_path)
    me = psutil.Process()
    previous = _previous_status(job_dir)
    attempt = int(previous.get("attempt", 1)) + 1 if previous else 1
    status: dict[str, Any] = {
        "job_id": spec.job_id,
        "state": "starting",
        "attempt": attempt,
        "resumed": attempt > 1,
        "pid": me.pid,
        # Every attempt's pid, so each kill-log row can be matched to this job.
        "pids": [*previous.get("pids", [previous["pid"]] if "pid" in previous else []), me.pid],
        "pid_create_time": me.create_time(),
        "started": time.time(),
        "heartbeat": time.time(),
        "progress_t": time.time(),
    }
    _write_json(job_dir / "status.json", status)
    (job_dir / "pidfile").write_text(json.dumps({"pid": me.pid, "create_time": me.create_time()}))

    here = jobs.code_hash(config.REPO_ROOT)
    bad_inputs = {
        k: v
        for k, v in sync.build_manifest(job_dir / "in").items()
        if spec.input_hashes.get(k) != v
    }
    if (
        here != spec.code_hash
        or bad_inputs
        or len(spec.input_hashes) != len(sync.build_manifest(job_dir / "in"))
    ):
        status.update(state="refused", error=f"hash mismatch: code={here} inputs={bad_inputs}")
        _write_json(job_dir / "status.json", status)
        return 2
    if not janitor.ensure_room(spec.est_disk_gb, keep=((spec.model_repo or "").split("/")[-1],)):
        status.update(state="refused", error=f"disk budget: {janitor.usage()}")
        _write_json(job_dir / "status.json", status)
        return 2
    if dry_run:
        status.update(state="smoke-ok", snapshot=resource_snapshot())
        _write_json(job_dir / "status.json", status)
        return 0

    out_dir = job_dir / "out"
    out_dir.mkdir(exist_ok=True)
    beat = _Heartbeat(job_dir, status, spec.gpu_gb)
    beat.start()

    def progress(update: dict[str, Any]) -> None:
        status.update(update, progress_t=time.time())
        _write_json(job_dir / "status.json", status)

    try:
        validated(spec.kind, spec.params)
        progress({"state": "running"})
        _resolve(spec.kind)(spec, job_dir / "in", out_dir, progress)
        (out_dir / "env.txt").write_text(json.dumps(hw.versions(), indent=1))
        sync.write_manifest(out_dir)
        beat.sample_peak()
        progress({"state": "done", "finished": time.time()})
        return 0
    except BaseException as exc:
        log.exception("job failed")
        progress({"state": "failed", "error": repr(exc), "traceback": traceback.format_exc()})
        return 1
    finally:
        beat.stop_event.set()


def _alive(status: dict[str, Any]) -> bool:
    if "pid" not in status or "pid_create_time" not in status:
        return False
    return gpu_budget.own_process(status["pid"], status["pid_create_time"]) is not None


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def overview() -> dict[str, Any]:
    """All job statuses (with liveness), a fresh resource snapshot, and what the Mac mirrors:
    the kill log, the per-heartbeat snapshots, the GPU ledger history, and the names of the
    code snapshots on disk."""
    gpu_budget.reclaim_stale()
    statuses = {}
    for path in sorted(config.path("runs").glob("*/status.json")):
        st = json.loads(path.read_text())
        st["alive"] = _alive(st)
        st.pop("traceback", None)
        statuses[path.parent.name] = st
    root = janitor.worker_root()
    return {
        "jobs": statuses,
        "snapshot": resource_snapshot(),
        "kill_log": _jsonl(gpu_budget.kill_log_path()),
        "heartbeats": _jsonl(root / "logs" / "snapshots.jsonl"),
        "ledger_history": _jsonl(gpu_budget.ledger_dir() / "ledger_history.jsonl"),
        "code_snapshots": sorted(p.name for p in (root / "code").glob("*") if p.is_dir()),
    }


def bundle(job_id: str) -> dict[str, Any]:
    """Copy a job's status and log tail into `jobs/<id>/meta/` with a manifest, so the Mac
    receives them as a verified transfer like everything else."""
    job_dir = config.path("runs") / job_id
    meta = job_dir / "meta"
    meta.mkdir(exist_ok=True)
    shutil.copy2(job_dir / "status.json", meta / "status.json")
    log_path = janitor.worker_root() / "logs" / f"{job_id}.log"
    tail = log_path.read_bytes()[-LOG_TAIL_BYTES:] if log_path.exists() else b""
    (meta / "worker.log").write_bytes(tail)
    if (job_dir / "out" / "metrics.json").exists():  # all a smoke run's collect needs
        shutil.copy2(job_dir / "out" / "metrics.json", meta / "metrics.json")
    return {"files": len(sync.write_manifest(meta))}


def stop_job(job_id: str) -> dict[str, Any]:
    """Terminate one of OUR jobs: the pidfile's process (owner, start time) and its children."""
    job_dir = config.path("runs") / job_id
    pidfile = json.loads((job_dir / "pidfile").read_text())
    proc = gpu_budget.own_process(pidfile["pid"], pidfile["create_time"])
    if proc is None:
        return {"stopped": False, "reason": "gone, or the pid now belongs to another process"}
    procs = [*proc.children(recursive=True), proc]
    for p in procs:
        with contextlib.suppress(psutil.Error):
            p.terminate()
    _gone, alive = psutil.wait_procs(procs, timeout=20)
    for p in alive:
        with contextlib.suppress(psutil.Error):
            p.kill()
    # Mark it stopped, or reconcile sees a dead "running" job and resumes it.
    status_path = job_dir / "status.json"
    with contextlib.suppress(OSError, ValueError):
        status = json.loads(status_path.read_text())
        status["state"] = "stopped"
        status_path.write_text(json.dumps(status, indent=1))
    row = {"t": time.time(), "killed_job": job_id, "pid": pidfile["pid"], "reason": "stop"}
    with gpu_budget.kill_log_path().open("a") as f:
        f.write(json.dumps(row) + "\n")
    gpu_budget.reclaim_stale()
    return {"stopped": True, "pids": [p.pid for p in procs]}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run: stop after the gates")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run (or resume) one job spec")
    r.add_argument("spec", type=Path)
    sub.add_parser("overview", help="print job statuses and a resource snapshot as JSON")
    sub.add_parser("stop", help="terminate one of our jobs by its pidfile").add_argument("job_id")
    sub.add_parser("bundle", help="stage status + log tail for a verified pull").add_argument(
        "job_id"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.cmd == "run":
        return run_job(args.spec, dry_run=args.smoke)
    actions = {"overview": overview, "stop": stop_job, "bundle": bundle}
    out = actions[args.cmd](*([args.job_id] if args.cmd != "overview" else []))
    sys.stdout.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
