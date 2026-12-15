"""Job specs (shared by controller and worker) and the controller-side job lifecycle (§3.4).

Controller flow:  submit() -> poll with overview() -> collect() (verify, then delete remote copy).
Each spec pins the code hash, the input hashes and the model revision; the worker refuses
to start if anything differs.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from extractor import config, journal
from extractor.remote import local, manifest, ssh, sync

log = logging.getLogger(__name__)
CODE_PATHS = ("src", "configs", "pyproject.toml", "uv.lock", ".python-version")
MAX_ATTEMPTS = 3
TERMINAL = ("done", "failed", "refused", "stopped")
HASH_PREFIX = 16
LONG_RUN_S = 600.0  # §10: a run longer than this needs a passed smoke run first
SMOKE_MAX_ITEMS = 20
MIN_THROUGHPUT = 0.7  # of the stated tokens/s; below it: profile and fix before the full run


@dataclass(frozen=True)
class JobSpec:
    """Everything the worker needs to run one job reproducibly."""

    job_id: str
    kind: str
    params: dict[str, Any]
    gpu_gb: float
    long_context: bool
    code_hash: str
    input_hashes: dict[str, str]
    model_repo: str | None
    model_revision: str | None
    est_disk_gb: float
    created: float
    # Run time stated at submit (§10); 0.0 in specs written before the field existed.
    expected_s: float = 0.0


def load_spec(path: Path) -> JobSpec:
    """Read a job spec written by `submit`."""
    return JobSpec(**json.loads(path.read_text()))


def code_files(root: Path) -> list[Path]:
    """Files of the code snapshot: source tree, configs, pyproject and uv.lock."""
    files: list[Path] = []
    for rel in CODE_PATHS:
        p = root / rel
        if p.is_dir():
            files += [
                f
                for f in p.rglob("*")
                if f.is_file() and "__pycache__" not in f.parts and f.name != sync.MANIFEST_NAME
            ]
        elif p.is_file():
            files.append(p)
    return sorted(files)


def code_hash(root: Path = config.REPO_ROOT) -> str:
    """SHA-256 over (relative path, file hash) of every snapshot file."""
    h = hashlib.sha256()
    for f in code_files(root):
        h.update(f.relative_to(root).as_posix().encode())
        h.update(sync.sha256_file(f).encode())
    return h.hexdigest()


def code_rel(digest: str) -> str:
    """Worker-relative directory of the code snapshot with this hash."""
    return f"code/{digest[:HASH_PREFIX]}"


def remote_python(module_args: str, digest: str) -> str:
    """Command that runs one of our modules on the worker from a pinned code snapshot."""
    return f"PYTHONPATH={code_rel(digest)}/src venv/bin/python -m {module_args}"


def push_code() -> str:
    """Send the current code snapshot to the worker (once per hash). Returns the hash."""
    digest = code_hash()
    rel = code_rel(digest)

    def there() -> bool:
        return ssh.run(f"test -f {rel}/{sync.MANIFEST_NAME} && echo yes || true").strip() == "yes"

    if there():
        return digest
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "code"
        for f in code_files(config.REPO_ROOT):
            dst = stage / f.relative_to(config.REPO_ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
        try:
            sync.push_dir(stage, rel)
        except RuntimeError:
            # Two chains pushing the same snapshot at once: the other one placed it first.
            if not there():
                raise
    log.info("pushed code snapshot %s", rel)
    return digest


def status_path() -> Path:
    """Where the Mac keeps the worker's last job list (read by STATE.md and verify)."""
    return config.path("runs") / "linux_status.json"


def job_dir(job_id: str) -> Path:
    """The Mac's permanent record directory of one job: under `runs/local/` if it ran on
    this machine, else the Mac's copy of a worker job."""
    here = local.root() / job_id
    return here if here.exists() else config.path("runs") / "remote" / job_id


def run_key(spec: dict[str, Any]) -> tuple[Any, ...]:
    """What a smoke run and its full run must share: kind, model, reservation, every param."""
    model = (spec.get("model_repo"), spec.get("model_revision"))
    # A param left at None equals one the code did not have yet, so a new optional param does
    # not void earlier smoke runs.
    params = {k: v for k, v in spec["params"].items() if v is not None}
    return (spec.get("kind"), *model, spec.get("gpu_gb"), spec.get("long_context"), params)


def smoke_of(spec: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The newest finished smoke run among `records` ({id, dir, spec, status} each) that was
    launched before `spec` with the same run key, so its `expected_tok_s` was stated before
    it ran. The newest one counts, pass or fail: it measured the code closest to the run's."""
    found = None
    for other in records:
        status = other["status"]
        earlier = other["spec"].get("created", 0.0) < spec.get("created", 0.0)
        small = 0 < int(status.get("n") or 0) <= SMOKE_MAX_ITEMS
        same = "params" in other["spec"] and run_key(other["spec"]) == run_key(spec)
        newest = found is None or other["spec"]["created"] > found["spec"]["created"]
        if earlier and small and status.get("state") == "done" and same and newest:
            found = other
    return found


def preflight_problems(spec: dict[str, Any], records: list[dict[str, Any]]) -> list[str]:
    """Why §10 does not yet allow a run longer than 10 minutes with this spec ([] = allowed).

    It needs a finished smoke run with identical parameters whose real memory peak fits the
    estimate and whose tokens/s reached 70% of the expectation stated in its spec.
    """
    smoke = smoke_of(spec, records)
    if smoke is None:
        return ["no finished smoke run with the same model, reservation and parameters"]
    path = smoke["dir"] / "out" / "metrics.json"
    metrics = json.loads(path.read_text()) if path.is_file() else {}
    sampled = float(smoke["status"].get("peak_vram_gb") or 0.0)
    estimate = float(metrics.get("memory_estimate", {}).get("estimate_gb") or 0.0)
    expected = float(spec["params"].get("expected_tok_s") or 0.0)
    measured = float(metrics.get("output_tok_per_s") or 0.0)
    problems = []
    if sampled <= 0.0 or "peak_allocator_gb" not in metrics:
        problems.append("recorded no real memory peak (1 s samples and the allocator's peak)")
    elif max(sampled, float(metrics["peak_allocator_gb"])) > estimate:
        peak = max(sampled, float(metrics["peak_allocator_gb"]))
        problems.append(f"peak {peak} GB is above the {estimate} GB estimate")
    if expected <= 0.0 or measured < MIN_THROUGHPUT * expected:
        problems.append(f"ran at {measured} tok/s, under 70% of the stated {expected}")
    return [f"smoke {smoke['id']} {p}" for p in problems]


def submit(
    kind: str,
    params: dict[str, Any],
    inputs: dict[str, Path],
    *,
    gpu_gb: float,
    tag: str,
    expected_s: float,
    long_context: bool = False,
    model_repo: str | None = None,
    model_revision: str | None = None,
    est_disk_gb: float,
) -> JobSpec:
    """Stage a job on the Mac and launch it detached: on the worker after pushing code and
    inputs, or on this machine for the kinds in `worker.LOCAL_KINDS`.

    Refuses while `extractor verify` is stale or has a safety-class FAIL (§13b.5 C; verifier
    agent items do not block, §13b.5 A) and a training job whose parent lacks an interp
    report. Rejects params that do not match the job kind's `Params` model, and refuses a run
    stated to take longer than 10 minutes until a smoke run with the same parameters has
    passed (§10).
    """
    # Imported here: both modules import this one.
    from extractor.remote import worker
    from extractor.verify import bookkeeping

    blockers = bookkeeping.launch_blockers()
    if kind == "lora_train":
        blockers += bookkeeping.interp_blockers()
    if blockers:
        raise RuntimeError("launch refused (§13b): " + "; ".join(blockers))
    params = worker.validated(kind, params)
    if expected_s > LONG_RUN_S:
        key = {"kind": kind, "params": params, "gpu_gb": gpu_gb, "long_context": long_context}
        key |= {"model_repo": model_repo, "model_revision": model_revision, "created": time.time()}
        # A smoke run counts only on the machine and backend of the run it clears.
        on_this_machine = kind in worker.LOCAL_KINDS
        records = bookkeeping.local_jobs() if on_this_machine else bookkeeping.remote_jobs()
        problems = preflight_problems(key, records)
        if problems:
            raise RuntimeError("launch refused (§10 pre-flight): " + "; ".join(problems))
    here = kind in worker.LOCAL_KINDS
    digest = code_hash() if here else push_code()
    job_id = f"{kind}-{tag}-{time.strftime('%Y%m%d-%H%M%S')}"
    stage = (local.root() if here else config.path("runs") / "remote") / job_id
    incumbent = config.path("runs") / "INCUMBENT"
    words = incumbent.read_text().split() if incumbent.exists() else []
    held = [w for w in words if w.startswith("merged/")]
    journal.log_test_read(job_id, f"{kind} job", **({"incumbent": held[0]} if held else {}))
    (stage / "in").mkdir(parents=True)
    for name, src in inputs.items():
        shutil.copy2(src, stage / "in" / name)
    # Disk estimate = declared downloads + the inputs + outputs of about the inputs' size.
    est_disk_gb += 2 * manifest.tree_size_gb(stage / "in")
    spec = JobSpec(
        job_id=job_id,
        kind=kind,
        params=params,
        gpu_gb=gpu_gb,
        long_context=long_context,
        code_hash=digest,
        input_hashes=sync.build_manifest(stage / "in"),
        model_repo=model_repo,
        model_revision=model_revision,
        est_disk_gb=est_disk_gb,
        created=time.time(),
        expected_s=expected_s,
    )
    (stage / "spec.json").write_text(json.dumps(asdict(spec), indent=1))
    if here:
        local.launch(job_id)
    else:
        sync.push_dir(stage, f"jobs/{job_id}")
        _launch(job_id, digest)
    return spec


def _launch(job_id: str, digest: str) -> None:
    sync_deps = f"uv sync --frozen --no-install-project --project {code_rel(digest)}"
    worker = remote_python(f"extractor.remote.worker run jobs/{job_id}/spec.json", digest)
    ssh.launch_detached(job_id, f"{sync_deps} && {worker}")


def _mirror(name: str, rows: list[dict[str, Any]]) -> None:
    """Keep the Mac's copy of an append-only worker log (the longer copy wins)."""
    path = config.path("runs") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    have = len(path.read_text().splitlines()) if path.exists() else 0
    if len(rows) > have:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def overview() -> dict[str, Any]:
    """Worker-side view of all jobs plus a resource snapshot.

    Also mirrors to the Mac what `extractor verify` audits: this snapshot, the worker's
    per-heartbeat snapshots, its kill log and its GPU ledger history.
    """
    digest = push_code()
    out = ssh.run(remote_python("extractor.remote.worker overview", digest), timeout=300)
    view = json.loads(out.strip().splitlines()[-1])
    view["tmux_sessions"] = ssh.sessions()
    log_path = config.path("runs") / "linux_snapshots.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        f.write(json.dumps({"t": time.time(), **view["snapshot"]}) + "\n")
    _mirror("linux_kill_log.jsonl", view.pop("kill_log"))
    _mirror("linux_heartbeats.jsonl", view.pop("heartbeats"))
    _mirror("linux_ledger_history.jsonl", view.pop("ledger_history", []))
    status_path().write_text(json.dumps({"t": time.time(), **view}, indent=1))
    return view


def stop(job_id: str) -> dict[str, Any]:
    """Stop one of our jobs: its pidfile process tree first, then its tmux session."""
    digest = push_code()
    out = ssh.run(remote_python(f"extractor.remote.worker stop {job_id}", digest), check=False)
    ssh.stop(job_id)
    return json.loads(out.strip().splitlines()[-1]) if out.strip() else {"stopped": False}


def _fetch_meta(job_id: str, digest: str) -> None:
    """Bring the job's status and log tail to the Mac as a verified transfer."""
    local = job_dir(job_id)
    if not (local / "meta").exists():
        ssh.run(remote_python(f"extractor.remote.worker bundle {job_id}", digest))
        sync.pull_dir(f"jobs/{job_id}/meta", local / "meta")
    for name in ("status.json", "worker.log"):
        shutil.copy2(local / "meta" / name, local / name)


def _delete_remote(job_id: str, digest: str) -> None:
    janitor = f"extractor.remote.janitor delete jobs/{job_id} logs/{job_id}.log"
    ssh.run(remote_python(janitor, digest))


def discard(job_id: str) -> None:
    """Keep a failed job's status and log on the Mac (verified), then delete the worker's copy.
    Run by hand this also drops a kept (suspended or failed) training run and its checkpoints."""
    digest = push_code()
    _fetch_meta(job_id, digest)
    _delete_remote(job_id, digest)
    (job_dir(job_id) / SUSPENDED).unlink(missing_ok=True)


def keep_failed(job_id: str, state: str) -> None:
    """A failed full training run keeps its worker copy (ckpt/) and code snapshot under the
    suspend marker, so `resume` continues from the last good step instead of row 0. Only
    status and log come to the Mac. Dropped by `discard`, or once a successor is collected."""
    _fetch_meta(job_id, push_code())
    (job_dir(job_id) / SUSPENDED).write_text(json.dumps({"t": time.time(), "failed": state}))


def _successor_collected(job_id: str) -> bool:
    """Whether a later run with the same run key (same experiment) has been collected."""
    spec = json.loads((job_dir(job_id) / "spec.json").read_text())
    for path in (config.path("runs") / "remote").glob("*/spec.json"):
        other = json.loads(path.read_text())
        later = other.get("created", 0.0) > spec.get("created", 0.0)
        same = "params" in other and run_key(other) == run_key(spec)
        if later and same and (path.parent / "collected.json").exists():
            return True
    return False


def _merge_collected(train_id: str) -> bool:
    """Whether a merge of this training job's adapter has been collected on the Mac."""
    for src in (config.path("runs") / "remote").glob("merge_adapter-*/in/source.json"):
        merged = (src.parent.parent / "collected.json").exists()
        if merged and json.loads(src.read_text()).get("adapter_job") == train_id:
            return True
    return False


def collect(job_id: str, smoke: bool = False, keep_remote: bool = False) -> Path:
    """Pull a finished job's outputs, status and log (hash-verified), record that on the
    Mac, and only then delete the worker's copy.

    A smoke run only gates the full run on its peak and tok/s (`preflight_problems`), so for
    it only metrics.json comes back (inside the verified meta bundle), not its adapter.
    `keep_remote` leaves the worker's copy in place (a training job whose merge reads it)."""
    local = job_dir(job_id)
    out = local / "out"
    digest = push_code()
    if smoke:
        _fetch_meta(job_id, digest)
        out.mkdir(exist_ok=True)
        if (local / "meta" / "metrics.json").exists():
            shutil.copy2(local / "meta" / "metrics.json", out / "metrics.json")
        sync.write_manifest(out)
    elif not out.exists():
        sync.pull_dir(f"jobs/{job_id}/out", out)
    if not smoke:
        _fetch_meta(job_id, digest)
    (local / "collected.json").write_text(
        json.dumps({"t": time.time(), "verified_files": len(sync.build_manifest(out))})
    )
    if not keep_remote:
        _delete_remote(job_id, digest)
    return out


@contextlib.contextmanager
def _job_lock(job_id: str) -> Iterator[bool]:
    """Non-blocking per-job lock: parallel chains each run `reconcile`, and without it every
    tick starts another pull of the same job over a slow link. Yields False if held."""
    path = job_dir(job_id) / ".collect.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


SUSPENDED = "suspended.json"


def suspend(job_id: str) -> dict[str, Any]:
    """Stop a training job but keep it on the worker with its checkpoints, to `resume` later.
    The Mac-side marker keeps reconcile from discarding (state `stopped`) or resuming it."""
    (job_dir(job_id) / SUSPENDED).write_text(json.dumps({"t": time.time()}))
    return stop(job_id)


def resume(job_id: str) -> None:
    """Relaunch a dead or suspended job from its own checkpoints, on the code snapshot its
    spec pins."""
    (job_dir(job_id) / SUSPENDED).unlink(missing_ok=True)
    ssh.stop(job_id)
    _launch(job_id, load_spec(job_dir(job_id) / "spec.json").code_hash)


PENDING_S = 86400.0


def _pending_snapshots() -> set[str]:
    """Code snapshots pinned by jobs submitted in the last day and not yet collected. A job
    whose inputs are still uploading is not in the worker's view yet; without this, a code
    edit during that upload made reconcile delete the snapshot it is about to start on."""
    keep = set()
    for spec_path in (config.path("runs") / "remote").glob("*/spec.json"):
        if (spec_path.parent / "collected.json").exists():
            continue
        spec = json.loads(spec_path.read_text())
        if time.time() - float(spec.get("created") or 0.0) < PENDING_S:
            keep.add(str(spec.get("code_hash", ""))[:HASH_PREFIX])
    return keep


def _settle(job_id: str, st: dict[str, Any], needed: set[str]) -> str:
    """Collect, keep or discard one ended worker job; returns the action taken. Adds the code
    snapshot of a job kept with its checkpoints to `needed`."""
    state = st.get("state")
    # A full training run stays on the worker until its merge (which reads the adapter
    # there) is collected. ponytail: a never-merged run stays too; delete it by hand.
    kind = load_spec(job_dir(job_id) / "spec.json").kind
    smoke = kind == "lora_train" and 0 < int(st.get("n") or 0) <= SMOKE_MAX_ITEMS
    keep = kind == "lora_train" and not smoke and not _merge_collected(job_id)
    with _job_lock(job_id) as mine:
        if not mine:
            return "busy (another reconcile holds it)"
        elif (job_dir(job_id) / "collected.json").exists():
            if not keep:
                _delete_remote(job_id, push_code())
            return "kept for its merge" if keep else "already collected"
        elif state == "done":
            collect(job_id, smoke=smoke, keep_remote=keep)
            return "collected"
        elif kind == "lora_train" and not smoke and int(st.get("trained") or 0) > 0:
            keep_failed(job_id, str(state))
            needed.add(load_spec(job_dir(job_id) / "spec.json").code_hash[:HASH_PREFIX])
            return f"{state}, kept with its checkpoints for resume"
        else:
            discard(job_id)
            return f"discarded ({state})"


def reconcile() -> dict[str, str]:
    """After any reconnect (§3.4): pull finished jobs, resume dead ones, drop hopeless ones.

    Returns {job_id: action}. Also deletes code snapshots that no unfinished job needs.
    """
    view = overview()
    actions: dict[str, str] = {}
    needed = {code_rel(code_hash()).split("/")[-1]} | _pending_snapshots()
    for job_id, st in view["jobs"].items():
        state = st.get("state")
        if (job_dir(job_id) / SUSPENDED).exists():
            if _successor_collected(job_id):
                discard(job_id)
                actions[job_id] = "discarded (a successor run was collected)"
                continue
            needed.add(load_spec(job_dir(job_id) / "spec.json").code_hash[:HASH_PREFIX])
            actions[job_id] = "suspended"
            continue
        ended = state in TERMINAL or (not st.get("alive") and st.get("attempt", 1) >= MAX_ATTEMPTS)
        if ended:
            actions[job_id] = _settle(job_id, st, needed)
        else:
            needed.add(load_spec(job_dir(job_id) / "spec.json").code_hash[:HASH_PREFIX])
            if st.get("alive"):
                actions[job_id] = "running"
            else:
                resume(job_id)
                actions[job_id] = f"resumed (attempt {st.get('attempt', 1) + 1})"
    stale = [f"code/{name}" for name in view["code_snapshots"] if name not in needed]
    if stale:
        ssh.run(remote_python("extractor.remote.janitor delete " + " ".join(stale), push_code()))
    return actions


def link_speed_test(size_mb: int = 1024) -> dict[str, Any]:
    """§3.4: time one incompressible test file Mac -> worker -> Mac; nothing is left behind."""
    rel = "tmp/linktest"
    report: dict[str, Any] = {
        "command": f"uv run extractor remote linktest --size-mb {size_mb}",
        "size_mb": size_mb,
        "t": time.time(),
    }
    push_code()
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "up"
        src.mkdir()
        with (src / "blob.bin").open("wb") as f:
            for _ in range(size_mb):
                f.write(os.urandom(1 << 20))
        t0 = time.time()
        sync.push_dir(src, rel)
        report["up_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        sync.pull_dir(rel, Path(tmp) / "down")
        report["down_s"] = round(time.time() - t0, 1)
    report["up_mb_s"] = round(size_mb / report["up_s"], 1)
    report["down_mb_s"] = round(size_mb / report["down_s"], 1)
    path = config.REPO_ROOT / "reports" / "link_speed.json"
    path.write_text(json.dumps(report, indent=1))
    # The snapshot pushed at the start may have been pruned during a long test: push again.
    ssh.run(remote_python(f"extractor.remote.janitor delete {rel}", push_code()))
    return report
