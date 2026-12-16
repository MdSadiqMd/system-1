"""Resource checks: locks (§3.0), GPU caps, ledger and monitor (§3.1), disk (§3.3).

Runtime evidence: this machine's ledger files under `<cache>/gpu/`, and what the Mac
holds about the Linux worker (`runs/remote/<job_id>/`, `runs/linux_snapshots.jsonl`).
"""

from __future__ import annotations

import ast
import itertools
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

from extractor import config, hw
from extractor.infer import common
from extractor.remote import env as worker_env
from extractor.remote import jobs as job_specs
from extractor.remote import worker
from extractor.verify import base
from extractor.verify.base import Result
from extractor.verify.bookkeeping import (
    decision_mentions,
    function_source,
    load_json,
    local_jobs,
    parse_source,
    pending,
    pipeline_grep,
    pipeline_sources,
    remote_jobs,
    repo,
    stamp,
)

EPS = 1e-9
LONG_CONTEXT_TOKENS = common.LONG_CONTEXT_TOKENS
POLL_S = 30.0
MAX_POLL_GAP_S = 60.0
ZSTD_MAGIC = bytes.fromhex("28b52ffd")
ACCEL_LIBS = ("torch", "vllm", "mlx", "mlx_lm")
# vLLM's own arguments size only the KV cache, so its engine runs under the same limit.
CAPPED_IN_PROCESS = ("torch", "mlx", "mlx_lm", "vllm")
HEADROOM = 1.1
LEDGER_FILES = (".gpu_ledger.json", "ledger_history.jsonl")
FOREIGN_LOCKS = (
    r"\bfcntl\b|\bflock\(|\blockf\(|\bmsvcrt\b|O_EXCL|(?:threading|multiprocessing)\.R?Lock\("
)
DOWNLOAD_CALLS = r"snapshot_download\(|hf_hub_download\(|load_dataset\(|urlretrieve\("
DISK_CHECKS = ("disk_free_gb(", "disk_usage(", "ensure_room(", ".fits(")
CAP_CALLS = (
    "torch.cuda.set_per_process_memory_fraction(",
    "torch.mps.set_per_process_memory_fraction(",
    "set_memory_limit(",
)
ALLOCATOR_STATS = (
    "current_allocated_memory",
    "driver_allocated_memory",
    "get_active_memory",
    "get_peak_memory",
)
OVER_CAP_LOG = re.compile(r"over cap \((\d+(?:\.\d+)?) > (\d+(?:\.\d+)?)\)")
LONG_GUARD = re.compile(r"if long_context and any\([^\n]*long_context[^\n]*\):\s*return None")


def _ledger_dir() -> Path:
    """This machine's GPU ledger directory (not created here)."""
    return config.path("cache") / "gpu"


def _rows(name: str) -> list[dict[str, Any]]:
    """Rows of one JSONL file in the ledger directory."""
    return base.read_jsonl(_ledger_dir() / name)


def mac_actual_gpu_usage_under_cap() -> Result:
    """R-186, R-986, R-1134: what our Mac processes really used (the monitor's samples in the
    local usage log), not what they reserved, stayed under MAC_GPU_CAP_GB."""
    if not hw.is_mac():
        return pending("controller-side check: it reads the Mac's own usage log")
    cap = config.load().MAC_GPU_CAP_GB
    busy = [row for row in _rows("usage.jsonl") if row.get("jobs")]
    if not busy:
        return pending("no Mac GPU job has run yet (no usage sample with a live reservation)")
    over = [f"{stamp(r['t'])}: {r['used_gb']} GB > {cap:g} GB" for r in busy if r["used_gb"] > cap]
    peak = max(r["used_gb"] for r in busy)
    return base.verdict(
        over, f"{len(busy)} usage sample(s) with Mac jobs, peak {peak} GB <= {cap:g}"
    )


def _snapshots() -> list[dict[str, Any]]:
    """Linux resource snapshots logged on the controller."""
    return base.read_jsonl(config.path("runs") / "linux_snapshots.jsonl")


def _alive(entry: dict[str, Any]) -> bool:
    """True if the reservation's process still exists (same PID and create time)."""
    try:
        created = psutil.Process(int(entry["pid"])).create_time()
    except (psutil.Error, KeyError, ValueError):
        return False
    return abs(created - float(entry.get("pid_create_time", created))) < 1.0


def _ledger() -> list[dict[str, Any]] | None:
    """Current reservations of this machine's ledger (None if it was never written)."""
    return load_json(_ledger_dir() / LEDGER_FILES[0])


def _function(rel: str, name: str) -> ast.FunctionDef | None:
    """Top-level function `name` of src/extractor/<rel>."""
    for node in parse_source(base.SRC / rel).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _has_block(func: ast.FunctionDef | None, kind: type, test: str, body: str) -> bool:
    """True if `func` has an `if`/`while` whose test and body contain the given code."""
    for node in ast.walk(func) if func else ():
        if isinstance(node, kind):
            block = "\n".join(ast.unparse(stmt) for stmt in node.body)
            if test in ast.unparse(node.test) and body in block:
                return True
    return False


def _unguarded(tree: ast.AST, wanted: Callable[[ast.AST], bool], guard: str) -> list[int]:
    """Lines of `wanted` nodes that are not inside a `with` whose expression contains `guard`."""
    hits: list[int] = []

    def visit(node: ast.AST, guarded: bool) -> None:
        if isinstance(node, ast.With):
            guarded = guarded or any(guard in ast.unparse(i.context_expr) for i in node.items)
        if wanted(node) and not guarded:
            hits.append(getattr(node, "lineno", 0))
        for child in ast.iter_child_nodes(node):
            visit(child, guarded)

    visit(tree, False)
    return hits


def _imported_libs(node: ast.AST) -> set[str]:
    """Top-level package names that one import statement brings in."""
    if isinstance(node, ast.Import):
        return {alias.name.split(".")[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom) and node.module:
        return {node.module.split(".")[0]}
    return set()


def _calls(names: tuple[str, ...]) -> Callable[[ast.AST], bool]:
    """Predicate: the node is a call of one of the plain function `names`."""
    return lambda n: isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names


# Caps before the human raised them on 2026-12-09 (program.md §13b.5 J): ledger rows written
# under them stay valid, and only a 30 GB row was a long-context-alone reservation.
PRE_J_CAPS_GB = {24.0, 30.0}
PRE_J_LONGCTX_CAP_GB = 30.0


def _job_cap(spec: dict[str, Any]) -> float:
    """Linux limit for one job spec: the long-context job size, or the combined cap."""
    cfg = config.load()
    return cfg.LINUX_GPU_LONGCTX_CAP_GB if spec.get("long_context") else cfg.LINUX_GPU_CAP_GB


# A record still 'running' with no heartbeat for this long is a dead job (heartbeats every 30 s).
DEAD_AFTER_S = 600.0


def _job_span(job: dict[str, Any]) -> tuple[float, float]:
    """(reservation start, end) of a remote job; a live job without a final status has no end."""
    status = job["status"]
    beat = status.get("heartbeat")
    dead = beat and not status.get("finished") and time.time() - float(beat) > DEAD_AFTER_S
    end = status.get("finished") or (beat if status.get("error") or dead else None)
    return float(status.get("started") or job["spec"].get("created", 0.0)), float(end or "inf")


def _over_cap_events(job: dict[str, Any]) -> list[float]:
    """GB values of every `over cap` line the monitor wrote into the job's worker log."""
    log_path = job["dir"] / "worker.log"
    text = log_path.read_text(errors="replace") if log_path.is_file() else ""
    return [float(m.group(1)) for m in OVER_CAP_LOG.finditer(text)]


def every_lock_uses_filelock() -> Result:
    """R-139: every lock is a `filelock.FileLock`, the GPU ledger's included."""
    violations = pipeline_grep(FOREIGN_LOCKS)
    if "FileLock(" not in function_source("gpu_budget.py", "_lock"):
        violations.append("gpu_budget._lock does not build a FileLock")
    locks = pipeline_grep(r"FileLock\(")
    return base.verdict(violations, f"{len(locks)} FileLock use(s), no other lock primitive")


def _job_kind_files() -> set[str]:
    """Repo-relative files of the modules the worker runs as job kinds."""
    modules = re.findall(r'"extractor\.([\w.]+):\w+"', base.source_text("remote/worker.py"))
    return {f"src/extractor/{m.replace('.', '/')}.py" for m in modules}


def free_space_checked_with_shutil_before_downloads() -> Result:
    """R-266: free space is checked with `shutil.disk_usage` before every download."""
    violations = [f"calls df: {hit}" for hit in pipeline_grep(r"""["']df["' ]""")]
    if "shutil.disk_usage(" not in function_source("hw.py", "disk_free_gb"):
        violations.append("hw.disk_free_gb does not use shutil.disk_usage")
    launch = function_source("remote/worker.py", "run_job")
    room, start = launch.find("ensure_room("), launch.find("_resolve(spec.kind)(")
    worker_checks = 0 <= room < start
    sites = pipeline_grep(DOWNLOAD_CALLS)
    for site in sites:
        rel = site.split(":", 1)[0]
        checked = any(call in repo(rel).read_text() for call in DISK_CHECKS)
        if not checked and not (worker_checks and rel in _job_kind_files()):
            violations.append(f"download without a free-space check: {site}")
    return base.verdict(
        violations,
        f"{len(sites)} download site(s) run behind a shutil.disk_usage check "
        "(worker.run_job calls janitor.ensure_room before the job starts)",
    )


def _uncapped_modules() -> tuple[int, list[str]]:
    """(torch/MLX modules outside hw.py, those of them that never call hw.apply_memory_cap)."""
    users, uncapped = 0, []
    for path in pipeline_sources():
        libs = set().union(*(_imported_libs(n) for n in ast.walk(parse_source(path))))
        capped = sorted(libs & set(CAPPED_IN_PROCESS))
        if capped and path.name != "hw.py":
            users += 1
            if "apply_memory_cap(" not in path.read_text():
                uncapped.append(f"{path.name} imports {capped}, never calls hw.apply_memory_cap")
    return users, uncapped


def _cap_held(jobs: list[dict[str, Any]]) -> list[str]:
    """Ids of finished jobs whose allocator peak and sampled peak both fit the reservation."""
    out = []
    for job in jobs:
        metrics = load_json(job["dir"] / "out" / "metrics.json") or {}
        reserved = float(job["spec"].get("gpu_gb") or 0.0)
        sampled = float(job["status"].get("peak_vram_gb") or 0.0)
        allocator = float(metrics.get("peak_allocator_gb") or 0.0)
        if 0.0 < allocator <= reserved and 0.0 < sampled <= reserved:
            out.append(job["id"])
    return out


def in_process_cap_enforced() -> Result:
    """R-154, R-155, R-196, R-200 to R-202: `hw.apply_memory_cap` caps each backend in-process."""
    cap = function_source("hw.py", "apply_memory_cap")
    violations = [f"hw.apply_memory_cap lacks {call}...)" for call in CAP_CALLS if call not in cap]
    users, uncapped = _uncapped_modules()
    if not users and not violations:
        return pending("no module outside hw.py uses an accelerator library yet")
    # Code presence proves nothing about enforcement: each backend needs a job that ran
    # under the limit and stayed inside its reservation by both measurements.
    held = {"Linux": _cap_held(remote_jobs()), "Mac": _cap_held(local_jobs())}
    unproven = [name for name, jobs in held.items() if not jobs]
    if not (violations or uncapped) and unproven:
        return pending(
            f"hw.apply_memory_cap is called by {users} module(s), but no {' or '.join(unproven)} "
            "job has yet run under it with `peak_allocator_gb` and a sampled peak within its "
            "reservation"
        )
    return base.verdict(
        violations + uncapped,
        f"hw.apply_memory_cap sets the CUDA and MPS fractions and the MLX limit; "
        f"{users} torch/MLX module(s) outside hw.py all call it",
    )


def _reserve_gaps(path: Path) -> list[str]:
    """Accelerator imports in one source file that no ledger reservation covers."""
    tree = parse_source(path)
    top = [n for n in tree.body if _imported_libs(n) & set(ACCEL_LIBS)]
    lazy = _unguarded(
        tree, lambda n: bool(_imported_libs(n) & set(ACCEL_LIBS)) and n not in top, "reserve("
    )
    gaps = [f"{path.name}:{line}: accelerator import outside `with reserve(...)`" for line in lazy]
    if top and "reserve(" not in path.read_text():
        gaps.append(f"{path.name}: imports an accelerator library but never reserves")
    return gaps


def jobs_reserve_before_touching_accelerator() -> Result:
    """R-192: every job reserves its GB in the ledger before it touches the accelerator."""
    violations = []
    for path in pipeline_sources():
        if path.name != "hw.py":
            violations += _reserve_gaps(path)
    snapshots = _snapshots()
    violations += [
        f"snapshot {stamp(s['t'])}: {s['our_vram_gb']} GB VRAM held with nothing reserved"
        for s in snapshots
        if s.get("our_vram_gb", 0) > 0.5 and not s.get("our_reserved_gb")
    ]
    return base.verdict(
        violations,
        "every accelerator import sits inside `with gpu_budget.reserve(...)`; "
        f"{len(snapshots)} Linux snapshot(s) show no VRAM without a reservation",
    )


def _history_violations() -> list[str]:
    """Ledger rows whose total exceeded the cap, whose cap is not a configured one, whose
    long-context job is over its size limit, or (pre-J rows) that used the old long-context
    cap without being one long-context job on its own."""
    cfg = config.load()
    caps = {cfg.LINUX_GPU_CAP_GB, cfg.MAC_GPU_CAP_GB, *PRE_J_CAPS_GB}
    out = []
    for row in _rows(LEDGER_FILES[1]):
        alone = row.get("long_context") and abs(row["total_gb"] - row["gb"]) <= EPS
        old_long_cap = row["event"] == "reserve" and row["cap_gb"] == PRE_J_LONGCTX_CAP_GB
        if row["total_gb"] > row["cap_gb"] + EPS:
            out.append(f"ledger {row['event']} {row['job']}: {row['total_gb']} > {row['cap_gb']}")
        elif row["cap_gb"] not in caps:
            out.append(f"ledger {row['job']}: cap {row['cap_gb']} GB is not a configured cap")
        elif old_long_cap and not alone:
            out.append(f"ledger {row['job']}: long-context cap next to another reservation")
        elif row.get("long_context") and row["gb"] > cfg.LINUX_GPU_LONGCTX_CAP_GB + EPS:
            out.append(f"ledger {row['job']}: long-context job {row['gb']} GB > job cap")
    return out


def _job_violations(job: dict[str, Any]) -> list[str]:
    """Reservation, measured peak and monitor events of one Linux job against its cap."""
    cap, spec = _job_cap(job["spec"]), job["spec"]
    out = []
    if float(spec.get("gpu_gb", 0.0)) > cap + EPS:
        out.append(f"{job['id']}: reserved {spec['gpu_gb']} GB > cap {cap}")
    if float(job["status"].get("peak_vram_gb", 0.0)) > cap + EPS:
        out.append(f"{job['id']}: peak {job['status']['peak_vram_gb']} GB > cap {cap}")
    for used in _over_cap_events(job):
        if used <= cap + EPS:
            continue
        if decision_mentions(f"{used:g} GB"):
            base.admit(f"{job['id']} reached {used:g} GB against the {cap:g} GB cap")
        else:
            out.append(f"{job['id']}: monitor measured {used:g} GB > cap {cap} (not logged)")
    return out


def _snapshot_violations() -> list[str]:
    """Linux snapshots where our reserved or used VRAM exceeded the combined cap (§13b.5 J:
    one cap for any mix of jobs; older snapshots were under the lower caps, so they pass)."""
    out = []
    cap = config.load().LINUX_GPU_CAP_GB
    for snap in _snapshots():
        used = max(snap.get("our_reserved_gb", 0.0), snap.get("our_vram_gb", 0.0))
        if used > cap + EPS:
            out.append(f"snapshot {stamp(snap['t'])}: {used} GB > cap {cap}")
    return out


def ledger_history_never_exceeds_cap() -> Result:
    """R-182, R-186, R-188, R-300, R-926 to R-928, R-986, R-1132, R-1134, R-1174: caps held."""
    jobs, history, snapshots = remote_jobs(), _rows(LEDGER_FILES[1]), _snapshots()
    if not (jobs or history or snapshots):
        return pending("no ledger history, remote job or Linux snapshot exists yet")
    violations = _history_violations() + _snapshot_violations()
    for job in jobs:
        violations += _job_violations(job)
    killed = sorted({f"{used:g} GB" for job in jobs for used in _over_cap_events(job)})
    return base.verdict(
        violations,
        f"{len(history)} local ledger row(s), {len(jobs)} Linux job(s) and {len(snapshots)} "
        f"snapshot(s) within the caps; over-cap moments the monitor killed and decisions.md "
        f"logs: {killed or 'none'}",
    )


def ledger_is_file_locked_gpu_ledger_json() -> Result:
    """R-191, R-667: `gpu_budget.py` is a file-locked ledger named `.gpu_ledger.json`."""
    tree = parse_source(base.SRC / "gpu_budget.py")
    violations = [
        f"gpu_budget.py:{line}: ledger read/write outside `with _lock()`"
        for line in _unguarded(tree, _calls(("_read", "_write")), "_lock(")
    ]
    if "FileLock(" not in function_source("gpu_budget.py", "_lock"):
        violations.append("gpu_budget._lock does not build a FileLock")
    name = re.search(
        r"""["'](\.?gpu_ledger\.json)["']""", function_source("gpu_budget.py", "_ledger_path")
    )
    if not name:
        violations.append("gpu_budget._ledger_path does not name gpu_ledger.json")
    elif not name.group(1).startswith(".") and not decision_mentions(LEDGER_FILES[0]):
        violations.append(
            f"ledger file is `{name.group(1)}`, program.md says `.gpu_ledger.json`, and "
            "decisions.md has no entry for the rename"
        )
    return base.verdict(violations, "every ledger read and write happens under the FileLock")


def _job_tokens(job: dict[str, Any]) -> int:
    """The longest input a job was built for or met: the engine's context length, or the
    longest training example it reported before reserving (status) or after training."""
    metrics = load_json(job["dir"] / "out" / "metrics.json") or {}
    reported = (metrics.get("longest_tokens", 0), job["status"].get("longest_tokens", 0))
    return max(int(job["spec"].get("params", {}).get("max_model_len", 0)), *map(int, reported))


def longctx_cap_only_for_128k_jobs() -> Result:
    """R-183: only jobs at 128K tokens or more reserve under the long-context cap."""
    jobs, history = remote_jobs(), _rows(LEDGER_FILES[1])
    if not (jobs or history):
        return pending("no remote job spec and no ledger history exist yet")
    context = {j["id"]: _job_tokens(j) for j in jobs}
    long_ids = {j["id"] for j in jobs if j["spec"].get("long_context")}
    long_ids |= {str(r["job"]) for r in history if r.get("long_context")}
    # A training job not yet collected has no local status or metrics, so its token count is
    # unknown: it is judged once collected, instead of blocking every launch while it runs.
    long_ids -= {j["id"] for j in jobs if not j["status"] and not context[j["id"]]}
    violations = [
        f"{job_id}: long-context reservation at {context.get(job_id, 0)} tokens"
        for job_id in sorted(long_ids)
        if context.get(job_id, 0) < LONG_CONTEXT_TOKENS
        and not decision_mentions("DEVIATION", f"`{job_id}`", "long-context cap")
    ]
    return base.verdict(
        violations,
        f"{len(long_ids)} long-context job(s) of {len(jobs)} spec(s) and {len(history)} ledger "
        f"row(s), each at >= {LONG_CONTEXT_TOKENS} tokens",
    )


def _concurrent_long_rows(history: list[dict[str, Any]]) -> list[str]:
    """Long-context reservations made while another long-context one was still held."""
    active: dict[tuple[str, int], bool] = {}
    out = []
    for row in history:
        key = (str(row["job"]), int(row["pid"]))
        if row["event"] != "reserve":
            active.pop(key, None)
            continue
        if row.get("long_context") and any(active.values()):
            out.append(f"ledger: {row['job']} reserved while another long-context job held one")
        active[key] = bool(row.get("long_context"))
    return out


def longctx_jobs_one_at_a_time() -> Result:
    """R-184: at most one job holds a long-context reservation at any time."""
    violations = []
    if not LONG_GUARD.search(function_source("gpu_budget.py", "try_reserve")):
        violations.append("gpu_budget.try_reserve has no one-long-context-job-at-a-time guard")
    history = _rows(LEDGER_FILES[1])
    linux = base.read_jsonl(config.path("runs") / "linux_ledger_history.jsonl")
    violations += _concurrent_long_rows(history) + _concurrent_long_rows(linux)
    # Job lifetimes include the wait for a reservation, so they are only a fallback for the
    # time before the Linux ledger was mirrored.
    first = min((float(r["t"]) for r in linux), default=float("inf"))
    spans = sorted(
        _job_span(j)
        for j in remote_jobs()
        if j["spec"].get("long_context") and float(j["spec"].get("created", 0.0)) < first
    )
    violations += [
        f"long-context Linux jobs overlap at {stamp(start)}"
        for (_s, end), (start, _e) in itertools.pairwise(spans)
        if start < min(end, first)
    ]
    return base.verdict(
        violations,
        f"try_reserve refuses a second long-context job; {len(history)} Mac and {len(linux)} "
        f"Linux ledger row(s) and {len(spans)} earlier long-context Linux job(s) never overlap",
    )


def mac_disk_free_never_below_min() -> Result:
    """R-267, R-985: the Mac's free disk stays at or above MAC_DISK_MIN_FREE_GB."""
    minimum = config.load().MAC_DISK_MIN_FREE_GB
    samples = {"now (shutil.disk_usage)": hw.disk_free_gb()} if hw.is_mac() else {}
    doctor = (load_json(repo("reports/doctor.json")) or {}).get("hw", {})
    if doctor.get("os") == "darwin":
        samples["reports/doctor.json"] = float(doctor["disk_free_gb"])
    if not samples:
        return pending("not on the Mac and no Mac doctor report: no free-disk sample exists")
    violations = [
        f"{where}: {gb:.1f} GB < {minimum}" for where, gb in samples.items() if gb < minimum
    ]
    shown = {where: round(gb, 1) for where, gb in samples.items()}
    return base.verdict(
        violations, f"Mac free disk >= {minimum} GB in every sample on record: {shown}"
    )


ESTIMATE_PARTS = ("weights_gb", "overhead_gb", "kv_gb")
# A training job also names what backprop adds inside the free term (§10.3: gradients +
# optimizer + activations).
TRAIN_PARTS = ("gradients_optimizer_gb", "activations_gb")


def _estimate_gap(job: dict[str, Any]) -> str:
    """What is wrong with the memory estimate a job logged ('' if it is complete)."""
    estimate = job["status"].get("memory_estimate") or {}
    wanted = ESTIMATE_PARTS + (TRAIN_PARTS if job["spec"].get("kind") == "lora_train" else ())
    missing = [k for k in wanted if k not in estimate]
    if missing:
        return f"memory_estimate lacks {missing}"
    total = sum(float(estimate[k]) for k in ESTIMATE_PARTS)
    need, reserved = HEADROOM * total, float(job["spec"]["gpu_gb"])
    if reserved + EPS < need:
        return f"reserved {reserved} GB < estimate {total:.2f} GB + 10% = {need:.2f} GB"
    return ""


def _estimate_violations() -> tuple[int, list[str]]:
    """(jobs that reached the model load, estimate problems that decisions.md does not admit)."""
    loaded = [
        j
        for j in remote_jobs()
        if j["status"].get("stage") in ("reserve", "load", "generate")
        or j["status"].get("state") == "done"
    ]
    bad = [
        f"{j['id']}: {_estimate_gap(j)}"
        for j in loaded
        if _estimate_gap(j)
        and not decision_mentions("DEVIATION", f"`{j['id']}`", "memory_estimate")
    ]
    return len(loaded), bad


def memory_estimate_logged_before_every_launch() -> Result:
    """R-224, R-718: every job kind logs its estimate (weights + overhead + KV; a training job
    also gradients + optimizer + activations) before it reserves the GPU."""
    violations = []
    for kind, target in worker.KINDS.items():
        module, name = target.split(":")
        run = function_source(module.removeprefix("extractor.").replace(".", "/") + ".py", name)
        if not 0 <= run.find('"memory_estimate"') < run.find("gpu_budget.reserve("):
            violations.append(f"{kind}: {target} does not log the estimate before reserving")
    loaded, bad = _estimate_violations()
    if not loaded and not violations:
        return pending("no remote job has reached the model-load stage yet")
    return base.verdict(
        violations + [b for b in bad if "lacks" in b],
        f"{loaded} launched job(s): each logged {ESTIMATE_PARTS} (training: also {TRAIN_PARTS}) "
        f"before reserving; so does the code of all {len(worker.KINDS)} job kinds",
    )


def _held_spans(history: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """(start, end) of every reservation in the ledger history; end is inf while still held."""
    opened: dict[tuple[str, int], float] = {}
    spans = []
    for row in history:
        key = (str(row["job"]), int(row["pid"]))
        if row["event"] == "reserve":
            opened[key] = float(row["t"])
        elif key in opened:
            spans.append((opened.pop(key), float(row["t"])))
    return spans + [(start, float("inf")) for start in opened.values()]


def _poll_gaps(usage: list[dict[str, Any]], history: list[dict[str, Any]]) -> list[str]:
    """Gaps longer than MAX_POLL_GAP_S between two usage samples inside one reservation.

    Two samples that both saw a job can belong to two jobs with nothing running in between;
    only a reservation held from before the first to after the second makes the gap a
    missed poll."""
    spans = _held_spans(history)
    return [
        f"usage.jsonl: {b['t'] - a['t']:.0f} s between samples at {stamp(a['t'])}"
        for a, b in itertools.pairwise(usage)
        if a.get("jobs")
        and b.get("jobs")
        and b["t"] - a["t"] > MAX_POLL_GAP_S
        and any(start <= a["t"] and end >= b["t"] for start, end in spans)
    ]


def monitor_polls_usage_every_30s() -> Result:
    """R-203: a monitor polls actual usage every 30 s through `hw.py`."""
    loop = _function("gpu_budget.py", "monitor_loop")
    default = loop.args.defaults[0] if loop and loop.args.defaults else None
    violations = []
    if not isinstance(default, ast.Constant) or default.value != POLL_S:
        violations.append("gpu_budget.monitor_loop does not default to a 30 s interval")
    if "hw.accel_used_by_pids(" not in function_source("gpu_budget.py", "monitor_once"):
        violations.append("gpu_budget.monitor_once does not measure usage through hw.py")
    worker = base.source_text("remote/worker.py")
    beat = re.search(r"^HEARTBEAT_S = ([\d.]+)", worker, re.M)
    if not beat or float(beat.group(1)) != POLL_S:
        violations.append("remote/worker.py HEARTBEAT_S is not 30 s")
    if "gpu_budget.monitor_once()" not in function_source("remote/worker.py", "_Heartbeat"):
        violations.append("the worker heartbeat does not run gpu_budget.monitor_once")
    usage = _rows("usage.jsonl")
    violations += _poll_gaps(usage, _rows(LEDGER_FILES[1]))
    return base.verdict(
        violations,
        f"monitor_loop and the worker heartbeat poll every {POLL_S:.0f} s through hw.py; "
        f"{len(usage)} local usage sample(s) show no gap above {MAX_POLL_GAP_S:.0f} s",
    )


def monitor_sources_per_platform() -> Result:
    """R-204, R-205: NVML or the NVIDIA CLI on Linux; psutil plus allocator stats on macOS."""
    used = function_source("hw.py", "accel_used_by_pids")
    whole = base.source_text("hw.py")
    violations = []
    if "NVSMI_APPS_QUERY" not in used and "pynvml" not in used:
        violations.append("hw.accel_used_by_pids has no NVML / NVIDIA CLI query for CUDA")
    if "psutil" not in used or "memory_info()" not in used:
        violations.append("hw.accel_used_by_pids has no psutil process memory for macOS")
    if not any(stat in whole for stat in ALLOCATOR_STATS):
        violations.append(
            f"hw.py reads no MPS/MLX allocator statistic (none of {list(ALLOCATOR_STATS)})"
        )
    return base.verdict(
        violations, "hw.py measures usage with the NVIDIA query, psutil and allocator stats"
    )


def no_stale_reservations() -> Result:
    """R-195, R-929: no reservation of a dead process remains in the ledger."""
    violations = []
    if "_alive(" not in function_source("gpu_budget.py", "reclaim_stale"):
        violations.append("gpu_budget.reclaim_stale does not test whether the process is alive")
    entries = _ledger()
    if entries is None and not violations:
        return pending("this machine has no GPU ledger file yet")
    violations += [
        f"stale reservation: job {e.get('job')} pid {e.get('pid')} ({e.get('gb')} GB) is dead"
        for e in entries or []
        if not _alive(e)
    ]
    return base.verdict(
        violations, f"{len(entries or [])} reservation(s) in the ledger, all of live processes"
    )


def one_ledger_per_machine_kept_on_that_machine() -> Result:
    """R-187: each machine keeps its own ledger, and no ledger is ever copied across."""
    violations = []
    if "cache" not in function_source("gpu_budget.py", "ledger_dir"):
        violations.append("gpu_budget.ledger_dir is not under the machine-local cache path")
    if not worker_env.WORKER_DIRS.get("EXTRACTOR_CACHE_DIR"):
        violations.append("the worker env does not pin EXTRACTOR_CACHE_DIR inside WORKER_ROOT")
    cache_rel = config.load().PATHS.cache
    if cache_rel in job_specs.CODE_PATHS:
        violations.append(f"jobs.CODE_PATHS ships {cache_rel} (the ledger) to the worker")
    copies = [p for name in LEDGER_FILES for p in config.path("runs").rglob(name)]
    violations += [
        f"ledger copy pulled from another machine: {p.name} in {p.parent.name}" for p in copies
    ]
    machines = {str(r.get("machine")) for r in _rows(LEDGER_FILES[1])}
    if machines - {hw.detect_machine_name()}:
        violations.append(f"local ledger history holds rows of other machines: {sorted(machines)}")
    return base.verdict(
        violations,
        f"ledger lives under each machine's own cache dir; none under runs/; local history "
        f"machines: {sorted(machines) or 'no rows yet'}",
    )


def over_cap_kills_own_newest_job_and_logs() -> Result:
    """R-206: when usage exceeds the cap, the monitor kills our newest job and logs it."""
    monitor = function_source("gpu_budget.py", "monitor_once")
    violations = [
        f"gpu_budget.monitor_once lacks `{part}`"
        for part in ("e.started", "kill_log_path()", ".terminate()")
        if part not in monitor
    ]
    kill_times = {row.get("t") for row in _rows("kill_log.jsonl")}
    violations += [
        f"usage {stamp(row['t'])}: {row['used_gb']} GB > {row['cap_gb']} with no kill-log row"
        for row in _rows("usage.jsonl")
        if row.get("jobs") and row["used_gb"] > row["cap_gb"] and row["t"] not in kill_times
    ]
    events = {j["id"]: j["status"].get("state") for j in remote_jobs() if _over_cap_events(j)}
    violations += [
        f"{job_id}: monitor logged over cap but the job ended as {state!r}"
        for job_id, state in events.items()
        if state == "done"
    ]
    return base.verdict(
        violations,
        f"monitor_once kills the newest own job and writes the kill log; {len(kill_times)} "
        f"local kill row(s), {len(events)} Linux job(s) killed over cap: {sorted(events)}",
    )


def predictions_stored_as_zstd_jsonl() -> Result:
    """R-271: predictions are stored as zstd-compressed JSONL."""
    files = sorted(p for p in config.path("runs").rglob("predictions*") if p.is_file())
    if not files:
        return pending("no predictions file exists under runs/ yet")
    violations = []
    for path in files:
        with path.open("rb") as f:
            magic = f.read(len(ZSTD_MAGIC))
        if not path.name.endswith(".jsonl.zst") or magic != ZSTD_MAGIC:
            violations.append(f"{path.parent.parent.name}/{path.name} is not zstd JSONL")
    return base.verdict(violations, f"{len(files)} predictions file(s), all zstd JSONL")


def reservation_over_cap_waits() -> Result:
    """R-194: a reservation that would exceed the cap waits instead of being granted."""
    violations = []
    refuse = _has_block(
        _function("gpu_budget.py", "try_reserve"), ast.If, "> cap_for(", "return None"
    )
    if not refuse:
        violations.append("gpu_budget.try_reserve does not refuse a total above the cap")
    if not _has_block(_function("gpu_budget.py", "reserve"), ast.While, "try_reserve(", "sleep("):
        violations.append("gpu_budget.reserve does not wait and retry while the cap is full")
    history = _rows(LEDGER_FILES[1])
    violations += [
        f"ledger granted {r['job']} at {r['total_gb']} GB > cap {r['cap_gb']}"
        for r in history
        if r["event"] == "reserve" and r["total_gb"] > r["cap_gb"] + EPS
    ]
    return base.verdict(
        violations,
        f"try_reserve refuses and reserve waits; {len(history)} ledger row(s) show no grant "
        "above the cap",
    )


def _unreleased(history: list[dict[str, Any]]) -> list[str]:
    """Reservations of dead processes that no release or reclaim row ever closed."""
    open_rows: dict[tuple[str, int], dict[str, Any]] = {}
    for row in history:
        key = (str(row["job"]), int(row["pid"]))
        if row["event"] == "reserve":
            open_rows[key] = row
        else:
            open_rows.pop(key, None)
    live = {(str(e.get("job")), int(e.get("pid", 0))) for e in _ledger() or [] if _alive(e)}
    return [
        f"{job} (pid {pid}) reserved {stamp(row['t'])} and was never released"
        for (job, pid), row in open_rows.items()
        if (job, pid) not in live
    ]


def reservations_released_on_exit_including_crashes() -> Result:
    """R-193: reservations are released on every exit, crashes included."""
    reserve = function_source("gpu_budget.py", "reserve")
    func = _function("gpu_budget.py", "reserve")
    violations = [
        f"gpu_budget.reserve lacks `{part}`"
        for part in ("atexit.register(release", "signal.SIGTERM", "signal.SIGINT", "signal.signal(")
        if part not in reserve
    ]
    finals = [n.finalbody for n in ast.walk(func) if isinstance(n, ast.Try)] if func else []
    if not any("release(" in ast.unparse(stmt) for body in finals for stmt in body):
        violations.append("gpu_budget.reserve has no try/finally that releases")
    history = _rows(LEDGER_FILES[1])
    violations += _unreleased(history)
    return base.verdict(
        violations,
        f"reserve releases through finally, atexit and SIGTERM/SIGINT handlers; every "
        f"reservation in {len(history)} ledger row(s) was released or reclaimed",
    )


def _llm_keywords() -> dict[str, str]:
    """{keyword: source of its value} of the `LLM(...)` call in infer/vllm_offline.py."""
    for node in ast.walk(parse_source(base.SRC / "infer" / "vllm_offline.py")):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "LLM":
            return {kw.arg: ast.unparse(kw.value) for kw in node.keywords if kw.arg}
    return {}


def _spec_gaps(param: str) -> list[str]:
    """vLLM job specs that do not set `param` themselves."""
    return [
        f"{j['id']}: spec.params has no {param}"
        for j in remote_jobs()
        if str(j["spec"].get("kind", "")).startswith("vllm")
        and param not in j["spec"].get("params", {})
    ]


def _allocator_peaks() -> list[tuple[str, float, float]]:
    """(job, peak GB of the in-process allocator, reserved GB) of every job that measured it."""
    out = []
    for job in remote_jobs():
        metrics = load_json(job["dir"] / "out" / "metrics.json") or {}
        if "peak_allocator_gb" in metrics:
            peak, reserved = float(metrics["peak_allocator_gb"]), float(job["spec"]["gpu_gb"])
            out.append((job["id"], peak, reserved))
    return out


def vllm_gpu_memory_utilization_matches_reservation() -> Result:
    """R-197: vLLM gets `gpu_memory_utilization = reserved_GB / total_GB`, and because that
    setting stops sizing anything once `kv_cache_memory_bytes` is given, the engine also runs
    in-process under the allocator limit of `hw.apply_memory_cap` (the real bound, §3.1)."""
    keywords = _llm_keywords()
    value = keywords.get("gpu_memory_utilization", "")
    run = function_source("infer/vllm_offline.py", "run")
    violations = []
    if "vllm_memory_utilization(" not in value or "gpu_gb" not in value:
        violations.append(f"LLM(gpu_memory_utilization={value or 'unset'}) is not the reservation")
    if "reserved_gb / total" not in function_source("hw.py", "vllm_memory_utilization"):
        violations.append("hw.vllm_memory_utilization is not reserved_gb / total")
    extra = "kv_cache_memory_bytes"
    if extra in keywords and not decision_mentions(extra):
        violations.append(f"LLM({extra}=...) is a deviation with no decisions.md entry")
    if 'VLLM_ENABLE_V1_MULTIPROCESSING="0"' not in run:
        violations.append("the engine may run in a child process, outside the allocator limit")
    if not 0 <= run.find("hw.apply_memory_cap(") < run.find("LLM("):
        violations.append("vllm_offline.run does not set the allocator limit before LLM(...)")
    peaks = _allocator_peaks()
    violations += [
        f"{job}: allocator peak {peak} GB > its limit below the {reserved} GB reservation"
        for job, peak, reserved in peaks
        if peak > reserved + EPS
    ]
    if not peaks and not violations:
        return pending(
            "gpu_memory_utilization = reserved / total is passed, but with kv_cache_memory_bytes "
            "set it bounds nothing; the in-process allocator limit is in the code and no job "
            "has measured it yet (metrics.json `peak_allocator_gb`)"
        )
    return base.verdict(
        violations,
        f"LLM(gpu_memory_utilization={value}) = reserved / total (bounds nothing once {extra} "
        f"is set); in-process allocator limit held in {len(peaks)} job(s): "
        f"{[(j[-15:], peak) for j, peak, _ in peaks][-5:]}",
    )


def vllm_kv_cache_dtype_set_explicitly() -> Result:
    """R-199: vLLM gets an explicit `kv_cache_dtype`."""
    keywords = _llm_keywords()
    violations = _spec_gaps("kv_cache_dtype")
    if "kv_cache_dtype" not in keywords:
        violations.append("the LLM(...) call in vllm_offline.py does not pass kv_cache_dtype")
    return base.verdict(
        violations,
        f"LLM(kv_cache_dtype={keywords.get('kv_cache_dtype')}); every vLLM job spec sets it",
    )


def vllm_max_model_len_set_explicitly() -> Result:
    """R-198: vLLM gets an explicit `max_model_len`, with no silent default."""
    value = _llm_keywords().get("max_model_len", "")
    violations = _spec_gaps("max_model_len")
    if not value or ".get(" in value:
        violations.append(f"LLM(max_model_len={value or 'unset'}) may fall back to a default")
    return base.verdict(violations, f"LLM(max_model_len={value}); every vLLM job spec sets it")


def reservation_is_estimate_plus_10pct() -> Result:
    """R-719: each job reserves at least its full memory estimate plus 10% in the GPU ledger."""
    source = base.source_text("infer/common.py")
    violations = []
    if "reserved / HEADROOM" not in source or f"HEADROOM = {HEADROOM}" not in source:
        violations.append("common.memory_plan does not size the estimate as reserved / 1.1")
    loaded, bad = _estimate_violations()
    if not loaded and not violations:
        return pending("no remote job has logged a memory estimate yet")
    return base.verdict(
        violations + bad, f"{loaded} job(s) reserved >= (weights + overhead + KV) x {HEADROOM}"
    )
