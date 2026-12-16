"""The machine-written block of STATE.md (§13b.4).

Running jobs with their PIDs, the last Linux snapshot, the last verify, verifier and coverage
results and the launch gate are rendered from the records on disk, so they cannot drift from
the evidence. `refresh()` rewrites the text between the two markers; everything outside them
(phase, incumbent, hypothesis, backlog, next action) is written by the agent.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from extractor import config, gpu_budget, hw, journal
from extractor.remote import jobs
from extractor.verify import bookkeeping

STATE = config.REPO_ROOT / "STATE.md"
BLOCKED = config.REPO_ROOT / "BLOCKED.md"
# A job that waits this long in `reserve` (not enough actually-free VRAM) is reported, not
# waited on silently (§13b.5 D).
RESERVE_STALL_S = 1800.0
TOP_BEGIN = "<!-- top:begin -->"
TOP_END = "<!-- top:end -->"
BEGIN = "<!-- machine:begin -->"
END = "<!-- machine:end -->"
WRITTEN = "_Written by `uv run extractor state`"
RESUME = (
    "Resume: `uv run extractor remote reconcile` (collects it if done, resumes it from its "
    "checkpoint if dead)"
)
SESSION_PREFIX = "ext-"
MATRIX_ROW = re.compile(r"\| ([^|:]+, (?:Linux|Mac)): (.*)")
COUNT_ORDER = (
    "PASS",
    "FAIL",
    "NOT_IMPLEMENTED",
    "VIOLATED_ADMITTED",
    "DEFERRED-HUMAN",
    "PENDING",
    "REVIEW",
)


def _clock(t: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) if t else "unknown"


def _read(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def _linux_jobs() -> list[str]:
    view = _read(jobs.status_path()) or {}
    lines = []
    for job_id, st in sorted(view.get("jobs", {}).items()):
        if st.get("state") in jobs.TERMINAL:
            continue
        spec = _read(jobs.job_dir(job_id) / "spec.json") or {}
        finish = float(st.get("started") or 0.0) + float(spec.get("expected_s") or 0.0)
        lines.append(
            f"  - Linux: `{job_id}` on host `{config.load().WORKER_SSH_HOST}`, PID {st.get('pid')} "
            f"(create time {st.get('pid_create_time')}, attempt {st.get('attempt')}, "
            f"alive {st.get('alive')}), tmux `{SESSION_PREFIX}{job_id}`, reservation "
            f"{spec.get('gpu_gb')} GB, state {st.get('state')}, stage {st.get('stage')}, started "
            f"{_clock(st.get('started'))}, expected finish {_clock(finish)}. {RESUME}."
        )
    seen = _clock(view.get("t"))
    return lines or [f"  - Linux: none (worker job list read {seen})."]


def mac_sessions() -> list[str]:
    """`name PID` of each of our detached tmux sessions on this machine."""
    fmt = "#{session_name}\t#{pane_pid}"
    proc = subprocess.run(
        [hw.binary("tmux"), "list-panes", "-a", "-F", fmt],
        capture_output=True,
        text=True,
        check=False,
    )
    rows = [line.split("\t") for line in proc.stdout.splitlines()]
    return [f"`{r[0]}` PID {r[1]}" for r in rows if r[0].startswith(SESSION_PREFIX)]


def _mac_jobs(live: bool) -> str:
    local = {j["id"]: j for j in bookkeeping.local_jobs()}
    held = []
    for e in gpu_budget.current():
        text = f"`{e.job}` PID {e.pid}, reservation {e.gb} GB"
        if e.job in local:
            st, spec = local[e.job]["status"], local[e.job]["spec"]
            finish = float(st.get("started") or 0.0) + float(spec.get("expected_s") or 0.0)
            text += (
                f", stage {st.get('stage')}, started {_clock(st.get('started'))}, expected "
                f"finish {_clock(finish)}, how to resume: `uv run extractor local resume {e.job}`"
            )
        held.append(text)
    gpu = "; ".join(held) if held else "none on the GPU (ledger empty)"
    sessions = "; ".join(mac_sessions()) if live else "(not listed)"
    return f"  - Mac: {gpu}. Detached tmux sessions: {sessions or 'none'}."


def _snapshot() -> tuple[str, str]:
    rows = bookkeeping.base.read_jsonl(config.path("runs") / "linux_snapshots.jsonl")
    if not rows:
        return "- **Last Linux snapshot (none yet):** no snapshot logged.", "unknown"
    s = rows[-1]
    line = (
        f"- **Last Linux snapshot ({_clock(s['t'])}):** VRAM free {s['vram_free_gb']} / "
        f"{s['vram_total_gb']} GB, ours {s['our_vram_gb']} GB (reserved {s['our_reserved_gb']}), "
        f"WORKER_ROOT {s['root_gb']} GB, fs free {s['fs_free_gb']} GB, our RSS "
        f"{s['our_rss_gb']} GB, RAM available {s['ram_available_gb']} GB."
    )
    cfg = config.load()
    need = cfg.LINUX_GPU_JOB_GB + cfg.LINUX_GPU_FREE_MARGIN_GB
    free = [r["vram_free_gb"] + r["our_vram_gb"] >= need for r in rows]
    since = next((i for i in range(len(rows) - 1, -1, -1) if free[i] != free[-1]), -1) + 1
    negation = "" if free[-1] else "not "
    status = (
        f"{negation}free for a standard job ({need:g} GB incl. margin, counting what our own "
        f"jobs hold) since {_clock(rows[since]['t'])}"
    )
    return line, status


def _verify_line() -> str:
    reports = sorted((config.REPO_ROOT / "reports" / "verify").glob("*.json"))
    if not reports:
        return "- **Last verify:** none yet."
    report = json.loads(reports[-1].read_text())
    counts = report.get("counts", {})
    shown = ", ".join(f"{k} {counts[k]}" for k in COUNT_ORDER if k in counts)
    fails = [r["id"] for r in report.get("fails", [])]
    admitted = [r["id"] for r in report.get("admitted", [])]
    return (
        f"- **Last verify:** `reports/verify/{reports[-1].name}` (phase {report.get('phase')}): "
        f"{shown}. FAIL: {fails or 'none'}. VIOLATED_ADMITTED (past violations admitted in "
        f"decisions.md, never counted as PASS): {admitted or 'none'}."
    )


def _review_lines() -> list[str]:
    out = []
    verdicts = bookkeeping._verdict_paths()
    if verdicts:
        verdict = json.loads(verdicts[-1].read_text())
        out.append(
            f"- **Last verifier verdict:** `reports/verifier/{verdicts[-1].name}`: "
            f"{verdict.get('verdict')}, {len(verdict.get('blocking', []))} blocking (open until "
            f"a later verdict lists none): {bookkeeping.open_verifier_items() or 'none'}."
        )
    else:
        out.append("- **Last verifier verdict:** none yet.")
    when, coverage = bookkeeping._latest_coverage()
    gaps = len(coverage.get("gaps", [])) if isinstance(coverage, dict) else "no report"
    stale = bookkeeping._coverage_stale(coverage, when)
    covers = f"STALE, it read another version of {stale}" if stale else "on the current files"
    out.append(f"- **Last coverage check:** {_clock(when)}: {gaps} gap(s); {covers}.")
    return out


def matrix_cells() -> tuple[list[str], list[str]]:
    """(verified, open) cells of the §3.0 capability matrix in research/notes.md.

    A cell is verified only if its row starts `<capability>, <platform>: VERIFIED` and says
    `NOT VERIFIED YET` nowhere.
    """
    notes = config.REPO_ROOT / "research" / "notes.md"
    text = notes.read_text() if notes.is_file() else ""
    section = text.partition("## Capability matrix")[2].partition("\n## ")[0]
    verified, unverified = [], []
    for row in section.splitlines():
        cell = MATRIX_ROW.match(row)
        if cell:
            done = cell.group(2).startswith("VERIFIED") and "NOT VERIFIED YET" not in row
            (verified if done else unverified).append(cell.group(1))
    return verified, unverified


def _phase_lines() -> list[str]:
    report = _read(bookkeeping.runner.latest_report() or Path()) or {}
    due = report.get("due_at_phase_exit", [])
    verified, unverified = matrix_cells()
    linux = [c for c in unverified if c.endswith("Linux")]
    mac = [c for c in unverified if c.endswith("Mac")]
    return [
        f"- **Due before leaving P{report.get('phase')}** (newest verify report): {len(due)} "
        f"checklist id(s): {due or 'none'}.",
        f"- **Capability matrix (§3.0):** {len(verified)} of {len(verified) + len(unverified)} "
        f"cells verified (by a run; a capability the platform lacks, by `extractor doctor` and "
        f"the package index); open on Linux: {linux or 'none'}; Mac cells deferred by the human "
        f"(program.md §13b.5 F), not counted as open: {mac or 'none'}.",
    ]


def render(live: bool = True) -> list[str]:
    """Lines of the machine block. `live=False` leaves out what only a live query can know."""
    snapshot, linux_status = _snapshot()
    tests = _read(config.path("cache") / "verify" / "pytest_last.json") or {}
    breaks = journal.context_breaks()
    last_break = f"{breaks[-1]['event']} at {_clock(breaks[-1]['t'])}" if breaks else "none"
    blockers = bookkeeping.launch_blockers()
    return [
        "- **Running jobs:**",
        *_linux_jobs(),
        _mac_jobs(live),
        snapshot,
        f"- **Linux status:** {linux_status}.",
        _verify_line(),
        *_phase_lines(),
        *_review_lines(),
        f"- **Launch gate:** {'BLOCKED: ' + '; '.join(blockers) if blockers else 'open'}.",
        f"- **Tests:** {tests.get('passed')} passed, {tests.get('failed')} failed "
        f"(last full pytest session {_clock(tests.get('t'))}).",
        f"- **Last context break:** {last_break}.",
        f"- **Session model:** {journal.session_model() or 'not recorded'} (as named by the "
        "newest row of runs/compactions.jsonl).",
    ]


def stale_lines() -> list[str]:
    """Lines the block should hold now that STATE.md does not (empty = the block is current)."""
    text = STATE.read_text() if STATE.exists() else ""
    return [line for line in render(live=False) if "Detached tmux" not in line and line not in text]


def _last_score() -> str:
    """The newest score.json of any job: model, weighted Value Accuracy, job."""
    scores = [j["dir"] / "score.json" for j in _all_jobs() if (j["dir"] / "score.json").exists()]
    if not scores:
        return "none yet"
    path = max(scores, key=lambda p: p.stat().st_mtime)
    score = _read(path) or {}
    held = ' (HELD: see "Held results")' if path.parent.name in _held_text() else ""
    return (
        f"{_clock(path.stat().st_mtime)}, {score.get('model')} {score.get('suite', 'SOB')} "
        f"{score.get('split', 'test')} weighted VA "
        f"{score.get('ours_weighted_value_accuracy', 0.0):.5f}, n {score.get('n')}, "
        f"{score.get('backend')}, `{path.parent.name}`{held}"
    )


def _all_jobs() -> list[dict[str, Any]]:
    return [*bookkeeping.remote_jobs(), *bookkeeping.local_jobs()]


def _held_text() -> str:
    text = STATE.read_text() if STATE.exists() else ""
    return (
        text[text.find("## Held results") :].split("\n## ", 2)[0]
        if "## Held results" in text
        else ""
    )


def reserve_stalls(now: float | None = None) -> list[tuple[str, float]]:
    """(job id, minutes waited) of every unfinished remote job stuck in `reserve` for more
    than RESERVE_STALL_S."""
    now = time.time() if now is None else now
    seen = (bookkeeping.load_json(config.path("runs") / "linux_status.json") or {}).get("jobs", {})
    stalls = []
    for job in bookkeeping.remote_jobs():
        status = {**seen.get(job["id"], {}), **job["status"]}
        if status.get("state") in bookkeeping.JOB_ENDED or status.get("stage") != "reserve":
            continue
        waited = now - float(status.get("started") or now)
        if waited > RESERVE_STALL_S:
            stalls.append((job["id"], waited / 60))
    return stalls


def report_reserve_stalls(stalls: list[tuple[str, float]]) -> None:
    """One BLOCKED.md item per stalled job (written once; the human frees VRAM)."""
    text = BLOCKED.read_text() if BLOCKED.exists() else "# BLOCKED\n"
    new = [(job, m) for job, m in stalls if f"`{job}`" not in text]
    if not new:
        return
    n = len(re.findall(r"^\d+\. ", text, flags=re.M))
    lines = [
        f"{n + i + 1}. **GPU reserve wait** (written by `extractor state` at "
        f"{_clock(time.time())}): `{job}` has waited {m:.0f} min in `reserve`; the "
        "actually-free VRAM on linux-gpu is below its reservation plus the 4 GB margin. "
        "Free VRAM there; the job starts by itself within about 2 minutes."
        for i, (job, m) in enumerate(new)
    ]
    BLOCKED.write_text(text.rstrip("\n") + "\n" + "\n".join(lines) + "\n")


def accountability() -> list[str]:
    """The three lines §13b.5 puts at the top of STATE.md, from the records on disk."""
    jobs = sorted(_all_jobs(), key=lambda j: float(j["spec"].get("created", 0.0)))
    last = "none yet"
    if jobs:
        where = "Mac" if jobs[-1]["dir"].parent.name == "local" else "Linux"
        last = f"{_clock(jobs[-1]['spec'].get('created'))}, {where}, `{jobs[-1]['id']}`"
    since, running = bookkeeping.linux_gpu_idle_since()
    stalls = reserve_stalls()
    if stalls:
        report_reserve_stalls(stalls)
        waits = ", ".join(f"`{job}` {m:.0f} min" for job, m in stalls)
        idle = f"idle, waiting for VRAM in `reserve` (see BLOCKED.md): {waits}"
    elif running:
        idle = f"not idle: {running} on the Linux GPU"
    elif since is None:
        idle = "no Linux job launched yet"
    else:
        idle = (
            f"{_clock(since)} (Linux; {(time.time() - since) / 60:.0f} min at the time of writing)"
        )
    check = bookkeeping.linux_gpu_not_idle_while_job_runnable()
    if check[0] == "FAIL":
        idle += f". FAIL (§13b.5 D): {check[1]}"
    return [
        f"- **last GPU job launched:** {last}",
        f"- **last scored result:** {_last_score()}",
        f"- **GPU idle since:** {idle}",
    ]


def _with_top(text: str) -> str:
    """`text` with the accountability block rewritten right under the title."""
    block = "\n".join([TOP_BEGIN, *accountability(), TOP_END])
    if TOP_BEGIN in text and TOP_END in text:
        return text[: text.index(TOP_BEGIN)] + block + text[text.index(TOP_END) + len(TOP_END) :]
    title, _, rest = text.partition("\n")
    return f"{title}\n\n{block}\n{rest}"


def refresh() -> None:
    """Rewrite the machine block of STATE.md in place (appended if the markers are absent)
    and the accountability lines at its top."""
    stamp = f"{WRITTEN} at {_clock(time.time())} from the records on disk; do not edit by hand._"
    block = "\n".join([BEGIN, stamp, *render(), END])
    text = STATE.read_text() if STATE.exists() else "# STATE\n"
    if BEGIN in text and END in text:
        text = text[: text.index(BEGIN)] + block + text[text.index(END) + len(END) :]
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    STATE.write_text(_with_top(text))
