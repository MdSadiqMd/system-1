"""Bookkeeping checks (§13b.1 to §13b.4, §6.4, §6.5, the §0 config block).

The first part of this module holds the evidence readers that the `resources`,
`git_tooling` and `model_config` checks share. Every path is resolved at call time
(`base.ROOT`, `config.path`), so tests can point the checks at a fake repo.

Approved-deviation convention: a deviation from program.md counts as approved only when
one `research/decisions.md` entry names it (`decision_mentions`).
"""

from __future__ import annotations

import ast
import collections
import functools
import hashlib
import itertools
import json
import logging
import math
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from extractor import config, journal
from extractor.verify import base, classes, runner
from extractor.verify.base import FAIL, PASS, PENDING, Result

log = logging.getLogger(__name__)

REQUIRED_KEYS = ("id", "source", "text", "check", "how", "when")
CHECK_KINDS = ("auto", "evidence", "review")
AUTO_HOW = re.compile(r"verify\.([a-z_0-9]+)\.([a-z_0-9]+)")
RAN_STATUSES = (
    "PASS",
    "FAIL",
    "PENDING",
    "PENDING-REFERENCE",
    "REVIEW",
    base.ADMITTED,
    runner.DEFERRED,
)
# What a verify report must be newer than before it may clear a launch.
VERDICT_MATCH_S = 30.0  # a verdict file is written right after its ledger row
GATED_INPUTS = (
    "requirements/checklist.yaml",
    "src/extractor/**/*.py",
    "tests/**/*.py",  # the report's ruff and pytest result is the pre-run check of §4
    "pyproject.toml",
    "uv.lock",
    "configs/**/*.yaml",
    "research/decisions.md",  # admissions (DEVIATION lines) change check results
    "BLOCKED.md",  # names the human-only FAILs
)
HUMAN_ONLY = re.compile(r"(?mi)^human-only verify fails?:(.*)$")
# §13b.5 A (amendment of 2026-12-06): a context break from this time on needs no verifier
# run; the compaction logged at 01:53:54 IST that day is the first one under it.
VERIFIER_AFTER_BREAK_UNTIL = 1796502234.0
DECISION_FORMAT = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2} \| [^|]+ \| .+ \| .+")
DEFAULT_MARK = "*(default)*"
PROGRAM_SECTIONS = ("0", "0b", *(str(n) for n in range(1, 18)), "13b")
# "Before a review gate" and "before stopping": no longer than this before the gate's review
# file or the final report was written.
BEFORE_S = 7200
CLEAN_ID = "R-671"  # checklist id whose status is the ruff + pytest verdict
# Same directory as `review/opus_review.REVIEWS_DIR`; not imported, because the worker can
# load this module and must never load Claude code (§3.4).
REVIEWS_DIR = config.REPO_ROOT / "reports" / "reviews"
STATE_FIELDS = (
    "Phase / step",
    "Running jobs",
    "Last Linux snapshot",
    "Linux status",
    "Backlog top 10",
    "Open blocking items",
    "Last verify",
    "Incumbent",
    "Confirmation queue",
    "In-flight hypothesis",
    "Novel ideas",
    "KEEP count",
)
SNAPSHOT_PARTS = {
    "actually-free VRAM": r"VRAM free",
    "our VRAM": r"\bours\b",
    "WORKER_ROOT size": r"WORKER_ROOT",
    "filesystem free": r"fs free",
    "RAM": r"RSS|RAM",
}
JOB_PARTS = {
    "job ID": r"`[^`]+`",
    "PIDs": r"\bPIDs?\b",
    "GPU reservation": r"[Rr]eserv",
    "expected finish": r"[Ee]xpected finish|\bETA\b",
    "how to resume": r"[Rr]esume",
}
VERIFIER_INPUTS = ("program.md", "requirements/checklist.yaml", "STATE.md", "results.tsv")
COVERAGE_INPUTS = ("program.md", "requirements/checklist.yaml")


def repo(rel: str) -> Path:
    """Repo-relative path, resolved at call time."""
    return base.ROOT / rel


def text_of(rel: str) -> str:
    """Text of a repo-relative file ('' if missing)."""
    path = repo(rel)
    return path.read_text() if path.is_file() else ""


def load_json(path: Path) -> Any:
    """Parsed JSON file, or None if it is missing or unreadable."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def mtime(path: Path) -> float:
    """Modification time (0.0 if the path does not exist)."""
    return path.stat().st_mtime if path.exists() else 0.0


def stamp(t: float) -> str:
    """Local `YYYY-MM-DD HH:MM:SS` of a unix time, for check details."""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def pending(reason: str) -> Result:
    """PENDING because the evidence a rule needs does not exist yet."""
    return PENDING, reason


def needs_review(reason: str) -> Result:
    """PENDING for a rule that code cannot decide; the verifier agent judges it."""
    return PENDING, f"needs review: {reason}"


def decisions() -> list[str]:
    """Entries (`time | exp_id | decision | why`) of research/decisions.md."""
    lines = text_of("research/decisions.md").splitlines()
    return [line[2:].strip() for line in lines if line.startswith("- ")]


def decision_mentions(*terms: str) -> bool:
    """True if one decisions.md entry contains every term (an approved deviation).

    With the term "DEVIATION" the entry admits a broken rule: that is recorded, so the
    check is reported as VIOLATED_ADMITTED instead of PASS.
    """
    found = any(all(term in entry for term in terms) for entry in decisions())
    if found and "DEVIATION" in terms:
        base.admit(" ".join(t for t in terms if t != "DEVIATION"))
    return found


def pipeline_sources() -> list[Path]:
    """Our sources minus the verify package, whose checks quote the patterns they hunt."""
    return [p for p in base.own_sources() if "verify" not in p.relative_to(base.SRC).parts]


def pipeline_grep(pattern: str) -> list[str]:
    """`file:line: text` hits of `pattern` in `pipeline_sources()`."""
    rx = re.compile(pattern)
    hits = []
    for path in pipeline_sources():
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if rx.search(line):
                hits.append(f"{path.relative_to(base.ROOT)}:{n}: {line.strip()[:160]}")
    return hits


def parse_source(path: Path) -> ast.Module:
    """AST of a source file (an empty module if it is missing or does not parse)."""
    try:
        return ast.parse(path.read_text())
    except OSError:
        return ast.Module(body=[], type_ignores=[])
    except SyntaxError as exc:
        log.warning("cannot parse %s: %s", path, exc)
        return ast.Module(body=[], type_ignores=[])


def function_source(rel: str, name: str) -> str:
    """Source of the top-level function or class `name` in src/extractor/<rel> ('' if absent)."""
    text = base.source_text(rel)
    for node in parse_source(base.SRC / rel).body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name == name:
            return ast.get_source_segment(text, node) or ""
    return ""


@functools.lru_cache(maxsize=4)
def _parse_checklist(path: Path, _mtime_ns: int) -> list[dict[str, Any]]:
    return yaml.safe_load(path.read_text()) or []


def checklist() -> list[dict[str, Any]]:
    """Entries of requirements/checklist.yaml ([] if missing); parsed once per file version."""
    path = repo("requirements/checklist.yaml")
    return _parse_checklist(path, path.stat().st_mtime_ns) if path.is_file() else []


def current_phase() -> int:
    """Phase number from the `**Phase / step:** P<n>` line of STATE.md (0 if absent)."""
    m = runner.PHASE_PATTERN.search(text_of("STATE.md"))
    return int(m.group(1)) if m else 0


def remote_jobs() -> list[dict[str, Any]]:
    """One {id, dir, spec, status} per runs/remote/<job_id>/ that has a spec.json."""
    jobs = []
    for spec_path in sorted((config.path("runs") / "remote").glob("*/spec.json")):
        job_dir = spec_path.parent
        status = load_json(job_dir / "status.json") or {}
        spec = load_json(spec_path) or {}
        jobs.append({"id": job_dir.name, "dir": job_dir, "spec": spec, "status": status})
    return jobs


def local_jobs() -> list[dict[str, Any]]:
    """Jobs run on this machine (runs/local/<job_id>/), in the shape of `remote_jobs()`."""
    out = []
    for path in sorted((config.path("runs") / "local").glob("*/spec.json")):
        job = {"id": path.parent.name, "dir": path.parent, "spec": load_json(path) or {}}
        out.append({**job, "status": load_json(path.parent / "status.json") or {}})
    return out


JOB_ENDED = ("done", "failed", "refused")
IDLE_GPU_S = 1800.0  # §13b.5 D
NO_RUNNABLE_JOB = re.compile(r"(?mi)^no runnable gpu job:")
ACCOUNTABILITY = ("last GPU job launched", "last scored result", "GPU idle since")


def linux_gpu_idle_since() -> tuple[float | None, list[str]]:
    """(when the Linux GPU last finished a job of ours, ids of our jobs still on it), by the
    Mac's records: the newest worker job list and each job's collected status. The time is
    None while a job runs or if none was ever launched."""
    seen = (load_json(config.path("runs") / "linux_status.json") or {}).get("jobs", {})
    running, ended = [], []
    for job in remote_jobs():
        status = {**seen.get(job["id"], {}), **job["status"]}
        if status.get("state") in JOB_ENDED:
            ended.append(float(status.get("finished") or status.get("heartbeat") or 0.0))
        else:
            running.append(job["id"])
    return (None if running or not ended else max(ended)), running


def linux_gpu_not_idle_while_job_runnable() -> Result:
    """R-1191 (§13b.5 D): the Linux GPU does not sit idle for more than 30 minutes while a
    job could run. `No runnable GPU job: <why>` in BLOCKED.md is the only excuse."""
    since, running = linux_gpu_idle_since()
    if running:
        return PASS, f"{len(running)} job(s) of ours on the Linux GPU: {running}"
    if since is None:
        return pending("no Linux job has been launched yet")
    idle_min = (time.time() - since) / 60
    if idle_min * 60 <= IDLE_GPU_S:
        return PASS, f"Linux GPU idle for {idle_min:.0f} min (since {stamp(since)})"
    if NO_RUNNABLE_JOB.search(text_of("BLOCKED.md")):
        return PASS, f"Linux GPU idle since {stamp(since)}; BLOCKED.md says no job is runnable"
    return FAIL, (
        f"Linux GPU idle for {idle_min:.0f} min (since {stamp(since)}) with no job of ours and "
        "no `No runnable GPU job:` line in BLOCKED.md: launch the next runnable job"
    )


def state_md_has_accountability_lines() -> Result:
    """R-1193 (§13b.5): STATE.md starts with the three accountability lines."""
    head = text_of("STATE.md")[:3000]
    missing = [name for name in ACCOUNTABILITY if f"**{name}:**" not in head]
    return base.verdict(
        [f"STATE.md's top lacks `{m}`" for m in missing],
        f"the top of STATE.md carries {', '.join(ACCOUNTABILITY)}",
    )


def experiments() -> dict[str, float]:
    """{exp_id: start time} from every runs/<exp_id>/hypothesis.md (§9)."""
    return {p.parent.name: mtime(p) for p in config.path("runs").glob("*/hypothesis.md")}


def launch_times() -> dict[str, float]:
    """{name: start time} of every experiment and every job, on the worker or here."""
    jobs = {j["id"]: float(j["spec"].get("created", 0.0)) for j in [*remote_jobs(), *local_jobs()]}
    return {**experiments(), **jobs}


def timed_reports(kind: str) -> list[tuple[float, dict[str, Any]]]:
    """(time, content) of every JSON object in reports/<kind>/, oldest first."""
    out = []
    for path in repo(f"reports/{kind}").glob("*.json"):
        data = load_json(path)
        if isinstance(data, dict):
            out.append((float(data.get("t") or mtime(path)), data))
    return sorted(out, key=lambda pair: pair[0])


def verify_reports() -> list[tuple[float, dict[str, Any]]]:
    """`extractor verify` reports, oldest first."""
    return timed_reports("verify")


def verifier_verdicts() -> list[tuple[float, dict[str, Any]]]:
    """Verifier-agent verdicts (coverage reports excluded), oldest first."""
    return [(t, d) for t, d in timed_reports("verifier") if "verdict" in d]


def _results_rows() -> int:
    """Number of experiment rows in runs/results.tsv (header excluded)."""
    path = config.path("runs") / "results.tsv"
    lines = path.read_text().splitlines() if path.is_file() else []
    return max(0, len([line for line in lines if line.strip()]) - 1)


def _agent_fixable_fails(report: dict[str, Any]) -> list[str]:
    """IDs of a verify report's FAILs, minus the checklist ids that BLOCKED.md lists on its
    `Human-only verify FAILs: R-nnn, ...` line (§14: only the human can fix those)."""
    listed = HUMAN_ONLY.search(text_of("BLOCKED.md"))
    human_only = set(re.findall(r"R-\d+", listed.group(1))) if listed else set()
    return [str(f.get("id")) for f in report.get("fails", []) if f.get("id") not in human_only]


def blocking_fails(report: dict[str, Any]) -> list[str]:
    """IDs of a verify report's agent-fixable FAILs of the safety class: the ones that block
    a launch (§13b.5 C). Every other FAIL is fixed while jobs run."""
    # measure_of: a per-id wrapper's `how` is `verify.per_id.r_NNNN`, which names no class.
    how = {e.get("id"): measure_of(e) for e in checklist()}
    return [i for i in _agent_fixable_fails(report) if classes.is_safety(how.get(i, ""))]


def _launches_while_blocked(
    reports: list[tuple[float, bool]], until: float = math.inf
) -> list[str]:
    """Launches before `until` that started while the newest earlier report still had
    blocking items.

    A past launch that broke the rule stays a violation until decisions.md admits it by name.
    """
    out = []
    for name, t in sorted(launch_times().items(), key=lambda kv: kv[1]):
        earlier = [blocked for report_t, blocked in reports if report_t <= t]
        if t >= until:
            continue
        if earlier and earlier[-1] and not decision_mentions("DEVIATION", f"`{name}`"):
            out.append(f"{name} started {stamp(t)} while a blocking report was open")
    return out


def _verdict_paths() -> list[Path]:
    """Verifier-agent verdict files, oldest first (their names are timestamps)."""
    paths = sorted(repo("reports/verifier").glob("*.json"))
    return [p for p in paths if "verdict" in (load_json(p) or {})]


def _unfixed(path: Path) -> list[str]:
    """Blocking items of one verdict with no fix recorded in `<verdict>.fixes.json`."""
    blocking = [str(b.get("id")) for b in (load_json(path) or {}).get("blocking", [])]
    record = load_json(path.with_suffix(".fixes.json"))
    fixes = record.get("fixes", {}) if isinstance(record, dict) else {}
    return [i for i in blocking if not str(fixes.get(i, "")).strip()]


def open_verifier_items() -> list[str]:
    """What the newest verifier verdict leaves open (§13b.3); [] only for a clean verdict.

    A blocking item stays open until a later verdict no longer lists it: a fix we record
    ourselves closes nothing, the fixes file is what that later run is given to check.
    A FAIL verdict without blocking items is not clean either: each claim it could not
    verify stays open until `<verdict>.fixes.json` says, under `unverified`, which evidence
    was added for it or which run will produce it.
    """
    paths = _verdict_paths()
    if not paths:
        return []
    verdict = load_json(paths[-1]) or {}
    out = [str(b.get("id")) for b in verdict.get("blocking", [])]
    if verdict.get("verdict") != "PASS":
        record = load_json(paths[-1].with_suffix(".fixes.json"))
        answered = record.get("unverified", {}) if isinstance(record, dict) else {}
        out += [
            f"unverified claim: {claim}"
            for claim in verdict.get("unverified_claims", [])
            if not str(answered.get(claim, "")).strip()
        ]
    return out


def _verifier_timeline() -> list[tuple[float, bool]]:
    """(time, blocked) steps: a verdict with blocking items blocks until a clean verdict."""
    return [(mtime(p), bool((load_json(p) or {}).get("blocking"))) for p in _verdict_paths()]


def file_sha256(rel: str) -> str:
    """sha256 of a repo-relative file as it is on disk now ('' if missing)."""
    return hashlib.sha256(repo(rel).read_bytes()).hexdigest() if repo(rel).is_file() else ""


def _verdict_started(path: Path) -> float:
    """When the verifier run behind a verdict began: its ledger row's end minus its duration.

    0.0 without a ledger row, so a verdict of unknown start clears no context break.
    """
    end = mtime(path)
    ledger = base.read_jsonl(config.path("runs") / "claude_ledger.jsonl")
    runs = [r for r in ledger if r.get("duration_s") and abs(float(r["t"]) - end) < VERDICT_MATCH_S]
    return min((float(r["t"]) - float(r["duration_s"]) for r in runs), default=0.0)


def interp_blockers() -> list[str]:
    """§13b.5 I (2026-12-08): a training job needs the interpretability report of its parent,
    the incumbent named on the first line of runs/INCUMBENT: `reports/interp/<parent>.md`."""
    incumbent = config.path("runs") / "INCUMBENT"
    parent = incumbent.read_text().split()[0] if incumbent.exists() else "base"
    report = base.ROOT / "reports" / "interp" / f"{parent}.md"
    if report.exists():
        return []
    return [f"no interpretability report {report.relative_to(base.ROOT)} for parent {parent}"]


def break_blockers(verify_due: bool = True) -> list[str]:
    """Steps still owed for the last context break; [] once all are done. A running verify
    passes `verify_due=False`: its own report is not on disk yet.

    §13b.5 B: the re-read (of the sections it names) and a verify report. The verifier
    agent no longer belongs to a break (§13b.5 A)."""
    breaks = journal.context_breaks()
    if not breaks:
        return []
    last, out = breaks[-1]["t"], []
    program = file_sha256("program.md")
    if not any(
        row.get("event") == journal.REREAD
        and row["t"] > last
        and row.get("program_sha256") == program
        for row in journal.rows()
    ):
        out.append("no re-read of the current program.md recorded since the break (§13b.4 step 1)")
    if verify_due and not any(t > last for t, _ in verify_reports()):
        out.append("no verify report since the last context break (§13b.4 step 3)")
    return out


def launch_blockers() -> list[str]:
    """Why no job or experiment may be launched right now; [] means the launch is allowed.

    §13b.5 J (U2) narrows C: only a safety-class FAIL in the newest verify report blocks, plus
    the context-break steps of §13b.5 B (re-read before any launch). A stale report, a failing
    ruff or pytest and other FAILs no longer block a launch (they are fixed while jobs run).
    """
    reports = verify_reports()
    if not reports:
        return ["no verify report yet", *break_blockers()]
    fails = blocking_fails(reports[-1][1])
    out = [f"the newest verify report has safety-class FAILs: {fails[:8]}"] if fails else []
    return out + break_blockers()


def _entry_problems(entry: dict[str, Any]) -> list[str]:
    """Schema problems of one checklist entry."""
    problems = [f"missing {key}" for key in REQUIRED_KEYS if not entry.get(key)]
    if not re.fullmatch(r"R-\d{3,}", str(entry.get("id", ""))):
        problems.append("id is not R-nnn")
    if entry.get("check") not in CHECK_KINDS:
        problems.append(f"check is {entry.get('check')!r}")
    if not re.match(r"§\d|header", str(entry.get("source", ""))):
        problems.append("source is not a program.md section")
    if not isinstance(entry.get("when"), list):
        problems.append("when is not a list")
    if entry.get("check") == "auto" and not AUTO_HOW.fullmatch(str(entry.get("how", ""))):
        problems.append("auto `how` is not verify.<module>.<function>")
    return problems


def checklist_schema_valid() -> Result:
    """R-914: every checklist entry has id, source, text, check, how and when."""
    entries = checklist()
    if not entries:
        return FAIL, "requirements/checklist.yaml is missing or empty"
    ids = [e.get("id") for e in entries if isinstance(e, dict)]
    violations = [f"duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for entry in entries:
        problems = _entry_problems(entry) if isinstance(entry, dict) else ["not a mapping"]
        if problems:
            violations.append(f"{str(entry)[:60]}: {problems}")
    return base.verdict(violations, f"{len(entries)} checklist entries have all six fields")


def _cleared_at(t: float) -> float:
    """When the procedure for a context break at `t` was done: its verify report and, for a
    break before the §13b.5 amendment, the verdict of a verifier run started after it."""
    report = min((r for r, _ in verify_reports() if r > t), default=math.inf)
    if t >= VERIFIER_AFTER_BREAK_UNTIL:
        return report
    verdict = min((mtime(p) for p in _verdict_paths() if _verdict_started(p) > t), default=math.inf)
    return max(report, verdict)


def remote_commands() -> list[dict[str, Any]]:
    """Every command sent to the worker, as logged by `remote/ssh.py` on this machine."""
    return base.read_jsonl(config.path("runs") / "remote_commands.jsonl")


def _early_actions(brk: dict[str, Any], cleared: float) -> list[str]:
    """Launches and worker commands between a context break and the end of its procedure."""
    when = time.strftime("%H:%M", time.localtime(brk["t"]))
    out = []
    for name, t in sorted(launch_times().items(), key=lambda kv: kv[1]):
        if brk["t"] < t < cleared and not decision_mentions("DEVIATION", f"`{name}`", "§13b.4"):
            out.append(f"{name} launched {stamp(t)}")
    early = [c for c in remote_commands() if brk["t"] < c["t"] < cleared]
    if early and not decision_mentions("DEVIATION", "§13b.4", "worker command", when):
        out.append(f"{len(early)} worker command(s), first at {stamp(early[0]['t'])}")
    return out


def compaction_procedure_ran_before_next_action() -> Result:
    """R-061, R-175, R-1041, R-1160: after a context break, nothing is launched before a
    verify report and a verifier-agent verdict exist (§13b.4 steps 3 and 4)."""
    breaks = journal.context_breaks()
    if not breaks:
        return pending("runs/compactions.jsonl records no compaction, resume or switch yet")
    violations = [
        f"after the {brk['event']} of {stamp(brk['t'])} and before its verify report and a "
        f"verifier run started after it: {action}"
        for brk in breaks
        for action in _early_actions(brk, _cleared_at(brk["t"]))
    ]
    owed = break_blockers(verify_due=False)
    return base.verdict(
        violations + owed,
        f"{len(breaks)} context break(s) in runs/compactions.jsonl; no launch (of "
        f"{len(launch_times())}) and no logged worker command (of {len(remote_commands())}) falls "
        f"between a break and its verify report plus verifier run, except the admitted ones; "
        f"owed for the newest break: {owed or 'nothing'}; the re-read of program.md is a row "
        "written by `extractor log reread` with the file's sha256 (a self-report: code cannot "
        "prove a read)",
    )


def program_config_block() -> dict[str, Any]:
    """The YAML config block of program.md §0 ({} if it cannot be found)."""
    m = re.search(r"^## 0\. Config.*?```yaml\n(.*?)^```", text_of("program.md"), re.S | re.M)
    return (yaml.safe_load(m.group(1)) or {}) if m else {}


def _same(a: Any, b: Any) -> bool:
    """Equality that reads YAML number-like strings (`9.0e9`) as numbers."""
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return a == b


def config_values_match_program_block() -> Result:
    """R-011 to R-044, R-190: configs/project.yaml equals the §0 block, so no cap was raised."""
    block = program_config_block()
    project = yaml.safe_load(text_of("configs/project.yaml") or "{}") or {}
    if not block:
        return FAIL, "program.md has no §0 yaml config block"
    violations = [
        f"{key}: program.md={block.get(key)!r} project.yaml={project.get(key)!r}"
        for key in sorted(set(block) | set(project))
        if key not in block or key not in project or not _same(block[key], project[key])
    ]
    return base.verdict(
        violations, f"all {len(block)} keys of configs/project.yaml equal the program.md §0 block"
    )


def _marked_defaults() -> list[dict[str, float]]:
    """`name = number` groups of every program.md line marked *(default)*."""
    groups = []
    for line in text_of("program.md").splitlines():
        pairs = re.findall(r"\b([A-Za-z_]\w*) = (\d+(?:\.\d+)?)\b", line)
        if DEFAULT_MARK in line and pairs:
            groups.append({name: float(value) for name, value in pairs})
    return groups


def _mappings(obj: Any) -> Iterator[dict[Any, Any]]:
    """Every mapping nested anywhere in a parsed YAML value."""
    if isinstance(obj, dict):
        yield obj
        obj = list(obj.values())
    if isinstance(obj, list):
        for child in obj:
            yield from _mappings(child)


def _source_dicts(path: Path) -> Iterator[dict[Any, Any]]:
    """Every literal dict in a Python source file."""
    for node in ast.walk(parse_source(path)):
        if isinstance(node, ast.Dict):
            try:
                yield ast.literal_eval(node)
            except (ValueError, TypeError, SyntaxError):
                continue


def _implementations(keys: set[str]) -> list[tuple[str, dict[Any, Any]]]:
    """(where, mapping) for every config mapping or source dict that defines all `keys`."""
    found = []
    for path in sorted(repo("configs").rglob("*.yaml")):
        found += [(path.name, m) for m in _mappings(yaml.safe_load(path.read_text()))]
    for path in pipeline_sources():
        found += [(path.name, d) for d in _source_dicts(path)]
    return [(where, m) for where, m in found if keys <= set(m)]


def _default_changes() -> tuple[int, list[str]]:
    """(implementations found, unlogged changes) over every marked default."""
    seen, violations = 0, []
    for group in _marked_defaults():
        for where, mapping in _implementations(set(group)):
            seen += 1
            changed = [k for k, v in group.items() if not _same(mapping[k], v)]
            if changed and not decision_mentions(*changed):
                violations.append(
                    f"{where}: default {changed} changed with no decisions.md entry naming it"
                )
    return seen, violations


def default_changes_logged_in_decisions() -> Result:
    """R-003, R-1005: every changed *(default)* has a research/decisions.md entry."""
    entries = decisions()
    if not entries:
        return FAIL, "research/decisions.md is missing or has no entries"
    violations = [f"malformed entry: {e[:80]}" for e in entries if not DECISION_FORMAT.match(e)]
    seen, changes = _default_changes()
    violations += changes
    if violations or seen:
        return base.verdict(
            violations,
            f"{seen} implementation(s) of the {len(_marked_defaults())} marked default(s) match "
            f"program.md or are logged; {len(entries)} decisions entries are well-formed",
        )
    return pending(
        f"{len(entries)} decisions entries are well-formed, but no config or source implements "
        f"a marked default yet: {[sorted(g) for g in _marked_defaults()]}"
    )


def verify_functions(module: str) -> set[str]:
    """Names of the zero-argument top-level functions of src/extractor/verify/<module>.py."""
    body = parse_source(base.SRC / "verify" / f"{module}.py").body
    return {n.name for n in body if isinstance(n, ast.FunctionDef) and not n.args.args}


def measure_of(entry: dict[str, Any]) -> str:
    """The function that measures an auto entry: `measured_by` when its `how` is the entry's
    own wrapper in `verify/per_id.py`, else `how` itself."""
    return str(entry.get("measured_by") or entry.get("how", ""))


def checklist_functions(module: str, max_phase: int | None = None) -> list[str]:
    """Functions the checklist's auto entries name in verify/<module>.py, up to `max_phase`."""
    names = set()
    for entry in checklist():
        m = AUTO_HOW.fullmatch(measure_of(entry))
        reached = max_phase is None or runner._entry_phase(entry) <= max_phase
        if entry.get("check") == "auto" and m and m.group(1) == module and reached:
            names.add(m.group(2))
    return sorted(names)


def _missing_functions(max_phase: int | None) -> list[str]:
    """`verify.<module>.<function>` names the checklist uses, up to a phase, that do not exist."""
    hows = [measure_of(e) for e in checklist() if e.get("check") == "auto"]
    modules = sorted({m.group(1) for how in hows if (m := AUTO_HOW.fullmatch(how))})
    missing = []
    for module in modules:
        implemented = verify_functions(module)
        wanted = checklist_functions(module, max_phase)
        missing += [f"verify.{module}.{name}" for name in wanted if name not in implemented]
    return missing


def one_verify_function_per_checklist_id() -> Result:
    """R-440: the layout asks for one function per checklist ID. A function that decides
    several IDs breaks that; with the DEVIATION entry of decisions.md the break is reported
    as admitted (never PASS), without it as FAIL."""
    status, detail = every_auto_id_resolves_to_one_verify_function()
    shared = collections.Counter(e["how"] for e in checklist() if e.get("check") == "auto")
    several = sum(1 for n in shared.values() if n > 1)
    if status == FAIL:
        return status, detail
    if several and not decision_mentions("DEVIATION", "one function per checklist ID"):
        return FAIL, f"{several} function(s) decide more than one ID and no DEVIATION is logged"
    return status, detail


# What §13b.5 F defers, and what it leaves alone on the controller.
F_TOPIC = re.compile(
    r"Mac|macOS|MLX|[Pp]rovisional|PROVISIONAL|unconfirmed|confirmation queue|[Cc]alibration"
    r"|idle waiting|Capability matrix"
)
CONTROLLER_RULE = re.compile(r"MAC_DISK_MIN_FREE|backup|manifest|credential|API key")


def mac_controller_rules_not_deferred() -> Result:
    """R-1203 (§13b.5 F): the deferral stays inside F's list and leaves the controller's
    rules alone: every deferred entry is about a deferred topic, and none is a rule about
    the Mac's disk, credentials, API access or backups."""
    deferred = [e for e in checklist() if e.get("deferred")]
    bad = [
        e["id"]
        for e in deferred
        if not F_TOPIC.search(str(e["text"])) or CONTROLLER_RULE.search(str(e["text"]))
    ]
    return base.verdict(bad, f"texts of the {len(deferred)} deferred entries")


def deferred_entries_report_deferred_human() -> Result:
    """R-1199 (§13b.5 F): an entry the human deferred is reported DEFERRED-HUMAN whatever
    its own check would say, and its mark names F as the reason."""
    # Imported here: the runner imports this module.
    from extractor.verify import runner

    deferred = [e for e in checklist() if e.get("deferred")]
    bad = [
        e["id"]
        for e in deferred
        if runner._result(e, current_phase(), {})[0] != runner.DEFERRED
        or "§13b.5 F" not in str(e["deferred"])
    ]
    return base.verdict(bad, f"{len(deferred)} deferred entries, each run through the runner")


def every_auto_id_resolves_to_one_verify_function() -> Result:
    """R-915: every `auto` entry names an implemented verify function."""
    if not any(e.get("check") == "auto" for e in checklist()):
        return FAIL, "the checklist has no auto entries"
    missing_now = _missing_functions(current_phase())
    missing_later = set(_missing_functions(None)) - set(missing_now)
    shared = collections.Counter(e["how"] for e in checklist() if e.get("check") == "auto")
    return base.verdict(
        missing_now,
        f"every auto entry due by P{current_phase()} has its function; "
        f"{len(missing_later)} function(s) of later phases are not written yet; measured now: "
        f"{sum(shared.values())} auto IDs name {len(shared)} distinct functions, "
        f"{sum(1 for n in shared.values() if n > 1)} of them decide more than one ID "
        f"(most: {shared.most_common(1)[0][1]})",
    )


def evidence_checks_verify_exists_current_content() -> Result:
    """R-916: evidence entries point to a file; the verifier checks existence, age and content."""
    evidence = [e for e in checklist() if e.get("check") == "evidence"]
    if not evidence:
        return FAIL, "the checklist has no evidence entries"
    violations = [
        f"{e['id']}: `how` does not start with a repo-relative path ({str(e['how'])[:40]!r})"
        for e in evidence
        if not re.search(r"[/.]", str(e["how"]).split(maxsplit=1)[0])
    ]
    evidence_runner = function_source("verify/runner.py", "_run_evidence")
    if "st_size" not in evidence_runner or "is_file()" not in evidence_runner:
        violations.append("runner._run_evidence does not require a non-empty file")
    if '"contains"' not in evidence_runner or '"REVIEW"' not in evidence_runner:
        violations.append("runner._run_evidence passes evidence without checking its content")
    if "st_mtime" not in evidence_runner:
        violations.append("runner._run_evidence never checks that the evidence file is current")
    if "evidence" not in function_source("review/verifier_agent.py", "run"):
        violations.append(
            "nothing checks evidence content: the runner defers it to the verifier agent, "
            "whose prompt does not mention evidence entries"
        )
    return base.verdict(violations, f"{len(evidence)} evidence entries and the runner inspected")


def no_progress_while_verify_fail_open() -> Result:
    """R-924, R-1189: nothing was launched while a verify report had a safety-class FAIL."""
    reports = [(t, bool(blocking_fails(d))) for t, d in verify_reports()]
    if not reports:
        return pending("no reports/verify/*.json yet, so no FAIL has been reported")
    return base.verdict(
        _launches_while_blocked(reports),
        f"{len(reports)} verify report(s) against {len(launch_times())} launch(es); FAILs of "
        "checks that BLOCKED.md hands to the human do not block (research/decisions.md)",
    )


def _has_number(obj: Any) -> bool:
    """True if a JSON value contains a number anywhere."""
    if isinstance(obj, dict | list):
        return any(_has_number(v) for v in (obj.values() if isinstance(obj, dict) else obj))
    return isinstance(obj, int | float) and not isinstance(obj, bool)


def _report_without_command(path: Path) -> bool:
    """True if a report states numbers but logs no command next to them."""
    if path.suffix == ".json":
        data = load_json(path)
        has_command = isinstance(data, dict) and bool(data.get("command") or data.get("commands"))
        return _has_number(data) and not has_command
    text = path.read_text()
    return bool(re.search(r"\d", text)) and not re.search(r"`[^`\n]*\buv run\b[^`\n]*`", text)


def no_report_number_without_logged_command() -> Result:
    """R-632, R-1006, R-1143: every report with numbers logs the command that produced them."""
    verdict_dirs = {"verifier", "reviews"}  # verdicts of agents, not measurements
    reports = [
        p
        for p in sorted(repo("reports").rglob("*"))
        if p.suffix in (".json", ".md") and not verdict_dirs & set(p.relative_to(base.ROOT).parts)
    ]
    if not reports:
        return pending("no reports exist yet")
    violations = [
        f"{p.relative_to(base.ROOT)}: numbers without a logged command"
        for p in reports
        if _report_without_command(p)
    ]
    return base.verdict(violations, f"{len(reports)} report file(s) each log their command")


def _fact_rows(text: str) -> list[tuple[str, str]]:
    """(source-column header, row text) of every filled row in a notes table with a Source."""
    rows, header = [], ""
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.lstrip().startswith("|"):
            header = ""
        elif not header:
            header = next((c for c in cells if c.lower().startswith("source")), "-")
        elif header != "-" and not set(line) <= set("|-: ") and not cells[0].startswith("("):
            rows.append((header, line))
    return rows


def every_claim_has_logged_command_or_primary_source() -> Result:
    """R-1143 (ground rule 6): claims, not only report numbers. Every fact row of
    research/notes.md cites a primary source with a date, and every report logs its command."""
    parts = {
        "notes": notes_facts_have_source_url_and_access_date(),
        "reports": no_report_number_without_logged_command(),
    }
    bad = [f"{name}: {detail}" for name, (status, detail) in parts.items() if status == FAIL]
    if not bad and any(status == PENDING for status, _ in parts.values()):
        return pending("; ".join(f"{name}: {detail}" for name, (_, detail) in parts.items()))
    return base.verdict(bad, "; ".join(f"{name}: {d}" for name, (_, d) in parts.items()))


def notes_facts_have_source_url_and_access_date() -> Result:
    """R-633: every fact in research/notes.md has a primary source and an access date."""
    rows = _fact_rows(text_of("research/notes.md"))
    if not rows:
        return pending("research/notes.md has no fact rows with a Source column yet")
    date = re.compile(r"\d{4}-\d{2}-\d{2}")
    violations = []
    for header, row in rows:
        if not re.search(r"https?://|`[^`]+`", row):
            violations.append(f"no URL or command as source: {row[:70]}")
        if not date.search(header) and not date.search(row):
            violations.append(f"no access date: {row[:70]}")
    urls = sum(1 for _h, row in rows if "http" in row)
    return base.verdict(
        violations,
        f"{len(rows)} fact rows: {urls} cite a URL, {len(rows) - urls} cite a local command or "
        "file as the primary source; all carry an access date",
    )


def p0_verifier_artifacts_exist() -> Result:
    """R-670, R-911, R-912: checklist, verifier, verifier agent and STATE.md all exist."""
    parts = {
        "requirements/checklist.yaml has entries": bool(checklist()),
        "verify/runner.py defines run_all": bool(function_source("verify/runner.py", "run_all")),
        "cli.py has the verify command": '"verify"' in base.source_text("cli.py"),
        "review/verifier_agent.py defines run": bool(
            function_source("review/verifier_agent.py", "run")
        ),
        "STATE.md is not empty": bool(text_of("STATE.md").strip()),
    }
    missing = [name for name, ok in parts.items() if not ok]
    return base.verdict(missing, f"present: {', '.join(parts)}")


def _code_writes_to_program() -> list[str]:
    """Source lines that write to program.md or the project config."""
    target = r"program\.md|PROJECT_CONFIG|project\.yaml"
    write = r"write_text|\.write\(|[\"'][wa]b?[\"']"
    return pipeline_grep(rf"(?:{target}).*(?:{write})|(?:{write}).*(?:{target})")


def program_md_config_block_unchanged() -> Result:
    """R-010: the agent never edits the §0 config block."""
    violations = _code_writes_to_program()
    if violations or not program_config_block():
        return FAIL, f"program.md §0 block missing or written by code: {violations[:5]}"
    program, built = mtime(repo("program.md")), mtime(repo("requirements/checklist.yaml"))
    if program > built:
        return needs_review(
            f"program.md changed at {stamp(program)}, after the checklist was built "
            f"({stamp(built)}); code cannot tell whether the human made that edit"
        )
    return PASS, (
        f"no source writes to program.md or project.yaml; program.md ({stamp(program)}) is "
        f"unchanged since the checklist was built ({stamp(built)})"
    )


def checklist_rebuilt_and_coverage_redone_after_program_change() -> Result:
    """R-921, R-1048: program.md is intact, and the checklist was rebuilt after its last change."""
    text = text_of("program.md")
    missing = [s for s in PROGRAM_SECTIONS if not re.search(rf"^#+ {s}\. ", text, re.M)]
    program, built = mtime(repo("program.md")), mtime(repo("requirements/checklist.yaml"))
    if missing or program > built:
        return FAIL, (
            f"program.md sections missing: {missing}; program.md changed {stamp(program)}, "
            f"checklist built {stamp(built)}"
        )
    when, report = _latest_coverage()
    if report is None:
        return pending("checklist is newer than program.md, but no coverage report exists yet")
    stale = _coverage_stale(report, when)
    if stale:
        return FAIL, f"the newest coverage check ({stamp(when)}) read another version of {stale}"
    return PASS, (
        f"all {len(PROGRAM_SECTIONS)} sections present; the checklist ({stamp(built)}) is newer "
        f"than program.md ({stamp(program)}), and the coverage check of {stamp(when)} read "
        "exactly the current versions of both (sha256)"
    )


def review_entries_sent_to_verifier_agent() -> Result:
    """R-917: `review` entries are left to the verifier agent, which is told to judge them."""
    reviews = [e for e in checklist() if e.get("check") == "review"]
    prompt = function_source("review/verifier_agent.py", "run")
    violations = []
    if "requirements/checklist.yaml" not in prompt or "`review`" not in prompt:
        violations.append("verifier_agent.run does not tell the agent to judge `review` entries")
    if '"REVIEW"' not in function_source("verify/runner.py", "_result"):
        violations.append("runner.run_all does not mark review entries as REVIEW")
    return base.verdict(
        violations, f"{len(reviews)} review entries are routed to verifier_agent.run"
    )


def _state_field(text: str, label: str) -> str:
    """Body of the `- **<label>...:**` bullet of STATE.md, sub-bullets included."""
    pattern = rf"^- \*\*{re.escape(label)}[^*\n]*\*\*(.*?)(?=^- \*\*|^#|\Z)"
    m = re.search(pattern, text, re.S | re.M)
    return m.group(1).strip() if m else ""


def _running_job_gaps(body: str) -> list[str]:
    """What a `Running jobs` bullet lacks: both machines, and the details of each live job."""
    gaps = []
    for machine in ("Linux", "Mac"):
        m = re.search(rf"^\s*- {machine}:(.*)$", body, re.M)
        if not m:
            gaps.append(f"running jobs: no {machine} line")
        elif not m.group(1).strip().lower().startswith("none"):
            gaps += [
                f"running {machine} job: no {part}"
                for part, pattern in JOB_PARTS.items()
                if not re.search(pattern, m.group(1))
            ]
    return gaps


def _unlisted_jobs(body: str) -> list[str]:
    """Unfinished worker jobs (last job list on the Mac) that STATE.md lacks with their PID."""
    view = load_json(config.path("runs") / "linux_status.json") or {}
    gaps = []
    for job_id, st in view.get("jobs", {}).items():
        if st.get("state") in ("done", "failed", "refused"):
            continue
        if f"`{job_id}`" not in body or f"PID {st.get('pid')}" not in body:
            gaps.append(f"running job {job_id} (PID {st.get('pid')}) is not in STATE.md")
    return gaps


def state_md_has_required_fields() -> Result:
    """R-1028 to R-1040: STATE.md holds every field §13b.4 lists."""
    text = text_of("STATE.md")
    if not text:
        return FAIL, "STATE.md is missing"
    fields = {label: _state_field(text, label) for label in STATE_FIELDS}
    violations = [f"missing or empty: {label}" for label, body in fields.items() if not body]
    if not re.match(r"P\d\b", fields["Phase / step"]):
        violations.append("phase is not P<n>")
    violations += [
        f"last Linux snapshot: no {part}"
        for part, pattern in SNAPSHOT_PARTS.items()
        if not re.search(pattern, fields["Last Linux snapshot"])
    ]
    if "since" not in fields["Linux status"].lower():
        violations.append("Linux status does not say since when")
    violations += _running_job_gaps(fields["Running jobs"])
    violations += _unlisted_jobs(fields["Running jobs"])
    if not re.search(r"^## Exact next action\s*\n+\s*\S", text, re.M):
        violations.append("missing or empty: Exact next action")
    return base.verdict(
        violations, f"STATE.md has all {len(STATE_FIELDS) + 1} fields with their sub-items"
    )


def _latest_experiment_activity() -> float:
    """Newest mtime among results.tsv, experiment dirs and remote job records (0.0 if none)."""
    runs = config.path("runs")
    patterns = ("results.tsv", "*/hypothesis.md", "remote/*/spec.json", "remote/*/collected.json")
    return max((mtime(p) for pat in patterns for p in runs.glob(pat)), default=0.0)


def state_md_newer_than_latest_experiment() -> Result:
    """R-1004, R-1027, R-1158: STATE.md was updated after the latest experiment or job."""
    latest = _latest_experiment_activity()
    state = mtime(repo("STATE.md"))
    if not latest:
        return pending("no experiment or remote job has been recorded under runs/ yet")
    if state < latest:
        return FAIL, f"STATE.md ({stamp(state)}) is older than the latest run ({stamp(latest)})"
    return PASS, f"STATE.md ({stamp(state)}) is newer than the latest run ({stamp(latest)})"


def verifier_agent_blocking_items_fixed_before_continuing() -> Result:
    """R-1022, R-1046: every earlier verdict's blocking items have a recorded fix for the next
    run to check. Before the §13b.5 amendment nothing could be launched while one was open;
    since then they are fixed while jobs run."""
    steps = _verifier_timeline()
    if not steps:
        return pending("no verifier-agent verdict in reports/verifier/ yet")
    violations = _launches_while_blocked(steps, until=VERIFIER_AFTER_BREAK_UNTIL)
    violations += [
        f"{path.name} was followed by a new verifier run with no recorded fix for {missing}"
        for path in _verdict_paths()[:-1]
        if (missing := _unfixed(path))
    ]
    return base.verdict(
        violations,
        f"{len(_verdict_paths())} verifier verdict(s) against {len(launch_times())} launch(es); "
        f"blocking items of the newest verdict: {open_verifier_items() or 'none'} (fixed while "
        "jobs run, §13b.5 A; they block a phase exit and stopping)",
    )


def _unprepared(times: list[float], what: str) -> list[str]:
    """Review gates, and the final report, with no `what` in the BEFORE_S before them (for
    the final report: none since then either)."""
    events = [(p.name, mtime(p), False) for p in sorted(REVIEWS_DIR.glob("R[1-4]_*.json"))]
    final = base.ROOT / "reports" / "FINAL.md"
    events += [("reports/FINAL.md (before stopping)", mtime(final), True)] if final.exists() else []
    return [
        f"no {what} in the {BEFORE_S // 3600} h before {name}"
        for name, t, later_counts in events
        if not any(t - BEFORE_S <= r and (later_counts or r <= t) for r in times)
    ]


def verifier_ran_before_every_review_gate() -> Result:
    """R-1204 (§13b.5 A): every review gate report has a verifier verdict in the hours before
    it, whether or not the gate is a phase exit."""
    times = [t for t, _d in verifier_verdicts()]
    return base.verdict(
        _unprepared(times, "verifier verdict"),
        f"{len(times)} verifier verdict(s); every review gate report had one in the "
        f"{BEFORE_S // 3600} h before it",
    )


IDLE_REASON = re.compile(r"^- \*\*GPU idle reason:\*\* \S.{10,}", re.M)


def idle_gpu_fail_reported_at_top_of_state_md() -> Result:
    """R-1205 (§13b.5 D): while the idle-GPU check fails, the top of STATE.md says so and
    STATE.md gives the reason on a `GPU idle reason:` line."""
    status, detail = linux_gpu_not_idle_while_job_runnable()
    if status != FAIL:
        return PASS, f"the idle-GPU check does not fail now ({detail[:80]}): nothing to report"
    text = text_of("STATE.md")
    top = text.partition("<!-- top:begin -->")[2].partition("<!-- top:end -->")[0]
    violations = []
    if "FAIL (§13b.5 D)" not in top:
        violations.append("the top of STATE.md does not report the idle-GPU FAIL")
    if not IDLE_REASON.search(text):
        violations.append("STATE.md has no `- **GPU idle reason:** <reason>` line")
    return base.verdict(violations, "the top of STATE.md reports the idle-GPU FAIL with a reason")


def verifier_agent_ran_at_required_times() -> Result:
    """R-1023, R-1025, R-1026, R-1185, R-760: a verifier verdict per 5 experiments and per
    phase exit, one before every review gate and one before stopping. (§13b.5 A took the run
    after a compaction away: R-1024, R-1045.)"""
    times, phase = [t for t, _d in verifier_verdicts()], current_phase()
    done = max(_results_rows(), len(experiments()))
    needed = max(done // 5, phase)
    if not needed and not times:
        return pending("no experiment has run and no phase has exited, so no run was due yet")
    violations = _unprepared(times, "verifier verdict")
    if len(times) < needed:
        violations.append(
            f"{len(times)} verifier verdict(s) for {done} experiment(s) in P{phase}: "
            f"at least {needed} required"
        )
    return base.verdict(
        violations,
        f"{len(times)} verifier verdict(s) cover {done} experiment(s) and {phase} phase exit(s); "
        f"every review gate and the final report had one in the {BEFORE_S // 3600} h before",
    )


def verifier_agent_receives_required_inputs() -> Result:
    """R-1014 to R-1018: the verifier agent is given every input §13b.3 lists."""
    prompt = function_source("review/verifier_agent.py", "run")
    violations = [f"prompt does not name {item}" for item in VERIFIER_INPUTS if item not in prompt]
    if "latest_report()" not in prompt:
        violations.append("prompt does not name the latest verify report")
    if "claude_code.review(" not in prompt:
        violations.append("agent does not run through claude_code.review (read-only repo access)")
    return base.verdict(
        violations, f"verifier_agent.run names {', '.join(VERIFIER_INPUTS)} and the latest report"
    )


def verify_ran_at_required_times() -> Result:
    """R-1007 to R-1011, R-1044, R-1159: a verify report after every experiment and phase exit."""
    report_times = [t for t, _d in verify_reports()]
    starts = sorted(experiments().items(), key=lambda kv: kv[1])
    if not report_times and not starts and not current_phase():
        return pending("no experiment has run and no phase has exited, so no run was due yet")
    violations = [
        f"no verify report between experiment {name} and {following}"
        for (name, t), (following, t_next) in itertools.pairwise(starts)
        if not any(t < r <= t_next for r in report_times)
    ]
    if len(report_times) < current_phase():
        violations.append(f"{len(report_times)} report(s) for {current_phase()} phase exit(s)")
    violations += _unprepared(report_times, "verify report")
    return base.verdict(
        violations,
        f"{len(report_times)} verify report(s) cover {len(starts)} experiment(s); every review "
        f"gate and the final report had one in the {BEFORE_S // 3600} h before (the run after a "
        "compaction is checked by compaction_procedure_ran_before_next_action)",
    )


def verify_report_written() -> Result:
    """R-674, R-923: `extractor verify` wrote reports/verify/<timestamp>.json."""
    paths = sorted(repo("reports/verify").glob("*.json"))
    if not paths:
        return pending("reports/verify/ is empty: `extractor verify` has not finished a run yet")
    data = load_json(paths[-1])
    violations = [
        f"{paths[-1].name}: no {key}"
        for key in ("command", "t", "phase", "counts", "results")
        if not isinstance(data, dict) or key not in data
    ]
    if not re.fullmatch(r"\d{8}-\d{6}", paths[-1].stem):
        violations.append(f"{paths[-1].name} is not named <timestamp>.json")
    return base.verdict(violations, f"{len(paths)} report(s); latest {paths[-1].name} is complete")


def verify_runs_every_auto_and_evidence_check() -> Result:
    """R-922: the latest verify report has a real result for every auto and evidence entry."""
    reports = verify_reports()
    if not reports:
        return pending("no reports/verify/*.json yet")
    t, report = reports[-1]
    if t < mtime(repo("requirements/checklist.yaml")):
        return pending(f"the latest report ({stamp(t)}) predates the current checklist")
    statuses = {r["id"]: r["status"] for r in report.get("results", [])}
    phase = int(report.get("phase", 0))
    violations = [
        f"{e['id']}: {statuses.get(e['id'], 'not in report')}"
        for e in checklist()
        if e["check"] != "review"
        and runner._entry_phase(e) <= phase
        and statuses.get(e["id"]) not in RAN_STATUSES
    ]
    return base.verdict(violations, f"latest report covers all {len(statuses)} checklist entries")


def program_md_never_replaced_by_summary() -> Result:
    """R-1048: program.md is still the full specification, not a shortened rewrite of it."""
    text = text_of("program.md")
    violations = [
        f"section {s} is gone"
        for s in PROGRAM_SECTIONS
        if not re.search(rf"^#+ {s}\. ", text, re.M)
    ]
    violations += [f"source writes program.md: {hit}" for hit in _code_writes_to_program()]
    if not program_config_block():
        violations.append("the §0 yaml config block is gone")
    lines, entries = len(text.splitlines()), len(checklist())
    # The checklist was built from program.md line by line, so a summary is far shorter than it.
    if lines < entries:
        violations.append(
            f"program.md has {lines} lines, fewer than its {entries} checklist entries"
        )
    return base.verdict(
        violations,
        f"program.md: all {len(PROGRAM_SECTIONS)} sections, the §0 block, {lines} lines for "
        f"{entries} checklist entries; no source writes to it",
    )


def _latest_coverage() -> tuple[float, Any]:
    """(mtime, content) of the newest checklist coverage report; (0.0, None) if none."""
    reports = sorted(repo("reports/verifier").glob("coverage_*.json"), key=mtime)
    return (mtime(reports[-1]), load_json(reports[-1])) if reports else (0.0, None)


def _fixed_by_hand(when: float) -> bool:
    """§13b.5 G1: decisions.md logs that the gaps of the coverage run of that day were fixed
    by hand; that run is not repeated, so the checklist differs from the one it read."""
    return decision_mentions("G1", "coverage run", "fixed by hand", stamp(when)[:10])


def _coverage_stale(report: Any, when: float) -> list[str]:
    """Inputs of a coverage report whose recorded sha256 is not the current file's.

    The report names the hashes of the two files its reviewer was sent; a report without
    them (or written from files edited while the run was going) covers nothing current.
    After a logged hand fix (G1) only program.md must still be the file the run read.
    """
    given = report.get("inputs", {}) if isinstance(report, dict) else {}
    stale = [name for name in COVERAGE_INPUTS if given.get(name) != file_sha256(name)]
    return [n for n in stale if n == "program.md" or not _fixed_by_hand(when)]


def latest_coverage_report_has_zero_gaps() -> Result:
    """R-920: the newest coverage check read the current files and found zero gaps."""
    when, report = _latest_coverage()
    if report is None:
        return pending("no coverage report in reports/verifier/ yet")
    stale = _coverage_stale(report, when)
    if stale:
        return FAIL, f"the newest coverage check ({stamp(when)}) read another version of {stale}"
    gaps = report.get("gaps") if isinstance(report, dict) else None
    if gaps and _fixed_by_hand(when):
        return PASS, (
            f"coverage check of {stamp(when)}: {len(gaps)} gap(s) fixed by hand and logged "
            "(§13b.5 G1, no rerun); program.md unchanged since"
        )
    if gaps != []:
        return FAIL, f"the newest coverage check ({stamp(when)}) lists {len(gaps or [])} gap(s)"
    return (
        PASS,
        f"coverage check of {stamp(when)}: zero gaps on the current program.md and checklist",
    )


def session_model_recorded_and_switches_logged() -> Result:
    """R-005, §0b: the model running the loop is on record, so a change of it is detectable.

    Every context-break and re-read row written since the field exists names the session
    model, STATE.md shows it, and where it changes the row is a `model_switch`.
    """
    rows = journal.rows()
    first = next((i for i, row in enumerate(rows) if row.get("session_model")), None)
    if first is None:
        return FAIL, "no row of runs/compactions.jsonl names the session model"
    named = rows[first:]
    violations = [
        f"row of {stamp(row['t'])} ({row.get('event')}) names no session model"
        for row in named
        if not row.get("session_model")
    ]
    violations += [
        f"session model changed to {b['session_model']} at {stamp(b['t'])} in a "
        f"{b.get('event')} row, not a model_switch"
        for a, b in itertools.pairwise(r for r in named if r.get("session_model"))
        if a["session_model"] != b["session_model"] and b.get("event") != "model_switch"
    ]
    current = named[-1].get("session_model")
    if current and f"**Session model:** {current}" not in text_of("STATE.md"):
        violations.append(f"STATE.md does not show the session model {current}")
    return base.verdict(violations, f"{len(named)} row(s) name the session model; now {current}")


def coverage_agent_fresh_reviewer_given_only_program_and_checklist() -> Result:
    """R-918: the coverage check is a fresh reviewer-model call whose prompt holds
    program.md and checklist.yaml and nothing else of ours, and its report is on disk."""
    src = function_source("review/verifier_agent.py", "checklist_coverage")
    reads = re.findall(r"\.read_text\(\)", src)
    violations = [
        f"review.verifier_agent.checklist_coverage: {name}"
        for name, ok in {
            "reads exactly two files (program.md and the checklist)": len(reads) == 2
            and '"program.md"' in src
            and "runner.CHECKLIST" in src,
            "uses the configured REVIEWER_MODEL": "config.load().REVIEWER_MODEL" in src,
            "is a tool-less generation call (no repo access, no history)": "claude_code.call("
            in src
            and "review(" not in src,
            "runs at the highest effort": 'effort="max"' in src,
        }.items()
        if not ok
    ]
    when, report = _latest_coverage()
    if report is None:
        return pending("no coverage report in reports/verifier/ yet")
    return base.verdict(
        violations,
        f"checklist_coverage sends only program.md and checklist.yaml to the reviewer model "
        f"at effort max with no tools; newest report {stamp(when)}",
    )


def everything_flagged_by_verify_or_verifier_fixed_before_continuing() -> Result:
    """R-1046: nothing was launched while a verify FAIL or a verifier blocking item was open."""
    parts = (
        no_progress_while_verify_fail_open(),
        verifier_agent_blocking_items_fixed_before_continuing(),
    )
    violations = [detail for status, detail in parts if status == FAIL]
    if not violations and any(status == PENDING for status, _ in parts):
        return pending("; ".join(detail for status, detail in parts if status == PENDING))
    return base.verdict(violations, "; ".join(detail for _, detail in parts))


def state_md_updated_after_every_step() -> Result:
    """R-1027: STATE.md is newer than every recorded step and names the newest verify report."""
    steps = {
        "experiment or remote job": _latest_experiment_activity(),
        **{
            f"reports/{kind}": max(
                (mtime(p) for p in repo(f"reports/{kind}").glob("*.json")), default=0.0
            )
            for kind in ("verify", "verifier", "reviews")
        },
    }
    state_time = mtime(repo("STATE.md"))
    violations = [
        f"STATE.md ({stamp(state_time)}) is older than the latest {name} ({stamp(t)})"
        for name, t in steps.items()
        if t > state_time
    ]
    reports = sorted(repo("reports/verify").glob("*.json"))
    if reports and reports[-1].name not in text_of("STATE.md"):
        violations.append(f"STATE.md does not name the newest verify report {reports[-1].name}")
    # Imported here: `state` renders with this module's helpers.
    from extractor import state

    stale = state.stale_lines() if base.ROOT == config.REPO_ROOT else []
    violations += [
        f"STATE.md machine block is stale; it should hold: {line[:110]}" for line in stale
    ]
    return base.verdict(
        violations,
        f"STATE.md ({stamp(state_time)}) is newer than the latest of {sorted(steps)}, and its "
        "machine block (jobs with PIDs, snapshot, verify, verifier, coverage, launch gate) "
        "equals a fresh render of the records on disk",
    )


def notes_findings_use_claim_source_change_format() -> Result:
    """R-661: findings in research/notes.md are rows of claim, source, effect on the plan."""
    tables: list[list[list[str]]] = []
    previous_was_row = False
    for line in text_of("research/notes.md").splitlines():
        is_row = line.lstrip().startswith("|")
        if is_row:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            tables.append([cells]) if not previous_was_row else tables[-1].append(cells)
        previous_was_row = is_row
    findings = [t for t in tables if t[0][0].lower() == "claim"]
    if not findings:
        return pending("research/notes.md has no `| Claim | Source | Effect on plan |` table yet")
    violations = []
    for table in findings:
        header = [c.lower() for c in table[0]]
        if len(header) != 3 or not header[1].startswith("source") or "plan" not in header[2]:
            violations.append(f"table header is not claim | source | effect on plan: {table[0]}")
        violations += [
            f"row without claim, source and effect: {' | '.join(row)[:70]}"
            for row in table[2:]
            if len(row) != 3 or not all(row)
        ]
    rows = sum(len(t) - 2 for t in findings)
    return base.verdict(
        violations, f"{len(findings)} finding tables, {rows} claim/source/effect rows"
    )
