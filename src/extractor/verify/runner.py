"""`extractor verify` (§13b.2): run every auto and evidence check in the requirements checklist.

A check function lives in `extractor/verify/<module>.py`, takes no arguments, and returns
`(status, detail)` with status one of PASS, FAIL, PENDING, PENDING-REFERENCE.
Every implemented check runs in every phase: a check decides from the activity it finds
(jobs, runs, files) whether its rule applies yet, never from the phase label. The `phase`
of an entry only says from when a missing function or a missing evidence file blocks:
before that phase it is PENDING, from that phase on NOT_IMPLEMENTED or FAIL.
A PASS that rests on a violation admitted in decisions.md is reported as VIOLATED_ADMITTED.
An evidence entry is PASS only if its file holds every `contains` pattern of the entry;
without patterns it is REVIEW, because only the verifier agent can judge its content.
An entry the human deferred (`deferred:` in the checklist, program.md §13b.5 F) is reported
as DEFERRED-HUMAN: its check does not run, and it is never PASS and never FAIL.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from extractor import config
from extractor.verify import base

CHECKLIST = config.REPO_ROOT / "requirements" / "checklist.yaml"
STATE = config.REPO_ROOT / "STATE.md"
AMENDMENTS = re.compile(r"(?s)### 13b\.5 Human amendment.*?\n---\n")
DEFERRED = "DEFERRED-HUMAN"
BLOCKING = ("FAIL", "NOT_IMPLEMENTED")
MISSING_EVIDENCE = "missing evidence"
INCOMPLETE_EVIDENCE = "incomplete evidence"
DUE_AT_EXIT = "due before leaving"
PHASE_PATTERN = re.compile(r"\*\*Phase[^:]*:\*\*\s*P(\d)")


def current_phase() -> int:
    """Phase number from the `**Phase / step:** P<n>` line of STATE.md (0 if absent)."""
    if not STATE.exists():
        return 0
    m = PHASE_PATTERN.search(STATE.read_text())
    return int(m.group(1)) if m else 0


def load_checklist() -> list[dict[str, Any]]:
    """Every entry of `requirements/checklist.yaml`."""
    return yaml.safe_load(CHECKLIST.read_text())


def _program() -> Path:
    return config.REPO_ROOT / "program.md"


def _substance_file() -> Path:
    return config.REPO_ROOT / "requirements" / "program_substance.json"


def _substance_sha() -> str:
    """Hash of program.md without the §13b.5 amendment block."""
    return hashlib.sha256(AMENDMENTS.sub("", _program().read_text(), count=1).encode()).hexdigest()


def note_substance() -> None:
    """Record when program.md last changed outside the §13b.5 amendment block."""
    seen = json.loads(_substance_file().read_text()) if _substance_file().exists() else None
    if seen is None or seen["sha256"] != _substance_sha():
        # ponytail: the first sighting counts as "no change" (t = 0); every evidence file was
        # fresh against program.md in the last verify report before the first amendment.
        t = 0.0 if seen is None else _program().stat().st_mtime
        _substance_file().write_text(json.dumps({"sha256": _substance_sha(), "t": t}))


def substance_time() -> float:
    """What evidence must be newer than: the last change of program.md outside the §13b.5
    amendment block (E: an amendment there is an edit to §13b only). Unknown text counts
    as changed now."""
    seen = json.loads(_substance_file().read_text()) if _substance_file().exists() else {}
    return seen["t"] if seen.get("sha256") == _substance_sha() else _program().stat().st_mtime


def _entry_phase(entry: dict[str, Any]) -> int:
    m = re.match(r"P(\d)", str(entry.get("phase", "P0")))
    return int(m.group(1)) if m else 0


def _run_auto(how: str) -> tuple[str, str]:
    parts = how.split(".")
    if len(parts) != 3 or parts[0] != "verify":
        return "NOT_IMPLEMENTED", f"bad check name: {how}"
    try:
        func = getattr(importlib.import_module(f"extractor.verify.{parts[1]}"), parts[2])
    except (ImportError, AttributeError):
        return "NOT_IMPLEMENTED", how
    base.take_admitted()
    try:
        status, detail = func()
    except Exception as exc:
        return "FAIL", f"check raised {exc!r}"
    admitted = base.take_admitted()
    if admitted and status == base.PASS:
        return base.ADMITTED, f"admitted in decisions.md: {admitted}; otherwise: {detail}"[:2000]
    return status, str(detail)[:2000]


def _run_evidence(entry: dict[str, Any]) -> tuple[str, str]:
    """Evidence = a repo-relative path (the first token of `how`; a trailing `/` means the
    files below it). It must exist, be non-empty, be newer than program.md's last change
    of substance, and hold every regex in the entry's `contains` list. A directory by itself
    is never evidence."""
    rel = entry["how"].split(maxsplit=1)[0].strip("`'\",;:")
    pattern = f"{rel}**/*" if rel.endswith("/") else rel
    matches = [p for p in config.REPO_ROOT.glob(pattern) if p.is_file() and p.stat().st_size > 0]
    if not matches:
        return "FAIL", f"{MISSING_EVIDENCE}: {rel}"
    newest = max(p.stat().st_mtime for p in matches)
    if newest < substance_time():
        return "FAIL", f"stale evidence: {rel} is older than program.md"
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(newest))
    found = f"{rel}: {len(matches)} file(s), newest {stamp}"
    wanted = entry.get("contains") or []
    if not wanted:
        return "REVIEW", f"{found}; no `contains` pattern, so the verifier agent judges the content"
    text = "\n".join(p.read_text(errors="replace") for p in matches)
    absent = [w for w in wanted if not re.search(w, text, re.IGNORECASE | re.DOTALL)]
    if absent:
        return "FAIL", f"{INCOMPLETE_EVIDENCE}: {found}; missing: {absent}"
    return "PASS", f"{found}; holds all {len(wanted)} required pattern(s)"


def _result(
    entry: dict[str, Any], phase: int, cache: dict[str, tuple[str, str]]
) -> tuple[str, str]:
    if entry.get("deferred"):
        return DEFERRED, str(entry["deferred"])
    check = entry["check"]
    if check == "review":
        return "REVIEW", "judged by the fresh-context verifier agent (§13b.3)"
    key = f"{check}:{entry['how']}:{entry.get('contains')}"
    if key not in cache:
        cache[key] = _run_auto(entry["how"]) if check == "auto" else _run_evidence(entry)
    status, detail = cache[key]
    not_yet = status == "NOT_IMPLEMENTED" or detail.startswith(MISSING_EVIDENCE)
    if not_yet and _entry_phase(entry) > phase:
        return "PENDING", f"applies from {entry.get('phase')} (now P{phase}): {detail}"
    # A deliverable of the current phase is due when the phase ends. Until then it is listed
    # as due, not failed; once STATE.md names a later phase the same gap is a FAIL.
    unfinished = detail.startswith((MISSING_EVIDENCE, INCOMPLETE_EVIDENCE))
    if check == "evidence" and unfinished and _entry_phase(entry) >= phase:
        return "PENDING", f"{DUE_AT_EXIT} P{_entry_phase(entry)}: {detail}"
    return status, detail


def run_all(write: bool = True) -> dict[str, Any]:
    """Run the checklist; write reports/verify/<timestamp>.json; return the summary.

    `write=False` (reviewers, who must not change the repo) only returns the report.
    """
    # The report is stamped with its start: a file edited while the checks run is then newer
    # than the report, and the launch gate asks for another run (job `...101211` got through
    # on a report whose ruff result changed mid-run).
    started = time.time()
    phase = current_phase()
    base.WRITE_EVIDENCE = write
    if write:
        note_substance()
    cache: dict[str, tuple[str, str]] = {}
    results = []
    due = []
    for entry in load_checklist():
        status, detail = _result(entry, phase, cache)
        results.append(
            {"id": entry["id"], "check": entry["check"], "status": status, "detail": detail}
        )
        # Due before the phase can be left: its unfinished evidence, and every check tagged
        # for this phase (`when: [p<n>, ...]`) that has nothing to inspect yet.
        tagged = f"p{phase}" in entry.get("when", []) and _entry_phase(entry) <= phase
        if status == "PENDING" and (detail.startswith(DUE_AT_EXIT) or tagged):
            due.append(entry["id"])
    counts = dict(Counter(r["status"] for r in results))
    report = {
        "command": "uv run extractor verify",
        "t": started,
        "phase": phase,
        "counts": counts,
        "fails": [r for r in results if r["status"] in BLOCKING],
        "admitted": [r for r in results if r["status"] == base.ADMITTED],
        "deferred": [r["id"] for r in results if r["status"] == DEFERRED],
        "due_at_phase_exit": due,
        "results": results,
    }
    if not write:
        return {**report, "path": None}
    out_dir = config.REPO_ROOT / "reports" / "verify"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1))
    return {**report, "path": path.relative_to(config.REPO_ROOT)}


def latest_report() -> Path | None:
    """Path of the newest `reports/verify/*.json`, or None."""
    reports = sorted((config.REPO_ROOT / "reports" / "verify").glob("*.json"))
    return reports[-1] if reports else None
