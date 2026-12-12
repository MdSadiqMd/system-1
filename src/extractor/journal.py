"""Append-only project logs stamped from the system clock (§13b).

`research/decisions.md` is the audit trail, so its timestamps are never typed by hand.
`runs/compactions.jsonl` records every context compaction, resume and model switch, which is
what the launch gate and `extractor verify` compare verify reports and verifier verdicts with.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from extractor import config

DECISIONS = config.REPO_ROOT / "research" / "decisions.md"
EVENTS = ("compaction", "resume", "model_switch", "machine_change")
REREAD = "reread"
# A run name reads a test split if it is a SOB text-test run or names a `test` pool or split.
# SOB image and audio are validation for every candidate (human, 2026-12-09, §13b.5 J addendum):
# their runs are not test reads; only SOB text test (`sob-e2e-<model>`) and `*test*` names are.
TEST_SPLIT_NAME = re.compile(r"sob-e2e-(?!image-|audio-)|(^|[-_.])test([-_.]|$)")


def compactions_path() -> Path:
    """The machine-readable log of context breaks."""
    return config.path("runs") / "compactions.jsonl"


def decide(scope: str, decision: str, why: str = "") -> str:
    """Append one `time | scope | decision | why` entry to research/decisions.md."""
    if "\n" in scope + decision + why:
        raise ValueError("a decisions.md entry is one line")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    line = f"- {stamp} | {scope} | {decision}" + (f" | {why}" if why else "")
    with DECISIONS.open("a") as f:
        f.write(line + "\n")
    return line


def _append(row: dict[str, Any]) -> dict[str, Any]:
    path = compactions_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def context_break(event: str, session_model: str, note: str = "") -> dict[str, Any]:
    """Record a compaction, resume, model switch or machine change (§13b.4 starts here).

    `session_model` is the model running the loop: §0b treats a change of it as a break.
    """
    if event not in EVENTS:
        raise ValueError(f"event must be one of {EVENTS}")
    return _append({"t": time.time(), "event": event, "session_model": session_model, "note": note})


def reread(session_model: str) -> dict[str, Any]:
    """Record that program.md was re-read in full (§13b.4 step 1), with the file's hash."""
    text = (config.REPO_ROOT / "program.md").read_bytes()
    return _append(
        {
            "t": time.time(),
            "event": REREAD,
            "session_model": session_model,
            "program_sha256": hashlib.sha256(text).hexdigest(),
            "program_lines": len(text.splitlines()),
        }
    )


def rows() -> list[dict[str, Any]]:
    """Every row of the log (context breaks and re-read records), oldest first."""
    path = compactions_path()
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def context_breaks() -> list[dict[str, Any]]:
    """Every recorded context break, oldest first."""
    return [row for row in rows() if row.get("event") in EVENTS]


def session_model() -> str | None:
    """The session model named by the newest row that names one."""
    named = [row["session_model"] for row in rows() if row.get("session_model")]
    return named[-1] if named else None


def test_reads_path() -> Path:
    return config.path("runs") / "test_reads.jsonl"


def log_test_read(name: str, purpose: str, **extra: str) -> bool:
    """Append a row to runs/test_reads.jsonl if run `name` reads a test split (§13b.2, R-957).
    `extra` fields (e.g. the incumbent at read time) go into the row."""
    if not TEST_SPLIT_NAME.search(name):
        return False
    path = test_reads_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps({"t": time.time(), "name": name, "purpose": purpose, **extra}) + "\n")
    return True
