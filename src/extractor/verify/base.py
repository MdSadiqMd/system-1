"""Shared helpers for requirement checks (§13b.2).

Contract for every check function in `extractor/verify/<module>.py`:
    def some_check() -> tuple[str, str]:   # (status, detail)
status is PASS, FAIL, PENDING (artifact does not exist yet, so nothing can be violated)
or PENDING_REFERENCE (needs the reference backend). A check never returns PASS without
having inspected real code, logs or files; `detail` says what was inspected.

A rule that was broken in immutable history and that `research/decisions.md` admits is
recorded with `admit()`: the runner then reports the check as VIOLATED_ADMITTED, a status
of its own that is never counted as PASS.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from extractor import config

PASS = "PASS"
FAIL = "FAIL"
PENDING = "PENDING"
PENDING_REFERENCE = "PENDING-REFERENCE"
ADMITTED = "VIOLATED_ADMITTED"
Result = tuple[str, str]
ROOT = config.REPO_ROOT
SRC = ROOT / "src" / "extractor"


_admitted: list[str] = []

# False during a `verify --no-write` run: a check then leaves its evidence files alone.
WRITE_EVIDENCE = True


def admit(what: str) -> None:
    """Record a past violation that decisions.md admits (see the module docstring)."""
    _admitted.append(what)


def take_admitted() -> list[str]:
    """The admitted violations recorded since the last call; clears the record."""
    out = sorted(set(_admitted))
    _admitted.clear()
    return out


def own_sources() -> list[Path]:
    """Our Python sources (the vendored SOB scorer excluded)."""
    return sorted(p for p in SRC.rglob("*.py") if "vendor" not in p.parts)


def grep_sources(pattern: str, exclude: tuple[str, ...] = ()) -> list[str]:
    """`file:line: text` for every source line matching `pattern` (regex)."""
    rx = re.compile(pattern)
    hits = []
    for path in own_sources():
        if path.name in exclude:
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if rx.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()[:160]}")
    return hits


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSONL file; [] if it does not exist."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def source_text(rel: str) -> str:
    """Text of a file under src/extractor ('' if missing)."""
    path = SRC / rel
    return path.read_text() if path.exists() else ""


def verdict(violations: list[Any], inspected: str) -> Result:
    """FAIL listing the violations, or PASS naming what was inspected."""
    if violations:
        return FAIL, f"{len(violations)} violation(s): {violations[:5]}"
    return PASS, inspected


def all_of(checks: Sequence[Callable[[], Result]], summary: str) -> Result:
    """FAIL if any sub-check fails, else PENDING if any is pending, else PASS."""
    results = [(check.__name__, *check()) for check in checks]
    for status in (FAIL, PENDING):
        hit = [f"{name}: {detail}" for name, got, detail in results if got == status]
        if hit:
            return status, "; ".join(hit)[:1800]
    return PASS, f"{summary}; passing sub-checks: {[name for name, _, _ in results]}"
