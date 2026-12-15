"""The ONLY Claude access point: headless `claude -p` through Claude Code (§3.2). No API.

    result = call("prompt", model=cfg.GENERATOR_MODEL, system="...", schema={...})

Every subprocess runs with API-key variables removed, with all tools disabled, from an
empty temp directory. Results are cached on disk and every call is logged to the ledger.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import jsonschema
from filelock import FileLock, Timeout

from extractor import config, hw

log = logging.getLogger(__name__)
# Claude Code bills the API instead of the subscription when either of these is set.
STRIP_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
SUBSCRIPTION_AUTH = "claude.ai"
MAX_SCHEMA_RETRIES = 2
MAX_BACKOFF_S = 3600.0
LIMIT_PATTERN = re.compile(r"usage limit|rate limit|overloaded|too many requests", re.IGNORECASE)
# Flags verified against `claude --help` (2.1.337): pure generation, no tools, no settings.
GENERATION_FLAGS = (
    "--output-format",
    "json",
    "--tools",
    "",
    "--strict-mcp-config",
    "--setting-sources",
    "",
    "--no-session-persistence",
    "--disable-slash-commands",
)
# §3.2 asks for one turn per pure-generation call: `--max-turns 1` goes on every single-turn
# call. `claude --help` (2.1.337) does not list the flag, but the CLI parses it (tested
# 2026-12-06: with it before an unknown flag, the error names only the unknown one). It is
# kept out of GENERATION_FLAGS so the cache keys of earlier calls stay valid.
SINGLE_TURN_FLAGS = ("--max-turns", "1")


class UsageLimitError(RuntimeError):
    """Claude Code reported a usage or rate limit."""


@dataclass
class Result:
    """One Claude answer. `payload` is the schema-validated JSON when a schema was given."""

    text: str
    payload: Any
    model: str
    cache_hit: bool
    duration_s: float


def clean_env() -> dict[str, str]:
    """Environment for every `claude` subprocess, with API-key variables removed."""
    return {k: v for k, v in os.environ.items() if k not in STRIP_ENV}


def _ledger(row: dict[str, Any]) -> None:
    path = config.path("runs") / "claude_ledger.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"), path.open("a") as f:
        f.write(json.dumps({"t": time.time(), **row}) + "\n")


@contextlib.contextmanager
def _slot() -> Iterator[None]:
    """Hold one of CLAUDE_CONCURRENCY slots, shared across threads and processes."""
    slots = config.path("cache") / "claude" / "slots"
    slots.mkdir(parents=True, exist_ok=True)
    n = config.load().CLAUDE_CONCURRENCY
    while True:
        for i in range(n):
            lock = FileLock(str(slots / f"{i}.lock"))
            try:
                lock.acquire(timeout=0)
            except Timeout:
                continue
            try:
                yield
            finally:
                lock.release()
                # Waiters poll every 0.5 s. Without this pause a pool of threads takes each
                # freed slot back at once, and a single call from another process waited
                # 55 minutes (2026-12-06).
                time.sleep(1.0)
            return
        time.sleep(0.5)


def _invoke(
    argv: list[str],
    prompt: str | None,
    timeout: float,
    cwd: str | None = None,
    read_only: bool = False,
) -> subprocess.CompletedProcess:
    env = clean_env()
    if read_only:
        env.update(READ_ONLY_ENV)
    with tempfile.TemporaryDirectory() as tmp:
        return subprocess.run(
            [hw.binary("claude"), *argv],
            input=prompt,
            env=env,
            cwd=cwd or tmp,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )


def _run_once(
    prompt: str,
    model: str,
    system: str,
    effort: str | None,
    timeout: float,
    *,
    single_turn: bool = True,
) -> dict:
    """One `claude -p` call. Returns the parsed JSON result; raises on limits and errors.

    `single_turn=False` is only for tool-less agent calls (the §13b.1 coverage check), whose
    long answers Claude Code may continue in a second turn after an output-limit stop.
    """
    argv = ["-p", "--model", model, "--system-prompt", system, *GENERATION_FLAGS]
    if effort:
        argv += ["--effort", effort]
    if single_turn:
        argv += SINGLE_TURN_FLAGS
    with _slot():
        proc = _invoke(argv, prompt, timeout)
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        if LIMIT_PATTERN.search(proc.stdout + proc.stderr):
            raise UsageLimitError((proc.stdout + proc.stderr)[-500:]) from None
        raise RuntimeError(f"claude returned no JSON (rc={proc.returncode})") from None
    if out.get("is_error"):
        message = str(out.get("result", ""))
        if out.get("api_error_status") in (429, 529) or LIMIT_PATTERN.search(message):
            raise UsageLimitError(message[-500:])
        raise RuntimeError(f"claude error: {message[-500:]}")
    if model not in out.get("modelUsage", {}):
        raise RuntimeError(f"requested {model} but usage shows {list(out.get('modelUsage', {}))}")
    # The flag is not in the CLI's help, so the turn count is still checked on every result.
    if single_turn and out.get("num_turns") != 1:
        raise RuntimeError(f"generation call took {out.get('num_turns')} turns, expected 1")
    return out


def _with_backoff(prompt: str, model: str, system: str, **kwargs: Any) -> dict:
    delay = 60.0
    while True:
        try:
            return _run_once(prompt, model, system, **kwargs)
        except UsageLimitError as exc:
            log.warning("claude limit hit (%s); sleeping %.0fs", str(exc)[:120], delay)
            _ledger({"model": model, "ok": False, "limit": True, "sleep_s": delay})
            time.sleep(delay)
            delay = min(delay * 2, MAX_BACKOFF_S)


def extract_payload(text: str) -> Any:
    """JSON value from a model answer: raw JSON, or the outermost {...} / [...] span.
    Raw control characters inside strings (newlines in a written document) are accepted."""
    stripped = text.strip()
    with contextlib.suppress(json.JSONDecodeError):
        return json.loads(stripped, strict=False)
    starts = [i for i in (stripped.find("{"), stripped.find("[")) if i >= 0]
    end = max(stripped.rfind("}"), stripped.rfind("]"))
    if not starts or end < 0:
        raise ValueError("no JSON found in answer")
    return json.loads(stripped[min(starts) : end + 1], strict=False)


def cache_key(model: str, system: str, prompt: str, effort: str | None) -> str:
    """SHA-256 of (model, system prompt, prompt, flags, effort): the disk-cache key."""
    blob = json.dumps([model, system, prompt, list(GENERATION_FLAGS), effort])
    return hashlib.sha256(blob.encode()).hexdigest()


def call(
    prompt: str,
    *,
    model: str,
    system: str,
    schema: dict[str, Any] | None = None,
    effort: str | None = None,
    timeout: float = 1800.0,
    single_turn: bool = True,
    kind: str = "generation",
) -> Result | None:
    """Ask Claude once (cached). With `schema`, validate and retry up to twice; None = dropped.

    Pure generation is single-turn; pass `single_turn=False` only for a tool-less agent call.
    `kind` names the call in the ledger (generation, coverage, ...).
    """
    key = cache_key(model, system, prompt, effort)
    path = config.path("cache") / "claude" / key[:2] / f"{key}.json"
    if path.exists():
        hit = json.loads(path.read_text())
        hit_row = {"model": model, "ok": True, "cache_hit": True, "kind": kind, "key": key}
        _ledger({**hit_row, "duration_s": 0.0})
        return Result(hit["text"], hit["payload"], model, True, 0.0)

    attempt_prompt = prompt
    for attempt in range(MAX_SCHEMA_RETRIES + 1):
        t0 = time.time()
        out = _with_backoff(
            attempt_prompt, model, system, effort=effort, timeout=timeout, single_turn=single_turn
        )
        duration = time.time() - t0
        text = str(out.get("result", ""))
        payload, error = None, None
        if schema is not None:
            try:
                payload = extract_payload(text)
                jsonschema.validate(payload, schema)
            except (ValueError, jsonschema.ValidationError) as exc:
                error = str(exc)[:1500]
        _ledger(
            {
                "model": model,
                "ok": error is None,
                "cache_hit": False,
                "kind": kind,
                "key": key,
                "attempt": attempt,
                "error": None if error is None else error[:300],
                "duration_s": round(duration, 2),
                "num_turns": out.get("num_turns"),
                "nominal_cost_usd": out.get("total_cost_usd"),
                **_env_log(),
            }
        )
        if error is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"text": text, "payload": payload, "model": model}))
            return Result(text, payload, model, False, duration)
        attempt_prompt = (
            f"{prompt}\n\nYour previous answer failed validation:\n{error}\n"
            "Return only corrected JSON."
        )
    _ledger({"model": model, "ok": False, "dropped": True, "key": key})
    return None


# The only shell commands a reviewer agent may run (§13). Each is allowed as an exact string,
# never as a prefix, so no flag that writes (--fix, --output, --basetemp, ...) can be added.
REVIEW_COMMANDS = (
    "git --no-optional-locks status --short",
    "git --no-optional-locks diff --stat",
    "git --no-optional-locks diff",
    "git log --oneline",
    "git stash list",
    "uv run --frozen --no-sync ruff check --no-cache .",
    "uv run --frozen --no-sync ruff format --check --no-cache .",
    "uv run --frozen --no-sync pytest -q -p no:cacheprovider",
    "uv run --frozen --no-sync extractor verify --no-write",
)
READ_ONLY_TOOLS = ("Read", "Grep", "Glob", *(f"Bash({c})" for c in REVIEW_COMMANDS))
# Set for reviewer subprocesses: our own tools then write nothing either (no .pyc, no
# pytest session record, no verify report).
READ_ONLY_ENV = {"EXTRACTOR_READ_ONLY": "1", "PYTHONDONTWRITEBYTECODE": "1"}
REVIEW_TOOLS_NOTE = (
    "\n\nTools: Read, Grep and Glob work on every file. Bash runs only these exact commands, "
    "character for character (anything else is denied):\n"
    + "\n".join(f"  {c}" for c in REVIEW_COMMANDS)
)


def review(
    prompt: str, *, model: str, system: str, schema: dict[str, Any], timeout: float = 7200.0
) -> dict[str, Any]:
    """Fresh-context reviewer agent with read-only repo access at the highest effort (§13).

    Not cached: a review must look at the repo as it is now. Returns the validated verdict.
    """
    argv = [
        "-p",
        "--model",
        model,
        "--system-prompt",
        system,
        "--effort",
        "max",
        "--output-format",
        "json",
        "--tools",
        "Read,Grep,Glob,Bash",
        "--allowed-tools",
        *READ_ONLY_TOOLS,
        "--permission-mode",
        "dontAsk",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--disable-slash-commands",
    ]
    t0 = time.time()
    with _slot():
        proc = _invoke(
            argv, prompt + REVIEW_TOOLS_NOTE, timeout, cwd=str(config.REPO_ROOT), read_only=True
        )
    out = json.loads(proc.stdout)
    ok = not out.get("is_error") and model in out.get("modelUsage", {})
    _ledger(
        {
            "model": model,
            "ok": ok,
            "cache_hit": False,
            "kind": "review",
            "duration_s": round(time.time() - t0, 1),
            "num_turns": out.get("num_turns"),
            **_env_log(),
        }
    )
    if not ok:
        raise RuntimeError(f"review call failed: {str(out.get('result'))[-500:]}")
    verdict = extract_payload(str(out.get("result", "")))
    jsonschema.validate(verdict, schema)
    return verdict


def _env_log() -> dict[str, Any]:
    """Ledger fields proving the subprocess environment was sanitized."""
    return {"stripped_env": list(STRIP_ENV), "env_keys": sorted(clean_env())}


def auth_status() -> dict[str, Any]:
    """`claude auth status` under the sanitized env (identity fields dropped)."""
    t0 = time.time()
    with _slot():
        proc = _invoke(["auth", "status"], None, 60.0)
    status = json.loads(proc.stdout)
    _ledger(
        {
            "model": None,
            "kind": "auth_status",
            "ok": proc.returncode == 0,
            "cache_hit": False,
            "duration_s": round(time.time() - t0, 2),
            **_env_log(),
        }
    )
    keep = ("loggedIn", "authMethod", "apiProvider", "subscriptionType", "loginExpiresAt")
    return {k: status.get(k) for k in keep}


def startup_check() -> dict[str, Any]:
    """§3.2: confirm subscription auth (not API key) and that every configured model answers."""
    auth = auth_status()
    report: dict[str, Any] = {
        "auth": auth,
        "models": {},
        "command": "uv run extractor claude-check",
    }
    report["auth_ok"] = bool(auth["loggedIn"]) and auth["authMethod"] == SUBSCRIPTION_AUTH
    if report["auth_ok"]:
        for model in config.all_claude_models():
            t0 = time.time()
            try:
                out = _run_once("ok", model, "Reply with the single word OK.", None, 300.0)
                report["models"][model] = {"ok": True, "num_turns": out.get("num_turns")}
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                report["models"][model] = {"ok": False, "error": str(exc)[:300]}
            _ledger(
                {
                    "model": model,
                    "kind": "startup_check",
                    "ok": report["models"][model]["ok"],
                    "cache_hit": False,
                    "duration_s": round(time.time() - t0, 2),
                    "num_turns": report["models"][model].get("num_turns"),
                    **_env_log(),
                }
            )
    report["ok"] = report["auth_ok"] and all(m["ok"] for m in report["models"].values())
    report["t"] = time.time()
    out_path = config.REPO_ROOT / "reports" / "claude_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1))
    _ledger({"event": "startup_check", "ok": report["ok"], "auth_method": auth["authMethod"]})
    return report
