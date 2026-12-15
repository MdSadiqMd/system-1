"""Run commands on the Linux worker: foreground, or detached in tmux (§3.4).

The Mac always opens the connection. Detached jobs live in a tmux server whose socket
is inside WORKER_ROOT, so they survive the Mac sleeping and leave nothing outside it.
"""

from __future__ import annotations

import json
import logging
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

from extractor import config, hw
from extractor.remote import env

log = logging.getLogger(__name__)
SESSION_PREFIX = "ext-"
MAX_SOCKET_PATH = 100
CONTROL_PERSIST_S = 120
COMMAND_LOG_CHARS = 200


def options() -> list[str]:
    """ssh options: never prompt, and reuse one connection (a new one costs seconds here)."""
    opts = ["-o", "BatchMode=yes"]
    socket = config.path("cache") / "ssh" / "%C"
    # ponytail: Unix socket paths are capped near 104 bytes; skip multiplexing if the repo
    # path is too long rather than fail every remote command.
    if len(str(socket)) + 38 < MAX_SOCKET_PATH:
        socket.parent.mkdir(parents=True, exist_ok=True)
        opts += ["-o", "ControlMaster=auto", "-o", f"ControlPath={socket}"]
        opts += ["-o", f"ControlPersist={CONTROL_PERSIST_S}"]
    return opts


def _ssh(
    remote_cmd: str, timeout: float, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    host = config.load().WORKER_SSH_HOST
    argv = [hw.binary("ssh"), *options(), host, remote_cmd]
    return subprocess.run(
        argv, input=stdin, capture_output=True, text=True, timeout=timeout, check=False
    )


def _admit(cmd: str) -> None:
    """Refuse a worker command while a context break's §13b.4 steps are owed; log the rest."""
    from extractor.verify import bookkeeping  # imported here: it imports the remote package

    owed = bookkeeping.break_blockers()
    if owed:
        raise PermissionError(f"no worker command before the §13b.4 steps are done: {owed}")
    with (config.path("runs") / "remote_commands.jsonl").open("a") as f:
        f.write(json.dumps({"t": time.time(), "cmd": cmd[:COMMAND_LOG_CHARS]}) + "\n")


def run(cmd: str, timeout: float = 120.0, check: bool = True, stdin: str | None = None) -> str:
    """Run `cmd` inside WORKER_ROOT with the worker environment; return stdout."""
    _admit(cmd)
    p = _ssh(env.wrap(cmd), timeout, stdin)
    if check and p.returncode != 0:
        raise RuntimeError(f"remote command failed ({p.returncode}): {cmd}\n{p.stderr[-2000:]}")
    return p.stdout


def run_script(script: Path, *args: object, timeout: float = 600.0) -> dict[str, Any]:
    """Pipe a standard-library-only script of ours to the worker's Python; parse its JSON line.

    Used for steps that must work before any code snapshot exists there (receiving one).
    """
    argv = " ".join(shlex.quote(str(a)) for a in args)
    out = run(f'python3 -I - --root "$PWD" {argv}', timeout=timeout, stdin=script.read_text())
    return json.loads(out.strip().splitlines()[-1])


def reachable(timeout: float = 20.0) -> bool:
    """Cheap liveness probe."""
    try:
        return _ssh("true", timeout).returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def _tmux(args: str) -> str:
    return f"tmux -S {env.TMUX_SOCKET} {args}"


def launch_detached(job_id: str, cmd: str) -> str:
    """Start `cmd` niced in a detached tmux session; the session ends when the job does."""
    session = SESSION_PREFIX + job_id
    inner = env.wrap(f"{env.NICE} sh -c {shlex.quote(cmd)} >> logs/{job_id}.log 2>&1")
    run(_tmux(f"new-session -d -s {shlex.quote(session)} {shlex.quote(inner)}"))
    log.info("launched %s in tmux session %s", job_id, session)
    return session


def sessions() -> list[str]:
    """Names of our live tmux sessions on the worker."""
    out = run(_tmux("list-sessions -F '#{session_name}' 2>/dev/null || true"))
    return [s for s in out.split() if s.startswith(SESSION_PREFIX)]


def stop(job_id: str) -> None:
    """Stop one of OUR jobs by killing its own tmux session (never a foreign process)."""
    run(_tmux(f"kill-session -t {shlex.quote(SESSION_PREFIX + job_id)}"), check=False)
