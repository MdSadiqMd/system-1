"""Jobs that run on the controller itself (§3.4: Mac GPU work), under the worker's own runner.

A local job has the same spec, pidfile, heartbeat, status and checkpoints as a job on the
Linux worker (`remote/worker.py`). Only the launch differs: no code push and no transfer,
a detached tmux session on this machine, and everything inside `runs/local/`:

  runs/local/<job_id>/   spec.json, in/, out/, ckpt/, status.json, pidfile (permanent)
  runs/local/logs/       per-job logs, per-heartbeat snapshots, the janitor's log
  runs/local/cache/      rebuildable downloads and conversions (the janitor may evict them)
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from extractor import config, hw
from extractor.remote import env, ssh


def root() -> Path:
    """Directory of every local job (controller side; a running job sees it as its root)."""
    return config.path("runs") / "local"


def _worker(*args: str) -> list[str]:
    return [sys.executable, "-m", "extractor.remote.worker", *args]


def launch(job_id: str) -> str:
    """Start (or resume) a staged job in a detached tmux session that ends when the job does."""
    session = ssh.SESSION_PREFIX + job_id
    log_path = root() / "logs" / f"{job_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.local(root()).items())
    run = shlex.join(_worker("run", str(root() / job_id / "spec.json")))
    cmd = f"cd {shlex.quote(str(config.REPO_ROOT))} && env {exports} {run}"
    cmd += f" >> {shlex.quote(str(log_path))} 2>&1"
    subprocess.run([hw.binary("tmux"), "new-session", "-d", "-s", session, cmd], check=True)
    return session


def call(*args: str) -> dict[str, Any]:
    """Run one worker subcommand (`overview`, `stop <job_id>`) here; return its JSON line."""
    done = subprocess.run(
        _worker(*args),
        env={**os.environ, **env.local(root())},
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


def stop(job_id: str) -> dict[str, Any]:
    """Stop one of our local jobs: its pidfile's process tree, then its tmux session."""
    result = call("stop", job_id)
    session = ssh.SESSION_PREFIX + job_id
    subprocess.run([hw.binary("tmux"), "kill-session", "-t", session], check=False)
    return result
