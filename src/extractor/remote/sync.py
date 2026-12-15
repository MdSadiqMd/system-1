"""rsync transfers with SHA-256 manifests and atomic placement (§3.4).

Both directions stage into `.incoming/<transfer_id>/` on the receiver, verify every hash
there, and only then rename into place. An unverified file is never read. Every transfer
is sized first and checked against the receiver's disk rules.
"""

from __future__ import annotations

import json
import logging
import shlex
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from extractor import config, hw
from extractor.remote import manifest, ssh
from extractor.remote.manifest import (
    INCOMING,
    MANIFEST_NAME,
    build_manifest,
    sha256_file,
    verify_manifest,
    write_manifest,
)

__all__ = [
    "INCOMING",
    "MANIFEST_NAME",
    "build_manifest",
    "discard_incoming",
    "pull_dir",
    "push_dir",
    "sha256_file",
    "verify_manifest",
    "write_manifest",
]
log = logging.getLogger(__name__)
RECEIVER = Path(manifest.__file__)
ESTIMATE_ABOVE_MB = 16  # smaller transfers finish in seconds on any link
SEED_MIN_BYTES = 1 << 20  # smaller files are not worth a lookup on the worker


def _rsync(src: str, dst: str, timeout: float, skip: tuple[str, ...] = ()) -> None:
    # ponytail: -z (zlib) because the stock macOS rsync speaks protocol 29 and has no zstd;
    # payloads that matter (predictions) are already .zst files.
    rsh = shlex.join(["ssh", *ssh.options()])
    excludes = [f"--exclude=/{rel}" for rel in skip]
    argv = [hw.binary("rsync"), "-a", "-z", "--partial", *excludes, "-e", rsh, src, dst]
    subprocess.run(argv, check=True, capture_output=True, text=True, timeout=timeout)


def link_mib_per_s() -> float | None:
    """The slower direction of the measured link (reports/link_speed.json); None if unmeasured."""
    path = config.REPO_ROOT / "reports" / "link_speed.json"
    report = json.loads(path.read_text()) if path.is_file() else {}
    speeds = [report[k] for k in ("up_mb_s", "down_mb_s") if report.get(k)]
    return min(speeds) if speeds else None


def _estimated(what: str, gb: float, timeout: float) -> dict[str, Any]:
    """§3.4 "size before speed": estimate a transfer before it starts, refuse one that cannot
    finish inside its time limit, and return the row that `_timed` completes."""
    speed = link_mib_per_s()
    est_s = gb * 1024 / speed if speed else None
    row = {"t": time.time(), "what": what, "gb": round(gb, 4), "est_s": est_s and round(est_s, 1)}
    if gb * 1024 >= ESTIMATE_ABOVE_MB:
        log.info("transfer %s: %.1f MiB, estimated %s s at %s MiB/s", what, gb * 1024, est_s, speed)
        if est_s is not None and est_s > timeout:
            raise RuntimeError(
                f"transfer {what} ({gb:.2f} GB) is estimated at {est_s:.0f} s, over its "
                f"{timeout:.0f} s limit: move something smaller or raise the limit on purpose"
            )
    return row


def _logged(row: dict[str, Any]) -> None:
    row["actual_s"] = round(time.time() - row["t"], 1)
    with (config.path("runs") / "transfers.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


def _remote(rel: str) -> str:
    cfg = config.load()
    return f"{cfg.WORKER_SSH_HOST}:{cfg.WORKER_ROOT}/{rel}"


def push_dir(local: Path, remote_rel: str, timeout: float = 3600.0) -> dict[str, str]:
    """Send `local/` to WORKER_ROOT/<remote_rel>/: sized, staged, hash-checked, then renamed."""
    cfg = config.load()
    files = write_manifest(local)
    est_gb = manifest.tree_size_gb(local)
    room = ssh.run_script(
        RECEIVER, "prepare", est_gb, cfg.LINUX_DISK_BUDGET_GB, cfg.LINUX_DISK_MIN_FREE_GB
    )
    if not room["fits"]:
        raise RuntimeError(f"worker disk rules refuse {est_gb:.3f} GB more: {room}")
    staging = f"{INCOMING}/{uuid.uuid4().hex}"
    # Files the worker already has (same sha256, e.g. a pool shared by two runs) are hardlinked
    # there instead of sent again over the slow link.
    big = {rel: sha for rel, sha in files.items() if (local / rel).stat().st_size >= SEED_MIN_BYTES}
    seeded = ssh.run_script(RECEIVER, "seed", staging, json.dumps(big))["seeded"] if big else []
    sent_gb = est_gb - sum(manifest.tree_size_gb(local / rel) for rel in seeded)
    row = _estimated(f"push {remote_rel}", sent_gb, timeout) | {"seeded": seeded}
    _rsync(f"{local}/", _remote(staging) + "/", timeout, skip=tuple(seeded))
    _logged(row)
    placed = ssh.run_script(RECEIVER, "place", staging, remote_rel)
    if not placed["ok"]:
        raise RuntimeError(f"worker refused transfer {staging} -> {remote_rel}: {placed}")
    return files


def pull_dir(remote_rel: str, dest: Path, timeout: float = 3600.0) -> Path:
    """Fetch WORKER_ROOT/<remote_rel>/ into `dest`: sized, staged, hash-checked, then renamed."""
    est_gb = ssh.run_script(RECEIVER, "size", remote_rel)["gb"]
    disk_free_gb = hw.disk_free_gb(str(config.REPO_ROOT))
    if disk_free_gb - est_gb < config.load().MAC_DISK_MIN_FREE_GB:
        raise RuntimeError(f"pulling {est_gb:.2f} GB would leave under the Mac's minimum free disk")
    incoming = config.REPO_ROOT / ".incoming" / uuid.uuid4().hex
    incoming.mkdir(parents=True)
    row = _estimated(f"pull {remote_rel}", est_gb, timeout)
    _rsync(_remote(remote_rel) + "/", f"{incoming}/", timeout)
    _logged(row)
    bad = verify_manifest(incoming)
    if bad:
        raise RuntimeError(f"transfer {incoming.name} failed verification: {bad[:10]}")
    if dest.exists():
        raise FileExistsError(f"refusing to overwrite verified artifact {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    incoming.rename(dest)
    log.info("pulled %s -> %s (%d files verified)", remote_rel, dest, len(build_manifest(dest)))
    return dest


def discard_incoming() -> None:
    """Remove leftovers of failed transfers (local scratch only)."""
    shutil.rmtree(config.REPO_ROOT / ".incoming", ignore_errors=True)
