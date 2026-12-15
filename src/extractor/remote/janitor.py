"""The only code that deletes on the Linux worker, and only inside WORKER_ROOT (§3.4).

Runs ON the worker:  python -m extractor.remote.janitor {delete REL... | usage | room GB}
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

from extractor import config, hw
from extractor.remote.manifest import tree_size_gb

log = logging.getLogger(__name__)
GIB = 1024**3
# Rebuildable items, evicted least-recently-used first when the budget is tight.
HUB = "cache/hf/hub"
MODEL_PREFIX = "models--"
MAX_MODELS = 2  # §3.4: at most 2 models on disk at once
EVICTABLE = (
    HUB,
    # Merged checkpoints: rebuilt from their adapter (kept on the Mac) by `train merge`.
    "merged",
    "cache/vllm",
    "cache/inductor",
    "cache/triton",
    "cache/cuda",
    "cache/mlx",
)


def worker_root() -> Path:
    """Absolute WORKER_ROOT on this machine. A job run on the controller gets its root
    from `EXTRACTOR_WORKER_ROOT_DIR` (set by `remote/local.py`), inside the repo."""
    override = os.environ.get("EXTRACTOR_WORKER_ROOT_DIR")
    return Path(override or Path.home() / config.load().WORKER_ROOT).resolve()


def safe_target(rel: str) -> Path:
    """Resolve `rel` under WORKER_ROOT; refuse anything that escapes it or is the root."""
    root = worker_root()
    target = (root / rel).resolve()
    if target == root or root not in target.parents:
        raise PermissionError(f"refusing to touch {target}: outside {root}")
    return target


def delete(rel: str) -> bool:
    """Delete one path inside WORKER_ROOT. Returns False if it did not exist."""
    target = safe_target(rel)
    if not target.exists() and not target.is_symlink():
        return False
    if target.is_dir() and not target.is_symlink():
        shutil.rmtree(target)
    else:
        target.unlink()
    _log_event({"event": "delete", "path": rel})
    return True


def _log_event(row: dict) -> None:
    logs = worker_root() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "janitor.jsonl").open("a") as f:
        f.write(json.dumps({"t": time.time(), **row}) + "\n")


def usage() -> dict:
    """WORKER_ROOT size and filesystem free space, in GB."""
    root = worker_root()
    return {
        "root_gb": round(tree_size_gb(root), 2),
        "fs_free_gb": round(shutil.disk_usage(root).free / GIB, 2),
    }


def fits(
    new_gb: float, used: dict | None = None, limits: tuple[float, float] | None = None
) -> bool:
    """True if `new_gb` more keeps the root in budget and the filesystem above its floor.
    `limits` = (budget, floor) in GB; this machine's own (`hw.disk_limits`) by default."""
    budget, min_free = limits or hw.disk_limits()
    u = used or usage()
    return u["root_gb"] + new_gb <= budget and u["fs_free_gb"] - new_gb >= min_free


# Shared stores inside an evictable directory: never entries themselves. The hub keeps the
# file contents in `hub/blobs`; a model directory holds only links into it.
STORES = ("blobs", ".locks")


def _evictable_entries() -> list[Path]:
    entries: list[Path] = []
    for rel in EVICTABLE:
        base = worker_root() / rel
        if base.is_dir():
            entries += [p for p in base.iterdir() if p.is_dir() and p.name not in STORES]
    return sorted(entries, key=lambda p: p.stat().st_atime)


def _linked_blobs(entry: Path) -> set[Path]:
    """Files outside `entry` that its links point to (a hub model's blobs), inside the root."""
    root, inside = worker_root(), entry.resolve()
    targets = {p.resolve() for p in entry.rglob("*") if p.is_symlink()}
    return {t for t in targets if t.is_file() and inside not in t.parents and root in t.parents}


def models_on_disk() -> dict[str, list[str]]:
    """Model directories inside the root (§3.4 lifetimes): hub downloads, merged checkpoints."""
    root = worker_root()
    return {
        "hub": sorted(p.name for p in (root / HUB).glob(MODEL_PREFIX + "*")),
        "merged": sorted(p.name for p in (root / "merged").glob("*")),
    }


def ensure_room(new_gb: float, keep: tuple[str, ...] = ()) -> bool:
    """Evict rebuildable items (LRU first) until `new_gb` fits and, counting the model the
    caller is about to use, at most MAX_MODELS models are on disk. `keep` = names to spare.

    An entry goes together with the blobs it links to, except blobs a spared entry also uses:
    deleting the links alone frees nothing."""
    root = worker_root()
    entries = _evictable_entries()
    spared = [e for e in entries if any(k and k in e.name for k in keep)]
    protected = {blob for e in spared for blob in _linked_blobs(e)}
    models = [e for e in entries if e.name.startswith(MODEL_PREFIX)]
    incoming = any(keep) and not any(e in spared for e in models)
    surplus = [e for e in models if e not in spared][: max(0, len(models) + incoming - MAX_MODELS)]
    for entry in [*surplus, *(e for e in entries if e not in spared and e not in surplus)]:
        if entry not in surplus and fits(new_gb):
            break
        for blob in sorted(_linked_blobs(entry) - protected):
            delete(blob.relative_to(root).as_posix())
        delete(entry.relative_to(root).as_posix())
    return fits(new_gb)


def evict(name: str) -> list[str]:
    """Delete the rebuildable entries whose name contains `name` (a baseline model after its
    batch, §3.4), each with the blobs no other entry links to. Returns what was deleted."""
    root = worker_root()
    entries = _evictable_entries()
    gone = [e for e in entries if name in e.name]
    protected = {blob for e in entries if e not in gone for blob in _linked_blobs(e)}
    for entry in gone:
        for blob in sorted(_linked_blobs(entry) - protected):
            delete(blob.relative_to(root).as_posix())
        delete(entry.relative_to(root).as_posix())
    return [e.relative_to(root).as_posix() for e in gone]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; prints one JSON object."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="dry run: resolve, do not delete")
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("delete", help="delete paths relative to WORKER_ROOT")
    d.add_argument("paths", nargs="+")
    sub.add_parser("usage", help="print WORKER_ROOT size and free space")
    e = sub.add_parser("evict", help="delete rebuildable entries by name, with their blobs")
    e.add_argument("name")
    r = sub.add_parser("room", help="evict rebuildable items until GB fits")
    r.add_argument("gb", type=float)
    r.add_argument("--keep", nargs="*", default=[])
    args = parser.parse_args(argv)
    if args.cmd == "delete" and args.smoke:
        out: dict = {p: safe_target(p).exists() for p in args.paths}
    elif args.cmd == "delete":
        out = {p: delete(p) for p in args.paths}
    elif args.cmd == "evict" and not args.smoke:
        out = {"evicted": evict(args.name), **usage()}
    elif args.cmd == "usage" or args.smoke:
        out = {"fits": fits(getattr(args, "gb", 0.0)), **usage()}
    else:
        out = {"fits": ensure_room(args.gb, tuple(args.keep)), **usage()}
    sys.stdout.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
