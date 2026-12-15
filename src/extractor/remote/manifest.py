"""SHA-256 manifests and the worker-side receive step (§3.4). Standard library only.

The Mac imports these helpers. The same file is also piped to the worker's `python3 -I -`
(nothing of ours needs to exist there yet) as `python3 -I - --root WORKER_ROOT COMMAND`:

    prepare NEW_GB BUDGET_GB MIN_FREE_GB   check the disk budget, create the staging parent
    place STAGING_REL DEST_REL             verify every hash in STAGING_REL, then rename it
    size REL                               size of a path in GB
    --smoke                                self-test in a temp directory
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

MANIFEST_NAME = "manifest.json"
INCOMING = ".incoming"
CHUNK = 1 << 20
GIB = 1024**3


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of one file, read in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(root: Path) -> dict[str, str]:
    """{relative posix path: sha256} for every file under `root` except the manifest."""
    return {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != MANIFEST_NAME and "__pycache__" not in p.parts
    }


def write_manifest(root: Path) -> dict[str, str]:
    """Write `root/manifest.json` and return its content."""
    manifest = build_manifest(root)
    (root / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


def verify_manifest(root: Path) -> list[str]:
    """Paths whose content differs from (or is missing from) the manifest in `root`."""
    path = root / MANIFEST_NAME
    if not path.exists():
        return [MANIFEST_NAME]
    expected = json.loads(path.read_text())
    actual = build_manifest(root)
    return sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))


def tree_size_gb(path: Path) -> float:
    """Disk blocks used by a file or directory tree, in GB (symlinks not followed)."""
    if path.is_file():
        return os.lstat(path).st_blocks * 512 / GIB
    total = 0
    for dirpath, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_blocks * 512
            except OSError:
                continue
    return total / GIB


def _inside(root: Path, rel: str) -> Path:
    """Resolve `rel` under `root`; refuse anything that escapes it or is the root itself."""
    target = (root / rel).resolve()
    if target == root or root not in target.parents:
        raise PermissionError(f"refusing {target}: outside {root}")
    return target


def prepare(root: Path, new_gb: float, budget_gb: float, min_free_gb: float) -> dict:
    """Would `new_gb` more fit the worker's disk rules? Also creates the staging parent."""
    used = tree_size_gb(root)
    avail = shutil.disk_usage(root).free / GIB
    fits = used + new_gb <= budget_gb and avail - new_gb >= min_free_gb
    if fits:
        (root / INCOMING).mkdir(exist_ok=True)
    return {"fits": fits, "root_gb": round(used, 2), "fs_free_gb": round(avail, 2)}


def seed(root: Path, staging_rel: str, wanted_json: str) -> dict:
    """Hardlink into the staging dir every wanted file ({rel: sha256}) that a job directory on
    the worker already holds under that hash (its job manifest says so), so the sender can skip
    it. `place` still verifies every hash, so a stale manifest only costs a refused transfer."""
    wanted = json.loads(wanted_json)
    staging = _inside(root, staging_rel)
    have: dict[str, Path] = {}
    for manifest in (root / "jobs").glob(f"*/{MANIFEST_NAME}"):
        for rel, sha in json.loads(manifest.read_text()).items():
            src = manifest.parent / rel
            if sha in wanted.values() and src.is_file():
                have.setdefault(sha, src)
    seeded = []
    for rel, sha in wanted.items():
        if sha in have:
            target = staging / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(have[sha], target)
            seeded.append(rel)
    return {"seeded": seeded}


def place(root: Path, staging_rel: str, dest_rel: str) -> dict:
    """Verify the staged transfer against its manifest; only then rename it into place."""
    staging, dest = _inside(root, staging_rel), _inside(root, dest_rel)
    bad = verify_manifest(staging)
    if bad:
        return {"ok": False, "error": f"hash mismatch: {bad[:10]}"}
    if dest.exists():
        return {"ok": False, "error": f"{dest_rel} already exists"}
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(dest)
    return {"ok": True, "files": len(build_manifest(dest))}


def _smoke() -> dict:
    """Manifest round trip in a throwaway directory: clean passes, a changed file is caught."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a.txt").write_text("a")
        write_manifest(root)
        clean = verify_manifest(root)
        (root / "a.txt").write_text("b")
        return {"ok": not clean and verify_manifest(root) == ["a.txt"]}


def main(argv: list[str] | None = None) -> int:
    """Worker-side entry point; prints one JSON object."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, help="absolute WORKER_ROOT (every command needs it)")
    parser.add_argument("--smoke", action="store_true", help="self-test without touching --root")
    parser.add_argument("command", nargs="?", choices=("prepare", "seed", "place", "size"))
    parser.add_argument("args", nargs="*")
    ns = parser.parse_args(argv)
    if ns.smoke:
        out = _smoke()
    elif ns.root is None or ns.command is None:
        parser.error("--root and a command are required")
    else:
        root = ns.root.resolve()
        if ns.command == "prepare":
            out = prepare(root, *(float(a) for a in ns.args))
        elif ns.command == "seed":
            out = seed(root, *ns.args)
        elif ns.command == "place":
            out = place(root, *ns.args)
        else:
            out = {"gb": tree_size_gb(_inside(root, ns.args[0]))}
    sys.stdout.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
