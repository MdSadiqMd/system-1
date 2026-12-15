"""What every offline generation backend shares (§4: one interface, no copy-paste).

A backend module (`vllm_offline`, `mlx_offline`) provides `Params` and
`run(spec, in_dir, out_dir, progress)`; the job files, the memory estimate, the chunked
generation loop with checkpoints and the outputs are the same for all of them:

Input  `in/items.jsonl`: {"id", "messages", "schema"?} per line.
Output `out/predictions.jsonl.zst` ({"id","text","prompt_tokens","output_tokens","finish"})
and `out/metrics.json`.
Resume: finished chunks are kept in `<job>/ckpt/partial.jsonl`; a rerun skips them.
"""

from __future__ import annotations

import collections
import json
import math
import os
import struct
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import zstandard

from extractor import hw

MIN_KV_GB = 1.0
HEADROOM = 1.1  # §10.3: the ledger reservation is the memory estimate plus 10%
# Memory of the process that the framework's allocator does not manage (CUDA context,
# library workspaces, the interpreter); the allocator limit is the reservation minus this.
# ponytail: one constant for every model; replace with the per-smoke measurement
# (`peak_vram_gb - peak_allocator_gb`) if a model ever comes within it.
NON_ALLOCATOR_GB = 1.0
# §3.1: only a job at this many tokens or more may reserve under the long-context cap.
LONG_CONTEXT_TOKENS = 128_000
# A stretch slower than this share of the job's stated `expected_tok_s` ends the run (§10.6).
COLLAPSE_FRACTION = 0.2
COLLAPSE_MIN_ITEMS = 200
GIB = 1024**3
Row = dict[str, Any]
Progress = Callable[[dict[str, Any]], None]


def checkpoint_gb(model_path: str) -> float:
    """Size on disk of the checkpoint's safetensors files."""
    return sum(f.stat().st_size for f in Path(model_path).glob("*.safetensors")) / GIB


# Mistral repositories ship the same weights twice: shards for transformers and this single
# file for mistral-inference. Skipping it halves the download and keeps `weights_gb` exact.
# ponytail: a repository with only this file would load nothing; add a per-model list then.
DUPLICATE_WEIGHTS = ["consolidated.safetensors"]


def weights_gb(
    model_path: str,
    unloaded_prefixes: tuple[str, ...] = (),
    scale: Callable[[str, dict[str, Any]], float] = lambda name, meta: 1.0,
) -> float:
    """GiB of the tensors the engine loads, read from the safetensors headers.

    `scale(name, header entry)` is the share of a tensor's stored size it takes once loaded
    (below 1 when it is loaded quantized).
    """
    total = 0
    for path in sorted(Path(model_path).glob("*.safetensors")):
        with path.open("rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        total += sum(
            (meta["data_offsets"][1] - meta["data_offsets"][0]) * scale(name, meta)
            for name, meta in header.items()
            if name != "__metadata__" and not name.startswith(unloaded_prefixes)
        )
    return total / GIB


def memory_plan(weights: float, overhead: float, reserved: float) -> dict[str, float]:
    """§10.3 estimate behind a reservation: weights + overhead + KV = reserved / 1.1.

    The KV cache is the only free term, so it gets what the estimate leaves. (vLLM's own
    sizing profiles GPU-wide free memory, which other users corrupt on a shared GPU.)
    """
    # Round against ourselves (weights up, KV down) so the parts never sum above the estimate.
    weights = math.ceil(weights * 100) / 100
    estimate = reserved / HEADROOM
    kv = math.floor((estimate - weights - overhead) * 100) / 100
    if kv < MIN_KV_GB:
        raise MemoryError(
            f"model does not fit: estimate {estimate:.2f} GB (= {reserved} GB reserved / "
            f"{HEADROOM}) - weights {weights:.2f} - overhead {overhead} = {kv:.2f} GB of KV cache"
        )
    return {
        "weights_gb": weights,
        "overhead_gb": overhead,
        "kv_gb": kv,
        "estimate_gb": round(estimate, 2),
        "reserved_gb": reserved,
    }


def read_items(path: Path) -> list[Row]:
    """Rows of a JSONL file (empty list if it does not exist)."""
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_zst_jsonl(path: Path, rows: list[Row]) -> None:
    """Write rows as zstd-compressed JSONL."""
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    path.write_bytes(zstandard.ZstdCompressor(level=9).compress(payload))


def read_zst_jsonl(path: Path) -> list[Row]:
    """Rows of a zstd-compressed JSONL file."""
    text = zstandard.ZstdDecompressor().decompress(path.read_bytes(), max_output_size=1 << 34)
    return [json.loads(line) for line in text.decode().splitlines() if line.strip()]


def resolve_model(model: str, revision: str | None) -> str:
    """Local path as-is; otherwise download the pinned revision into HF_HOME."""
    if Path(model).exists():
        return model
    from huggingface_hub import snapshot_download

    # §3.3: the job's size estimate was checked against the budget before it started
    # (`janitor.ensure_room`); never start a download with the disk already at its floor.
    free, floor = hw.disk_free_gb(), hw.disk_limits()[1]
    if free < floor:
        raise OSError(f"no download: {free:.1f} GB free, the floor is {floor} GB")
    return snapshot_download(model, revision=revision, ignore_patterns=DUPLICATE_WEIGHTS)


def load_checkpoint(out_dir: Path) -> tuple[Path, dict[str, Row]]:
    """The job's checkpoint file and the rows that earlier attempts already finished."""
    ckpt = out_dir.parent / "ckpt" / "partial.jsonl"
    ckpt.parent.mkdir(exist_ok=True)
    return ckpt, {r["id"]: r for r in read_items(ckpt)}


def generate_in_chunks(
    todo: list[int],
    generate: Callable[[list[int]], list[Row]],
    *,
    every: int,
    expected_tok_s: float,
    ckpt: Path,
    done: dict[str, Row],
    progress: Progress,
) -> int:
    """Run `generate` over `todo` in chunks of `every` items; every finished chunk is
    appended to the checkpoint file before the next one starts.

    `generate(chunk)` returns one prediction row per item index, in order. Returns the
    output tokens generated by this call (a resumed job generates only what was left).
    """
    total = 0
    floor = COLLAPSE_FRACTION * expected_tok_s
    # (items, output tokens, seconds) of the newest chunks that together hold at least
    # COLLAPSE_MIN_ITEMS items: one slow small chunk is noise, a slow stretch is not.
    recent: collections.deque[tuple[int, int, float]] = collections.deque()
    for start in range(0, len(todo), every):
        chunk = todo[start : start + every]
        t0 = time.time()
        rows = generate(chunk)
        with ckpt.open("a") as f:
            for row in rows:
                done[row["id"]] = row
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        seconds = max(time.time() - t0, 1e-6)
        n_out = sum(r["output_tokens"] for r in rows)
        total += n_out
        progress({"generated": len(done), "chunk_tok_per_s": round(n_out / seconds, 1)})
        recent.append((len(chunk), n_out, seconds))
        while sum(n for n, _, _ in recent) - recent[0][0] >= COLLAPSE_MIN_ITEMS:
            recent.popleft()
        tok_s = sum(o for _, o, _ in recent) / sum(s for _, _, s in recent)
        # §10.6: stop early on a throughput collapse; the rerun resumes from the checkpoint.
        if sum(n for n, _, _ in recent) >= COLLAPSE_MIN_ITEMS and tok_s < floor:
            raise RuntimeError(f"throughput collapse: {tok_s:.0f} tok/s, floor {floor:.0f}")
    return total


def write_outputs(
    out_dir: Path,
    items: list[Row],
    lengths: list[int],
    done: dict[str, Row],
    measured: dict[str, Any],
) -> None:
    """Write the predictions (an item too long for the model gets a `too_long` row) and
    metrics.json: the counts every backend reports plus what the backend `measured`."""
    too_long = {"text": None, "output_tokens": 0, "finish": "too_long"}
    rows: list[Row] = [
        done.get(it["id"]) or {"id": it["id"], "prompt_tokens": n, **too_long}
        for it, n in zip(items, lengths, strict=True)
    ]
    write_zst_jsonl(out_dir / "predictions.jsonl.zst", rows)
    # Tokens/s counts only what this attempt generated in `generate_s` (not resumed rows).
    tok_s = measured["attempt_output_tokens"] / max(measured["generate_s"], 1e-9)
    metrics = {
        "n": len(items),
        "n_too_long": sum(r["finish"] == "too_long" for r in rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "output_tok_per_s": round(tok_s, 1),
        "peak_allocator_gb": round(hw.peak_allocator_gb(), 2),
        "backend": hw.backend(),
        "machine": hw.detect_machine_name(),
        **measured,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
