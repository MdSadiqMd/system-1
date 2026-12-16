"""Deliverable-model checks (program.md §2, C1-C5).

    uv run extractor check-model <model_dir>

Static checks (C1, C4, C5) read the checkpoint directory only, so they run on any machine.
C2 (serves on stock vLLM) and "works at 262,144 tokens" need the reference backend: they
are PENDING-REFERENCE here until a worker job has written `serve_check.json` next to the model.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

from extractor import config

PASS, FAIL, PENDING_REFERENCE = "PASS", "FAIL", "PENDING-REFERENCE"
Result = tuple[str, str]
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
FLOAT_DTYPES = {"F16", "F32", "F64", "BF16"}
CONTEXT_KEYS = ("max_position_embeddings", "n_positions", "max_seq_len", "model_max_length")


def safetensors_header(path: Path) -> dict[str, Any]:
    """Tensor table of one safetensors file (header only; no weights are read)."""
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    return header


def safetensors_numel(path: Path) -> int:
    """Sum of element counts over every tensor in one safetensors file."""
    return sum(math.prod(t["shape"]) for t in safetensors_header(path).values())


def count_params(model_dir: Path) -> int:
    """C1: numel summed over EVERY tensor in every shipped safetensors file."""
    return sum(safetensors_numel(p) for p in sorted(model_dir.glob("*.safetensors")))


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def check_c1(model_dir: Path) -> Result:
    """C1: exact parameter count of the shipped safetensors lies in [MIN_PARAMS, MAX_PARAMS]."""
    cfg = config.load()
    n = count_params(model_dir)
    ok = cfg.MIN_PARAMS <= n <= cfg.MAX_PARAMS
    return (
        PASS if ok else FAIL
    ), f"{n:,} parameters (allowed {cfg.MIN_PARAMS:.1e}..{cfg.MAX_PARAMS:.1e})"


def check_c4_config(model_dir: Path) -> Result:
    """The model's own config must allow TARGET_CONTEXT tokens."""
    target = config.load().TARGET_CONTEXT
    model_cfg = _json(model_dir / "config.json")
    nested = [model_cfg, *[v for v in model_cfg.values() if isinstance(v, dict)]]
    limits = [c[k] for c in nested for k in CONTEXT_KEYS if isinstance(c.get(k), int)]
    if not limits:
        return FAIL, "config.json declares no context length"
    return (PASS if max(limits) >= target else FAIL), f"config context {max(limits)} vs {target}"


def chat_template(model_dir: Path) -> str:
    """The checkpoint's chat template text (file or tokenizer config), or None."""
    jinja = model_dir / "chat_template.jinja"
    if jinja.exists():
        return jinja.read_text()
    return str(_json(model_dir / "tokenizer_config.json").get("chat_template") or "")


def check_c5_files(model_dir: Path) -> Result:
    """Merged bf16 safetensors, tokenizer, chat template, generation config; no adapters."""
    problems = []
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        problems.append("no safetensors weights")
    dtypes = {t["dtype"] for p in shards for t in safetensors_header(p).values()}
    if (dtypes & FLOAT_DTYPES) - {"BF16"}:
        problems.append(f"non-bf16 float tensors: {sorted((dtypes & FLOAT_DTYPES) - {'BF16'})}")
    problems += [f"adapter file present: {a}" for a in ADAPTER_FILES if (model_dir / a).exists()]
    names = [n for p in shards for n in safetensors_header(p)]
    problems += [f"adapter tensor: {n}" for n in names if "lora_" in n or ".adapter" in n][:3]
    if not (model_dir / "tokenizer.json").exists():
        problems.append("tokenizer.json missing")
    if not chat_template(model_dir):
        problems.append("chat_template missing")
    if not (model_dir / "generation_config.json").exists():
        problems.append("generation_config.json missing")
    return (FAIL, "; ".join(problems)) if problems else (PASS, f"{len(shards)} bf16 shard(s)")


def check_c5_non_thinking(model_dir: Path) -> Result:
    """The default generation prompt must not open a reasoning block."""
    template = chat_template(model_dir)
    if not template:
        return FAIL, "chat_template missing"
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(ValueError(message))
    special = _json(model_dir / "special_tokens_map.json")
    tokens = {k: (v["content"] if isinstance(v, dict) else v) for k, v in special.items()}
    prompt = env.from_string(template).render(
        messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        add_generation_prompt=True,
        **{k: v for k, v in tokens.items() if isinstance(v, str)},
    )
    opened = prompt.rstrip().endswith("<think>")
    return (FAIL if opened else PASS), f"default prompt ends with {prompt[-40:]!r}"


def check_reference(model_dir: Path, key: str) -> Result:
    """C2 / long-context checks come from a worker job's serve_check.json."""
    report = _json(model_dir / "serve_check.json")
    if key not in report:
        return PENDING_REFERENCE, f"{key}: no reference-backend run recorded yet"
    return (PASS if report[key].get("ok") else FAIL), str(report[key])[:300]


def check_all(model_dir: Path) -> dict[str, Result]:
    """Every C1-C5 check for one checkpoint directory."""
    return {
        "C1_param_count": check_c1(model_dir),
        "C2_vllm_chat_completions": check_reference(model_dir, "c2_serving"),
        "C4_config_context": check_c4_config(model_dir),
        "C4_works_at_target_context": check_reference(model_dir, "c4_long_context"),
        "C5_files": check_c5_files(model_dir),
        "C5_non_thinking_default": check_c5_non_thinking(model_dir),
    }
