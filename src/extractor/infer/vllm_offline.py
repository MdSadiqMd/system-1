"""Batched offline vLLM inference (CUDA only; the reference backend). Runs as a worker job.

Job files, the chunked generation loop with checkpoints and the outputs are shared with the
other backends: `infer/common.py`.

Job params are the `Params` model below: every engine and decoding setting is explicit.
Memory (§3.1, §10.3): the estimate (weights + engine overhead + KV cache) is fixed before
the ledger reservation as reservation / 1.1, and the KV cache gets what the estimate leaves.
The engine runs inside this process, so the torch allocator limit set by `hw.py` is a hard
bound: an allocation beyond the reservation raises instead of exceeding the cap.
prompt_mode "sob" reproduces SOB's provider byte for byte: render the chat template to
text and let `LLM.generate` tokenize it (which adds special tokens a second time).
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from extractor import gpu_budget, hw
from extractor.infer import common
from extractor.remote.jobs import JobSpec

log = logging.getLogger(__name__)


class Params(BaseModel):
    """Settings of one vLLM generation job. Nothing has a default: a job states them all."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str  # repo id or local path
    revision: str | None
    max_model_len: int
    max_tokens: int | None  # None: whatever the prompt leaves of the window
    temperature: float
    kv_cache_dtype: str
    template_kwargs: dict[str, Any]
    structured: bool
    prompt_mode: Literal["sob", "chat"]
    # Engine tuning (§10 inference checklist).
    max_num_seqs: int
    max_num_batched_tokens: int
    language_model_only: bool
    # Tensor-name prefixes of the checkpoint that the engine does not load (a vision tower).
    unloaded_prefixes: tuple[str, ...]
    # Measured engine memory beyond weights and KV cache at this `max_num_batched_tokens`.
    overhead_gb: float
    # Output tokens/s stated before the run (§10.4); also sets the collapse floor (§10.6).
    expected_tok_s: float
    # Prompts per generate call; each finished chunk survives a restart.
    checkpoint_every: int
    # Answers sampled per prompt in one request, sharing its prefill; None: one.
    n: int | None = None


def _row(item_id: str, out: Any) -> dict[str, Any]:
    c = out.outputs[0]
    row = {
        "id": item_id,
        "text": c.text,
        "prompt_tokens": len(out.prompt_token_ids),
        "output_tokens": sum(len(o.token_ids) for o in out.outputs),
        "finish": c.finish_reason,
    }
    return row | ({"texts": [o.text for o in out.outputs]} if len(out.outputs) > 1 else {})


def _require_long_prompt(model_path: str, items: list[dict[str, Any]], budget: int) -> None:
    """§3.1: the long-context cap is only for a job that really is at 128K tokens or more.
    Counted before reserving, with the checkpoint's own tokenizer on the CPU."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    # Newer transformers return a BatchEncoding (len = number of keys), not a list of ids.
    encoded = [tok.apply_chat_template(it["messages"], add_generation_prompt=True) for it in items]
    counts = [len(e["input_ids"] if hasattr(e, "keys") else e) for e in encoded]
    longest = max((n for n in counts if n <= budget), default=0)
    if longest < common.LONG_CONTEXT_TOKENS:
        raise ValueError(f"long-context job, but the longest prompt has {longest} tokens")


def run(spec: JobSpec, in_dir: Path, out_dir: Path, progress: common.Progress) -> None:
    """Generate for every item with one model load; a rerun resumes from finished chunks."""
    p = Params.model_validate(spec.params)
    items = common.read_items(in_dir / "items.jsonl")
    progress({"stage": "download"})
    t0 = time.time()
    model_path = common.resolve_model(p.model, p.revision)
    download_s = time.time() - t0

    weights = common.weights_gb(model_path, p.unloaded_prefixes)
    plan = common.memory_plan(weights, p.overhead_gb, spec.gpu_gb)
    log.info("memory estimate before reserving: %s", plan)
    budget = p.max_model_len - (p.max_tokens or 1)
    if spec.long_context:
        _require_long_prompt(model_path, items, budget)
    progress({"stage": "reserve", "memory_estimate": plan})
    # vLLM serves from one busy loop; extra OpenMP threads only add spin-wait contention
    # (its own startup warning), which stalled graph capture for minutes on the shared box.
    # Multiprocessing off keeps the engine in this process, under the allocator limit below.
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VLLM_ENABLE_V1_MULTIPROCESSING="0")
    with gpu_budget.reserve(spec.gpu_gb, job=spec.job_id, long_context=spec.long_context):
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        hw.apply_memory_cap(spec.gpu_gb - common.NON_ALLOCATOR_GB)
        progress({"stage": "load"})
        t0 = time.time()
        llm = LLM(
            model=model_path,
            max_model_len=p.max_model_len,
            gpu_memory_utilization=hw.vllm_memory_utilization(spec.gpu_gb),
            kv_cache_memory_bytes=int(plan["kv_gb"] * common.GIB),
            kv_cache_dtype=p.kv_cache_dtype,
            dtype="bfloat16",
            enable_prefix_caching=True,
            trust_remote_code=False,
            seed=0,
            max_num_seqs=p.max_num_seqs,
            max_num_batched_tokens=p.max_num_batched_tokens,
            language_model_only=p.language_model_only,
        )
        load_s = time.time() - t0
        tok = llm.get_tokenizer()
        sob_mode = p.prompt_mode == "sob"
        prompts = [
            tok.apply_chat_template(
                it["messages"], tokenize=False, add_generation_prompt=True, **p.template_kwargs
            )
            for it in items
        ]
        lengths = [len(tok(pr, add_special_tokens=sob_mode).input_ids) for pr in prompts]
        keep = sorted((i for i, n in enumerate(lengths) if n <= budget), key=lambda i: lengths[i])
        log.info("%d items, %d too long for max_model_len", len(items), len(items) - len(keep))

        def sampling(i: int) -> Any:
            room = p.max_tokens or p.max_model_len - lengths[i]
            kw: dict[str, Any] = {"max_tokens": room, "temperature": p.temperature}
            if p.n:
                kw["n"] = p.n
            if p.structured:
                kw["structured_outputs"] = StructuredOutputsParams(json=items[i]["schema"])
            return SamplingParams(**kw)

        def generate(chunk: list[int]) -> list[common.Row]:
            sampling_params = [sampling(i) for i in chunk]
            if sob_mode:
                outs = llm.generate([prompts[i] for i in chunk], sampling_params=sampling_params)
            else:
                outs = llm.chat(
                    [items[i]["messages"] for i in chunk],
                    sampling_params=sampling_params,
                    chat_template_kwargs=p.template_kwargs,
                )
            return [_row(items[i]["id"], out) for i, out in zip(chunk, outs, strict=True)]

        ckpt, done = common.load_checkpoint(out_dir)
        todo = [i for i in keep if items[i]["id"] not in done]
        progress({"stage": "generate", "n": len(keep), "resumed_items": len(keep) - len(todo)})
        t0 = time.time()
        generated = common.generate_in_chunks(
            todo,
            generate,
            every=p.checkpoint_every,
            expected_tok_s=p.expected_tok_s,
            ckpt=ckpt,
            done=done,
            progress=progress,
        )
        gen_s = time.time() - t0

    measured = {
        "download_s": round(download_s, 1),
        "load_s": round(load_s, 1),
        "generate_s": round(gen_s, 1),
        "attempt_output_tokens": generated,
        "model": p.model,
        "revision": p.revision,
        "model_path": Path(model_path).name,
        "memory_estimate": plan,
        "kv_cache_gb": plan["kv_gb"],
        "weights_gb": plan["weights_gb"],
        "checkpoint_gb": round(common.checkpoint_gb(model_path), 2),
        "params": p.model_dump(),
    }
    common.write_outputs(out_dir, items, lengths, done, measured)
