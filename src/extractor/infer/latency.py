"""C2 serving check and latency against the stock vLLM OpenAI server (§2 C2, §5.3). A worker job.

The server is vLLM's own `main()` in a child process (`infer/serve_entry.py`), listening on a
Unix socket inside the job directory: no TCP port is opened on the shared machine.
Input  `in/items.jsonl`: {"id", "messages", "schema"} per line.
Output `out/serve_check.json` (the C2 record `check_model.check_reference` reads),
`out/latency.json` (per-request times), `out/metrics.json`.
Measured: batch-1 end-to-end time per request (p50, p95), then throughput with `concurrency`
requests in flight, after the prefix cache is reset (the same items are sent twice).
"""

from __future__ import annotations

import contextlib
import http.client
import importlib.metadata
import json
import logging
import os
import socket
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import psutil
from pydantic import BaseModel, ConfigDict

from extractor import gpu_budget, hw
from extractor.infer import common, serve_entry
from extractor.remote.jobs import JobSpec

log = logging.getLogger(__name__)
SERVED_NAME = "model"
READY_TIMEOUT_S = 900.0  # model load plus kernel compilation on a busy shared machine
STOP_TIMEOUT_S = 60.0
REQUEST_TIMEOUT_S = 600.0


class Params(BaseModel):
    """Settings of one serving job. Nothing has a default: a job states them all."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str  # repo id or local path
    revision: str | None
    max_model_len: int
    max_tokens: int
    temperature: float
    kv_cache_dtype: str
    template_kwargs: dict[str, Any]
    structured: bool
    max_num_seqs: int
    max_num_batched_tokens: int
    language_model_only: bool
    # Tensor-name prefixes of the checkpoint that the engine does not load (a vision tower).
    unloaded_prefixes: tuple[str, ...]
    # Measured engine memory beyond weights and KV cache at this `max_num_batched_tokens`.
    overhead_gb: float
    # Requests in flight for the throughput figure.
    concurrency: int
    # Output tokens/s with `concurrency` requests in flight, stated before the run (§10.4).
    expected_tok_s: float
    # Answers sampled per request, sharing its prefill; None: one.
    n: int | None = None


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: Path, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = str(path)

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def call(sock: Path, method: str, route: str, body: Any = None) -> tuple[int, Any]:
    """One HTTP request over the server's Unix socket: (status, parsed JSON or None)."""
    conn = _UnixConnection(sock, REQUEST_TIMEOUT_S)
    try:
        payload = None if body is None else json.dumps(body)
        conn.request(method, route, body=payload, headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
        return response.status, json.loads(raw) if raw[:1] in (b"{", b"[") else None
    finally:
        conn.close()


def server_args(p: Params, model_path: str, sock: Path, gpu_gb: float, kv_gb: float) -> list[str]:
    """Command-line arguments of `vllm serve` for this job (stock flags only)."""
    args = [
        *("--model", model_path),
        *("--served-model-name", SERVED_NAME),
        *("--uds", str(sock)),
        *("--max-model-len", str(p.max_model_len)),
        *("--gpu-memory-utilization", str(hw.vllm_memory_utilization(gpu_gb))),
        *("--kv-cache-memory-bytes", str(int(kv_gb * common.GIB))),
        *("--kv-cache-dtype", p.kv_cache_dtype),
        *("--dtype", "bfloat16"),
        *("--seed", "0"),
        *("--max-num-seqs", str(p.max_num_seqs)),
        *("--max-num-batched-tokens", str(p.max_num_batched_tokens)),
        "--enable-prefix-caching",
    ]
    return [*args, "--language-model-only"] if p.language_model_only else args


def chat_body(p: Params, item: dict[str, Any]) -> dict[str, Any]:
    """The chat-completions request for one item."""
    body: dict[str, Any] = {
        "model": SERVED_NAME,
        "messages": item["messages"],
        "max_tokens": p.max_tokens,
        "temperature": p.temperature,
        "seed": 0,
        "chat_template_kwargs": p.template_kwargs,
    }
    if p.n:
        body["n"] = p.n
    if p.structured:
        schema = {"name": "answer", "schema": item["schema"]}
        body["response_format"] = {"type": "json_schema", "json_schema": schema}
    return body


def percentile(values: list[float], q: float) -> float:
    """The q-th percentile (0 to 100) by linear interpolation; the value itself for one."""
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[round(q) - 1]


def _timed(sock: Path, p: Params, item: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    status, reply = call(sock, "POST", "/v1/chat/completions", chat_body(p, item))
    seconds = time.time() - t0
    if status != http.client.OK or not reply:
        raise RuntimeError(f"chat completion for {item['id']} failed: {status} {reply}")
    usage = reply["usage"]
    return {
        "id": item["id"],
        "seconds": round(seconds, 4),
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "text": reply["choices"][0]["message"]["content"],
    }


def _wait_ready(server: subprocess.Popen, sock: Path) -> float:
    """Seconds until the server answers /health; raises if it exits or never does."""
    t0 = time.time()
    while time.time() - t0 < READY_TIMEOUT_S:
        if server.poll() is not None:
            raise RuntimeError(f"the server exited with code {server.returncode} while starting")
        if sock.exists():
            try:
                if call(sock, "GET", "/health")[0] == http.client.OK:
                    return time.time() - t0
            except OSError:
                pass
        time.sleep(1.0)
    raise TimeoutError(f"the server was not ready after {READY_TIMEOUT_S:.0f} s")


def _stop(server: subprocess.Popen, started: float) -> None:
    """Stop our own server process (checked by pid, start time and owner): SIGTERM makes
    vLLM drain and shut down; whatever is left after the timeout is killed with its children."""
    proc = gpu_budget.own_process(server.pid, started)
    if proc is None:
        server.wait()
        return
    family = [*proc.children(recursive=True), proc]
    proc.terminate()
    try:
        server.wait(STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        for member in family:
            with contextlib.suppress(psutil.Error):
                member.kill()
        server.wait()


def uncapped_gpu_processes(server_pid: int, proof_dir: Path) -> list[int]:
    """Server processes that hold accelerator memory without having set the allocator limit."""
    capped = {int(p.stem) for p in proof_dir.glob("*.json")}
    family = [server_pid, *(c.pid for c in psutil.Process(server_pid).children(recursive=True))]
    # Each process is judged by its own memory: the API server holds none, its engine does.
    return [
        pid
        for pid in family
        if pid not in capped and hw.accel_used_by_pids({pid}, children=False) > 0
    ]


def measure(sock: Path, p: Params, items: list[dict[str, Any]]) -> dict[str, Any]:
    """Batch-1 times for every item, then the same items with `p.concurrency` in flight."""
    single = [_timed(sock, p, it) for it in items]
    # Dev-mode route of the stock server; without it the second pass would hit a warm cache.
    reset = call(sock, "POST", "/reset_prefix_cache", {})[0] == http.client.OK
    t0 = time.time()
    with ThreadPoolExecutor(p.concurrency) as pool:
        together = list(pool.map(lambda it: _timed(sock, p, it), items))
    wall = time.time() - t0
    seconds = [r["seconds"] for r in single]
    return {
        "n": len(items),
        "p50_ms": round(percentile(seconds, 50) * 1000, 1),
        "p95_ms": round(percentile(seconds, 95) * 1000, 1),
        "mean_output_tokens": round(sum(r["output_tokens"] for r in single) / len(single), 1),
        "batch1_output_tok_per_s": round(sum(r["output_tokens"] for r in single) / sum(seconds), 1),
        "concurrency": p.concurrency,
        "prefix_cache_reset_before_concurrent_pass": reset,
        "concurrent_requests_per_s": round(len(items) / wall, 2),
        "concurrent_output_tok_per_s": round(sum(r["output_tokens"] for r in together) / wall, 1),
        "requests": single,
    }


def run(spec: JobSpec, in_dir: Path, out_dir: Path, progress: common.Progress) -> None:
    """Start the server under the reservation, check C2, measure latency, stop the server."""
    p = Params.model_validate(spec.params)
    items = common.read_items(in_dir / "items.jsonl")
    progress({"stage": "download", "n": len(items)})
    model_path = common.resolve_model(p.model, p.revision)
    weights = common.weights_gb(model_path, p.unloaded_prefixes)
    plan = common.memory_plan(weights, p.overhead_gb, spec.gpu_gb)
    log.info("memory estimate before reserving: %s", plan)
    progress({"stage": "reserve", "memory_estimate": plan})
    sock, proof = out_dir.parent / "server.sock", out_dir.parent / "engine_cap"
    proof.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_SERVER_DEV_MODE": "1",
        serve_entry.CAP_ENV: str(spec.gpu_gb - common.NON_ALLOCATOR_GB),
        serve_entry.PROOF_ENV: str(proof),
    }
    command = [sys.executable, "-m", serve_entry.__name__]
    command += server_args(p, model_path, sock, spec.gpu_gb, plan["kv_gb"])
    with (
        gpu_budget.reserve(spec.gpu_gb, job=spec.job_id, long_context=spec.long_context),
        (out_dir / "server.log").open("w") as server_log,
    ):
        progress({"stage": "load"})
        server = subprocess.Popen(command, env=env, stdout=server_log, stderr=subprocess.STDOUT)
        started = psutil.Process(server.pid).create_time()
        try:
            ready_s = _wait_ready(server, sock)
            uncapped = uncapped_gpu_processes(server.pid, proof)
            if uncapped:
                raise RuntimeError(f"server processes {uncapped} hold GPU memory without the cap")
            family = [server.pid, *(c.pid for c in psutil.Process(server.pid).children())]
            held = [round(hw.accel_used_by_pids({pid}, children=False), 2) for pid in family]
            models = call(sock, "GET", "/v1/models")[1]
            progress({"stage": "generate", "n": len(items)})
            result = measure(sock, p, items)
        finally:
            _stop(server, started)

    served = {
        "ok": True,
        "endpoint": "/v1/chat/completions",
        "vllm": importlib.metadata.version("vllm"),
        "trust_remote_code": False,
        "served_models": [m["id"] for m in models["data"]],
        "requests_answered": len(result["requests"]),
        "ready_s": round(ready_s, 1),
        "gpu_gb_server_then_children_at_ready": held,
    }
    (out_dir / "serve_check.json").write_text(json.dumps({"c2_serving": served}, indent=1))
    (out_dir / "latency.json").write_text(json.dumps(result, indent=1))
    # Each capped process leaves its allocator peak in its proof file when it exits; they
    # hold memory at the same time, so the job's peak is their sum.
    peaks = [json.loads(f.read_text()).get("peak_allocator_gb") for f in proof.glob("*.json")]
    metrics = {
        **{k: v for k, v in result.items() if k != "requests"},
        "output_tok_per_s": result["concurrent_output_tok_per_s"],
        **({"peak_allocator_gb": round(sum(peaks), 2)} if peaks and None not in peaks else {}),
        "ready_s": round(ready_s, 1),
        "memory_estimate": plan,
        "kv_cache_gb": plan["kv_gb"],
        "weights_gb": plan["weights_gb"],
        "model": p.model,
        "revision": p.revision,
        "model_path": Path(model_path).name,
        "backend": hw.backend(),
        "machine": hw.detect_machine_name(),
        "params": p.model_dump(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
