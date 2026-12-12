# program.md: Autonomous research to build the best near-9B (8 to 9B) long-context structured-extraction model

> **Read this entire file before you do anything.** Every section is binding. Anything marked *(default)* may change, but only with measured evidence, and you must log the change in `research/decisions.md`.
> **This program runs inside Claude Code** (recommended session model: Claude Fable 5.2). All Claude usage goes through Claude Code: this session, its subagents, and headless `claude -p` calls. **There is zero Anthropic API spend** (§3.2).
> You are fully autonomous: don't ask the human questions. Make decisions, log them, and keep going.
> **This is a very long-running task, and your context WILL be compacted.** This file is the only source of truth for the rules. Never rely on your memory of it. Follow §13b (requirement verifier and compaction safety) without exception.

---

## 0. Config (the human edits this block; you treat it as read-only)

```yaml
# ---- two machines (§3.4): this prompt runs on the Mac; the Linux box is a shared GPU worker ----
CONTROLLER: mac                     # runs this prompt and every Claude Code call; owns ALL data, evals, results
WORKER_SSH_HOST: linux-gpu          # ssh alias of the Linux GPU box, set by the human in ~/.ssh/config on the Mac
WORKER_ROOT: extractor-worker       # relative to the Linux user's home; the ONLY place you may write on Linux
LINUX_GPU_CAP_GB: 55                # (was 24 until 2026-12-09, §13b.5 J) hard cap on ALL your Linux GPU processes combined
LINUX_GPU_LONGCTX_CAP_GB: 45        # (was 30 until 2026-12-09, §13b.5 J) max size of ONE >=128K-token job, inside the 55; one at a time, only if actually free
LINUX_GPU_JOB_GB: 24                # (added 2026-12-09, §13b.5 J) size of one standard job; "free for a job" checks use it + the margin
LINUX_GPU_BURST_CAP_GB: 70          # (added 2026-12-09, TEMPORARY, §13b.5 J addendum 2) combined cap only while no other user's GPU process is present; checked at every reservation
LINUX_GPU_FREE_MARGIN_GB: 4         # always leave at least this much VRAM free for other users
LINUX_RAM_CAP_GB: 40                # of 123 GB; the box's swap is already full, never plan on swap
LINUX_CPU_THREADS: 16               # of 32
LINUX_DISK_BUDGET_GB: 80            # max size of WORKER_ROOT
LINUX_DISK_MIN_FREE_GB: 30          # never let the Linux filesystem's free space drop below this
MAC_GPU_CAP_GB: 30                  # of the Mac's 48 GB unified memory, all your GPU work combined
MAC_DISK_MIN_FREE_GB: 30            # never let the Mac's free disk drop below this
PLATFORM: auto                      # auto | linux-cuda | macos-mps. Detected at runtime (§3.0), never assumed
REFERENCE_BACKEND: linux-cuda-vllm  # the ONLY backend whose numbers count for the locked test, §14, and FINAL.md
PATHS:                              # relative to the repo root; env vars EXTRACTOR_<NAME>_DIR may override
  data: data
  cache: .cache
  runs: runs
  models: models
CLAUDE_ACCESS: claude-code-only     # NO Anthropic API / SDK calls, NO API spend
CLAUDE_CONCURRENCY: 4               # max parallel headless `claude -p` processes
GENERATOR_MODEL: claude-opus-5-5    # (was claude-fable-5-2 until 2026-12-06, §13b.5 H) teacher: benchmark + synthetic data + label verification + probe design
REVIEWER_MODEL: claude-opus-5-5     # very strict reviewer (gates in §13)
REFERENCE_MODELS: [claude-opus-5-5, claude-sonnet-5-5, claude-haiku-5-5]  # Fable removed 2026-12-06, §13b.5 H
MAX_PARAMS: 9.0e9                   # counts EVERY tensor in the shipped checkpoint
MIN_PARAMS: 8.0e9                   # stay NEAR 9B: the final model must use the capacity
TARGET_CONTEXT: 262144              # tokens
PUBLISH: false                      # never push weights/data anywhere unless true
HF_REPO: null
```

### 0b. Model switching: the config wins

The human may change any model in this config, or the Claude model running this session, at any time. The program must survive that without silently changing what is measured.

- **Single source of truth.** Model names in the rest of this file (for example "Fable 5.2" or "Opus 5.5") are shorthand for the **role**: `GENERATOR_MODEL`, `REVIEWER_MODEL`, `REFERENCE_MODELS`. If the config names a different model, the config wins. Code reads model IDs **only** from one config file. No model ID is hard-coded anywhere else.
- **Check before use.** At startup and after any config change, make one tiny `claude -p --model <id>` call per configured model. If a model is unavailable, stop that role and log a blocking item. **Never silently fall back** to another model.
- **Generator changed.** Frozen dev and test splits are **never** regenerated or mixed. Comparisons across versions are only valid on the same frozen splits. New benchmark items or training data from the new generator get a new version, with `generator_model` recorded per item. Re-run label verification and the §5.1b hardness checks on anything new.
- **Reviewer changed.** Re-run the most recent review gate with the new reviewer before trusting any earlier PASS. Strictness never drops: the reviewer prompt in §13 stays unchanged.
- **Session model changed** (the model running this loop). Treat it exactly like a compaction: run the §13b.4 procedure before acting. The rules, thresholds, and stopping conditions don't relax for any model.
- **Base model changed** (the open 8 to 9B model being trained). Model-specific facts are read from the model's own config, never hard-coded:
  - layer count, hidden size, and module names (training targets and interpretability hooks)
  - chat template and special tokens
  - RoPE and context settings
  - exact parameter count

  A new base model starts as a new baseline: run the full benchmark and §12b mechanistic evaluation first. Never carry over results, probes, or checkpoints from another architecture. C1 to C7 still apply.
- Record every model change in `research/decisions.md`, with the time and the exp_id it affects.

---

## 1. Mission

Build the best possible **open-weight "System-1" extraction model near 9B parameters**: at least 8.0B and at most 9.0B (C1). Don't settle for a smaller model. Use the full capacity.

> **North star since 2026-12-09: §13b.5 J.** An extremely accurate and extremely fast extraction model that works on real documents. The primary metric is SOB validation (text + image + audio) plus a real-document dev set. LeafBench is a guardrail. J wins wherever this file conflicts with it.

**The task.** The model gets a long context (up to 256K tokens), a question, and a JSON Schema. It must return one JSON object that:
- validates against the schema, and
- has leaf values that exactly match the truth,
- with no reasoning text, as fast as possible.

**What "best" means:**
1. Highest accuracy on the strong benchmark suite you will build (§5). This is primary.
2. Lowest end-to-end latency. This is secondary.

You maintain an accuracy/latency **Pareto frontier**.

**There is no time limit.** You don't stop until every condition in §14 is true.

---

## 2. Hard constraints on the deliverable model

| # | Constraint | Checked by |
|---|---|---|
| C1 | **Between 8.0e9 and 9.0e9 parameters** (near 9B), summing `numel` over every tensor in the shipped safetensors: vision towers, embeddings, MTP/draft heads, everything. If a base exceeds 9.0e9 only because of a vision tower, derive a text-only checkpoint and verify that it loads, scores the same, and lands in range. If it is still over 9.0e9, it is out, unless a careful prune (e.g. vocabulary or embedding trimming) brings it in range without a measured accuracy loss. Smaller models may be used as baselines, teachers for ablations, or speed references, **never as the final model**. | `check_model.py` |
| C2 | Serves with stock **vLLM** (version pinned in `pyproject.toml`) as an OpenAI-compatible **chat-completions** server. No `trust_remote_code` unless there is no alternative; justify it if used. | `check_model.py` |
| C3 | Returns JSON that works **both with and without** guided/structured decoding. Optimize for *without*. | Evaluate both |
| C4 | Accepts **262,144 tokens** (config and RoPE), and actually works at that length on the `long` suite | `check_model.py` + S1 |
| C5 | Ships as **merged full weights**: bf16 safetensors, tokenizer, `chat_template` that is **non-thinking by default**, and `generation_config.json`. No adapters. An FP8 variant is optional and reported separately. | `check_model.py` |
| C6 | Base model license allows fine-tuning and redistribution of weights. Record the license. | `research/notes.md` |
| C7 | **No base model is prescribed.** Choose by measurement (§6, §11). The organizers publish only constraints C1 to C5. | n/a |

**Unknowns about the downstream evaluator. Design for robustness to each:**
- **Exact prompt.** SOB has two variants (§16), and there may be paraphrases. Train and test on both variants plus paraphrased system prompts.
- **Structured decoding** may be on or off. Measure both.
- **How accuracy and speed combine.** Keep the Pareto frontier and ship two models (§15).
- **Private test distribution.** Assume it is a "variant" of SOB with long contexts and document-style inputs that need normalization. Your benchmark must cover this (§5).
- **Whether the 9B limit counts vision towers.** Assume it counts everything (C1).

---

## 3. Resources

### 3.0 Platform: macOS or Linux, nothing hard-coded

The default setup uses **both machines at once** (§3.4): this prompt runs on a **Mac with Apple Silicon**, and a shared **Linux box with an NVIDIA GPU** does the GPU work it does better. The human may also run everything on one machine, or move the controller between machines. Write every line so that the same repo, unchanged, works on both.

**One place for platform logic.** `src/extractor/hw.py` is the only module allowed to contain OS- or accelerator-specific code. At runtime it detects:
- OS and CPU architecture
- accelerator: CUDA, MPS, or CPU only
- total and free accelerator memory
- CPU core count and free disk space
- the locations of external binaries (`claude`, `nvidia-smi`) via `shutil.which`

Every other module asks `hw.py`. It never checks the platform itself.

**Never hard-code any of these:**
- absolute paths, home directories, usernames, or `/tmp`. Use `pathlib` paths relative to the repo root from `PATHS` in §0, and `tempfile` for scratch.
- device strings like `"cuda"` or `"cuda:0"`, GPU counts, memory totals, or core counts
- binary locations
- shell commands with GNU-only or BSD-only behaviour, such as `sed -i`, `readlink -f`, `date -d`, `timeout`, `nproc`, or `free`. Do scripted steps in Python, not shell.
- anything under `/proc`. Use `psutil` for PID liveness and process memory.
- filenames that differ only by case, because the default macOS filesystem is case-insensitive

**Processes.** macOS starts `multiprocessing` workers with `spawn`, not `fork`.
- Guard every entry point with `if __name__ == "__main__":`.
- Keep worker arguments picklable.
- Never rely on state inherited from a fork.
- Use the `filelock` package for every lock, including the GPU ledger.

**Dependencies.** One `uv.lock` must resolve for both OSes. uv's lock is universal; check resolution for the other OS too (for example `uv pip compile --python-platform`).
- Use environment markers for platform-only packages. Likely Linux-only: `vllm`, `bitsandbytes`, `flash-attn`, `liger-kernel`, `nvidia-ml-py`. Likely macOS-only: `mlx`, `mlx-lm`.
- Pull CUDA torch wheels on Linux through `[tool.uv.sources]` with a marker.
- Verify each package's platform support when you add it. Don't guess.

**Capability matrix.** Verify every cell in P0, because tools change, and record the result in `research/notes.md`.

| Capability | Linux + NVIDIA (CUDA) | Mac, Apple Silicon (MPS / MLX) |
|---|---|---|
| Batched eval inference | vLLM, pinned version | MLX-LM, or transformers on MPS |
| C2 serving check, §6.2 SOB fidelity check, latency numbers | Yes | **No: stock vLLM needs CUDA.** Report these as `PENDING-REFERENCE`, **never** as PASS. |
| LoRA / QLoRA training | PEFT + bitsandbytes | MLX-LM LoRA/QLoRA, or PEFT on MPS (no bitsandbytes 4-bit; verify) |
| Long-context (≥128K) training at ~9B | Yes, with the §3.1 measures | Probably impractical. Measure it; don't assume either way. |
| Memory cap | per-process fraction + NVML monitor | `torch.mps.set_per_process_memory_fraction` or the MLX memory limit, plus process-memory monitoring. Unified memory is shared with the OS, so leave room for it. |
| Interpretability tools | Yes | Mostly. Set `PYTORCH_ENABLE_MPS_FALLBACK=1` for missing ops, and check results against CPU on a small case. |

**Results across backends are not comparable.** Kernels, quantization, and decoding differ.
- Every `results.tsv` row records `machine` and `backend`. Every cache key includes the backend.
- KEEP/DISCARD decisions only compare a candidate with the incumbent **on the same backend and the same hardware**. If the incumbent was never scored there, score it there first.
- Locked-test numbers, §14 stopping, R4, and `reports/FINAL.md` use **only `REFERENCE_BACKEND`**. Progress made only on a Mac is **provisional** until it is reproduced on the reference backend.

**`uv run extractor doctor`.** Prints the detected platform, accelerator, memory, and binaries; which capabilities are available here; and which checks will be `PENDING-REFERENCE` on this machine. Run it in P0 and after every machine change.

**Changing machines.** Treat it exactly like a model switch (§0b):
1. Run the §13b.4 procedure.
2. Run `extractor doctor`.
3. Re-score the incumbent on the new backend before any comparison.

`STATE.md` records the current machine and backend. All stored paths (`runs/INCUMBENT`, `results.tsv`, manifests) are relative to the repo root, so the repo can move between machines intact.

**No reference machine available** (for example, only a Mac): write the exact ask in `BLOCKED.md` ("final acceptance needs a Linux + NVIDIA run") and keep going with everything else. **Never** declare the work finished without reference-backend results.

### 3.1 GPU: hard caps per machine, all your processes combined
- **Linux** (caps raised by the human on 2026-12-09, §13b.5 J):
  - `LINUX_GPU_CAP_GB` (55 GB; was 24) caps all our Linux GPU processes combined, in any mix of jobs.
  - `LINUX_GPU_LONGCTX_CAP_GB` (45 GB; was 30) is the most that one job at 128K tokens or more may reserve, inside the 55. Only one such job runs at a time.
  - `LINUX_GPU_JOB_GB` (24 GB) is the size of one standard job.
  - On top of that, the actually-free rule in §3.4 applies, because other people use this GPU.
- **Mac:** `MAC_GPU_CAP_GB` (30 GB of 48 GB unified memory; never above 35). macOS and the apps need the rest.
- One ledger per machine, kept on that machine. **Never exceed a cap.** If a stage truly can't fit, write the exact ask in `BLOCKED.md`. Never raise a cap yourself.
- Implement `gpu_budget.py`, a file-locked ledger (`.gpu_ledger.json`):
  - Every job reserves its GB before it touches the accelerator and releases it on exit, including crashes (`atexit` plus signal handlers).
  - If a reservation would push the total over the cap, the job waits.
  - Stale reservations whose PID is dead are reclaimed.
- Enforce the cap inside each process, with the backend-specific call chosen by `hw.py`:
  - **vLLM (CUDA):** set `gpu_memory_utilization = reserved_GB / total_GB`, and set `max_model_len` and `kv_cache_dtype` explicitly.
  - **PyTorch:** `torch.cuda.set_per_process_memory_fraction(...)` on CUDA, `torch.mps.set_per_process_memory_fraction(...)` on MPS.
  - **MLX:** set its memory limit (check the current API name for the installed version).
- Run a monitor that polls actual usage every 30 s through `hw.py`: NVML or `nvidia-smi` on Linux; `psutil` process memory plus MPS/MLX allocator stats on macOS. If your processes exceed the cap, kill **your own** newest job and log it. **Never touch a process you did not start.**
- **Run jobs in parallel whenever they fit**, for example two ~14 GB evals, or a LoRA training run plus a small eval. Idle budget is wasted time.
- Memory facts to plan around. Verify these yourself.
  - **What fits per job on Linux** (a 24 GB standard job, a 45 GB long-context job; before 2026-12-09 the limits were 24 / 30) (typical 8 to 9B with 36 layers and 8 KV heads, ~0.14 MB of bf16 KV cache per token; recompute for the real model):
    - eval up to ~32K tokens, bf16 weights: ~22 to 24 GB, fits the 24 GB cap
    - eval at 128K, bf16 weights + fp8 KV cache: ~30 GB, needs the long-context cap
    - eval at 256K: ~40 GB. It fits only as the one long-context job, under its 45 GB limit (§13b.5 J); before 2026-12-09 it did not fit. Prefer base models with a small KV cache per token (fewer KV heads, or hybrid/linear-attention layers): it decides whether 256K can be measured at all. Otherwise ask in `BLOCKED.md` for a one-off window.
    - QLoRA training (Qwen3.5-9B, `grad_window` 4096, measured 2026-12-08): ~64K tokens peaked at 22.8 GB, rows of 128K tokens or more at 29.1 GB. ~200K is estimated at 35–40 GB, inside the 45 GB long-context limit. Measure it.
    - Any fp8 KV cache or quantization must be identical for every model compared, and recorded.
  - 8 to 9B in bf16 is about 16 to 18 GB of weights, which leaves little KV cache. A 256K-token eval of 8 to 9B models will need fp8 KV cache, batch size 1, and chunked prefill. Long-context *training* at ~9B under these caps will need QLoRA (4-bit base), gradient checkpointing, chunked loss, and possibly activation offloading. Plan for it; don't shrink the model to dodge it.
  - Full fine-tuning with AdamW above about 1.5B params won't fit. Use LoRA, rsLoRA, DoRA, or QLoRA with gradient checkpointing, fused/chunked cross-entropy (e.g. Liger), packing, and 8-bit or paged optimizers.
  - Before every launch, compute a memory estimate (§10).

### 3.2 Claude access: Claude Code only, zero API spend

**Never call the Anthropic API.**
- Don't install or import the `anthropic` SDK.
- Don't use the Message Batches API, `curl`, or any other path to `api.anthropic.com`.

**Use only these three routes:**
1. **This Claude Code session**, for reasoning, planning, and writing code.
2. **Claude Code subagents** spawned from this session, with the model chosen per task. Use these for reviews, label audits, probe design, and research fan-out.
3. **Headless Claude Code** (`claude -p ... --model <id> --output-format json`), called from Python through `subprocess`. Use this for scripted, high-volume generation: benchmark items, synthetic training data, label verification, and frontier-ceiling runs.

**Billing safety.** Claude Code bills the API instead of the subscription whenever `ANTHROPIC_API_KEY` (or `ANTHROPIC_AUTH_TOKEN`) is set.
- Every subprocess that runs `claude` must be started with those variables **removed** from its environment.
- At startup, run `claude -p "ok" --output-format json` once and confirm from the output that it isn't using API-key auth.
- If it is, stop all Claude work and write the problem in `BLOCKED.md`.
- Never print or log credentials.

**Wrapper.** Write `src/extractor/claude_code.py`, a single wrapper around `claude -p`:
- **Portability:** find `claude` with `shutil.which`. Never read Claude Code's credential files, because they are stored differently on macOS (Keychain) and Linux. Rely only on the startup output check above.
- **Flags:** check every flag against `claude --help` before using it. Don't guess. Use:
  - the flags for model, output format, and system prompt
  - the flags that **disable all tools** (generation calls need no tools)
  - a max-turns limit of 1 for pure generation
- **Parsing:** read the JSON result. Extract the payload and validate it with `jsonschema` against the expected schema. On failure, retry with the validation error appended, at most 2 retries. Then give up and log the item as dropped.
- **Concurrency:** at most `CLAUDE_CONCURRENCY` parallel processes. On a usage-limit or rate-limit message, back off exponentially and keep doing GPU work in the meantime.
- **Cache** every result on disk, keyed by the SHA-256 of (model, system prompt, prompt, flags), so nothing is generated twice.
- **Log** every call (model, duration, success, cache hit) to `runs/claude_ledger.jsonl`.

| Role | Model | How |
|---|---|---|
| Teacher: generate benchmark and training data, verify labels, design probes | **Claude Fable 5.2** `claude-fable-5-2` | `claude -p --model claude-fable-5-2` through the wrapper, or a Fable subagent for design work |
| Strict reviewer (§13) | **Claude Opus 5.5** `claude-opus-5-5` | An Opus subagent or `claude -p --model claude-opus-5-5`, with the **highest effort/thinking setting your Claude Code version supports** (check `claude --help` and `/model`) |
| Frontier ceilings (references, not candidates) | Fable 5.2, Opus 5.5, Sonnet 5.5 `claude-sonnet-5-5`, Haiku 5.5 `claude-haiku-5-5` | `claude -p` with tools disabled, Claude Code's system prompt **replaced** by SOB's system prompt (if the flag exists), and SOB's exact user message. Mark them as *approximate* ceilings because Claude Code's harness may differ from a raw API call. |

**Throughput planning.** Headless Claude Code is slower and rate-limited compared with batch APIs.
- Generate as much as possible per call: many benchmark items per request, returned as a JSON array that is validated item by item.
- Generate truth-first JSON programmatically wherever you can, and use Claude only for prose and rendering.
- Queue generation so it runs in the background while the GPU works.

**Model checks.** Before first use, verify that each model ID works in your Claude Code install by making one tiny call per model.

### 3.3 Disk
- Check free space before downloads (`shutil.disk_usage`, not `df`). Mac: keep at least `MAC_DISK_MIN_FREE_GB` free. Linux: the §3.4 budget rules.
- On the Mac, keep adapters, not merged checkpoints: the incumbent's, every KEEP's, and the last two. Keep the final merged model. Compress predictions (zstd JSONL). Prune the rest.

### 3.4 Two machines: the Mac controls and stores, the Linux box does heavy GPU work

| | **Mac** (controller) | **Linux** (shared GPU worker) |
|---|---|---|
| **Runs** | This prompt (the master loop). **Every** Claude Code call: generation, reviews, the verifier agent. Code, ruff, pytest. Data building, decontamination, scoring, statistics, reports. | Only GPU jobs that the Mac launches. |
| **Stores** | **Everything permanent:** code, benchmark, datasets, training data, predictions, per-item scores, `results.tsv`, `runs/`, `STATE.md`, reports, adapters, the final model. | Only working copies that can be rebuilt, inside `WORKER_ROOT`. |
| **GPU work** | Smoke tests, quick screening, short-context interpretability, small-model experiments when Linux is busy. Results are provisional (§3.0). | Everything that counts: vLLM evals, baselines, adversarial-filtering inference, the SOB fidelity check, training (SFT, long context, RL), merging adapters, latency, final checks. |
| **Claude** | Yes. | **Never.** Claude Code is not used on Linux and no credentials go there. |

**The placement rule:** if the Linux disk were wiped, nothing would be lost. Everything there can be rebuilt from the Mac plus public downloads.

**Linux is a shared machine. Be a careful guest.**
- **Files.** Write only inside `WORKER_ROOT`. Every remote command sets these inside it: `HF_HOME`, `UV_CACHE_DIR`, `XDG_CACHE_HOME`, `TMPDIR`, `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`. One function builds this environment; never write it by hand. You may read an existing model from the human's own HF cache, but never write or delete there.
- **Deleting.** Only the janitor (`remote/janitor.py`) deletes. It resolves the real path and refuses anything outside `WORKER_ROOT`. Never run `rm -rf` built from variables in a shell string.
- **Never:** `sudo`, system packages, driver changes, editing shell profiles, crontab, or system services. Never read or change other users' files. Never stop or signal a process you didn't start: check the pidfile, owner, and start time first.
- **GPU.** Launch only if **both** hold:
  1. your Linux reservations + the request ≤ the combined cap (55 GB). A long-context request also must be ≤ 45 GB, with no other long-context job holding a reservation. And
  2. the VRAM **actually free right now** (NVML / `nvidia-smi`) ≥ the request + `LINUX_GPU_FREE_MARGIN_GB`.

  Otherwise wait with backoff and do other work. Other users' usage can grow at any time. If your job dies with out-of-memory because of that, requeue it, log it, and don't count it as an experiment result. Stop every vLLM server and GPU process the moment its job ends. Stop any of your processes that holds VRAM while idle for more than 10 minutes.
- **RAM, CPU, disk I/O.** Your processes together stay under `LINUX_RAM_CAP_GB` (sum of RSS via `psutil`). Run under `nice -n 10` and `ionice -c 3`. Cap threads at `LINUX_CPU_THREADS` (`OMP_NUM_THREADS`, tokenizer threads, dataloader workers).
- **Disk.** Before every download, transfer, or job, estimate its size. Go ahead only if:
  - size of `WORKER_ROOT` + the new size ≤ `LINUX_DISK_BUDGET_GB`, and
  - filesystem free space − the new size ≥ `LINUX_DISK_MIN_FREE_GB`.

  Otherwise the janitor evicts rebuildable items (least recently used first) and you check again. If it still doesn't fit, wait or write the ask in `BLOCKED.md`. Jobs that grow (training) get a size limit, checked at every save.

**What may live on Linux, and for how long:**

| Item | Size | Lifetime |
|---|---|---|
| uv environment (torch, vLLM, …) | ~10 to 15 GB | Kept. One copy. |
| Base model being trained, at a pinned revision | ~17 GB | At most 2 models on disk at once. Evicted when unused, re-downloaded when needed. |
| Baseline models | ~16 to 18 GB each | Download, run every pending item for that model in one batch, delete. |
| Merged checkpoint | ~17 GB | Only during its eval. Deleted once the Mac has verified the results. |
| Job inputs (eval items, training shards) | MB to a few GB | Deleted once the job's results are verified on the Mac. |
| Training state for resume (adapter + optimizer) | 0.1 to 2 GB | Until the job ends and the adapter is verified on the Mac. |
| Tokenized data, compile caches | a few GB | Least-recently-used eviction within the budget. |

**Batch the baselines.** Baseline models are deleted after use, so collect everything one baseline must run (evals plus adversarial filtering of new benchmark items) and run it once over the whole batch. Cache the outputs on the Mac, keyed by (model revision, item hash, prompt, decoding settings), so nothing is ever run twice.

**Moving things.**
- **The Mac always starts every connection.** Linux never connects to the Mac, because the laptop sleeps, moves, and changes networks.

| Direction | What |
|---|---|
| Mac → Linux | A code snapshot (`src/`, `configs/`, `pyproject.toml`, `uv.lock`; never `data/`, `runs/`, or `.venv`), the job spec, that job's input shards, and adapters to merge or evaluate |
| Linux → Mac | Predictions, per-item scores, metrics, logs, `env.txt`, interpretability summaries, trained adapters, and the final merged model |
| Downloaded directly on Linux | Base and baseline models from Hugging Face at a **pinned revision**. Never routed through the Mac. |
| Never moved | Claude credentials and HF tokens (if a gated model needs a login on Linux, ask the human in `BLOCKED.md`). Merged checkpoints to the Mac, except the final one. Datasets are never created on Linux. |

- **Protocol.** Use `rsync` over SSH, resumable (`--partial`), with text compressed (zstd). Every transfer carries a manifest with a SHA-256 per file.
  - The receiver writes into `.incoming/<transfer_id>/`, checks every hash, and only then renames the files into place. **Never read an unverified file.**
  - Delete the Linux copy only after the Mac copy is verified and recorded in the run.
- **Same code, same model.** Each job spec records the code hash (SHA-256 of the source tree plus `uv.lock`), the data hashes, and the model repo and revision.
  - Linux runs `uv sync --frozen` and refuses to start if any hash differs.
  - Never edit code on Linux.
- **Sleep and network loss.** Linux jobs run detached (`setsid`/`nohup` or `tmux`), each with a pidfile, a heartbeat, `status.json`, and resume support. They survive the Mac sleeping.
  - While the loop runs, the Mac stays on power and awake (`caffeinate -dims`).
  - After any reconnect, reconcile: list remote jobs, pull finished results, and resume dead jobs from their checkpoint.
- **Size before speed.** In P0, measure the link with one 1 GB test file. Estimate every large transfer before starting it. Move adapters (~100 MB), never merged weights (~17 GB), unless it's the final model.

**Keep both busy.** While Linux runs GPU jobs, the Mac does Claude Code work, data building, scoring, and analysis. The guest rules always win over keeping the GPU busy.

**When Linux is not free, use the Mac as much as possible.** Linux is "not free" when any of these holds:
- actually-free VRAM is below the request plus the margin
- the disk rules fail
- SSH doesn't answer

Then **never sit idle waiting**. Move every GPU task the Mac can do onto the Mac right away, under `MAC_GPU_CAP_GB`, with MLX or PyTorch on MPS:
- short-context LoRA/QLoRA training experiments (up to the length you measured as fitting, roughly 16 to 32K tokens)
- screening evals on a fixed, stratified dev subset (the same subset for every candidate)
- baseline screening, failure analysis, behavioral probes, and mechanistic evaluation at short lengths
- smoke tests and pre-flight optimization (§10)

And all CPU and Claude Code work, as always.

**Rules for Mac-only progress:**
- **Mac results stay provisional** (§3.0). A win on the Mac is a `PROVISIONAL-KEEP` and goes into a Linux confirmation queue.
- **Stacking.** You may build on provisional KEEPs, but **at most 3 unconfirmed ones in a row**. After that, explore other branches from the last confirmed incumbent instead of stacking further.
- **Calibration.** Measure how often a Mac screening decision matches the Linux decision, in P0 and again every 10 confirmations. If they agree less than 80% of the time, use Mac screening only to discard clear losers, never to stack.
- **Linux-only work waits in its queue.** This means 128K+ jobs, vLLM numbers, speed numbers, the locked test, and final checks. Never fake them on the Mac.
- **Linux comes back.** Probe Linux availability every 5 minutes with a cheap SSH and `nvidia-smi` check. When it frees up, run the **confirmation queue first**, oldest first, before any new Linux experiment.
- **Linux rejects a provisional KEEP.** Roll back to the last confirmed incumbent and re-check everything that was built on it.

**P0 prerequisites (the human).** If any of these fails, write it in `BLOCKED.md` and continue with Mac-only work:
- `ssh $WORKER_SSH_HOST true` works from the Mac with a key, no password.
- `uv` is installed on Linux.
- Linux has free disk ≥ `LINUX_DISK_BUDGET_GB` + `LINUX_DISK_MIN_FREE_GB` (about 110 GB).
- At least 28 GB of Linux VRAM is actually free (one standard 24 GB job plus the margin).

---

## 4. Tooling, repository, and code quality

**`uv` only.**
- `uv init`, then `uv add <deps>`, then `uv run ...`. Never use `pip`. Use Python 3.12. Pin versions through `uv.lock`, which stays on disk and is never committed.

**Git rule:**
- Right after `uv init`, make **exactly one commit containing only uv init's boilerplate**.
- After that, **never** run `git commit`, `git push`, `git stash`, `git reset`, `git checkout -- <path>`, `git clean`, or anything else that writes history or discards work.
- `git status` and `git diff` are fine.
- You version experiments with snapshots instead (§9).

**Ruff:**
- Configure in `pyproject.toml`: `line-length = 100`, `target-version = "py312"`, lint `select = ["E","F","W","I","B","UP","SIM","RUF","N","PERF","PL"]`, with justified ignores only.
- `uv run ruff format . && uv run ruff check .` must be **clean before every run**.
- `pyright` in basic mode is encouraged.

**Neat code:**
- Small single-purpose modules. Type hints everywhere. Pydantic or dataclass configs.
- No copy-paste: shared logic lives in one place. No dead code. No notebooks in the pipeline.
- Docstrings on public functions.
- Deterministic seeds.
- `logging`, not `print`. Metrics are emitted as JSON lines.
- Every script has `--help` and `--smoke`.
- **Experiments differ by YAML config, not by code edits** (`configs/`).

**Tests** (`uv run pytest`, must pass before every run):
- Scorer equivalence (§6.1)
- Prompt bytes match SOB exactly (§6.3)
- Leakage/decontamination guard
- Parameter counter
- JSON-extraction behaviour matches SOB's parser
- GPU ledger
- **Portability:**
  - A static scan fails on absolute paths, home directories, `/tmp`, `/proc`, device strings, or `nvidia-smi` anywhere outside `hw.py` and config.
  - `hw.py` detection is tested with mocks for linux-cuda, macos-mps, and cpu-only.
  - Unit tests run on CPU on either OS. Tests that need an accelerator are skipped with an explicit reason, and the verify report lists every skip.
- A **no-API guard:** the test fails if `anthropic` is importable from the project environment, or if any source file references `api.anthropic.com` or `ANTHROPIC_API_KEY` other than to delete it from a subprocess environment.

**Default layout:**
```
pyproject.toml  uv.lock  .python-version  README.md
configs/                    # yaml: models, data recipes, train, eval, experiments
src/extractor/
  constants.py              # SOB prompts copied verbatim (paths come from config, never constants)
  hw.py                     # the ONLY platform-specific module: OS/accelerator detection, memory, binaries (§3.0)
  gpu_budget.py
  sob/                      # vendored READ-ONLY SOB scorer (pinned commit) + thin wrapper
  bench/                    # suite builders, loaders, scoring, slicing, stats (paired bootstrap)
  synth/                    # truth-first generators (Fable), renderers, validators
  data/                     # training-set builders, long-context augmenters, decontamination
  train/                    # sft.py, rft.py, dpo.py, grpo.py
  claude_code.py            # the ONLY Claude access point: wrapper around headless `claude -p` (no API)
  infer/                    # vllm_offline.py (batched, CUDA), mlx_offline.py (macOS), latency.py (server); one interface
  analysis/                 # failure mining, clustering, behavioral probes
  interp/                   # mechanistic evaluation: linear probes, attention/retrieval heads, logit lens, patching, SAEs
  review/                   # opus_review.py, verifier_agent.py
  remote/                   # ssh.py (run, launch detached, status), sync.py (rsync + manifests + atomic rename),
                            # jobs.py (specs with code/data/model hashes), janitor.py (Linux budget; deletes only in WORKER_ROOT)
  verify/                   # requirement checks: one function per checklist ID (§13b)
  check_model.py
  cli.py
tests/
research/notes.md  research/decisions.md
requirements/checklist.yaml   # every MUST in this file, with IDs and checks (§13b)
STATE.md                      # compaction-safe live state (§13b)
reports/
bench_data/  runs/  ckpt/  final/   # gitignored
```

---

## 5. The benchmark: "ExtractBench". Build it before training anything.

SOB alone is too weak a target:
- its text contexts are short (about 1K tokens),
- its text comes only from HotpotQA,
- its image and audio splits are tiny.

Build a suite strong enough that a model that wins on it would win on any reasonable private variant of SOB.

**The benchmark must be very, very hard** (§5.1b). An easy benchmark gives a false sense of progress and can't separate good models from great ones. Difficulty is a requirement with numeric targets, not a nice-to-have.

### 5.1 Principles

**Truth-first construction.** Wherever possible:
1. Generate the gold JSON **first**.
2. Render the document from it, using templates plus Fable-written prose around the values.

The label is then correct by construction.

**Leaf verification.** Programmatically verify every gold leaf. Each one must be either:
- present verbatim in the context, or
- derivable by a documented deterministic rule (date to ISO, money to number, and so on).

Store the rule for each leaf.

**Independent label check.** Any model-written label needs a second, independent pass that agrees leaf for leaf: Fable, with a different prompt, not shown the first answer. On disagreement, regenerate or drop the item.

**Human-grade audit.** Opus 5.5 re-derives gold for a random 5% sample of every suite from the context alone. **The target is a label error rate of 1% or less.** If a suite is above that, fix its generator and rebuild it.

**Generator ≠ test.** Test splits use **domains, templates, prompt wordings, and seeds that are disjoint** from anything used for training data. Otherwise you are measuring memorization of the generator. S0 and S9 contain no Fable-generated content at all, which keeps the benchmark honest.

**Scoring.**
- SOB's `evaluate_record`, **unchanged**, is the scorer, so numbers stay comparable.
- Diagnostics are added on top. They never replace it.

**Slices.** Tag every item with:
- suite and domain
- context-length bucket and needle depth
- schema depth, number of leaves, and array sizes
- normalization type
- whether a null is expected
- adversarial type
- language

**Splits.** Each suite has a `dev` split, used for decisions, and a `test` split, which is **locked** and used only at milestones.
- Freeze both with a SHA-256 manifest. Never regenerate a frozen split. Create `v2` instead and re-baseline everything.

**Power.** Aim for **at least 1,000 dev items** per major suite, enough to detect about a 1-point difference. Always report 95% confidence intervals.

**Decontamination.** There must be zero overlap with any training data: by id, by `source_id`, and by MinHash near-duplicate check on contexts. Enforce this in tests.

### 5.1b Difficulty: make it very, very hard, but always fair

**Research first.** Before generating anything, do a dedicated deep-research pass (§7) on **how hard benchmarks are built and kept hard**. Write the findings into `research/hardness.md` and turn them into concrete generator features. Look at:
- **Adversarial filtering:** AFLite, HellaSwag-style filtering, Dynabench/adversarial human-and-model-in-the-loop collection.
- **Saturation-resistant design:** GPQA ("Google-proof"), Humanity's Last Exam, FrontierMath, SWE-bench Verified. How they avoid label noise and leakage.
- **Hard long-context design:** NoLiMa (no literal overlap between question and needle), RULER (variable tracking, multi-key and multi-value needles), BABILong, LongBench v2, HELMET, Michelangelo / latent-structure queries, "lost in the middle" findings.
- **Extraction-specific difficulty:** DocILE, Kleister, CUAD, and table-extraction benchmarks. What makes small models fail on real documents.
- **Item response theory (IRT)** and discrimination-based item selection, so hard items still separate strong models from weak ones.

**Difficulty knobs.** Every generator must expose these and push them to the hard end:
- **Length and position.** Contexts up to 256K tokens. Needles in the middle (30 to 70% depth). Values for one answer spread across positions more than 100K tokens apart.
- **Near-duplicate distractors.** Many of them: the same entity type and template, with values that differ by one digit, one character, one date, or one unit. For example, 40 invoices from the same vendor, where only one matches the question's constraints.
- **No lexical overlap.** Schema keys, descriptions, and questions that share no words with the passage holding the answer (NoLiMa-style). The model must link meaning, not match strings.
- **Multi-hop linking.** The value for one field depends on resolving another, for example "the billing contact of the subsidiary that signed the second amendment".
- **Superseded information.** Amendments, corrections, errata, and "updated" values appearing *after* the original. Quoted and draft values that must not be used.
- **Structure stress.** Arrays of 100 to 200 objects that must be complete and correctly ordered. Schemas with depth 6 and 300 leaves. Enums, nullable unions, and mixed integer/number/string types.
- **Normalization traps.**
  - Locale-specific numbers (`1.234,56`, `12,34,567.00` Indian grouping) and ambiguous dates resolved only by the document's locale.
  - Currency symbols shared by several currencies ($ for USD, CAD, AUD, SGD).
  - Units that need conversion, *only* when the schema description says so.
- **Null traps.** The requested field is absent for the target entity but present for a near-duplicate entity. Partially filled forms.
- **Format chaos.**
  - Noisy OCR: broken lines, hyphenation, multi-column bleed, headers and footers interleaved with body text, rotated table fragments.
  - Nested HTML tables and markdown tables with merged cells.
  - Email threads with quoted replies, and logs with interleaved processes.
- **Adversarial content.**
  - Instructions planted inside the context.
  - Fake JSON and fake schemas inside the context.
  - Braces and quotes inside values.
  - Unicode confusables, zero-width characters, and accents that must be copied exactly.
- **Multilingual.** Mixed scripts within one document. Transliterated names. Values that must stay in the original script.

**Adversarial filtering.**
1. Over-generate candidates, about 3 to 5 times the target size.
2. Run the candidates through every ≤9B baseline and through Claude Haiku 5.5 and Sonnet 5.5, all via Claude Code.
3. Preferentially **keep items that most models fail**, but keep the *failure causes diverse*: balance across the difficulty knobs so a suite isn't hard for just one reason.
4. Drop items that every model solves.
5. Run the filtering against the **baselines only, never against your own candidate models**, so the test set doesn't get tuned to your model.

**Fairness: every hard item must still be solvable and unambiguous.** Difficulty must come from the task, never from broken or ambiguous labels.
- Each item's gold must pass the leaf verification and independent label check in §5.1.
- In addition, an Opus 5.5 solver at maximum effort, **given the item plus a pointer to the evidence spans**, must reproduce the gold exactly. Any disagreement means the item is ambiguous: fix it or drop it.
- Every suite also keeps a 5% "solvability audit" sample that the reviewer re-derives from scratch.

**Hardness targets.** These apply to each suite's `dev` and `test` splits *(default; only tighten them)*:

| Target | Threshold |
|---|---|
| Best open ≤9B baseline, weighted Value Accuracy | **≤ 35%** |
| Best Claude ceiling (Fable 5.2 or Opus 5.5), weighted Value Accuracy | **≤ 70%** (there is real headroom even for frontier models) |
| Items that **every** ≤9B baseline fails | **≥ 40%** |
| Item discrimination (IRT or point-biserial) | High. Prune items that are pure noise (solved or failed at random across models). |

S0 (the official SOB) is exempt, because it's a fixed reference.

**Difficulty tiers.** Tag every item L1 to L5.
- Item weights are L1 = 1, L2 = 1, L3 = 2, L4 = 3, L5 = 4 *(default)*.
- In aggregation only, multiply each item's weight by SOB's complexity weight. Per-item scores still come from the unchanged `evaluate_record`.
- Target mix: at least 60% of items at L4 or L5. Keep some L1 to L3 items so progress early on is still measurable.

**Stay hard over time.**
- When the incumbent passes **70%** on any suite's dev split, build a **harder `v(n+1)`** of that suite with stronger knobs.
- Keep the old version for continuity, but make decisions on the newest version.
- Never let the benchmark saturate.

### 5.2 Suites (minimum set; add more if research shows a gap)

| Suite | Contents |
|---|---|
| **S0 `sob`** | Official SOB: text test (5,000), image (209), audio (115), scored exactly as the public leaderboard is. SOB validation (1,966) goes into `dev`. Use it to reproduce public numbers. |
| **S1 `long`** | SOB-style and doc-style items embedded in 8K, 32K, 64K, 128K, 200K, and 256K-token contexts. Needle depth from 0 to 100%. Random distractors and **near-duplicate distractors** (same entity type, different values). Multi-needle items whose values sit far apart. |
| **S2 `docs`** | Realistic documents: invoices, receipts, POs, bank and card statements, payslips, tax forms, insurance claims, lab reports, shipping manifests, contracts and NDAs, resumes, listings, catalogs, meeting minutes, email threads, chat logs, tickets, log files, HTML, markdown and CSV tables, and noisy OCR (headers and footers, multi-column, broken lines, OCR errors). Single- and multi-document. |
| **S3 `schema`** | Depth 4 to 6. Arrays of objects with 1 to 200 items. Enums, nullable unions, integer vs number vs numeric string, booleans, `additionalProperties:false`, schemas with 50 to 300 leaves, field names that differ from the document's wording, and formatting rules that live only in `description`. |
| **S4 `norm`** | Normalization required by schema descriptions: ISO-8601 dates and times, ISO-4217 currency codes, numeric money with no symbols or commas, units, percentages, E.164 phone numbers, country codes, case rules. |
| **S5 `absent`** | Unanswerable or missing fields (correct answer is `null`), tempting wrong values, partial information. Measures hallucination. |
| **S6 `conflict`** | Amended or corrected values, "latest" vs "original", quoted vs actual, light temporal reasoning. |
| **S7 `adversarial`** | Prompt injection inside the context, fake JSON inside the context, braces inside values, unicode and accents, very long strings, whitespace traps. |
| **S8 `multilingual`** | Non-English and mixed-language documents, including Indic languages mixed with English. Values stay verbatim in their original script unless the schema says otherwise. |
| **S9 `public`** | Converted public datasets found during research: candidates include CORD, SROIE, FUNSD, Kleister-NDA/Charity, CUAD, DocILE, SWDE, and long-context sets in the style of RULER, HELMET, NoLiMa, or LongBench v2. **Verify each one's license, availability, and label quality.** Include only clean, compatibly licensed sets. |

### 5.3 Score definitions

**DEV_SCORE** *(default weights)* is Value Accuracy on each suite's `dev` split, weighted per item by SOB complexity × difficulty tier (§5.1b). S0 uses SOB's own weighting. The suites are combined as:

| Suite | Weight |
|---|---|
| sob_text | 0.25 |
| long | 0.20 |
| docs | 0.20 |
| schema | 0.10 |
| norm | 0.08 |
| absent | 0.07 |
| conflict | 0.04 |
| adversarial | 0.03 |
| multilingual | 0.03 |

- S9 starts as a diagnostic. Once it's built, fold it in and re-score history.
- SOB image and audio are diagnostics only.
- If you ever change the weights, re-score every past experiment with the new weights.

**Guardrails** (an experiment that breaks any of these can't be kept):
- JSON pass rate ≥ 99% on every suite.
- No suite regresses beyond its noise band (the half-width of its CI).

**Speed** (`infer/latency.py`), measured on a fixed 200-item latency set stratified by length:
- vLLM OpenAI server at a fixed VRAM reservation
- batch-1 p50 and p95 end-to-end latency per request
- throughput at concurrency 16
- mean output tokens

### 5.4 Baselines: famous models

Run **every suite** on each of these.

**Open-model candidates.**
- Research the strongest as of today, and verify each one's existence, size, context, license, and vLLM support.
- **Final-model candidates must be 8.0B to 9.0B (C1).**
  - Starting list: Qwen3.5-9B (text-only, see C1), Qwen3-8B, Llama-3.1-8B-Instruct, Ministral 8B / Ministral-3 8B, GLM-4-9B, Gemma models in range, IBM Granite 4.0 models in range, NuExtract 2.0 8B (NuMind), Schematron-8B (inference.net), and interfaze-1-lite (check its size, license, and architecture).
- **Smaller references only** (never final): Qwen3.5-4B, Qwen3.5-2B, Qwen3-4B-Instruct-2507, Phi-4-mini-instruct, SmolLM3-3B, Schematron-3B, Granite micro/tiny.
- Add anything newer that you find.

**Larger open references that fit under the Linux caps** (for example, about 12 to 14B in FP8, if it fits in 24 to 30 GB). These are for reference only.

**Claude ceilings:** Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5, run through Claude Code (§3.2).

**Output:** `reports/baselines.md`, with per-suite and per-slice tables, latency, and a Pareto plot.

---

## 6. Verify everything before you trust it

1. **Scorer fidelity.** Re-score every published response file in the vendored SOB repo (`data/{text,images,audio}_responses/`) with your wrapper. Every model's weighted `leaf_value_em` must equal its published `eval_summary.json` value within 1e-9.
2. **End-to-end fidelity.** Run `inference-net/Schematron-8B` on the SOB text test. It fits under the Linux cap, and it must land within ±1.0 point of its published weighted Value Accuracy of 0.754. If it doesn't, find out why (template, prompt, decoding, vLLM version, `max_model_len`) **before going on**.
3. **Prompt fidelity.** Your prompts must be byte-identical to SOB's `SYSTEM_PROMPT`, its `build_user_message`, and the vLLM variant.
4. **Every number** in every report comes from a script whose exact command is logged next to it.
5. **Every external fact** you rely on (sizes, context lengths, licenses, library flags, API parameters) must be verified from a primary source and recorded in `research/notes.md` with its URL and access date. **This includes every fact in this file. Treat §16 as hints to verify.**

---

## 7. Deep research (do it first; redo it whenever progress stalls)

Use web search extensively: many queries, primary sources, papers, model cards, official docs, GitHub. Cover:

- **Small models.** The current strongest 8 to 9B instruct models (plus smaller references) for extraction and long context: native context, RoPE scaling, licenses, vLLM support, chat templates, thinking toggles.
- **SOB.** The paper (arXiv 2604.25359), its repo and issues, and any follow-ups. Structured-extraction fine-tunes (Schematron, NuExtract, Interfaze) and their recipes. JSON-schema benchmarks. The trade-offs of constrained decoding.
- **Long context on limited memory.** YaRN, LongRoPE, position interpolation, packing with correct masking, chunked loss, activation offloading, and context/ring parallelism. Long-context evals (RULER, HELMET, NoLiMa, LongBench v2, BABILong) and the documented ways small models fail there.
- **Post-training.** SFT, rejection-sampling fine-tuning, DPO/SimPO/KTO, GRPO/RLVR with verifiable rewards, distillation from frontier teachers, LoRA variants (DoRA, rsLoRA, PiSSA), and model merging (TIES, DARE, soups).
- **Speed.** vLLM latency for small models: prefix caching, CUDA graphs, FP8, chunked prefill, and speculative decoding or MTP heads (only if C1 and C2 still hold).
- **Mechanistic interpretability for evaluation.**
  - Linear probing with controls (Hewitt & Liang).
  - Retrieval and copy heads in long context (e.g. "Retrieval Head Mechanistically Explains Long-Context Factuality").
  - Logit and tuned lens.
  - Activation and attribution patching, causal tracing.
  - SAEs and transcoders, and attribution graphs / circuit tracing.
  - Steering vectors and representation engineering.
  - Which tools support which architectures today, and their memory needs.
  - Output: `research/interp.md`.
- **Novel ideas.** Look for recent unconventional post-training and long-context methods, and for gaps nobody has tried for extraction. Cross-check each idea against prior work before testing it. Output: `research/novel_ideas.md` (§11b).
- **Making and keeping benchmarks very hard.** Adversarial filtering, saturation-resistant design, hard long-context design, IRT item selection, and label-quality control for hard items. See the source list in §5.1b; go wider than it. Output: `research/hardness.md`.

Record each finding in `research/notes.md` as *claim → source → what it changes in our plan*. Turn findings into backlog items (§11).

---

## 8. Phases

| Phase | Work | Exit criterion |
|---|---|---|
| P0 Setup | uv, layout, ruff, tests, GPU ledger, vendored SOB, cached `claude_code.py` wrapper with the auth check from §3.2, **`requirements/checklist.yaml`, `extractor verify`, and `STATE.md`** (§13b) | ruff and pytest clean; Claude Code confirmed not to be using API-key auth; checklist coverage confirmed by an independent subagent; `extractor verify` runs |
| P1 Verify | §6, items 1 to 3 | All pass |
| P2 Research | §7 | `notes.md` written and backlog seeded |
| P3 Benchmark | §5 with Fable, including the hardness research and adversarial filtering in §5.1b | Label audit ≤ 1% error per suite, **every hardness target in §5.1b met**, then review gate **R1** passes |
| P4 Baselines | §5.4 | `reports/baselines.md`, plus `reports/interp/baselines.md` (§12b). Pick 2 to 3 bases **in the 8.0B to 9.0B range** to carry forward, by accuracy, speed, long context, mechanistic findings, license, and C1 to C6 |
| P5 Diagnose | §12 on the best baselines | Probe reports, prioritized backlog |
| P6 Pipeline review | Gate **R2** on the training and eval code before the first expensive run | R2 PASS |
| P7 Improve | The loop in §11 | Runs until §14 |
| P8 Finalize | §15, then gate **R4** | R4 PASS |

---

## 9. Experiment protocol (versioning without git commits)

**Defining an experiment:**
- Each experiment is one `configs/exp/<exp_id>.yaml`, plus code changes only when they are unavoidable.
- **Before running**, write `runs/<exp_id>/hypothesis.md`: one hypothesis, the expected effect, how it will be measured, and what result would falsify it.

**Snapshot before running:**
- `runs/<exp_id>/config.yaml`
- `runs/<exp_id>/code.diff` (`git diff` against the boilerplate commit, plus a tarball of untracked source files)
- `runs/<exp_id>/env.txt` (machine, OS and arch, backend, accelerator, driver and CUDA or macOS/Metal versions, uv.lock hash, torch, vLLM and MLX versions)

**Incumbent:**
- `runs/INCUMBENT` holds the exp_id and checkpoint path.
- To revert, restore code and config from the incumbent's snapshot. Never use git.

**Decision rule.** Use a **paired bootstrap** (10,000 resamples) over per-item scores on every `dev` split, candidate vs incumbent.
- **KEEP** when all of these hold:
  - the lower bound of the 95% CI on the DEV_SCORE gain is above 0,
  - every guardrail passes, and
  - no suite regresses beyond its noise band.
- **Speed rule:** if accuracy is equal within noise and the candidate is at least 10% faster at p50, keep it as a **frontier point**.
- Otherwise **DISCARD**: keep the logs and delete the weights.

**Logging.** Append one row to `runs/results.tsv` for **every** experiment, crashes included. Columns:

`exp_id, parent, base, method, DEV_SCORE, CI_low, CI_high, per-suite VA, json_pass, p50_ms, p95_ms, out_tok, gpu_hours, claude_calls, status, description`

**Locked test.** Score the locked `test` splits only at milestones: every 5th KEEP, and the final model.
- If DEV_SCORE rises across two milestones while the test composite falls, you're overfitting. Revert to the best-on-test incumbent and diversify the training data.

---

## 10. Pre-flight: make the code fast before you spend compute

Do all of the following before any run longer than about 10 minutes:

1. **Clean checks.** `ruff format`, `ruff check`, and `pytest` are all clean.
2. **Smoke test.** Run `--smoke` end to end on about 16 items or 20 steps. It must:
   - finish,
   - emit metrics, and
   - save a checkpoint that reloads and passes `check_model.py`.
3. **Memory.** Print an estimate (weights + gradients + optimizer + activations + KV). Reserve that plus 10% in the GPU ledger, then confirm the actual peak during the smoke run.
4. **Throughput.** Measure tokens/s in the smoke run against a stated expectation for this GPU. If it's **below 70%** of expectation, profile (torch profiler on both; nsys on CUDA, Instruments on macOS) and fix it before the full run.

   **Training checklist:**
   - bf16
   - FlashAttention or SDPA
   - packing with correct masking
   - gradient checkpointing
   - Liger or fused kernels
   - pre-tokenized cached datasets (no tokenizing inside the loop)
   - enough dataloader workers
   - no host-device syncs inside the loop
   - cheap periodic eval

   **vLLM inference checklist:**
   - offline batched `LLM.generate` with all prompts at once
   - prefix caching on
   - inputs sorted by length
   - CUDA graphs on (CUDA only; on macOS, apply the MLX equivalents you verified)
   - `max_num_seqs` and `max_num_batched_tokens` tuned
   - one model load per eval that covers all suites

5. **Caching.** Never recompute baseline outputs, teacher outputs, or tokenization. Key every cache by (model hash, data hash, config hash).
6. **Run hygiene.**
   - Launch long runs in the background.
   - Checkpoint every N steps and support resume.
   - Watch loss and throughput. Kill a run early on NaNs, loss spikes, or a throughput collapse.

---

## 11. The improvement loop (P7: repeat until §14)

```
LOOP:
  1. Read results.tsv, the latest failure analysis (§12), probe reports, research notes.
  2. Pick ONE hypothesis: highest expected DEV_SCORE gain per GPU-hour. Write hypothesis.md.
  3. Pre-flight (§10).
  4. Run (use parallel GPU slots where they fit under each machine's cap).
  5. Evaluate on all dev suites + latency set. Apply the decision rule (§9).
  6. Failure analysis + behavioral probes (§12) + mechanistic evaluation (§12b) on the result;
     update the backlog, and add novel ideas (§11b) that the findings suggest.
  7. Log the row in results.tsv; update INCUMBENT on KEEP; update STATE.md; run `extractor verify` (§13b).
  8. Every 5th KEEP: locked-test milestone. Every 10th KEEP: review gate R3 (§13).
  9. If 10 consecutive experiments produce no KEEP: do a fresh research round (§7) before continuing.
 10. Every 5th experiment, or right after any context compaction: run the fresh-context verifier agent (§13b).
```

**Default backlog** (re-rank continuously from evidence):

1. **Output behaviour.**
   - Non-thinking chat template by default.
   - Compact single-line JSON, keys in schema order, every key present.
   - **EOS immediately after the closing `}`.**
2. **SFT on SOB train**, decontaminated against every eval split. Use prompt variants A and B plus paraphrased system prompts.
3. **Truth-first synthetic training data** from Fable. Mirror the suite *categories* but use disjoint templates and domains from the test splits.
4. **Long-context curriculum** from 4K up to 256K, with near-duplicate distractors.
   - Configure RoPE or YaRN.
   - Train at the longest length that fits under the Linux caps (§3.1), then verify extrapolation beyond it.
5. **Data for failure modes:** null and absent fields, conflict resolution, injection robustness, normalization rules.
6. **Rejection-sampling fine-tuning** from the incumbent. Score samples with `evaluate_record` and keep only perfect ones.
7. **Distillation** of Fable outputs on unlabeled documents. Keep only verified outputs.
8. **DPO** on (correct, near-miss) pairs mined from failures.
9. **GRPO/RLVR**, with reward = SOB's gated leaf exact-match minus a small output-length penalty.
10. **Hyperparameter sweeps**, one variable at a time.
11. **Merge** strong checkpoints (linear, TIES, DARE) for robustness.
12. **Speed, staying near 9B.**
    - Trim output tokens.
    - Make an FP8 variant, reported separately.
    - Try speculative decoding or MTP heads, only if they still fit C1 and C2.
    - Tune prefix caching and chunked prefill.
    - **Don't shrink the model.**
13. **Novel approaches (§11b).** At any time, at least 3 novel ideas must be in the backlog. Run at least one novel experiment for every 4 standard ones.

---

## 11b. Novelty mandate: invent, don't just follow recipes

Standard recipes (SFT, then DPO, then GRPO) are the floor, not the plan. You must **come up with and test novel approaches**: ideas that aren't in the standard playbook, motivated by your failure analysis and mechanistic findings (§12, §12b).

**Every novel idea:**
- gets an entry in `research/novel_ideas.md`: the idea, the mechanism it targets, the evidence that motivated it, the closest prior work found by a web search (so you know whether it really is new), and a falsifiable prediction;
- must **ship as a stock architecture** (C2). Training-time additions such as auxiliary heads, extra losses, and attention biases must be folded into standard weights or dropped at export, and the exported model re-verified.

**Directions to explore** (examples; go beyond them):
- **Copy and evidence objectives.**
  - An auxiliary span-pointer or evidence-localization loss: predict where each value comes from, then drop the head at export.
  - Token-level rewards from per-leaf correctness, instead of one sequence-level reward.
- **Targeted training.**
  - Identify retrieval or copy heads and the layers responsible for distractor confusion (§12b), then fine-tune or up-weight only those components.
  - Train LoRA only on the layers that mechanistic analysis implicates.
- **Contrastive data.**
  - Train on near-duplicate pairs that differ in one value, so the model is forced to bind values to the right entity.
  - Counterfactual augmentation: edit a value in the context and require the output to change with it.
- **Steering baked into weights.** Find directions for "answer is absent" (null awareness) or "superseded value", and merge them into the weights or a bias. Validate causally.
- **Distilled System-2.** Train with explicit evidence-then-answer traces from Fable, then distill into a direct-answer, System-1 model with no visible reasoning.
- **Long-context attention shaping.** Regularize attention entropy or penalize mass on distractors at long lengths, using position-aware curricula driven by the depth curves from probes.
- **Capacity re-allocation within 8 to 9B.** Depth up-scaling or layer duplication from a smaller strong model, vocabulary trimming, or merging specialists (long-context, docs, normalization) into one 9B model with TIES or DARE.
- **Probe-guided data selection.** Pick training items where internal probes show the model "knows" the answer but fails to output it, versus items where it never locates the evidence. Treat the two differently.

Novel ideas go through the same decision rule as everything else (§9). Write up negative results too.

---

## 12. Failure analysis and behavioral probes (how the model actually gets better)

Run this after every baseline and every KEEP.

1. **Mine failures** on dev by diffing gold leaves against predicted leaves. Put each failure in a bucket:

   | Group | Buckets |
   |---|---|
   | Format | `parse_fail`, `think_leak`, `truncated` |
   | Structure | `schema_invalid`, `missing_key`, `extra_key`, `array_len`, `array_order`, `type_error` |
   | Values | `near_miss_string` (token-F1 ≥ 0.8), `normalization_error` |
   | Grounding | `distractor_confusion` (the prediction is a verbatim value from the wrong place in the context), `hallucinated` (not in the context and not derivable) |
   | Nulls | `null_vs_value`, `value_vs_null` |

2. **Concentrate.** Cross every bucket with the slice tags (length, depth, domain, schema size, language) to find where the failure rate piles up.
3. **Explain.** For each top cluster, write a causal hypothesis. For example:
   - "it loses needles beyond 64K at depths of 30 to 60%"
   - "it picks the first matching entity instead of the one the question constrains"
   - "it drops optional keys at nesting depth 3"
   - "it reformats numbers"
4. **Build behavioral probes.** A behavioral probe is a minimal, controlled, truth-first test set (50 to 200 items) that **varies one factor and holds everything else fixed**. Examples:
   - a needle-depth sweep at a fixed length
   - a length sweep at a fixed depth
   - the same document with and without a distractor
   - the same field with and without a schema description
   - a key renamed
   - array size swept from 1 to 200
   - number-format variants
   - with and without an injection

   Save each probe to `bench_data/probes/<name>/`, with a README that states the hypothesis and the curve you expect.
5. **Run the behavioral probes** on the model and on a Claude ceiling model, so you know what is achievable. Run the mechanistic analysis (§12b) on the same items to find *where inside the model* it fails. Confirm or reject the hypothesis from both. Write `reports/probes/<name>.md` with plots and a conclusion.
6. **Fix.** Design the fix (data, template, curriculum, objective, or a novel idea from §11b) and run it as an experiment. **Every probe becomes a permanent regression test.**

---

## 12b. Mechanistic evaluation: use interpretability tools as part of the evaluation

Scores say *that* the model fails. Mechanistic interpretability says *why*. Run this mechanistic evaluation on the chosen baselines and on **every KEEP**, and write the results to `reports/interp/<exp_id>.md`.

These are **diagnostics that guide decisions**. They never replace DEV_SCORE as the keep/discard criterion.

**Tools.** Research what currently works best for the chosen architecture, and verify support before relying on it. Candidates:
- `nnsight` (works with any HF model)
- TransformerLens
- pyvene
- baukit
- SAELens and published sparse autoencoders or transcoders for the base model, if they exist
- attribution-graph / circuit-tracing tools (for example, the open `circuit-tracer`)
- tuned lens and logit lens

Install them with `uv add`. Keep every interp job under its machine's GPU cap and ledger: hook at shorter lengths, sample positions, and offload activations to disk.

**Required analyses** (each on a fixed, frozen set of 300 to 1,000 items drawn from the dev suites and behavioral probes):

1. **Linear probes on the residual stream**, layer by layer. Questions to answer:
   - (a) **evidence localization:** does the model internally mark the token span that holds the gold value?
   - (b) **target-entity identification:** among near-duplicates, does it represent which entity the question constrains?
   - (c) **null awareness:** does it "know" a field is absent?
   - (d) **superseded-value awareness.**

   Report probe accuracy by layer, context length, and needle depth. Validate every probe with **control tasks and selectivity** (Hewitt & Liang), random-label and random-layer baselines, and held-out splits, so a probe that merely memorizes doesn't count.
2. **Attention and retrieval-head analysis.**
   - Identify retrieval and copy heads.
   - Measure the attention mass placed on gold evidence vs. distractors, as a function of length and depth.
   - Track how these heads change across checkpoints.
3. **Logit lens / tuned lens on value tokens.** At which layer does the correct value become top-1? How often is it formed and then **overwritten**, for example by a distractor, a format token, or a premature EOS?
4. **Causal tests.**
   - Run activation patching (clean vs. corrupted context, for example with the distractor swapped) and attribution patching to localize the components that cause distractor confusion and hallucination.
   - Every claim of the form "component X does Y" must be **causally validated** by ablation or patching, not just by correlation.
5. **Failure attribution.** Classify each wrong leaf as one of:
   - **never located** (evidence not represented)
   - **located but mis-bound** (wrong entity)
   - **known but not emitted** (the probe is right but the output is wrong)
   - **format or copy corruption**

   Track this breakdown per experiment. It is the main signal for choosing the next hypothesis and for spotting novel ideas (§11b).
6. **Interpretability-informed checks.** Optionally test whether a steering direction or targeted component edit fixes a failure class. Promote it to a training-time idea (§11b) only if it holds up causally.

**Mechanistic summary.** Add a compact summary per experiment to `runs/<exp_id>/interp_summary.json`:
- probe accuracy at the best layer for (a) to (d)
- the evidence-attention ratio
- the failure-attribution breakdown

Include these summary columns in the final report.

---

## 13. Review gates: Claude Opus 5.5 as a very, very strict reviewer

**The reviewer tool.** Implement `review/opus_review.py`. It runs **through Claude Code only**: either an Opus 5.5 subagent, or `claude -p --model claude-opus-5-5` via `claude_code.py`. It never uses the API.

Give the reviewer read access to the repo with read-only tools (Read, Grep, Glob, and Bash limited to read-only commands), so it can inspect files and re-run checks itself. It must not be able to edit anything.

It reviews the relevant artifacts:
- code and diffs
- configs
- sampled data items with gold
- reports
- `results.tsv`
- behavioral-probe reports and mechanistic (interp) reports
- prior reviews and the fixes made for them

It runs at the highest effort/thinking setting your Claude Code version supports. It must return this verdict, which `opus_review.py` validates with `jsonschema`:

```json
{"verdict": "PASS" | "FAIL",
 "blocking":     [{"id": "", "area": "", "evidence": "", "why_it_matters": "", "required_fix": ""}],
 "non_blocking": [{"id": "", "area": "", "evidence": "", "suggestion": ""}],
 "unverified_claims": ["..."]}
```

**Reviewer system prompt.** Use this verbatim:

> You are an adversarial, extremely strict reviewer of an ML research project. Assume every result is wrong until the evidence provided proves otherwise. Report findings only; never praise. Check, at minimum:
> (1) the metric is faithful to the SOB scorer, which must be unmodified;
> (2) there is no data leakage or contamination between training data and any eval split, including generator-template overlap;
> (3) label quality: re-derive gold for at least 20 sampled items from their contexts yourself and report every mismatch;
> (4) statistical validity: CIs, paired tests, multiple comparisons, cherry-picking, dev overfitting;
> (5) compliance with C1–C7, including an exact parameter count, the per-machine GPU caps (Linux 24 GB, 30 GB for long context; Mac 28 GB) and the Linux guest rules (§3.4), and the git rule;
> (6) reproducibility: every number must map to a logged command;
> (7) code correctness, efficiency, and neatness, with ruff and pytest clean;
> (8) fairness of the speed measurements and the baselines (same prompt, same decoding, same hardware budget);
> (9) benchmark hardness: the §5.1b targets are met with evidence, difficulty comes from the task rather than from ambiguous or wrong labels, failure causes are diverse, and the adversarial filtering never used the candidate models. A benchmark that is too easy is a blocking issue;
> (10) mechanistic rigor: every probe has control tasks, selectivity, and held-out evaluation; every "component X does Y" claim is causally validated; interp findings are not over-claimed;
> (11) model size: the final model is between 8.0e9 and 9.0e9 parameters by exact count;
> (12) novelty: novel ideas were genuinely tried, are documented with their closest prior work, and negative results are reported honestly.
> Any claim without evidence is a blocking issue. If you cannot verify something from the material provided, list it in unverified_claims and FAIL.

**Gates:**
- **R1:** after the benchmark is built
- **R2:** before the first expensive training run
- **R3:** every 10th KEEP
- **R4:** final

A gate passes **only** with `PASS` and zero blocking items.
- Fix every blocking item, then rerun the review as a fresh request that includes the previous findings and how each was fixed.
- Store each review as `reports/reviews/<gate>_<n>.json`.
- Non-blocking items go into the backlog.

---

## 13b. Requirement verifier and compaction safety (nothing may be lost)

This program runs for a very long time. Your context **will** be compacted or summarized, more than once.

Summaries drop details: a threshold, a "never", an edge case. Every requirement in this file must survive compaction. Three mechanisms guarantee that.

### 13b.1 Requirements checklist (built in P0)

**Build it.** Read this file **line by line** and turn **every** rule, threshold, "must", "never", target, and deliverable into an entry in `requirements/checklist.yaml`:

```yaml
- id: R-042
  source: "§3.1"                     # section of program.md
  text: "Your Linux VRAM never exceeds LINUX_GPU_CAP_GB (24), or LINUX_GPU_LONGCTX_CAP_GB (30) for long-context jobs"
  check: auto                        # auto | evidence | review
  how: "verify.gpu.ledger_history_never_exceeds_cap"   # function in src/extractor/verify/
  when: [every_experiment, phase_exit, final]
```

- **auto:** the rule can be checked by code. Implement it as a function in `src/extractor/verify/`.
- **evidence:** the rule needs a file or report. Point to it, and have the verifier check that the file exists, is current, and has the required content.
- **review:** the rule needs judgement. The fresh-context verifier agent (§13b.3) checks it.

**Check coverage.** A **separate subagent with a fresh context** (Opus 5.5) receives only `program.md` and `checklist.yaml`. It lists every requirement in `program.md` that is missing, merged, or weakened in the checklist.
- Repeat until it finds zero gaps.
- Whenever `program.md` changes, rebuild the checklist and redo this coverage check.

### 13b.2 Automated verifier: `uv run extractor verify`

**What it does.** It runs every `auto` and `evidence` check and writes `reports/verify/<timestamp>.json`. Any FAIL **blocks progress**: fix it before doing anything else.

**Edge cases it must check (minimum list; add more):**

**Resources**
- Each machine's GPU ledger history never exceeded its cap (Linux 24 GB, or 30 GB for a long-context job; Mac 28 GB), **including parallel jobs** and the moments when a crashed job held a reservation.
- No stale reservations remain.
- No `claude` subprocess was started with `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` in its environment. Log the sanitized environment keys for every call.
- `claude_ledger.jsonl` shows no API-key auth.
- The `anthropic` package is not installed.

**Git and tooling**
- `git log` shows exactly **one** commit, and it contains only uv-init boilerplate.
- `git stash list` is empty.
- No forbidden git commands appear in the shell history or the logs.
- ruff format, ruff check, and pytest are all clean.
- `uv.lock` exists, and `pip` was never used.

**Scorer and benchmark integrity**
- The vendored SOB scorer files match their pinned SHA-256 hashes.
- Every frozen benchmark split matches its manifest hash.
- Decontamination shows zero overlap (id, `source_id`, MinHash).
- No training data was generated from test-split templates, domains, or seeds.
- The §5.1b hardness targets are met for every suite, on the current benchmark version.
- The label audit is at or below 1% for every suite.
- Prompts are byte-identical to SOB (both variants).

**Experiments**
- Every `runs/<exp_id>/` has all of these: `hypothesis.md` written **before** its start time, `config.yaml`, `code.diff`, `env.txt`, and a `results.tsv` row, including crashed runs.
- Every KEEP has:
  - a paired-bootstrap result with CI_low above 0,
  - passing guardrails,
  - `interp_summary.json`,
  - a failure analysis, and
  - updated behavioral probes.
- Locked test splits were scored only at milestones, with no extra access. Log every read of a test split.
- The novel-to-standard experiment ratio is at least 1:4.
- At least 3 novel ideas are in the backlog.
- Review gates R1, R2, and R3 happened on schedule, each with a PASS file.

**Model compliance** (every candidate checkpoint and every final model)
- Exact parameter count is in [8.0e9, 9.0e9], counting every shipped tensor.
- No adapters remain, and no auxiliary or training-only heads remain.
- The checkpoint loads in stock vLLM without `trust_remote_code`, or with a documented justification.
- The config allows 262,144 tokens.
- The chat template is non-thinking by default.
- 20 sample outputs contain no `<think>` and no code fences.
- The model was evaluated both with and without structured decoding.
- The license is recorded.

**Two machines** (§3.4)
- In every logged Linux snapshot: `WORKER_ROOT` ≤ `LINUX_DISK_BUDGET_GB`, filesystem free ≥ `LINUX_DISK_MIN_FREE_GB`, your VRAM ≤ the applicable cap, the free margin was respected at every launch, and your RAM ≤ `LINUX_RAM_CAP_GB`.
- Nothing was written outside `WORKER_ROOT`. Check that the cache variables were set for every remote command, and check the modification times of `~/.cache/huggingface`, `~/.cache/uv`, `~/.cache/vllm`, `~/.triton`, and your files in `/tmp`.
- None of your processes holds Linux VRAM without an active job, and no remote job is orphaned.
- Every kill-log entry matches one of your own pidfiles.
- Every Linux → Mac artifact has a verified manifest. Nothing exists only on Linux: every result and adapter in `results.tsv` is on the Mac.
- Every remote job's code hash, data hashes, and model revision match its spec.
- No Claude Code call and no credential ever touched Linux.
- The Mac stayed above `MAC_DISK_MIN_FREE_GB`, and Mac GPU work stayed under `MAC_GPU_CAP_GB`.
- No idle waiting. Flag any period longer than 30 minutes where Linux was not free, Mac-capable work was in the backlog, and the Mac GPU sat idle.
- No more than 3 unconfirmed provisional KEEPs were ever stacked. The confirmation queue ran first whenever Linux freed up. No Linux-only number came from the Mac.

**Portability** (§3.0)
- The static scan finds no hard-coded paths, devices, binaries, or `/proc` use outside `hw.py` and config.
- `uv.lock` resolves for both Linux and macOS.
- Every `results.tsv` row records machine and backend, and every KEEP compared runs on the same backend and hardware.
- No reference-only check is reported as PASS from a non-reference backend. They show `PENDING-REFERENCE` instead.
- `STATE.md` names the current machine and backend, and `extractor doctor` ran after the last machine change.

**Model configuration** (§0b)
- No model ID appears in `src/` outside the single config file.
- Every configured Claude model answered the availability check, and no fallback model was used.
- Every benchmark item and training example records its `generator_model`.
- Frozen split hashes are unchanged across any generator change.
- After any reviewer change, the latest gate was re-run with the new reviewer.

**Bookkeeping**
- `STATE.md` is newer than the latest experiment.
- `research/decisions.md` logs every change to a *(default)*.
- No report number lacks a logged command.

**When it runs:**
- after every experiment,
- at every phase exit,
- before every review gate,
- **immediately after any context compaction or resume**, and
- before stopping.

### 13b.3 Fresh-context verifier agent (`review/verifier_agent.py`)

An Opus 5.5 subagent, or `claude -p --model claude-opus-5-5`, **with no access to your conversation history**. It receives:
- `program.md` in full
- `requirements/checklist.yaml`
- `STATE.md`
- the latest `extractor verify` report
- the tail of `results.tsv`
- read-only access to the repo

**Its job:** find any requirement or edge case that the current state, plan, or code violates, has silently dropped, or has weakened. It is especially looking for anything lost through compaction. Examples:
- a threshold that drifted
- a rule followed only partly
- a suite left out of evaluation
- a forgotten "never"

It returns the same verdict JSON as §13. Fix every blocking item before continuing.

**When it runs:**
- every 5 experiments,
- after every compaction or resume,
- at every phase exit, and
- before stopping.

### 13b.4 Compaction-safe state: `STATE.md`

Keep `STATE.md` current after **every** meaningful step, not just at the end. It holds:
- the current phase and step
- the incumbent (exp_id, checkpoint, DEV_SCORE with CI)
- running jobs on **each machine**: host, job ID, PIDs, GPU reservations, expected finish, and how to resume each one
- the last Linux resource snapshot: actually-free VRAM, your VRAM, `WORKER_ROOT` size, filesystem free, RAM
- Linux status (free / not free and why, since when), the Linux confirmation queue, and the provisional KEEPs that are not yet confirmed
- the in-flight hypothesis
- the top 10 of the backlog
- the novel-ideas count and the ratio
- the KEEP count and the next milestone or gate
- open blocking items
- the last verify result
- the exact next action

**After any compaction, resume, or model switch (§0b)** (you can tell when you see a summary of earlier work, or you're unsure about a detail), you must, **before taking any other action**:
1. Re-read **this entire file**.
2. Re-read `STATE.md`, the latest verify report, and the tail of `results.tsv`.
3. Run `uv run extractor verify`.
4. Run the fresh-context verifier agent.
5. Fix everything that either one flags.
6. Only then continue from the "exact next action" in `STATE.md`.

**Never** replace this file with your own summary of it. When in doubt about a rule, re-read the relevant section. Don't trust your recollection.

### 13b.5 Human amendment 2026-12-06

> **Provenance.** Received by the running session on 2026-12-06 at 02:10 IST from the reviewing agent in T3 thread `96dd416c-d2fd-485a-8c27-7c88e2173f48`, which the human asked to review this run and to "send the thread steps". The wording below was composed by that agent at the human's request; the human did not type it into this file. The session appended it as received. The human may confirm, edit, or delete this block at any time. Until then it is followed as their instruction.

The text of §13b above is unchanged. **Where this amendment conflicts with it, the amendment wins.**

**Why.** §13b.4 forced a frozen ~20-minute verifier run after every compaction, while compactions came every 25 to 35 minutes. No GPU job ran for over two hours.

- **A. Verifier timing.** [J/U1 supersedes: at most once a day, detached, never gating a launch; only safety-class checks matter.] The fresh-context verifier (§13b.3) no longer runs after a compaction or resume. It runs:
  - every 5 experiments,
  - at phase exits,
  - before review gates, and
  - before stopping.

  Always run it in detached tmux and keep working while it runs. Fix its blocking items when it lands.
- **B. After a compaction or resume:**
  - re-read §0, §8, §13b and §14, plus the sections needed for the exact next action;
  - read `STATE.md` and only the FAIL lines of the latest verify report;
  - run `extractor verify`, then continue.

  Re-read the whole of this file only at phase exits and when the session model changes.
- **C. Verify FAILs come in two classes.**
  - **Safety FAILs block everything:**
    - GPU, RAM or disk caps, or the free margin, on either machine
    - writes outside `WORKER_ROOT`
    - Claude or credentials on Linux
    - API-key auth or the `anthropic` package
    - git rules
    - scorer or split hashes
    - test-split access
    - decontamination
    - orphaned jobs or VRAM
    - results that exist only on Linux
  - **Every other FAIL does not block launches:** coverage staleness, check needles, `STATE.md` or doc rendering, evidence freshness. Fix these while GPU jobs run. They still block phase exit and stopping. [J/U1 supersedes: they no longer block anything and are not worked on.]
- **D. Idle-GPU check.** New auto check: if the Linux GPU sits idle for more than 30 minutes while a runnable job exists, FAIL. It is in the non-blocking class, and it is reported at the top of `STATE.md` with the reason.
- **E. Coverage check.** The §13b.1 coverage check runs once at P0 exit, then only when this file changes in substance. This amendment counts only as an edit to §13b: update the checklist entries it touches by hand. No full rebuild and no coverage rerun for it.
- **F. Mac/MLX compatibility is deferred by the human** (added 2026-12-06, about 02:55 IST; see the provenance note below this list). [J lifts F in part, 2026-12-09: the Mac works in parallel for the uses J lists. MLX parity, the Mac column of the capability matrix, calibration and the provisional-KEEP machinery stay deferred.]
  - Deferred: the Mac column of the §3.0 capability matrix; the §3.4 Mac/Linux calibration; the §3.4 duty to use the Mac when Linux is not free, and its idle-Mac verify check; the provisional-KEEP and confirmation-queue rules; and `infer/mlx_offline.py`.
  - P0 exits on the Linux column of the capability matrix alone.
  - If Linux is not free, do CPU and Claude Code work instead (P2 research, P3 benchmark preparation) and record the reason and the time in `STATE.md`. Not using the Mac is allowed.
  - The checklist entries this touches are marked `DEFERRED-HUMAN` by hand. `extractor verify` reports them as `DEFERRED-HUMAN`: never PASS, not FAIL. No checklist rebuild and no coverage rerun for this (E applies).
  - Portability code that already exists stays (`hw.py` detection, platform markers). No new portability work.
  - Mac work resumes only when the human says so.
  - The Mac stays the controller: every rule about its data, disk, caps, Claude access and backups is unchanged.

  > **Provenance of F.** Received by the running session on 2026-12-06 at about 02:55 IST from the reviewing agent in T3 thread `96dd416c-d2fd-485a-8c27-7c88e2173f48`. The human's own words in that thread, read by this session with the thread-read tool: "why that thread is checking mlx, is it checking compatability on both linux and mac ?" and then "let the thread know to forget compatability rn, after logging it, and also mention ultrathink". The wording of F is that agent's, written at the human's request. The human may confirm, edit or delete it.
- **G. Anti-loop rules** (added 2026-12-06, about 09:40 IST; see the provenance note below this item). Checking the checking is not progress.
  - **G1. Coverage.** Exactly one more coverage run (run 10) for P0 exit. Fix whatever it finds by hand and log it. Do not rerun. The next run happens only when this file changes in substance; amendments don't count.
  - **G2. Fresh verifier.** At most 2 rounds per phase exit. After round 2, every remaining *hard* item must still be fixed. Hard items: safety class (C above); leakage or contamination; scorer fidelity; wrong labels; C1 to C5 compliance; caps; git; test-split access. Every other item goes to `research/backlog.md` with its id, and the phase exits.
  - **G3. Review gates R1 to R3.** [J/U1: R1 and R2 are dropped.] At most 3 rounds each. After round 3, if no hard item (as in G2) remains, the gate is passed-with-exceptions: list the leftovers in `BLOCKED.md` for the human and proceed. If hard items remain, fix only those and run a 4th round scoped to them. R4, the final gate, is unchanged: it needs a real PASS.
  - **G4. Benchmark hardness.** The open-model targets are mandatory for v1 and are reached by adversarial filtering (§5.1b): best open ≤9B ≤ 35%, and ≥ 40% of items failed by every ≤9B baseline. The Claude-ceiling target (≤ 70%) gets at most 2 more pilot rounds; if it is still not met, freeze v1 at the hardest fair settings, record the measured ceilings with CIs, log the gap as a v2 goal, and move on. Fairness is never traded away: label audit ≤ 1%, Opus solvability with evidence pointers, the 5% solvability sample.
  - **G5. Stuck rule.** If the same blocker or item id fails 3 attempts, or a step runs past twice its timebox: stop that step, write the evidence in `BLOCKED.md`, and take the next item. Never loop on it silently.
  - **G6. No new checking machinery.** No new verify functions, checklist entries or refactors of `verify/` unless a real bug or safety gap needs one. Each admitted deviation gets one guard (code or test), then move on.

  > **Provenance of G.** Received by a new session on 2026-12-06 at about 09:37 IST as the resume directive from the reviewing agent in T3 thread `96dd416c-d2fd-485a-8c27-7c88e2173f48`. The human's own words in that thread, read by this session with the thread-read tool: "send the message in the thread, such that it don't start any dead loops and complete it, make sure the prompt is optimised to main things and complete those, give it context that might have lost in compaction". The wording of G is that agent's, written at the human's request. The human may confirm, edit or delete it.

- **H. Opus 5.5 takes every Claude role** (added 2026-12-06, about 19:45 IST; see the provenance note below this item).
  - `claude-opus-5-5` replaces `claude-fable-5-2` as `GENERATOR_MODEL` (benchmark, synthetic data, label verification, probe design), as the label-audit judge, and as the top ceiling model. `REFERENCE_MODELS` are now Opus, Sonnet and Haiku; every "Fable ceiling" in this file is the Opus ceiling. Fable calls: 0.
  - This is an explicit switch by the human, not a fallback: §0b still forbids silently falling back to another model. If Opus hits its usage limit, every Claude-dependent step stops, the reset time goes into `STATE.md`, the GPU queue keeps running, and work resumes after the reset. Log the planned call count before each Claude batch.
  - Items already generated with Fable keep their `generator_model`; nothing frozen is regenerated (§0b).
  - **Known limit: Opus both re-derives and adjudicates in the label audit.** So a disputed value counts as a label error only when the document text supports Opus over the gold: a deterministic check first (is Opus's value in the document at all), then a hand check of what remains, recorded per item. Never on Opus's word alone.
  - Pointer solve and ceilings run only on the candidate set from `bench select` (provisional after the 4 strongest filter models, final after all 13; only changed items get new Claude work).

  > **Provenance of H.** Received by the running session on 2026-12-06 at about 19:40 IST from the reviewing agent in T3 thread `96dd416c-d2fd-485a-8c27-7c88e2173f48`, stated as "Human decision 2026-12-06: use Claude Opus 5.5 (claude-opus-5-5) for ALL Claude roles from now on. Don't wait for the Fable reset." The wording of H is this session's, written from that message. The human may confirm, edit or delete it.

- **I. North star and Qwen3.5-9B-only loop** (added 2026-12-07, about 00:05 IST; see the provenance note below this item). Overrides earlier items and sections wherever they conflict.
  - **GOAL (verbatim):** "Post-train a System-1 extraction model with up to 9B parameters to extract the right values from long-context inputs. It must be the best and the fastest."
  - Base is fixed: `Qwen/Qwen3.5-9B`, text-only checkpoint (8.954e9 parameters, C1 ok). Best = highest weighted Value Accuracy on LeafBench v1 (short + long), primary, and SOB. Fastest = lowest end-to-end latency at equal accuracy. Output: no reasoning text, compact one-line JSON, nothing after the closing brace. External bar: the public SOB board's Prism 1 ("early preview"): best text VA 86.7, overall weighted VA 83.9 (text/image/audio = 13,054/602/343). Our base: 80.45 on the SOB text test.
  - **Stopped:** the 13-model filter batch and every other-model run. No open-model baselines, filters, pointer solve or Claude ceilings until the human says so.
  - **Deviations:** §5.1b "≥ 40% failed by all" and the Claude-ceiling checks (G4) are deferred, they need other models. LeafBench v1 dev/test are frozen as drawn, plus the label audit already done (0 label errors in 465 items). Hardness evidence for now: Qwen3.5-9B 0.325 dev / 0.322 test (≤ 35% target met).
  - **Once, in the freed GPU:** (1) SOB image (209) + audio (115) on the base (OCR markdown and transcripts, i.e. text), vendored loader, scored like the public board; overall weighted VA next to Prism's; logged as test reads, diagnostics only, never for decisions. (2) Fixed dev-eval set: seeded stratified ~1,500-item subset of `v1_short_dev` (all suites) + all of `v1_long_dev` (390) + SOB validation (1,966); base scores, batch-1 p50/p95 latency and output tok/s on it. Full v1 dev, v1 test and SOB text test only at milestones (each new KEEP). (3) The 20-step SFT/QLoRA smoke (§10).
  - **Loop (§11), Qwen3.5-9B only:** one hypothesis per experiment from the top failure bucket of the current best; start with backlog #1 (SFT on clean SOB train, QLoRA r16: 2,000-row pilot, then 16,306), and add long-context data early (train-role record types only, decontaminated against every LeafBench/SOB pool, curriculum toward 256K, backlog #8). GPU caps 24 GB, or 30 GB for one ≥ 128K job [J: now 55 GB combined, 45 GB for one ≥ 128K job]. [J replaces this metric and KEEP rule.] KEEP only if the paired-bootstrap 95% CI of the gain on LeafBench weighted VA (dev-eval set) is > 0, SOB validation shows no significant drop, and p50 latency is not > 10% worse; else DISCARD (record kept). On a KEEP: milestone eval (full v1 dev, v1 test, SOB text test + image + audio, latency) and `reports/progress.md`. Before each next hypothesis: §12b failure buckets (suite/cell, error type, evidence position/context length; cheap interp where it explains a bucket), top 3 + next hypothesis in `research/notes.md` (≤ 10 lines per experiment). Speed work once gains slow, only if C1 holds and accuracy is unchanged by paired bootstrap. Verifier detached every 5 experiments and at phase exits; anti-loop G1 to G6; the same hypothesis failing twice moves to the next bucket; never rerun an identical config. Every 5 experiments a ≤ 8-line summary. [J/U9: dropped.]
  - Limits unchanged: Opus 5.5 only, minimal, 0 Fable, planned call count logged before any Claude batch; no git commits; no API spend; never touch other users' processes; keep the GPU busy.

  - **Clarification (human, 2026-12-07, relayed by the same T3 thread).** Prism is one outside reference point, not the goal; do not optimize for the Prism table or SOB alone. The goal stays "the best and the fastest System-1 extraction model (≤9B, Qwen3.5-9B base) at extracting the right values from LONG-context inputs." Primary metric: LeafBench v1 weighted VA (short + long); SOB is secondary; Prism is a line in `reports/progress.md`. The loop runs continuously and never stops at a "good enough" number: (1) train the current hypothesis; (2) run the fixed dev-eval set every experiment, full dev, test and SOB at each KEEP; (3) probe every failure for its root cause, not its error label: read the failing items, evidence spans and outputs; group by root cause (long-range evidence not attended, near-duplicate record confusion, normalization, schema/key handling, conflicts or superseded values, output-format drift); interpretability where it helps (attention to evidence, logit lens on wrong leaves, probes by evidence position and context length); (4) deep research on the top root cause before choosing the fix (papers, model reports, open recipes, `research/`), ≤ 10 lines in `research/notes.md`: cause, evidence, candidate fixes with sources, chosen fix and why; (5) one targeted fix per experiment (data, curriculum, loss, decoding/prompt, or architecture/serving if C1 holds); (6) paired bootstrap vs the current best on accuracy and latency, KEEP or DISCARD, back to (3) on the new best. Fastest is part of the goal: batch-1 p50/p95 and output tok/s for every candidate; prefer the faster of two statistically equal models; spend experiments on speed once accuracy gains flatten. Anti-loop: the same root cause failing 2 fixes in a row moves to the next cause, noted.

  - **Interpretability is mandatory (human, 2026-12-08, relayed by the same T3 thread).** A new loop step between the benchmark and the next hypothesis; nothing launches without it. (1) Read activations on the current best model's failures: >= 50 wrong items plus matched correct items of the same cell; residual stream at all layers and attention of the full-attention layers at the decision tokens (the wrong leaf, or the `]`/`}` that ends a short list). Qwen3.5 is hybrid (about 1 layer in 4 has softmax attention): use ablation or patching for the linear-attention layers, not attention maps; at 200K never materialize full attention, compute only the decision-token query against all keys through hooks. (2) Name the mechanism with a causal test (activation patching wrong <- correct, a diff-of-means steering vector, or head ablation) and report the effect size; a correlation alone does not count. (3) Controls: linear probes with a shuffled-label control and selectivity, >= 5 seeds, grouped splits; say "inconclusive" when it is; report null results; never claim a mechanism without the causal test. (4) Research the mechanism with a web search, >= 3 sources, on how others fixed it. (5) Choose a fix that follows from the mechanism (targeted training data, loss weighting on failing tokens N7, evidence-attention auxiliary loss N4, activation-guided data selection, steering distilled into the weights, or better); state what is novel versus prior work; at least 1 experiment in 3 tests a novel idea. (6) Write `reports/interp/expNNN.md` (<= 1 page): question, method, numbers with controls, causal result, conclusion, chosen fix and why. The launch gate refuses a training job whose parent has no interp report. [J/U2: this is no longer a launch block. The report stays mandatory for every experiment, and a missing one is listed in `STATE.md`.] The 5-experiment summary includes the mechanism found and whether the causal test held.

  > **Provenance of I.** Received by the running session on 2026-12-07 at about 00:00 IST from the reviewing agent in T3 thread `96dd416c-d2fd-485a-8c27-7c88e2173f48`, stated as "New human direction, 2026-12-07. It overrides the earlier plan wherever they conflict." The GOAL sentence is verbatim; the rest is this session's condensation of that message. The human may confirm, edit or delete it.

- **J. North star, GPU budget and Mac in parallel** (added 2026-12-09, about 01:20 IST; see the provenance note below this item). J overrides A to I and the rest of this file wherever they conflict.
  - **How the conflicts were settled.** This is the reviewing agent's reading. The human may correct it.
    - **Caps.** These were changed in §0, §3.1, §3.4, `configs/project.yaml`, `gpu_budget.py`, `verify/` and their tests:
      - `LINUX_GPU_CAP_GB` 24 → 55, all our processes combined, in any mix;
      - `LINUX_GPU_LONGCTX_CAP_GB` 30 → 45, the most one ≥ 128K job may reserve, inside the 55;
      - new key `LINUX_GPU_JOB_GB` 24, a standard job, used by the "free for a job" checks.

      Unchanged: one long-context job at a time, `LINUX_GPU_FREE_MARGIN_GB` 4, the actually-free rule, `MAC_GPU_CAP_GB` 28. Ledger rows written under the old 24 / 30 caps stay valid.
    - **Goal, metric, KEEP rule.** The I GOAL sentence, its LeafBench-primary metric and its KEEP rule (p50 ≤ 10% worse) are replaced by J.1:
      - primary is SOB validation weighted VA, text + image + audio, at board weights;
      - co-primary is the real-doc dev set;
      - LeafBench is a guardrail;
      - p50 may be at most 5% worse.
    - **Scoring.** Every number is scored without guided decoding (J.2). Structured-decoding numbers already on record stay as history.
    - **Interp.** It stays mandatory for every experiment (`reports/interp/expNNN.md`), aimed at the new failure buckets. The I launch gate on the parent's interp report is no longer a launch block (U2: only safety and resource checks block a launch). Interp never takes a GPU slot from a pending candidate eval (U10).
    - **Checking machinery.** Verifier and coverage at most once a day, detached, never gating (U1). Non-safety FAILs are not worked on and block nothing. R1 and R2 are dropped; R3 and R4 are unchanged. The D idle-GPU check stays. The C safety class is unchanged and still blocks.
    - **Mac.** It works in parallel for the uses J lists. F stays only for MLX parity and the provisional-KEEP machinery. KEEP and DISCARD use Linux vLLM numbers only.
    - **LeafBench.** Frozen, a guardrail on the fixed dev-eval set. Full v1 dev and test milestone runs stop (U6). Final-model test reads under §14 and §15 are unchanged.
    - **Bookkeeping.** `STATE.md` stays around 30 lines, with one decision line per experiment. No 5-experiment summaries (U9). Watchers wake only on events (U3).
    - **Spend.** Don't waste compute, time or tokens (human, 2026-12-09): no polling chatter, no re-reading large files without a need, short reports.
  - **The human's steering, verbatim:**

```text
STEERING (human, 2026-12-09). The north star changes: the goal is an EXTREMELY accurate and
EXTREMELY fast System-1 extraction model (≤9B, Qwen3.5-9B base, merged bf16 weights, stock vLLM
chat-completions). It must work on real documents, not just our synthetic ones. Mechanistic
interpretability stays mandatory; it now serves this goal, not one benchmark cell.

GPU BUDGET (human-approved, replaces the old caps)
- Linux: our GPU jobs may use up to 55 GB COMBINED.
  - Set LINUX_GPU_CAP_GB = 55 (all our processes combined).
  - Long-context jobs (≥128K) may use up to 45 GB of that 55.
  - Update program.md §0/§3.1, configs/project.yaml, gpu_budget.py and their tests together.
- Use the room to run in parallel. For example: a full-length (~200K-token) training run at
  ~35–40 GB plus an eval at ~15–20 GB, or two 24 GB jobs (train + eval, or two evals).
  Merge and evals no longer wait in a serial chain behind each other.
- Unchanged: the §3.4 actually-free rule and its margin. Never touch other users' processes. If
  55 GB isn't free, run what fits and tell me what's holding memory.

MAC IN PARALLEL (human-approved; lifts §13b.5 F for this use)
- The Mac (M4 Max, 16 cores, 48 GB unified memory) works in parallel with Linux. It should never
  sit idle while Linux trains.
- Use it for:
  - data generation and Claude calls, dedup/decontamination, tokenization and packing;
  - building the real-doc dev set;
  - scoring, paired bootstrap, failure bucketing and reading items;
  - CPU-side analysis of saved activations;
  - MLX smoke tests and short-context interp or experiments, when they unblock Linux work.
- Limits: MAC_GPU_CAP_GB stays 28. Leave RAM for the OS. Run everything in detached tmux, with PATH exported.
- Mac GPU numbers are provisional. KEEP/DISCARD decisions use Linux vLLM numbers only. Full
  Mac/MLX parity work stays deferred.

MISTAKES SO FAR. Each one needs a line in research/decisions.md saying what changes.
M1. Optimizing our own benchmark instead of real extraction. LeafBench is synthetic, built by us,
    and became the target. exp001 (SOB-only SFT, SOB val +0.044) was discarded because LeafBench
    dropped. That was right under the rules then, but wrong for the real goal.
M2. Scoring with constrained decoding. The incumbent (exp004, then exp007) is scored with
    structured decoding, which C3 says not to optimize for. The unconstrained eval of exp004 has
    been "open" since 12-08 and never ran.
M3. Tunnel vision on one synthetic cell. moves_list has taken exp006, the exp007 twin tests,
    ablation 1, ablation 2 and exp008. That one cell is 24% of dev loss on a benchmark that isn't the goal.
M4. Scoring hides progress. The scorer gives 0 below 95% list coverage. exp006 fixed row selection
    and was still discarded at 0.0. Nothing tracked the ungated progress.
M5. Training can't reach the failure. Training rows are capped at ~20K tokens while failing
    documents are ~200K. The data is ~4K rows, grown 300–600 rows per experiment. QLoRA r16, the
    learning rate and the epochs never changed. The full 16K SOB train set was never used.
M6. Speed is neglected. Latency isn't measured per candidate, and output length isn't tracked.
M7. Image and audio are ignored. They stay at ~61 / ~21 VA with no failure buckets and no data.
M8. Real-world document types are absent. HF `interfaze-ai/system-one-extraction` (invoices, bank
    statements, email threads) is unused.
M9. Overhead beats GPU time. A probe job (ablate2) took the only GPU slot and delayed exp008's
    evals. The cycle is ~3 experiments/day, at best.
M10. Interp is aimed at the wrong failures. exp007 was KEPT with its predicted mechanism falsified,
    so the gain is unexplained. The interp work is thorough, but it targets M3, and its findings
    haven't moved the main metric.
M11. Strictly serial GPU use. One job at a time, with merge → SOB val → short dev → sweep → long
    dev chained over ~4 h. The new 55 GB budget fixes this.
M12. The Mac sits idle. It only controls and waits, while CPU/RAM work queues behind GPU jobs.

STOP DOING. These are unnecessary and take time from training and evals. Mech interp is NOT on
this list.
U1. Verifier and coverage rounds over the 1,184-entry checklist, R1/R2 review gates, and fixing
    non-safety verify FAILs (109 open). Keep only safety-class checks. Run the verifier at most
    once a day, detached, and never let it gate a launch.
U2. Launch-gate blocks for bookkeeping reasons, like "verify report predates BLOCKED.md". Only
    safety and resource checks may block a launch.
U3. Watcher wake-ups that post "nothing changed, re-arming". Wake only on events: job done,
    failed, or stalled. Stay silent otherwise.
U4. More baselines on other models (Qwen3-8B, 4B, 2B, Ministral, Granite, Nemotron, Schematron).
    That is done. Qwen3.5-9B is fixed.
U5. Claude "ceiling" runs (Haiku/Sonnet/Opus/Fable) on benchmark pools. Use Claude only to
    generate or label training data and the real-doc set.
U6. More LeafBench building: record types, hardness proofs, label audits, naming, full milestone
    runs on v1 dev/test. Freeze it. It is a guardrail now.
U7. Stale GPU reservations. 3 `v1_long_dev` jobs (…033202, …042908, …092222) have sat in
    `reserve` for ~40–45 h. Cancel or clean them, and requeue only if still needed.
U8. Re-running finished checks: SOB fidelity, doctor, link-speed tests, capability matrix, C1
    param counts. Re-run only after a real machine or model change.
U9. Long bookkeeping: multi-paragraph STATE blocks, provenance notes, lessons sections, 5-experiment
    summaries, timestamped logs for minor steps. Keep STATE.md to ~30 lines. One decision line per
    experiment.
U10. Probes or ablations that hold a GPU slot while a trained candidate waits for evals.

1. Primary metric changes. (fixes M1, M8)
   - Primary: SOB weighted Value Accuracy across text + image + audio (board weights), on SOB validation.
   - Co-primary: a real-document dev set from HF `interfaze-ai/system-one-extraction`, built on
     the Mac. Split it decontaminated, never train on its eval half.
   - LeafBench v1 (short+long) is now a guardrail: no significant drop allowed.
   - New KEEP rule: paired-bootstrap CI > 0 on the primary metric, no significant LeafBench drop,
     p50 not more than 5% worse.
   - Re-check exp001's recipe under the new metric.

2. Score only without constrained decoding. (fixes M2)
   - From now on, every number is scored WITHOUT guided decoding.
   - Re-score exp007 unconstrained FIRST.
   - If it falls apart, format robustness is the top root cause.

3. Speed is a first-class metric. (fixes M6)
   - Measure batch-1 p50/p95, output tok/s and output tokens/item for every candidate.
   - Compact one-line JSON, EOS right after the closing brace.
   - Once accuracy flattens, try prefix caching, FP8 (reported separately) and MTP/speculative
     decoding, only where accuracy stays statistically equal.

4. Stop the moves_list tunnel. (fixes M3, M4, M7)
   - When exp008 lands, decide KEEP/DISCARD and close that line.
   - Pick the next root cause from failure buckets on SOB val (text, image-OCR, audio-transcript
     slices) and the real-doc dev set: normalization, nested line items, tables, OCR noise,
     null vs missing, schema key handling.
   - Track an ungated list score (row recall, list accuracy without the 95% gate) next to the official one.

5. Bigger, broader training data. (fixes M5)
   - Use the full 16K SOB train set.
   - Add real-document-style synthetic data, generated on the Mac: invoices, statements, email
     threads, OCR-noisy text, transcripts.
   - Train at real length (≤200K) with grad_window under the 45 GB long-context budget.
   - Sweep LoRA rank, learning rate and epochs at least once.

6. Mech interp stays mandatory, aimed at the new failures. (fixes M10)
   - The pipeline stays as is: ≥50 wrong + matched correct items, a causal test (patching /
     steering / ablation) with effect size, controls (shuffled labels, ≥5 seeds, grouped splits),
     reported nulls, a fix that follows from the mechanism, and reports/interp/expNNN.md.
   - Run it on the top SOB/real-doc failure bucket. Example questions:
     - Which layers/heads carry a value from evidence to the output leaf?
     - Why does OCR noise or a transcript break copying?
     - Is there a format-drift direction without constrained decoding?
   - Every report ends with a fix that targets the PRIMARY metric, or says plainly that it didn't.
   - Explain exp007's gain, or record it as unexplained.
   - Collect activations on Linux. Analyse them on the Mac. Interp never takes a slot from a pending
     candidate eval.
   - Keep ≥1 in 3 experiments testing a novel, mechanism-derived idea.

7. Throughput. (fixes M9, M11, M12)
   - Target ≥4 experiments/day.
   - Train the next candidate while the previous one is evaluated, within 55 GB.
   - CPU/RAM work goes to the Mac at the same time.

8. Always keep a shippable checkpoint.
   - After every KEEP, the incumbent must be ready to serve: a merged full-weight checkpoint, chat
     template non-thinking by default, generation_config, a 262,144-token config, and a passing
     unconstrained smoke test on the real-doc set.
   - Keep a one-line model card current with VA (text/image/audio/overall), real-doc VA, p50/p95.

Next actions, in order:
(a) update the caps and rules (55 GB, Mac parallel, metric, KEEP rule), clear the stale reserves (U7);
(b) Linux: unconstrained re-score of exp007 on SOB val + latency, alongside exp008's evals.
    Mac: build the real-doc dev split and start generating real-doc-style training data;
(c) exp008 KEEP/DISCARD, close moves_list;
(d) failure buckets on the Mac + interp on the top new cause;
(e) exp009 = full SOB train + real-doc-style data + real-length long data, unconstrained-first,
    with the next candidate's eval running beside it.
```

  > **Provenance of J.** The human wrote the steering text above and asked the reviewing agent in T3 thread `96dd416c-d2fd-485a-8c27-7c88e2173f48` to check it against program.md and `configs/project.yaml`, edit both so nothing contradicts it, log it here and in `STATE.md`, and relay it. The steering text is verbatim. The conflict notes are that agent's.

- **J addendum 1 (human decision, 2026-12-09, relayed by the reviewing agent).**
  - SOB image (209) and audio (115) are validation for every candidate. Never train on them or derive templates from them.
  - Report text, image and audio separately. Image and audio are a guardrail: they block a KEEP only on a significant drop.
  - KEEP is decided by SOB text val plus the real-doc dev set.
  - Image and audio are their own priority: improve them with synthetic OCR-noisy markdown and transcript-style data, decontaminated against SOB.
  - R-476 and R-957 exempt these two splits only (`journal.TEST_SPLIT_NAME`).
- **J addendum 2 (human decision, 2026-12-09, TEMPORARY burst budget).**
  - Our combined reservations may exceed 55 GB, up to `LINUX_GPU_BURST_CAP_GB` 70, only while nvidia-smi shows no other user's GPU process. This is checked at every reservation in `gpu_budget.try_reserve`.
  - When another user appears, new reservations fall back to 55 GB. Nothing running is ever stopped, signalled or shrunk.
  - Any new reservation is refused if the `temperature.gpu.tlimit` margin is under 15 °C or a clocks_event_reasons bit is set: HW slowdown 0x8, SW thermal 0x20 or HW thermal 0x40. Each refusal is logged.
  - The actually-free rule and the 4 GB margin still apply. Never plan to fill the card.
  - Use the burst to overlap low-utilisation work (evals, merges, loads, prefill) with training. Run two trainings concurrently only if measured total throughput beats sequential.
  - The burst ends when the human says so.

- **J addendum 3 (2026-12-09 02:15, decisions delegated by the human to the reviewing agent; human-approved).** One Linux training at a time; a new training needs a tlimit margin of 15 C or more. A vLLM eval (not latency) of at most 24 GB may start beside a training at a margin of 5 C or more (decision said 20 GB; a 9B eval needs ~22 GB). Training pacing: pause between optimizer steps only below 3 C or on thermal-slowdown bits 0x20/0x40, resume at 5 C or more, log the pause time. `MAC_GPU_CAP_GB` 30 (never above 35). Both machines busy at all times: CLAUDE_CONCURRENCY 4 for Opus data work, MLX screening and interp on the Mac (provisional; KEEP/DISCARD on Linux vLLM only). The 51 real HF items stay the real-doc co-primary; Opus-written items are a separate real-doc-style set. Long training data uses real-world long formats, not LeafBench cells. Each experiment stacks large-effect levers with the expected size stated up front.

- **J addendum 4 (2026-12-09 22:25, human, relayed by the reviewing agent).** Goal for the next days: beat Prism 1 on the SOB test split (text 86.7, overall 84.0). This replaces the 2026-12-07 clarification that Prism is not the goal, and replaces "one Linux training at a time": the Linux GPU is ours, so run experiments in parallel when it has room. A second training may start beside a running one at a tlimit margin of 5 C or more (the card sits on its 600 W cap with one training; a second splits that power); the 15 C margin stays for a training on a GPU without one; pacing unchanged. Memory caps unchanged (two trainings of ~24 + 28 GB fit 55 GB). KEEP rules and guardrails unchanged (real-51, deveval_short, image/audio, p50). The SOB test split (text, image, audio) runs once, only for a candidate that wins on val and passes the guardrails, before any claim of a Prism beat.
- **J addendum 5 (2026-12-10 ~20:00, human, relayed by the reviewing agent).** Target: at least 90 on SOB text as the stretch goal, Prism 1's 86.7 as the first milestone; promise neither. exp009 is the incumbent (human: "best for us"): candidates are judged against its SOB val 0.8530 and real-51 0.842; deveval_short must not fall below its 0.730 and should return to exp007's 0.805. exp009's latency is measured after the pending decision evals. No training over 2 h without a winning pilot of at most 1 h. Order after exp013, blend (a) and blend (b), one GPU job at a time: P0 gold-answer loss per val item as a finer pilot metric (used only if it ranks exp014 < exp007 < exp009); P1 five samples and a vote, an optional accurate mode at most; P2 capacity pilot, rank 16 attention-only against rank 64 all linear layers, both alpha 32, same 3400 SOB train rows; P3 preference pilot on exp009's own mistakes on SOB train, structure failures first. A long run needs a P2 or P3 win. RL on SOB's score comes after. SOB train only for training and mining, val only for judging, test untouched.
- **J addendum 6 (2026-12-10 ~21:45, human, relayed by the reviewing agent).** Goal: 92 on SOB text and Overall (stretch), and a model that generalizes to extraction sets much harder than SOB. No wasted compute. exp013, blends (a) and (b), and P0-P3 stay exactly as queued. Voting more models is worth about +1 point over exp009 in total, so no training run exists only to feed a blend. Additions: (1) a harder held-out set, the text-only subset of LlamaIndex ExtractBench (HF llamaindex/ExtractBench, Apache-2.0): filter checked and frozen before any model sees it, split by document type into dev and a locked test, scored with the dataset's own order-insensitive value F1 plus JSON validity and cut-off rate; never trained on, nor its document instances; after the queued decision evals run exp009, blend (a) and the untouched base (allowed, to see whether our training hurt generalization) in a 32K window, waiting if it does not fit; report only, the guardrail is set once the noise is known. (2) P1 also reports the best of five samples (oracle) and how often disagreement on structure flags a wrong structure; if the oracle is at least 3 points above the vote, P3 takes its wrong answers from those samples. (3) P4, a data-mix sensitivity pilot, is a proposal only: not launched, needs P0 to pass, at most 2 GPU h. Not doing: SGLD influence functions or susceptibilities, SAEs, steering; list-length probes only if P1 shows the right length is often among the samples. Update 2026-12-10 ~22:50 (reviewing agent): P3 is held and the 3-point oracle trigger is withdrawn, because a high oracle also comes from a model torn between two answers; P0, P1 and P2 stay. After the ExtractBench dev baseline, break the errors down by kind and cost; if they are real errors, the freed 2.5-3 GPU h go to P4, aimed at the costliest kind.
- **J addendum 7 (2026-12-11 ~01:15, human, relayed by the reviewing agent).** exp013 cost about 8 GPU h for a tie (+0.0065 over exp009): SOB has plateaued (votes with exp013 reach 0.8632 to 0.8638 against its own 0.8594), while real documents have fixable errors, mostly wrong row counts (6.4 of exp009's 9.6 lost points on real-51, 8.4 of 22.5 on CORD, 6.0 of 18.4 on Opus-265). Order: (1) exp013's real-doc sets; (2) ExtractBench dev with the error breakdown for the untouched base, exp009 and exp013; (3) exp013's deveval_short, for its KEEP decision; (4) one equal-weight blend of exp007, exp009 and exp013: SOB val, and its real-doc sets only above 0.8594; (5) SOB image for the better of exp013 and that blend, and audio when it fits, for a measured Overall. Cut: P1, the n=5 latency run, P2, blend (b), blend (a)'s remaining evals; P0 only if P4 reads out with it; P3 stays held. CPU: find the causes of the wrong row counts, see whether exp013 fixes them, then rewrite P4 around the biggest real cause (one control, one or two test arms, at most 2 GPU h, expected gain stated first). Rules from here: no training aimed only at SOB text; no training over 2 h unless its pilot gains at least 3 points on ExtractBench dev or on real-document row errors, interval above 0, with no SOB val loss; P4 launches only after the reviewing agent has checked the cause counts.
- **J addendum 8 (2026-12-11 ~01:30, human, relayed by the reviewing agent; replaces addendum 7's "no training aimed only at SOB text").**
  - Goal: 92 on SOB text and on Overall. First milestone: above 86.7 text and 84.0 Overall on the test split. Other benchmarks matter too, but any long run must also improve SOB.
  - **Reporting.** "Overall" is pooled Value Accuracy over text, image and audio at weights 13054 / 602 / 343. Table columns: Text, Overall, JSON valid (`schema_compliance` pooled the same way, not the parse rate). Mark every number test or validation, and mark exp004 as constrained decoding. Overall stays blank, or is labelled an estimate, while image or audio is unmeasured. SOB's seven-metric mean is an optional second line, never called Overall. All from `sob_e2e.overall`.
  - **Order.** Addendum 7's order stands; exp013's image and audio run before S1 (audio when it fits). P0's remaining runs are dropped: the training logs already show that loss ranks exp014, exp007, exp009 and exp013 correctly. Pilots then run one at a time.
  - **S1 (replaces P2).** 3,400 SOB rows, rank 16, alpha 32, lr 1e-4, same warmup and decay. Control: attention only. Test: all linear layers including MLP.
  - **S2.** A second pass from exp013 over about 7,000 SOB train rows it has seen once, lr 3e-5 falling to 0, at most 1 h of training, compared with exp013. A higher SOB val loss means it memorises label noise: stop.
  - **Gate.** Gold loss on SOB val at least 10% lower than the comparison, interval below 0; only then SOB val, which for S2 must not fall below exp013.
  - **Any run over 2 h needs all three:** its recipe passed this SOB gate; its real-document change (P4) showed a gain on ExtractBench dev or on row errors; one run combines both. Real-51, ExtractBench dev and deveval_short must not get significantly worse.
  - **From interpretability.** No training on our own mistakes (P3 stays held), no layer steering, no hidden-state work. S1, S2 and P4 report gold loss split three ways: the token that continues or closes a list, the first token of each value, and the rest. The first is P4's main readout.
  - P4 still launches only after the reviewing agent has checked the cause counts, and must explain what differs from exp011b.
- **J addendum 9 (2026-12-11 ~01:40, human, relayed by the reviewing agent, which calls it addendum 8). Time is very short: cut every run that can't move the result.** Where it differs from addendum 8, this wins.
  - Cut: everything left for exp013 (DISCARD: significantly worse on real-51), the three-model blend, S2, and S1's control arm.
  - GPU order: (1) ExtractBench dev for base and exp009 only. (2) **S1:** exp009's exact rows, order and constant lr 1e-4, with `gate_proj`, `up_proj`, `down_proj` added at rank 16, alpha 32. Its online loss is compared with exp009's on the same SOB rows, without the first 1,000. At 2,000 SOB rows: stop if the ratio is 0.95 or higher. At 3,400: continue only if the ratio is at most 0.90, its interval is below 0.95, and the second half is no closer to 1 than the first. If it passes it runs to the end: that is the one long run. (3) **P4 is approved.** Its control arm is exp009's missing cool-down (same mix, lr falling to 0); both arms get SOB val gold loss against exp009, and the control gets SOB val and real-51 if its loss is lower with the interval below 0. (4) If S1 passes, the long run ends with the cool-down, with rule rows if P4's test arm won. If S1 fails there is no long run.
  - Mac meanwhile: P4's rule rows, and a new eval `rules_real_dev`: real documents with human gold, each asked with stated rules, gold computed in code, at least 150 items, frozen before any model sees it, wordings apart from the training rows, decontaminated. It is P4's main real-document readout; real-51 is the guardrail.
  - Realistic target: beat Prism 1 on the test split (86.7 text, 84.0 Overall). On SOB test text a vote of the ten best board models scores 0.857, and the best of the top five per item 0.917 (totals only). Never read or mine the test responses in `data/sob_repo`.
  - State the expected gain and the stopping point before every launch; stop our own job once it can no longer reach its bar.
- **J addendum 10 (2026-12-11 ~01:55, human, relayed by the reviewing agent, which calls it addendum 9). No benchmaxxing: the model will be judged on a benchmark about 3x harder, with documents nobody here has seen.**
  - Why: real-51 is 18 invoices, 18 statements and 15 emails, the three types `realdoc_gen` trained exp009 on. On CORD, a type never trained on, the untrained base scores 0.677 (provisional, Mac) against 0.625 for exp009 and 0.614 for exp013.
  - **Seen types** (real-51, Opus-265) are guardrails only, never proof of real-document skill. **Unseen types** (ExtractBench dev, CORD, `rules_real_dev`) are co-primary with SOB val. Report each as a paired difference against the untrained base and against exp009, and report the unseen table first, then SOB.
  - **KEEP** needs a SOB val gain, unseen sets above base when pooled (equal weight per set), and no unseen set significantly below base or exp009.
  - Never make training data by looking at the document types, schemas or errors of an unseen set. ExtractBench test stays locked for one final run. Receipts stay out of all training data.
  - GPU: run the untrained base on real-51, Opus-265, CORD and `rules_real_dev`. If exp009 isn't above base on ExtractBench dev, run exp007 there too.
  - **P4's data changes.** At least 8 document types, at most a quarter of the new rows from invoices, statements and emails. Prefer real public documents that come with an official structured record; check the licence. Vary the schemas (flat, nested, long lists, rules, missing fields). Two types stay out of training and are used only for evaluation. Same size, control and 1.7 GPU h cap. P4 passes on the unseen sets and the two held-out types, not on real-51.
  - **S1** also compares loss on exp009's rows that are not from SOB, by type: more than 5% worse fails it. If it passes, suspend it with its checkpoint and wait: the remaining rows use the mix that wins P4.
- **J addendum 11 (2026-12-11 ~02:10, human, relayed by the reviewing agent).** S1 no longer starts by itself: the queue stops at `EXTRACTBENCH DONE` and the base against exp009 (and exp007) table is read first. If exp009 loses to the base on the unseen sets, S1 is cancelled for good. Then:
  - Step 2, no training: blend (a) (exp007+exp009) on ExtractBench dev, CORD and `rules_real_dev`; then exp013 and exp009 with their weight change scaled to 0.7 and 0.5 (as in WiSE-FT) on SOB val, CORD and `rules_real_dev`, and ExtractBench dev for a winner. Stop a series that loses more than 0.5 SOB val points without recovering the unseen sets.
  - Step 3, five minutes: best of 8 against greedy on 200 training prompts (100 SOB train array items, 100 rule or null items of the six public types), temperature 0.6. A gap of 4 points or more plans one round of SFT on verified answers; otherwise no RL or RFT.
  - Step 4, the next training run, only after steps 1-3: attention plus MLP (never `in_proj_a` or `in_proj_b`; `in_proj_z` only as its own ablation), rank 16, gradient clip 1.0, short warmup (200-400 examples), linear decay to 0, perhaps MLP alpha 16. Data: SOB train plus the six public types, weighted toward complete lists, strict nulls, stated rules and deep nesting. Bills and clinical trials stay evaluation only. Gate at about 3,400 SOB rows on generated SOB val, CORD and `rules_real_dev` against the incumbent and the base, not on online loss alone.

**Accountability.**
- The top of `STATE.md` carries three lines: `last GPU job launched`, `last scored result`, `GPU idle since`.
- If 60 minutes pass with no GPU job running, write the reason in `STATE.md` and launch the next runnable job. If nothing can run, log a `BLOCKED.md` item.
- Unproven capability-matrix cells (§3.0) block P0 exit, not launches.

**Context hygiene.** Never print `requirements/checklist.yaml` or a full verify report: pull only the FAIL ids and messages. Read logs with `tail`. Keep tool output small.

**Unchanged:** `WORKER_ROOT` (the GPU caps changed in J, 2026-12-09); zero API spend; no git commits; frozen splits; test-split access only at milestones; never silently fall back to another model; safety FAILs still stop everything.

---

## 14. Stopping conditions: don't stop until it is the best

There is no time limit. Keep looping. You may stop **only when all of these hold**:

1. **Beats every baseline.** The incumbent beats every open baseline (the 8 to 9B candidates and the smaller references) on DEV_SCORE **and** on the locked test composite: the lower bound of the 95% CI of the paired difference is above 0. On each individual suite, it either beats them or the remaining gap is explained, with evidence, in `reports/FINAL.md`.
2. **Plateau.** The last 20 experiments **and** two fresh research rounds (§7) produced no KEEP, **and** at least 10 distinct novel approaches (§11b) have been tested in total, including at least 3 since the last KEEP.
3. **Review and verification.**
   - R4 returns `PASS` with zero blocking items.
   - `extractor verify` passes with zero FAILs.
   - The fresh-context verifier agent (§13b.3) returns `PASS`.
   - All of the above come from `REFERENCE_BACKEND`, with no `PENDING-REFERENCE` items left (§3.0).
4. **Deliverables.** Everything in §15 exists and reproduces.

**What does not end the loop:**
- **Hitting Claude Code usage limits.** Back off, keep doing GPU-only work, and resume Claude work when the limit resets.
- **Something only the human can fix** (login, disk, license). Write the exact ask in `BLOCKED.md` and keep doing any work that isn't blocked.

---

## 15. Final deliverables

- **Two models,** `final/best_accuracy/` and `final/best_tradeoff/`. Each contains:
  - merged bf16 HF checkpoint (plus an optional FP8 variant)
  - tokenizer, `chat_template`, and `generation_config.json`
  - passing output of `check_model.py`
  - a model card: base, license, data, recipe, scores with CIs, latency, known failure modes
- **`reports/FINAL.md`:**
  - baselines vs the final models on every suite and slice, for both dev and locked test
  - the Pareto plot
  - an ablation table of what helped and what hurt
  - behavioral-probe findings and remaining failure modes
  - a **mechanistic evaluation** section: the baselines vs the final model on probe accuracy, retrieval-head behavior, logit-lens formation and overwrite rates, causal findings, and the failure-attribution breakdown (§12b)
  - a **novel approaches** section: every idea from `research/novel_ideas.md`, its result, and what it taught
  - total GPU-hours and Claude Code calls (API spend must be $0)
  - exact reproduction commands
- **`uv run extractor reproduce --exp <final_exp_id>`**, which rebuilds the final model from scratch.
- **`reports/reviews/R4_*.json`** with `PASS`, the final `reports/verify/*.json` with zero FAILs, and the final verifier-agent verdict with `PASS`.
- `requirements/checklist.yaml`, where every entry is marked satisfied and linked to its evidence.
- `ruff` and `pytest` clean.

---

## 16. Hints from prior investigation (verify each one; see §6.5)

**SOB.**
- Sources: dataset `interfaze-ai/sob`, code `github.com/InterfazeAI/sob` (inspected at commit `da785a8`), paper arXiv 2604.25359.
- The repo pins `vllm==0.17.0`.

**System prompt.** This is `SOB_SYSTEM_PROMPT`, verbatim from `sob/common/prompts.py`:
```
Answer the question using only the provided context. Return a valid JSON object that strictly follows the given JSON schema. Do not output anything except the JSON object.

Rules:
- No explanations: Do not include reasoning, analysis, or any sentences outside the JSON.
- No markdown: Do not wrap the JSON in code blocks or add formatting like ``` or 'json'.
- No extra text: Do not add prefixes or suffixes such as 'Answer:' or 'Output:'.
- Follow the schema exactly: Use only the keys defined in the schema and ensure correct data types.
- Include all required fields: Every field listed as required in the schema must appear in the JSON.
- If unknown, return null: If the context does not contain the answer, set the field value to null instead of guessing.
```

**User message:**
- Variant A (API providers): `Context:\n{context}\n\nQuestion: {question}\n\nRespond with JSON matching this schema:\n{json.dumps(schema, indent=2)}`
- Variant B (the vLLM provider) appends `\n\nReturn ONLY the JSON object.\n\n`

**Decoding:**
- `temperature=0`, `max_tokens=2048`, `enable_thinking=False` passed to the chat template.
- `max_model_len` defaults to 8192 in the repo.

**Parsing:** `json.loads`, falling back to a **greedy** regex `\{.*\}`. Trailing text that contains braces breaks it.

**Scoring** (`evaluate.py`):
- **Leaf paths:** JSON is flattened to leaf paths with **indexed arrays** (`a.b[0].c`).
- **Hardening gate:** parse to a dict or list **and** pass Draft-7 `jsonschema` validation, or every semantic metric is 0 for that record.
- **Text coverage gate:** if the leaf-path-set F1 is below 0.95, Value Accuracy is 0 for that record. With about 6 leaves, one missing or one extra key wipes out the record.
- **Image and audio coverage gate:** soft, `min(1,(F1/0.9)^2)`.
- **Value Accuracy:** Python `==` on each leaf, with **no normalization**. `"2007" != 2007`, while `39 == 39.0`.
- **Weighting:** complexity weights are medium 2 and hard 3. Modality weights are text 13,054, image 602, audio 343, so text is about 93%.
- **Overall:** the mean of 7 metrics, multiplied by coverage.

**Data facts** (measured on the public splits):
- **94.3%** of text gold string leaves appear **verbatim** in the context. Example: gold is "Nico Hülkenberg" as written in the context, not HotpotQA's "Nicolas".
- Gold includes **every** top-level schema key in **99.7%** of text records.
- About 30% of text records contain arrays.
- Text contexts have a median of about 5.5K characters.
- "Image" items are **OCR markdown text** and "audio" items are **transcripts**. Both are text-only inputs.
- Audio gold values are only 8% verbatim; even the best model scores about 0.24 there.

**Public weighted text Value Accuracy:**

| Model | Text VA |
|---|---|
| Best frontier | about 0.845 |
| Qwen3.5-35B-A3B | 0.828 |
| Phi-4 (14B) | 0.798 |
| **Schematron-8B** (the only ≤9B model on the board) | **0.754** |
| GPT-OSS-20B | 0.693 |

The main finding: models score 97%+ on JSON validity but still get 17 to 31% of values wrong.

**Document-style target example (normalization):**
- the invoice date "13 December 2026" becomes `"2026-12-13"`
- "$" becomes `"USD"`
- `subtotal` is the number `39`, not the string "$39.00"
- `line_items` is an ordered array of objects

**Hugging Face API, December 2026:**

| Model | Params | Notes |
|---|---|---|
| Qwen/Qwen3.5-9B | **9,653,104,368** | Includes the vision tower, so it **violates C1 as shipped**. Check whether the text-only part lands at 9.0e9 or below. `max_position_embeddings` is 262144. |
| Qwen/Qwen3.5-4B | 4,659,865,088 | |
| Qwen/Qwen3-8B | 8,190,735,360 | |
| inference-net/Schematron-8B | 8,030,261,248 | Llama-3.1-8B base |
| interfaze-ai/interfaze-1-lite | not listed | Custom `InterfazeLiteModel`, license "other" |

---

## 17. Ground rules (short form)

1. Never exceed the GPU caps: **Linux 24 GB** (30 GB only for one long-context job), always leaving 4 GB actually free for others; **Mac 28 GB**.
2. Never commit (beyond the single uv-init boilerplate commit) and never push or publish.
3. Never modify the vendored SOB scorer. Never train on any dev or test item, or on anything generated from test-split templates.
4. One hypothesis per experiment. Log everything, including failures and crashes.
5. Never launch unoptimized or unverified code (§10).
6. Every claim must be backed by a logged command or a cited primary source.
7. Code is neat, typed, ruff-clean, and tested.
8. Don't stop until §14 is satisfied.
9. **Claude only through Claude Code** (this session, subagents, `claude -p`). Never use the Anthropic API or SDK, and never let `ANTHROPIC_API_KEY` reach a `claude` subprocess. API spend must stay at $0.
10. **The benchmark stays very, very hard** (§5.1b): it meets the hardness targets, is always fair and unambiguous, and is made harder whenever the incumbent passes 70% on a suite.
11. **The final model stays near 9B**: 8.0e9 to 9.0e9 parameters. Never shrink it to save time or memory.
12. **Invent.** Novel approaches (§11b) are mandatory, and mechanistic evaluation (§12b) runs on every baseline and every KEEP.
13. **Nothing is lost in compaction** (§13b).
    - Keep `STATE.md` current.
    - Run `extractor verify` after every experiment.
    - After any compaction, re-read this file, verify, and run the fresh-context verifier agent before acting.
    - This file always wins over your memory.
14. **The config decides the models** (§0b). Read model IDs only from config, never fall back silently, and never regenerate frozen splits. A model switch never lowers the bar.
15. **Nothing is hard-coded; it runs on macOS or Linux** (§3.0). Platform logic lives only in `hw.py`, paths come from config, results record their backend, and only the reference backend's numbers decide the final result.
16. **The Mac owns everything, and Linux is a careful guest** (§3.4). All data, evals, and Claude calls stay on the Mac. On Linux: stay inside `WORKER_ROOT`, under 24 GB of GPU (30 GB only for long context) and within what is actually free, inside the disk budget, never touch others' processes, and verify every transfer by hash. **When Linux is not free, use the Mac as much as possible**: Mac results are provisional, at most 3 stacked, and confirmed on Linux first thing when it frees up.
