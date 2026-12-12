# system-1

Research program to build the best open-weight structured-extraction model at 8.0 to 9.0
billion parameters with a 262,144-token context: long document + question + JSON Schema in,
one exact JSON object out. The binding specification is [program.md](program.md).

## Layout

- `program.md`: the rules. `STATE.md`: where the work stands and the exact next action.
- `configs/project.yaml`: machine-readable copy of the `program.md` §0 config (the only place
  model IDs live).
- `src/extractor/`: all code. `hw.py` is the only platform-specific module, `claude_code.py`
  the only Claude access point (headless Claude Code, no API), `remote/` runs GPU jobs on the
  Linux worker, `verify/` holds the requirement checks.
- `requirements/checklist.yaml`: every rule of `program.md` with its check.
- `research/`: notes, decisions log, research passes. `reports/`: generated reports.
- `data/`, `runs/`, `.cache/`, `models/`: local data and run records (not in git).

## Two machines

The Mac controls and stores everything. A shared Linux GPU box (ssh alias from
`WORKER_SSH_HOST`) only runs GPU jobs the Mac launches, inside `WORKER_ROOT`, under hard
caps. Nothing permanent lives there.

## Commands

Everything runs through `uv`:

```
uv run extractor doctor            # platform, accelerator, what this machine can check
uv run extractor verify            # run every requirement check -> reports/verify/
uv run extractor claude-check      # Claude Code auth (subscription, not API key) + models
uv run extractor sob-fidelity      # re-score SOB's published responses (§6.1)
uv run extractor sob-e2e submit …  # run a model on the SOB text test on the worker
uv run extractor remote status     # worker jobs + resource snapshot
uv run extractor remote reconcile  # collect finished jobs, resume dead ones
uv run extractor review verifier   # fresh-context verifier agent
uv run ruff format . && uv run ruff check . && uv run pytest -q
```

Every command has `--help`.
