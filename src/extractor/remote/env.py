"""The one function that builds the environment for every command on the Linux worker (§3.4).

Every cache, temp and venv location is pinned inside WORKER_ROOT, so nothing is ever
written elsewhere on the shared machine. `wrap()` is the only way commands reach ssh.
"""

from __future__ import annotations

from pathlib import Path

from extractor import config

# Environment variable -> directory relative to WORKER_ROOT.
WORKER_DIRS = {
    "HF_HOME": "cache/hf",
    "UV_CACHE_DIR": "cache/uv",
    "XDG_CACHE_HOME": "cache/xdg",
    "TMPDIR": "tmp",
    "VLLM_CACHE_ROOT": "cache/vllm",
    "TRITON_CACHE_DIR": "cache/triton",
    "TORCHINDUCTOR_CACHE_DIR": "cache/inductor",
    "CUDA_CACHE_PATH": "cache/cuda",
    "UV_PYTHON_INSTALL_DIR": "cache/uv-python",
    "UV_PROJECT_ENVIRONMENT": "venv",
    "EXTRACTOR_CACHE_DIR": "cache/extractor",
    "EXTRACTOR_RUNS_DIR": "jobs",
    "EXTRACTOR_MODELS_DIR": "models",
}
REQUIRED_CACHE_VARS = (
    "HF_HOME",
    "UV_CACHE_DIR",
    "XDG_CACHE_HOME",
    "TMPDIR",
    "VLLM_CACHE_ROOT",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "CUDA_CACHE_PATH",
)
TMUX_SOCKET = "tmp/tmux.sock"
NICE = "nice -n 10 ionice -c 3"


def local(root: Path) -> dict[str, str]:
    """Environment of a job run on the controller (`remote/local.py`), on top of the
    session's own: job directories, the job root and the model cache inside `root`. The
    GPU ledger stays the machine's one ledger, so the cache directory is not redirected."""
    return {
        "EXTRACTOR_RUNS_DIR": str(root),
        "EXTRACTOR_WORKER_ROOT_DIR": str(root),
        "HF_HOME": str(root / WORKER_DIRS["HF_HOME"]),
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }


def exports() -> str:
    """`export ...` clause; paths are built from $PWD after cd-ing into WORKER_ROOT."""
    threads = config.load().LINUX_CPU_THREADS
    parts = [f'{var}="$PWD/{rel}"' for var, rel in WORKER_DIRS.items()]
    parts += [
        f"OMP_NUM_THREADS={threads}",
        f"MKL_NUM_THREADS={threads}",
        f"RAYON_NUM_THREADS={threads}",
        "TOKENIZERS_PARALLELISM=false",
        "HF_HUB_DISABLE_TELEMETRY=1",
        "DO_NOT_TRACK=1",
        # uv-managed CPython ships Python.h (Triton JIT needs it); the system one may not.
        "UV_PYTHON_PREFERENCE=only-managed",
        'PATH="$HOME/.local/bin:$PATH"',
    ]
    return "export " + " ".join(parts)


def wrap(cmd: str) -> str:
    """Shell line that enters WORKER_ROOT, pins every cache inside it, then runs `cmd`."""
    root = config.load().WORKER_ROOT
    dirs = " ".join(sorted({*WORKER_DIRS.values(), "logs", "code"}))
    return (
        f'mkdir -p "$HOME/{root}" && cd "$HOME/{root}" && mkdir -p {dirs} && {exports()} && {cmd}'
    )
