"""Single loader for configs/project.yaml (program.md §0) and repo-relative paths."""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_CONFIG = REPO_ROOT / "configs" / "project.yaml"


class Paths(BaseModel):
    """Repo-relative storage roots; `EXTRACTOR_<NAME>_DIR` env vars override."""

    data: str
    cache: str
    runs: str
    models: str


class ProjectConfig(BaseModel):
    """Typed view of the §0 config block."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    CONTROLLER: str
    WORKER_SSH_HOST: str
    WORKER_ROOT: str
    LINUX_GPU_CAP_GB: float
    LINUX_GPU_LONGCTX_CAP_GB: float
    LINUX_GPU_JOB_GB: float
    LINUX_GPU_BURST_CAP_GB: float
    LINUX_GPU_FREE_MARGIN_GB: float
    LINUX_RAM_CAP_GB: float
    LINUX_CPU_THREADS: int
    LINUX_DISK_BUDGET_GB: float
    LINUX_DISK_MIN_FREE_GB: float
    MAC_GPU_CAP_GB: float
    MAC_DISK_MIN_FREE_GB: float
    PLATFORM: Literal["auto", "linux-cuda", "macos-mps"]
    REFERENCE_BACKEND: str
    PATHS: Paths
    CLAUDE_ACCESS: Literal["claude-code-only"]
    CLAUDE_CONCURRENCY: int
    GENERATOR_MODEL: str
    REVIEWER_MODEL: str
    REFERENCE_MODELS: list[str]
    MAX_PARAMS: float
    MIN_PARAMS: float
    TARGET_CONTEXT: int
    PUBLISH: bool
    HF_REPO: str | None


@functools.cache
def load() -> ProjectConfig:
    """Load and validate configs/project.yaml."""
    return ProjectConfig.model_validate(yaml.safe_load(PROJECT_CONFIG.read_text()))


def path(name: str) -> Path:
    """Absolute path of a PATHS entry (data/cache/runs/models), env override first."""
    override = os.environ.get(f"EXTRACTOR_{name.upper()}_DIR")
    rel = override or getattr(load().PATHS, name)
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p


def all_claude_models() -> list[str]:
    """Every configured Claude model, each once, in a stable order."""
    cfg = load()
    seen: dict[str, None] = dict.fromkeys(
        [cfg.GENERATOR_MODEL, cfg.REVIEWER_MODEL, *cfg.REFERENCE_MODELS]
    )
    return list(seen)
