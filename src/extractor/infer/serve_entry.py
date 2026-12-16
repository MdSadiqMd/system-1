"""Main module of the stock vLLM OpenAI server process, started by `infer/latency.py`.

Usage: `python -m extractor.infer.serve_entry <vllm serve arguments>`; `--smoke` only checks
that the parent's reservation and vLLM's entry point are there.

vLLM 0.34 always runs its engine in a child process, so the allocator limit cannot be set
from the job's process. With the spawn start method, Python imports the parent's main module
in every child under the name `__mp_main__` before the child does anything else: that import
is where the engine process gets the limit, and where it leaves the proof the job waits for
(and, when it exits, its allocator's peak).
"""

from __future__ import annotations

import argparse
import atexit
import importlib.util
import json
import os
import sys
from pathlib import Path

from extractor import gpu_budget, hw

CAP_ENV = "EXTRACTOR_ENGINE_CAP_GB"  # allocator limit of each spawned child, in GB
PROOF_ENV = "EXTRACTOR_ENGINE_CAP_PROOF"  # directory for one <pid>.json per capped child
SERVER_MODULE = "vllm.entrypoints.launchers.api_server.entry"


def main(argv: list[str] | None = None) -> int:
    """Run vLLM's own server `main()` under the reservation the parent job holds."""
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("-h", "--help", action="store_true", help="show this text")
    parser.add_argument("--smoke", action="store_true", help="check the setup, start nothing")
    args, vllm_args = parser.parse_known_args(argv)
    if args.help:
        parser.print_help()
        return 0
    with gpu_budget.parent_reserve() as reservation:
        if args.smoke:
            found = importlib.util.find_spec(SERVER_MODULE) is not None
            sys.stdout.write(json.dumps({"reservation": reservation.job, "vllm": found}) + "\n")
            return 0 if found else 1
        from vllm.entrypoints.launchers.api_server.entry import main as serve

        sys.argv = [sys.argv[0], *vllm_args]
        serve()
    return 0


def _cap_this_process(cap: float) -> None:
    """Set the allocator limit in this process; leave proof now and the peak at exit."""
    proof = Path(os.environ[PROOF_ENV]) / f"{os.getpid()}.json"
    hw.apply_memory_cap(cap)
    proof.write_text(json.dumps({"pid": os.getpid(), "cap_gb": cap}))

    def leave_peak() -> None:
        row = {"pid": os.getpid(), "cap_gb": cap, "peak_allocator_gb": hw.peak_allocator_gb()}
        proof.write_text(json.dumps(row))

    atexit.register(leave_peak)


if __name__ == "__mp_main__":
    _cap_this_process(float(os.environ[CAP_ENV]))

if __name__ == "__main__":
    sys.exit(main())
