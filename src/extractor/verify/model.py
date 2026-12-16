"""Checks on deliverable-model compliance (§2). P0/P1 subset."""

from __future__ import annotations

import inspect

from extractor import check_model
from extractor.verify.base import Result, verdict


def check_model_script_checks_c1_c2_c4_c5() -> Result:
    """check_model.check_all covers C1, C2, C4 and C5 with one real function each."""
    src = inspect.getsource(check_model.check_all)
    required = {
        "C1": "check_c1(",
        "C2": 'check_reference(model_dir, "c2_serving")',
        "C4 config": "check_c4_config(",
        "C4 long suite": 'check_reference(model_dir, "c4_long_context")',
        "C5 files": "check_c5_files(",
        "C5 non-thinking": "check_c5_non_thinking(",
    }
    return verdict(
        [name for name, needle in required.items() if needle not in src],
        "check_model.check_all runs C1, C2, C4 and C5 checks",
    )
