"""Outputs and gradients of `cases.CASES` against the frozen baseline in
GSPLAT_GOLDEN_DIR (see README.md); skipped when it is not set."""

import pytest
import torch
from cases import CASES, Case, run_case
from golden import compare, golden_dir_from_env, golden_path

GOLDEN_DIR = golden_dir_from_env()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.skipif(GOLDEN_DIR is None, reason="GSPLAT_GOLDEN_DIR is not set")
@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_matches_golden(case: Case) -> None:
    golden = torch.load(golden_path(GOLDEN_DIR, case))
    failed = [d for d in compare(run_case(case), golden) if not d.ok]
    assert not failed, "\n".join(f"{d.key}: {d.error:.3e}" for d in failed)
