"""Write, load and compare the golden results of `cases.CASES`.

Usage:
    python tests/equivalence/golden.py write DIR    # with the baseline build
    python tests/equivalence/golden.py report DIR   # error table of this build

`test_golden.py` reads DIR from the environment variable GSPLAT_GOLDEN_DIR.
"""

import argparse
import os
import sys
import typing as t
from dataclasses import dataclass
from pathlib import Path

import torch
from cases import CASES, Case, run_case
from torch import Tensor

# Floating-point quantities may differ by max|a - b| / max|b| up to
# max(TOLERANCE_FLOOR, NOISE_FACTOR * noise), where noise is the largest such
# difference between repeated runs of the baseline (atomic summation order;
# up to about 6e-5 for 2DGS gradients near the camera plane).
TOLERANCE_FLOOR = 1e-6
NOISE_FACTOR = 10.0
NOISE_RUNS = 3
# Per-Gaussian projection results whose culled rows (radii == 0) are not written.
VISIBLE_ONLY = (
    "meta/means2d",
    "meta/depths",
    "meta/conics",
    "meta/ray_transforms",
    "meta/normals",
)


@dataclass(frozen=True)
class Difference:
    key: str
    error: float  # relative error; for integer tensors, the fraction of mismatches
    ok: bool


def golden_dir_from_env() -> t.Optional[Path]:
    value = os.environ.get("GSPLAT_GOLDEN_DIR")
    return Path(value) if value else None


def golden_path(directory: Path, case: Case) -> Path:
    return directory / f"{case.name}.pt"


def _visible(radii: Tensor) -> Tensor:
    visible = radii > 0
    return visible.all(-1) if visible.dim() == 3 else visible


def relative_errors(
    actual: t.Dict[str, Tensor], golden: t.Dict[str, Tensor]
) -> t.Dict[str, float]:
    """Per key: max|a - b| / max|b| (floating point) or the fraction of
    mismatches (integers); inf when a key, shape, dtype or non-finite pattern
    differs."""
    errors = {}
    for key in sorted(set(actual) | set(golden)):
        if key not in actual or key not in golden:
            errors[key] = float("inf")
            continue
        a, b = actual[key], golden[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            errors[key] = float("inf")
            continue
        if key in VISIBLE_ONLY:
            visible = _visible(golden["meta/radii"])
            a, b = a[visible], b[visible]
        if not torch.is_floating_point(b):
            errors[key] = (a != b).float().mean().item() if b.numel() else 0.0
            continue
        a, b = a.double(), b.double()
        if not torch.isfinite(a).equal(torch.isfinite(b)):
            errors[key] = float("inf")
            continue
        finite = torch.isfinite(b)
        scale = b[finite].abs().max().item() if finite.any() else 0.0
        diff = (a[finite] - b[finite]).abs().max().item() if finite.any() else 0.0
        errors[key] = diff / scale if scale > 0 else diff
    return errors


def compare(
    actual: t.Dict[str, Tensor], golden: t.Dict[str, t.Any]
) -> t.List[Difference]:
    """Errors of `actual` against a golden file written by `write`."""
    reference, noise = golden["result"], golden["noise"]
    differences = []
    for key, error in relative_errors(actual, reference).items():
        if torch.is_floating_point(reference.get(key, torch.zeros(0))):
            allowed = max(TOLERANCE_FLOOR, NOISE_FACTOR * noise.get(key, 0.0))
        else:
            allowed = 0.0
        differences.append(Difference(key, error, error <= allowed))
    return differences


def write(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        result = run_case(case)
        noise = {key: 0.0 for key in result}
        for _ in range(NOISE_RUNS - 1):
            for key, error in relative_errors(run_case(case), result).items():
                noise[key] = max(noise[key], error)
        torch.save({"result": result, "noise": noise}, golden_path(directory, case))
        print(f"wrote {case.name}: noise {max(noise.values()):.2e}")


def report(directory: Path) -> bool:
    all_ok = True
    for case in CASES:
        golden = torch.load(golden_path(directory, case))
        differences = compare(run_case(case), golden)
        worst = max(differences, key=lambda d: d.error)
        failed = [d.key for d in differences if not d.ok]
        all_ok &= not failed
        print(f"{case.name:32s} worst {worst.error:.2e} ({worst.key})  failed {failed}")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["write", "report"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    import gsplat

    print(f"gsplat: {gsplat.__file__}")
    if args.command == "write":
        write(args.directory)
    elif not report(args.directory):
        sys.exit(1)


if __name__ == "__main__":
    main()
