# Equivalence against a frozen baseline

The tutorial refactor (`dev/dc_tutorial`) must not change what gsplat computes.
These tests render the cases in `cases.py` through the public API
(`rasterization`, `rasterization_2dgs`) and compare every rendered output, the
per-Gaussian projection results and the gradients of every input against golden
results written by the baseline build.

- Baseline: `dev/dc` at `1720281a072c6932d08ce0c876c21e548f45b493` (merge of the
  2DGS `ray_transforms` gradient refactor; same tree as its commit 5317db5).
- Cases: 3DGS and 2DGS, unpacked, one and two cameras, every render mode,
  distortion, median depth, intersection depth, Compact Box (sweep and
  rect_min), pixel and subtile forward, warp-private backward, antialiased,
  absgrad, pinhole/ortho/fisheye, covariance input, SH and N-D colors, and the
  settings dc_reality trains with. Packed mode is not covered yet.
- Tolerance: integers (radii) must match exactly. A floating-point quantity may
  differ by `max|a - b| / max|b| <= max(1e-6, 10 * noise)`, where `noise` is the
  largest difference between repeated runs of the baseline (atomic summation
  order), recorded per quantity when the golden files are written.

The golden files (about 45 MB) are not committed. Write them once with the
baseline build, then point the tests at them:

```bash
# 1. build the baseline in a separate checkout
git worktree add ../gsplat-baseline 1720281a072c6932d08ce0c876c21e548f45b493
(cd ../gsplat-baseline && git submodule update --init && python setup.py build_ext --inplace)

# 2. write the golden results with the baseline build
PYTHONPATH=../gsplat-baseline python tests/equivalence/golden.py write /path/to/golden

# 3. compare this checkout against them
GSPLAT_GOLDEN_DIR=/path/to/golden python -m pytest tests/equivalence
python tests/equivalence/golden.py report /path/to/golden   # error table
```

Without `GSPLAT_GOLDEN_DIR` the tests are skipped.
