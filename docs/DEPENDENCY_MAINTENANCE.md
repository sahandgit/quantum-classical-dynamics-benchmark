# Dependency maintenance notes

This document is a short checklist for maintaining the package when Python, NumPy, SciPy, Matplotlib, or Jupyter changes behavior.

## 1. Always start from a clean environment

```bash
python -m venv .venv-clean
source .venv-clean/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -e ".[dev,notebooks]"
pytest -q
```

If the clean environment passes, the failure probably comes from an old or inconsistent user environment.

## 2. Record versions before debugging

```bash
python - <<'PY'
import sys, numpy, scipy, matplotlib
print("python", sys.version)
print("numpy", numpy.__version__)
print("scipy", scipy.__version__)
print("matplotlib", matplotlib.__version__)
PY
```

Include this output in bug reports.

## 3. Separate packaging failures from numerical failures

Run checks in this order:

```bash
python -m compileall src tests
pytest -q
qcle-compare --help
qcle-sweep --help
```

If these pass, the package is importable and command-line entry points are visible.

## 4. Use smoke tests before production tests

A small trajectory count is useful for checking whether the pipeline runs:

```bash
qcle-compare 40 --outdir results/smoke_P0_40 --n-traj 1000
```

This is not a convergence test and should not be used as final scientific output.

## 5. Pin only when necessary

The package uses broad lower bounds in `pyproject.toml`. If a new dependency release breaks the package, temporarily pin the dependency in your local environment while debugging. Prefer code fixes over permanent upper bounds unless the upstream behavior is genuinely incompatible.

## 6. Matplotlib and headless machines

On remote machines without a display, use:

```bash
export MPLBACKEND=Agg
```

## 7. SciPy FFT worker control

If QCLE FFT performance or stability changes across machines, set:

```bash
export QCLE_FFT_WORKERS=1
```

Then rerun the relevant test or command-line driver.
