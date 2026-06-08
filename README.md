# QCLE vs PBME Tully Comparison

Numerical comparison of three dynamical descriptions for the one-dimensional Tully dual avoided crossing model:

1. fully quantum split-operator time-dependent Schrödinger equation, abbreviated TDSE or SE in the figures;
2. grid-based quantum-classical Liouville equation, abbreviated QCLE;
3. Poisson-bracket mapping equation trajectory dynamics, abbreviated PBME.

The package is designed for reproducible population, coherence, transmission/reflection, and phase-space-density comparisons in a two-state nonadiabatic scattering problem.

This is research software. The default examples are chosen to make the pipeline understandable and testable, while production-quality figures may require long runtime and a large number of PBME trajectories.

---

## Table of contents

- [What this repository contains](#what-this-repository-contains)
- [Installation](#installation)
- [Verify the installation](#verify-the-installation)
- [Run the command-line drivers](#run-the-command-line-drivers)
- [Tutorial notebooks](#tutorial-notebooks)
- [How to read the code](#how-to-read-the-code)
- [Programmatic examples](#programmatic-examples)
- [Physical and numerical conventions](#physical-and-numerical-conventions)
- [Output files](#output-files)
- [Testing](#testing)
- [Troubleshooting and dependency changes](#troubleshooting-and-dependency-changes)
- [Development workflow](#development-workflow)
- [Citation](#citation)
- [License](#license)

---

## What this repository contains

The package compares TDSE, grid-QCLE, and PBME for a one-dimensional two-state Tully dual avoided crossing model.

The main outputs are:

- diabatic electronic populations as functions of time;
- electronic coherences as functions of time;
- channel-resolved transmission/reflection probabilities;
- Wigner/QCLE/PBME phase-space density snapshots;
- reconstructed PBME density panels on the same phase-space grid used by QCLE;
- sweep figures across multiple initial momenta.

The code is intentionally organized as an installable Python package rather than a collection of scripts. After installation, users can either run command-line tools or import individual modules in notebooks and Python scripts.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/qcle-vs-pbme.git
cd qcle-vs-pbme
```

Replace `YOUR_USERNAME` with the GitHub username or organization that hosts the repository.

### 2. Create a clean virtual environment

On Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Upgrade packaging tools

```bash
python -m pip install --upgrade pip setuptools wheel
```

### 4. Install the package locally

For normal use:

```bash
pip install -e .
```

For development and testing:

```bash
pip install -e ".[dev]"
```

For notebooks:

```bash
pip install -e ".[notebooks]"
```

For both development tools and notebooks:

```bash
pip install -e ".[dev,notebooks]"
```

Editable installation is recommended while developing because code edits inside `src/qcle_vs_pbme/` are immediately reflected without reinstalling the package.

---

## Verify the installation

Run the test suite:

```bash
pytest -q
```

Expected result:

```text
5 passed
```

Check that the command-line tools are available:

```bash
qcle-compare --help
qcle-sweep --help
```

Check that Python can import the package:

```bash
python - <<'PY'
import qcle_vs_pbme
print(qcle_vs_pbme.__version__)
PY
```

---

## Run the command-line drivers

The package exposes two main command-line tools through `pyproject.toml`.

### `qcle-compare`

This driver runs TDSE, grid-QCLE, and PBME for one selected initial momentum or for the standard comparison set.

Run the default case with `P0 = 40`:

```bash
qcle-compare 40 --outdir results/P0_40
```

Run the standard set `P0 = 20, 40, 100`:

```bash
qcle-compare all --outdir results/standard
```

Run with a smaller PBME trajectory count for a faster local check:

```bash
qcle-compare 40 --outdir results/smoke_P0_40 --n-traj 1000
```

Use the production default PBME trajectory count:

```bash
qcle-compare 40 --outdir results/P0_40_production --n-traj 80000
```

Run the PBME KDE diagnostic:

```bash
qcle-compare --check-kde --p0 40 --t-target 1500 --outdir results/kde_check
```

Important note. The small `--n-traj 1000` run is only a smoke test. It is not intended to reproduce production PBME density figures.

### `qcle-sweep`

This driver produces population, coherence, and transmission/reflection sweep diagnostics.

Run the full sweep:

```bash
qcle-sweep --outdir sweep_results
```

Run a single momentum:

```bash
qcle-sweep --p0 40 --outdir sweep_results/P0_40
```

Render figures from existing saved sweep data without recomputing:

```bash
qcle-sweep --plot --outdir sweep_results
```

The sweep script saves per-momentum `.npz` files. If a run is interrupted, rerunning the same command skips completed momenta unless the corresponding `.npz` files are deleted.

---

## Tutorial notebooks

The `notebooks/` directory contains lightweight examples for users who want to inspect the code interactively before running long simulations.

Recommended order:

| Notebook | Purpose |
|---|---|
| `00_installation_and_smoke_test.ipynb` | Confirms imports, version, configuration, and command-line entry points. |
| `01_model_and_sampling.ipynb` | Explores the Tully model, focused MMST sampling, and initial mapping observables. |
| `02_mint_short_trajectory.ipynb` | Propagates a small PBME/MInt trajectory batch and checks energy drift. |
| `03_command_line_workflow.ipynb` | Shows how to call `qcle-compare` and `qcle-sweep` from a notebook. |

Launch JupyterLab with:

```bash
jupyter lab notebooks/
```

The notebooks are intentionally small. They are meant for learning the code structure and checking installation, not for generating final production figures.

---

## How to read the code

The source code lives under:

```text
src/qcle_vs_pbme/
```

A good reading order is:

### 1. Configuration

```text
src/qcle_vs_pbme/config.py
```

This file defines shared constants and numerical conventions:

- `MASS`;
- `HBAR`;
- `R0`;
- `PBME_N_TRAJ_DEFAULT`;
- `sigR(P0)`;
- `sigP(P0)`;
- `grid_params(P0)`;
- figure style helpers.

Start here if you want to know the default physical and numerical parameters.

### 2. Tully model

```text
src/qcle_vs_pbme/models.py
```

This file defines:

- `TullyParams`;
- `TullyModel`;
- diabatic potentials `V11`, `V22`, `V12`;
- derivatives with respect to `R`;
- assembled diabatic potential matrices;
- adiabatic energies and states.

This is the cleanest module for understanding the physical model.

### 3. Sampling

```text
src/qcle_vs_pbme/sampling.py
```

This file defines classical Gaussian Wigner sampling, mapping-variable sampling, focused MMST initialization, and density-matrix estimators.

Important objects:

- `GaussianWavePacketParams`;
- `MappingInitParams`;
- `MMSTSampler`;
- `pbme_density_matrix`;
- `pbme_diabatic_populations`.

### 4. PBME/MInt dynamics

```text
src/qcle_vs_pbme/mint.py
```

This file defines the MInt PBME propagator.

Important objects:

- `PBMEMIntParams`;
- `PBMEMIntDynamics`;
- `pack_z`;
- `unpack_z`;
- `compute_energy_z`;
- `compute_step_jacobian_z`.

The phase-space state vector is ordered as:

```text
z = [R, P, r0, r1, p0, p1]
```

### 5. Grid-QCLE

```text
src/qcle_vs_pbme/qcle_grid.py
```

This file defines the phase-space QCLE solver.

Important objects:

- `QCLEGridParams`;
- `QCLEGridState`;
- `QCLEGridSolver`.

The QCLE density matrix is represented through four real fields:

```text
A  = rho_00
C  = rho_11
bR = Re rho_01
bI = Im rho_01
```

### 6. Method wrappers

```text
src/qcle_vs_pbme/dynamics/se.py
src/qcle_vs_pbme/dynamics/qcle.py
src/qcle_vs_pbme/dynamics/pbme.py
```

These files provide higher-level wrappers used by the command-line scripts.

Important functions:

- `run_tdse(P0, t_saves)`;
- `run_qcle(P0, t_saves)`;
- `run_pbme(P0, t_saves, solver_q)`.

### 7. Visualization

```text
src/qcle_vs_pbme/visualization/phasespace.py
src/qcle_vs_pbme/visualization/populations.py
```

These files build the final comparison figures.

Important functions:

- `plot_phasespace(...)`;
- `plot_populations(...)`;
- `plot_tr_dynamics(...)`.

### 8. Command-line entry points

```text
src/qcle_vs_pbme/cli/compare.py
src/qcle_vs_pbme/cli/sweep.py
```

These modules connect the package internals to the terminal commands:

```bash
qcle-compare
qcle-sweep
```

When modifying how a full comparison is run, start with these two files.

---

## Programmatic examples

### Evaluate the Tully potential

```python
import numpy as np
from qcle_vs_pbme.models import TullyModel, TullyParams

model = TullyModel(TullyParams.defaults("dual"))
R = np.linspace(-10.0, 10.0, 400)
V = model.diabatic_potential(R)
E = model.adiabatic_energies(R)

print(V.shape)  # (400, 2, 2)
print(E.shape)  # (400, 2)
```

### Generate focused MMST initial conditions

```python
import numpy as np
from qcle_vs_pbme.config import HBAR, R0, sigR
from qcle_vs_pbme.sampling import GaussianWavePacketParams, MappingInitParams, MMSTSampler

P0 = 40.0
rng = np.random.default_rng(42)

sampler = MMSTSampler(
    GaussianWavePacketParams(R0=[R0], P0=[P0], sigma_R=[sigR(P0)], hbar=HBAR),
    MappingInitParams(nstates=2, init_state=0, hbar=HBAR, gamma=0.5),
)

samples = sampler.sample_focused(1000, rng=rng, random_angles=True)
print(samples.R.shape, samples.r.shape, samples.p.shape)
```

### Propagate a small PBME batch

```python
from qcle_vs_pbme.models import TullyModel, TullyParams
from qcle_vs_pbme.mint import PBMEMIntDynamics, PBMEMIntParams, pack_z, compute_energy_z
from qcle_vs_pbme.config import MASS, HBAR

model = TullyModel(TullyParams.defaults("dual"))
dyn = PBMEMIntDynamics(model, PBMEMIntParams(mass=MASS, hbar=HBAR))

z = pack_z(samples.R, samples.P, samples.r, samples.p)
E0 = compute_energy_z(model, z, mass=MASS, hbar=HBAR).mean()

for _ in range(10):
    z = dyn.step(z, dt=1.0)

E1 = compute_energy_z(model, z, mass=MASS, hbar=HBAR).mean()
print("mean energy drift", E1 - E0)
```

---

## Physical and numerical conventions

### Model

The default model is the one-dimensional Tully dual avoided crossing model.

Default parameters are defined in `TullyParams.defaults("dual")` and used by `TullyModel` unless another parameter set is supplied.

### Initial wavepacket

The default nuclear wavepacket starts at:

```text
R0 = -15
```

The default momentum-dependent widths are:

```text
sigma_R(P0) = 10 / P0
sigma_P(P0) = P0 / 20
```

These helper functions are implemented as `sigR(P0)` and `sigP(P0)` in `config.py`.

### Phase-space grid

The QCLE grid is generated by:

```python
from qcle_vs_pbme.config import grid_params

Rmin, Rmax, nR, Pmin, Pmax, nP = grid_params(P0)
```

The grid intentionally includes both positive and negative momentum sectors to resolve transmitted and reflected branches.

### PBME mapping variables

The PBME state vector uses:

```text
z = [R, P, r0, r1, p0, p1]
```

The focused MMST initialization uses `gamma = 1/2` by default in the production wrappers.

### Populations versus transmission/reflection

Integrated electronic populations are not the same as spatial transmission/reflection probabilities.

Integrated populations are:

```text
rho_λλ(t) = integral over all R and P of rho_λλ(R, P, t)
```

Transmission/reflection channels are resolved by momentum or spatial projections and are reported separately in the comparison figures.

---

## Output files

Generated output should be written into folders such as:

```text
results/
sweep_results/
```

These directories are ignored by Git.

The repository should contain source code, tests, notebooks, and documentation. It should not contain generated production figures, `.npz` result files, cache files, or unrelated papers.

---

## Testing

Run all lightweight tests:

```bash
pytest -q
```

Run a single test file:

```bash
pytest tests/test_models.py -q
```

Run import tests only:

```bash
pytest tests/test_imports.py -q
```

The tests are intentionally lightweight. They do not run a full production TDSE/QCLE/PBME comparison, because production comparisons may take a long time.

For a quick manual simulation check, use:

```bash
qcle-compare 40 --outdir results/smoke_P0_40 --n-traj 1000
```

For publication-level PBME figures, increase the trajectory count.

---

## Troubleshooting and dependency changes

Scientific Python libraries evolve. If a future version of NumPy, SciPy, Matplotlib, Jupyter, or Python changes behavior, use the following workflow. A shorter standalone checklist is also provided in `docs/DEPENDENCY_MAINTENANCE.md`.

### 1. Reproduce the failure in a clean environment

```bash
python -m venv .venv-clean
source .venv-clean/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -e ".[dev,notebooks]"
pytest -q
```

If the clean environment passes, the issue may be caused by the old local environment rather than the package.

### 2. Record installed versions

```bash
python - <<'PY'
import sys, numpy, scipy, matplotlib
print("python", sys.version)
print("numpy", numpy.__version__)
print("scipy", scipy.__version__)
print("matplotlib", matplotlib.__version__)
PY
```

Include this version report when debugging or opening an issue.

### 3. Check the failure level

Use this order:

```bash
python -m compileall src tests
pytest -q
qcle-compare --help
qcle-sweep --help
```

If imports fail, inspect packaging and dependency versions.

If tests pass but figures fail, inspect Matplotlib backend, file permissions, and output paths.

If full simulations fail but smoke tests pass, inspect numerical parameters, grid size, CFL settings, and trajectory count.

### 4. Temporarily pin versions

If a new dependency release breaks the code, temporarily pin the last known working version in your local environment. For example:

```bash
pip install "numpy<NEW_BREAKING_VERSION"
```

After identifying the cause, update the code and then relax the pin again.

### 5. Keep lower bounds conservative

The package currently declares broad lower bounds in `pyproject.toml`:

```text
numpy>=1.23
scipy>=1.9
matplotlib>=3.7
```

If a future library version introduces a breaking change, prefer fixing the package code rather than permanently restricting users to old libraries. Use an upper bound only when necessary and document why it is needed.

### 6. Check Matplotlib backend issues

For remote servers or headless machines, set:

```bash
export MPLBACKEND=Agg
```

or in Python before importing `pyplot`:

```python
import matplotlib
matplotlib.use("Agg")
```

### 7. Check SciPy FFT worker behavior

The QCLE solver uses SciPy FFT routines. If a future SciPy version changes FFT threading behavior or the machine has poor scaling with many threads, control worker count with:

```bash
export QCLE_FFT_WORKERS=1
```

or another small integer.

### 8. Do not debug production runs first

Start with notebooks and tests. Then run a small command-line case. Only after those pass should you run the full production comparison.

---

## Development workflow

### Recommended local loop

```bash
pip install -e ".[dev,notebooks]"
pytest -q
jupyter lab notebooks/
```

After edits, rerun:

```bash
pytest -q
qcle-compare --help
qcle-sweep --help
```

### Build the package

```bash
python -m build
```

This creates:

```text
dist/*.tar.gz
dist/*.whl
```

Check the distribution metadata:

```bash
twine check dist/*
```

### Git hygiene

Before committing, check:

```bash
git status
```

Do not commit:

```text
__pycache__/
*.pyc
results/
sweep_results/
*.npz
*.npy
generated figures
unrelated PDFs
```

These are already covered by `.gitignore`.

---

## Repository layout

```text
qcle-vs-pbme/
├── pyproject.toml
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── docs/
│   └── DEPENDENCY_MAINTENANCE.md
├── notebooks/
│   ├── 00_installation_and_smoke_test.ipynb
│   ├── 01_model_and_sampling.ipynb
│   ├── 02_mint_short_trajectory.ipynb
│   └── 03_command_line_workflow.ipynb
├── src/
│   └── qcle_vs_pbme/
│       ├── __init__.py
│       ├── config.py
│       ├── models.py
│       ├── mint.py
│       ├── sampling.py
│       ├── qcle_grid.py
│       ├── dynamics/
│       ├── visualization/
│       └── cli/
└── tests/
    ├── test_imports.py
    ├── test_models.py
    └── test_mint_smoke.py
```

---

## Citation

If you use this package in academic work, cite the repository and the theoretical references relevant to the Tully model, QCLE, MMST mapping, PBME, and phase-space/Wigner dynamics.

Repository citation metadata is provided in:

```text
CITATION.cff
```

---

## License

This project is released under the MIT License. See `LICENSE` for details.

Only keep this license if you are allowed to release the full code under MIT. The code is worked in the University of Toronto, Chemical physics theoretical laboratory. The work is produced by Sahand Nikzat under supervision of Jeremy Schofield.

---

## Disclaimer

This package is research software. Numerical settings, convergence with respect to grid size, timestep, and trajectory count must be checked before using the results in publication-quality comparisons.
