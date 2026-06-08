#!/usr/bin/env python3
"""
qcle_vs_pbme.cli.compare
=======================
SE / QCLE / PBME phase-space density comparison for the 1D Tully DAC model.

Usage
-----
    python qcle_vs_pbme.cli.compare              # P0 = 40 (default)
    python qcle_vs_pbme.cli.compare 20           # specific P0
    python qcle_vs_pbme.cli.compare all          # P0 in {20, 40, 100}
    python qcle_vs_pbme.cli.compare all --outdir ./results/
    python qcle_vs_pbme.cli.compare --check-kde --p0 40 --t-target 1500
    python qcle_vs_pbme.cli.compare 40 --n-traj 100000

The QCLE wrapper now treats dt as a maximum requested step and internally
subcycles below a conservative RK4-CFL safety factor.  Therefore the driver no
longer uses separate hard-coded QCLE timesteps for different P0 values.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np


from qcle_vs_pbme.config import MASS, R0, sigR, sigP
from qcle_vs_pbme.dynamics.se import run_tdse
from qcle_vs_pbme.dynamics.qcle import run_qcle
from qcle_vs_pbme.dynamics.pbme import run_pbme, check_kde_smoothing, N_TRAJ_DEFAULT
from qcle_vs_pbme.visualization.phasespace import plot_phasespace
from qcle_vs_pbme.visualization.populations import plot_populations, plot_tr_dynamics


def _snapshot_times(P0: float) -> list[int]:
    t1 = int(MASS * abs(R0) / P0)
    return [t1, 2 * t1]


def run_case(P0: float, out_dir: str, n_traj: int = N_TRAJ_DEFAULT) -> list[str]:
    ts = _snapshot_times(P0)

    print(f"\n{'=' * 60}")
    print(f"  P0={P0}  sR={sigR(P0):.4f}  sP={sigP(P0):.4f}  t_saves={ts}")
    print(f"{'=' * 60}")

    Rtd, se_sn, se_pt, se_pd, se_tr_t, se_tr = run_tdse(P0, ts)

    # dt is now a requested maximum.  run_qcle will reduce it automatically.
    solq, modq, qcle_sn, qc_pt, qc_pd, qc_tr_t, qc_tr = run_qcle(P0, ts, dt=1.0)

    pbme_sn, pb_pt, pb_pd, pb_tr_t, pb_tr = run_pbme(P0, ts, solq, n_traj=n_traj)

    dR_se = float(Rtd[1] - Rtd[0])
    print(f"\n  Final populations at t={ts[-1]}:")
    print(f"  {'Method':<10} {'rho00':>8} {'rho11':>8} {'trace':>8}")

    p0s = float(np.sum(np.abs(se_sn[ts[-1]][1][0]) ** 2) * dR_se)
    p1s = float(np.sum(np.abs(se_sn[ts[-1]][1][1]) ** 2) * dR_se)
    print(f"  {'SE':<10} {p0s:>8.4f} {p1s:>8.4f} {p0s + p1s:>8.4f}")

    p0q, p1q = solq.populations(qcle_sn[ts[-1]][1])
    print(f"  {'QCLE':<10} {p0q:>8.4f} {p1q:>8.4f} {p0q + p1q:>8.4f}")

    _, Ap, Cp, _, _ = pbme_sn[ts[-1]]
    p0p = float(Ap.sum() * solq.cell_area)
    p1p = float(Cp.sum() * solq.cell_area)
    print(f"  {'PBME':<10} {p0p:>8.4f} {p1p:>8.4f} {p0p + p1p:>8.4f}")

    paths: list[str] = []
    paths += plot_phasespace(P0, solq, modq, Rtd, se_sn, qcle_sn, pbme_sn, ts, out_dir)
    paths.append(plot_populations(P0, se_pt, se_pd, qc_pt, qc_pd, pb_pt, pb_pd, ts, out_dir))
    paths.append(plot_tr_dynamics(P0, se_tr_t, se_tr, qc_tr_t, qc_tr, pb_tr_t, pb_tr, ts, out_dir))
    return paths


def _parse(argv: list[str]) -> dict:
    args = dict(
        p0=40.0,
        run_all=False,
        check_kde=False,
        kde_t=None,
        outdir="results",
        n_traj=N_TRAJ_DEFAULT,
    )
    it = iter(argv[1:])
    for a in it:
        if a == "--outdir":
            args["outdir"] = next(it)
        elif a == "--n-traj":
            args["n_traj"] = int(next(it))
        elif a == "--check-kde":
            args["check_kde"] = True
        elif a == "--p0":
            args["p0"] = float(next(it))
        elif a == "--t-target":
            args["kde_t"] = float(next(it))
        elif a == "all":
            args["run_all"] = True
        elif a in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        else:
            try:
                args["p0"] = float(a)
            except ValueError:
                pass
    return args


def main(argv: list[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv
    args = _parse(argv)
    os.makedirs(args["outdir"], exist_ok=True)

    if args["check_kde"]:
        check_kde_smoothing(
            args["p0"],
            t_target=args["kde_t"],
            n_traj=args["n_traj"],
            out_dir=args["outdir"],
        )
        return

    P0s = [20.0, 40.0, 100.0] if args["run_all"] else [args["p0"]]
    all_paths: list[str] = []
    for P0 in P0s:
        t0 = time.perf_counter()
        try:
            paths = run_case(P0, args["outdir"], n_traj=args["n_traj"])
            all_paths.extend(paths)
            print(f"\n  P0={P0} done in {time.perf_counter() - t0:.0f}s")
        except Exception as e:
            import traceback
            print(f"\n  [ERROR] P0={P0}: {e}")
            traceback.print_exc()

    print("\nDone. Output files:")
    for p in all_paths:
        print(" ", p)


if __name__ == "__main__":
    main()
