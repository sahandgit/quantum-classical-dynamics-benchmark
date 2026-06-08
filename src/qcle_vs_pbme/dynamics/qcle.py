"""
qcle_vs_pbme.dynamics.qcle
==============================
Robust QCLE wrapper for the 1D Tully DAC comparison pipeline.

Corrections relative to the previous package wrapper
----------------------------------------------------
1. The QCLE timestep is no longer allowed to sit on the RK4-CFL boundary.
   The requested ``dt`` is treated as a maximum, then subcycled using a
   conservative safety factor.
2. The CFL check uses ``max(abs(P_min), abs(P_max))`` rather than only ``P_max``.
3. The computational grid can depend on ``tmax`` through ``config.grid_params``.
4. Non-finite or catastrophically large fields are trapped immediately instead
   of being sent into the plotting code as meaningless overflow.
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
from numpy.typing import NDArray

from ..config import MASS, HBAR, R0, sigR, grid_params


def _load_solver():
    from ..qcle_grid import QCLEGridSolver, QCLEGridParams
    return QCLEGridSolver, QCLEGridParams


def _load_model():
    from ..models import TullyModel, TullyParams
    return TullyModel(TullyParams.defaults("dual"))


def _state_max_abs(state_) -> float:
    return float(max(
        np.max(np.abs(state_.A)),
        np.max(np.abs(state_.C)),
        np.max(np.abs(state_.bR)),
        np.max(np.abs(state_.bI)),
    ))


def _state_is_finite(state_) -> bool:
    return bool(
        np.all(np.isfinite(state_.A))
        and np.all(np.isfinite(state_.C))
        and np.all(np.isfinite(state_.bR))
        and np.all(np.isfinite(state_.bI))
    )


# ──────────────────────────────────────────────────────────────────────────────
# QCLE runner
# ──────────────────────────────────────────────────────────────────────────────
def run_qcle(
    P0: float,
    t_saves: list,
    dt: float = 1.0,
    *,
    cfl_safety: float = 0.45,
    blowup_guard: float = 1.0e8,
) -> Tuple:
    """
    Propagate the QCLE Wigner density matrix on an adaptive phase-space grid.

    Parameters
    ----------
    P0
        Initial carrier momentum.
    t_saves
        Snapshot times at which the density matrix is archived.
    dt
        Requested maximum timestep.  The actual timestep is automatically
        reduced so that ``dta <= cfl_safety * CFL_min``.
    cfl_safety
        Conservative RK4-CFL safety factor.  Values near one are unsafe for the
        pseudospectral QCLE at high momentum.  The default 0.45 is deliberate.
    blowup_guard
        Stop if any field exceeds this absolute magnitude.

    Returns
    -------
    solver, model, snaps, pop_t, pop_d, tr_t, tr_arr
    """
    if not t_saves:
        raise ValueError("t_saves cannot be empty.")
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if not (0.0 < cfl_safety < 1.0):
        raise ValueError("cfl_safety must lie between 0 and 1.")

    QCLEGridSolver, QCLEGridParams = _load_solver()
    model = _load_model()

    tmax = float(max(t_saves))
    Rmin, Rmax, nR, Pm, PM, nP = grid_params(P0, t_final=tmax)

    solver = QCLEGridSolver(model, QCLEGridParams(
        R_min=Rmin, R_max=Rmax, n_R=nR,
        P_min=Pm,   P_max=PM,   n_P=nP,
        mass=MASS,  hbar=HBAR,
    ))

    P_active = float(max(abs(Pm), abs(PM)))
    cfl = solver.cfl_dt_max(P_max_active=P_active)
    dt_target = min(float(dt), cfl_safety * float(cfl["min"]))
    n = int(np.ceil(tmax / dt_target))
    dta = tmax / n
    pe = max(1, n // 200)

    if dta > cfl_safety * cfl["min"] * (1.0 + 1.0e-12):
        raise RuntimeError(
            f"internal QCLE timestep selection failed: dta={dta:.6g}, "
            f"safety*CFL={cfl_safety*cfl['min']:.6g}"
        )

    print(
        f"  [QCLE] grid {nR}×{nP}, "
        f"R∈[{Rmin:.1f},{Rmax:.1f}], P∈[{Pm:.1f},{PM:.1f}], "
        f"dR={solver.dR:.4f}, dP={solver.dP:.4f} "
        f"(σ_R/dR={sigR(P0)/solver.dR:.2f}), "
        f"CFL_min={cfl['min']:.4f}, dt={dta:.4f} "
        f"({dta/cfl['min']:.1%} of CFL)"
    )

    sav: Dict[int, float] = {int(round(float(t) / dta)): float(t) for t in t_saves}
    s0 = solver.initial_diabat_gaussian(
        R0=R0,
        P0=float(P0),
        sigma_R=sigR(P0),
        init_state=0,
    )

    cA = solver.cell_area
    p0i, p1i = solver.populations(s0)
    print(f"  [QCLE] init trace = {p0i + p1i:.6f}")

    # ── T/R masks ─────────────────────────────────────────────────────────
    sR_ = sigR(P0)
    R_c = 3.0 * sR_
    P_pos = solver.P > 0.0
    P_neg = solver.P < 0.0
    R_pos = solver.R > R_c
    R_neg = solver.R < R_c
    print(f"  [QCLE] spatial cut R_c = 3·σ_R(0) = {R_c:.3f} a.u.")

    def _tr(state_) -> NDArray:
        out = np.zeros(8, dtype=np.float64)
        out[0] = float(state_.A[:, P_pos].sum() * cA)
        out[1] = float(state_.C[:, P_pos].sum() * cA)
        out[2] = float(state_.A[:, P_neg].sum() * cA)
        out[3] = float(state_.C[:, P_neg].sum() * cA)
        out[4] = float(state_.A[R_pos, :].sum() * cA)
        out[5] = float(state_.C[R_pos, :].sum() * cA)
        out[6] = float(state_.A[R_neg, :].sum() * cA)
        out[7] = float(state_.C[R_neg, :].sum() * cA)
        return out

    # ── Time loop ─────────────────────────────────────────────────────────
    state = s0.copy()
    snaps: Dict[float, Tuple[float, object]] = {}
    pop_t = [0.0]
    pop_d = [[p0i, p1i]]
    tr_arr = [_tr(s0)]
    tr_t = [0.0]

    tw = time.perf_counter()
    for s in range(1, n + 1):
        state = solver.step(state, dta)

        if (not _state_is_finite(state)) or (_state_max_abs(state) > blowup_guard):
            p0, p1 = solver.populations(state)
            raise FloatingPointError(
                f"QCLE became unstable at step {s}/{n}, t={s*dta:.6g}. "
                f"max|field|={_state_max_abs(state):.3e}, "
                f"pop=({p0:.6e},{p1:.6e}), trace={p0+p1:.6e}. "
                f"Reduce cfl_safety, widen the grid, or increase resolution."
            )

        tr_arr.append(_tr(state))
        tr_t.append(s * dta)

        if (s % pe == 0) or (s == n):
            p0, p1 = solver.populations(state)
            pop_t.append(s * dta)
            pop_d.append([p0, p1])

        if s in sav:
            tn = sav[s]
            p0, p1 = solver.populations(state)
            print(
                f"  [QCLE] t={s*dta:.0f}: pop=({p0:.4f},{p1:.4f}), "
                f"trace={p0+p1:.6f}, max|field|={_state_max_abs(state):.3e}"
            )
            snaps[tn] = (s * dta, state.copy())

    # In case rounding placed a requested save one index away, fill missing saves
    # with the closest already-propagated final state only if it is exactly tmax.
    for tn in map(float, t_saves):
        if tn not in snaps and abs(tn - tmax) < 10.0 * np.finfo(float).eps * max(1.0, tmax):
            snaps[tn] = (n * dta, state.copy())

    print(f"  [QCLE] done {time.perf_counter() - tw:.1f}s")

    return (
        solver,
        model,
        snaps,
        np.array(pop_t, dtype=np.float64),
        np.array(pop_d, dtype=np.float64),
        np.array(tr_t, dtype=np.float64),
        np.array(tr_arr, dtype=np.float64),
    )
