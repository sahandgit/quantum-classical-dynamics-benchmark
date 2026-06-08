"""
qcle_vs_pbme.dynamics.se
============================
Split-operator TDSE propagator and Wigner transform for the 1D, 2-state
Tully Dual Avoided Crossing (DAC) model.

Public API
----------
run_tdse(P0, t_saves, dt=1.)
    Propagate the adiabatic-basis wavepacket and return snapshots.

wigner_transform(psi_d, R_td, R_out, P_out, Qtr=15.)
    Compute the 2×2 Wigner matrix from a 2-component diabatic wavefunction.

Grid note
---------
The number of grid points ``Ntd`` scales as P₀:

    Ntd = min(32768, 2^⌈log₂(max(4096, ⌈3·64·P₀/π⌉+1))⌉)

This is tighter than the v1 rule (min was 2048) to keep Nyquist margin
≥ 3× the carrier momentum P₀ even after the dynamic momentum gain
Δ P ≈ √(2M·ΔV) ≈ 15 a.u. at P₀ = 100.  The 32768 cap keeps RAM < 2 GB
for the dense wavefunction even at P₀ = 200.
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
from numpy.typing import NDArray

from ..config import MASS, HBAR, R0, sigR, sigP

# Lazy import to avoid hard dependency at package level.
def _load_model():
    from ..models import TullyModel, TullyParams
    return TullyModel(TullyParams.defaults("dual"))


# ──────────────────────────────────────────────────────────────────────────────
# TDSE propagator
# ──────────────────────────────────────────────────────────────────────────────

def run_tdse(
    P0: float,
    t_saves: list,
    dt: float = 1.0,
) -> Tuple:
    """
    Propagate the 2-state Tully DAC wavepacket via the split-operator method.

    Parameters
    ----------
    P0 : float
        Initial carrier momentum [a.u.].
    t_saves : list of float
        Snapshot times at which the wavefunction is archived.
    dt : float
        Nominal timestep [a.u.].  The actual step ``dta = t_max / n_steps`` is
        chosen so that ``t_max = max(t_saves)`` is hit exactly.

    Returns
    -------
    R_td   : NDArray  – real-space grid (Ntd,)
    snaps  : dict     – {t_save: (t_actual, psi_copy)}  where psi_copy is (2, Ntd)
    pop_t  : NDArray  – time points for populations  (n_saves,)
    pop_d  : NDArray  – populations [[ρ₀₀, ρ₁₁], ...]  (n_saves, 2)
    tr_t   : NDArray  – time points for T/R (every step)
    tr_arr : NDArray  – T/R array (n_steps+1, 8)
                        columns: [T0_P, T1_P, R0_P, R1_P, T0_R, T1_R, R0_R, R1_R]

    Notes
    -----
    The wavepacket is initialised on the ADIABATIC ground state at t = 0.
    Population is monitored on the DIABATIC basis (consistent with QCLE/PBME).
    T/R is computed via both momentum projection (FFT) and spatial projection
    at R_c = 3·σ_R(0).
    """
    sR_ = sigR(P0)
    sP_ = sigP(P0)

    # ── Grid ─────────────────────────────────────────────────────────────────
    # Finer than v1: minimum Ntd raised from 2048 → 4096, cap 16384 → 32768.
    Ntd = min(32768, 2 ** int(np.ceil(
        np.log2(max(4096, int(3 * 64 * P0 / np.pi + 1))))))
    dR  = 64.0 / Ntd
    R   = -22.0 + np.arange(Ntd) * dR

    model = _load_model()
    U = model.adiabatic_states(R)   # (Ntd, 2, 2)
    E = model.adiabatic_energies(R) # (Ntd, 2)
    k = 2.0 * np.pi * np.fft.fftfreq(Ntd, d=dR)

    k_max = np.pi / dR
    print(f"  [SE]   Ntd={Ntd}, dR={dR:.5f}, k_max={k_max:.1f}"
          f"  (Nyquist check: need > {2.5*P0:.0f})")

    # ── Time integration ─────────────────────────────────────────────────────
    tmax  = max(t_saves)
    n     = int(np.ceil(tmax / dt))
    dta   = tmax / n
    pe    = max(1, n // 200)

    ph0 = np.exp(-1j * E[:, 0] * dta / (2.0 * HBAR))
    ph1 = np.exp(-1j * E[:, 1] * dta / (2.0 * HBAR))
    Tp  = np.exp(-1j * HBAR * k**2 * dta / (2.0 * MASS))

    # ── Initial condition: Gaussian on adiabatic ground state ─────────────
    gauss = ((2.0 * np.pi * sR_**2) ** (-0.25)
             * np.exp(-(R - R0)**2 / (4.0 * sR_**2) + 1j * P0 * R / HBAR))
    psi   = np.array([U[:, 0, 0] * gauss, U[:, 1, 0] * gauss], dtype=complex)

    # ── T/R projection masks ─────────────────────────────────────────────
    P_axis    = HBAR * k
    pos_mask_P = P_axis > 0
    neg_mask_P = P_axis < 0
    pweight    = dR / (Ntd * HBAR)          # Parseval weight for FFT
    R_c        = 3.0 * sR_                  # spatial cut
    pos_mask_R = R > R_c
    neg_mask_R = R < R_c
    print(f"  [SE]   spatial cut R_c = 3·σ_R(0) = {R_c:.3f} a.u.")

    def _tr(psi_: NDArray) -> NDArray:
        out = np.zeros(8, dtype=np.float64)
        for lam in (0, 1):
            psi_k_sq = np.abs(np.fft.fft(psi_[lam]))**2 * pweight
            out[lam]     = float(psi_k_sq[pos_mask_P].sum())
            out[lam + 2] = float(psi_k_sq[neg_mask_P].sum())
            amp_sq = np.abs(psi_[lam])**2 * dR
            out[lam + 4] = float(amp_sq[pos_mask_R].sum())
            out[lam + 6] = float(amp_sq[neg_mask_R].sum())
        return out

    def _vstep(p: NDArray) -> NDArray:
        p0, p1 = p[0], p[1]
        a0 = U[:, 0, 0]*p0 + U[:, 1, 0]*p1
        a1 = U[:, 0, 1]*p0 + U[:, 1, 1]*p1
        a0 *= ph0;  a1 *= ph1
        p0 = U[:, 0, 0]*a0 + U[:, 0, 1]*a1
        p1 = U[:, 1, 0]*a0 + U[:, 1, 1]*a1
        p0 = np.fft.ifft(np.fft.fft(p0) * Tp)
        p1 = np.fft.ifft(np.fft.fft(p1) * Tp)
        a0 = U[:, 0, 0]*p0 + U[:, 1, 0]*p1
        a1 = U[:, 0, 1]*p0 + U[:, 1, 1]*p1
        a0 *= ph0;  a1 *= ph1
        return np.array([U[:, 0, 0]*a0 + U[:, 0, 1]*a1,
                         U[:, 1, 0]*a0 + U[:, 1, 1]*a1])

    # ── Time loop ─────────────────────────────────────────────────────────
    sav     = {int(round(t / dta)): t for t in t_saves}
    snaps:  Dict = {}
    pop_t   = [0.0]
    pop_d   = [[float(np.sum(np.abs(psi[i])**2) * dR) for i in (0, 1)]]
    tr_arr  = [_tr(psi)]
    tr_t    = [0.0]

    t0 = time.perf_counter()
    for s in range(1, n + 1):
        psi = _vstep(psi)
        tr_arr.append(_tr(psi))
        tr_t.append(s * dta)
        if s % pe == 0:
            pop_t.append(s * dta)
            pop_d.append([float(np.sum(np.abs(psi[i])**2) * dR) for i in (0, 1)])
        if s in sav:
            tn = sav[s]
            p0_ = float(np.sum(np.abs(psi[0])**2) * dR)
            p1_ = float(np.sum(np.abs(psi[1])**2) * dR)
            print(f"  [SE]   t={s*dta:.0f}: pop=({p0_:.4f},{p1_:.4f})")
            snaps[tn] = (s * dta, psi.copy())
    print(f"  [SE]   done {time.perf_counter()-t0:.1f}s")

    return (R, snaps,
            np.array(pop_t), np.array(pop_d),
            np.array(tr_t), np.array(tr_arr))


# ──────────────────────────────────────────────────────────────────────────────
# Wigner transform
# ──────────────────────────────────────────────────────────────────────────────

def wigner_transform(
    psi_d:  NDArray,
    R_td:   NDArray,
    R_out:  NDArray,
    P_out:  NDArray,
    Qtr:    float = 15.0,
) -> Tuple[NDArray, NDArray, NDArray, NDArray]:
    """
    Compute the 2×2 Wigner matrix from a diabatic 2-component wavefunction.

    Parameters
    ----------
    psi_d : (2, Ntd) complex   – diabatic wavefunction components
    R_td  : (Ntd,) float       – real-space grid for ``psi_d``
    R_out : (nR,) float        – output R grid (QCLE grid)
    P_out : (nP,) float        – output P grid (QCLE grid)
    Qtr   : float              – half-width of the coordinate displacement
                                 integral (a.u.)

    Returns
    -------
    A   : (nR, nP)  – W₀₀(R, P)  diagonal diabatic density
    C   : (nR, nP)  – W₁₁(R, P)  diagonal diabatic density
    bR  : (nR, nP)  – Re[W₀₁](R, P) off-diagonal real part
    bI  : (nR, nP)  – Im[W₀₁](R, P) off-diagonal imaginary part
    """
    dR  = float(R_td[1] - R_td[0])
    Ntd = len(R_td)
    K   = int(np.floor(Qtr / dR))
    kv  = np.arange(-K, K + 1, dtype=float)
    Qv  = kv * dR

    phase = np.exp(-2j * Qv[:, None] * P_out[None, :] / HBAR)
    pref  = dR / (np.pi * HBAR)

    def _interp(comp: int, Re: NDArray) -> NDArray:
        fr  = (Re - R_td[0]) / dR
        lo  = np.clip(fr.astype(int), 0, Ntd - 2)
        f   = fr - lo
        ok  = (fr >= 0) & (fr <= Ntd - 1)
        return np.where(
            ok,
            (1 - f) * psi_d[comp, lo.clip(0, Ntd - 2)]
            + f * psi_d[comp, (lo + 1).clip(0, Ntd - 1)],
            0.0 + 0.0j,
        )

    res: Dict = {}
    for i in range(2):
        for j in range(2):
            W = np.zeros((len(R_out), len(P_out)), dtype=complex)
            for m, Rm in enumerate(R_out):
                Rp = Rm + Qv
                Rn = Rm - Qv
                ok = ((Rp >= R_td[0]) & (Rp <= R_td[-1])
                      & (Rn >= R_td[0]) & (Rn <= R_td[-1]))
                g  = _interp(i, Rp) * np.conj(_interp(j, Rn))
                g[~ok] = 0.0
                W[m]   = g @ phase
            res[(i, j)] = W * pref

    A  = np.real(res[(0, 0)])
    C  = np.real(res[(1, 1)])
    bR = np.real(0.5  * (res[(0, 1)] + res[(1, 0)]))
    bI = np.real(-0.5j * (res[(0, 1)] - res[(1, 0)]))
    return A, C, bR, bI
