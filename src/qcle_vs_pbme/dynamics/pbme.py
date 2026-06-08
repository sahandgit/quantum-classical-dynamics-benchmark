"""
qcle_vs_pbme.dynamics.pbme
==============================
PBME trajectory dynamics with the IC-resolution-anchored adaptive
erf cell-integrated KDE density estimator.

Default trajectory count raised to 80 000 (from 40 000) for lower
statistical noise in the marginal distributions and for better peak
fidelity in the Abramson-adaptive kernel.

Public API
----------
run_pbme(P0, t_saves, solver_q, n_traj=80000, dt=1.)
check_kde_smoothing(P0, ...)      – bandwidth sensitivity diagnostic
"""

from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter
from scipy.special import erf as _scipy_erf

from ..config import MASS, HBAR, R0, sigR, sigP, PBME_N_TRAJ_DEFAULT

# Default trajectory count (v2: doubled from 40 000)
N_TRAJ_DEFAULT: int = PBME_N_TRAJ_DEFAULT


def _load_dynamics():
    from ..mint import PBMEMIntDynamics, PBMEMIntParams, pack_z
    return PBMEMIntDynamics, PBMEMIntParams, pack_z


def _load_sampler():
    from ..sampling import (GaussianWavePacketParams, MappingInitParams,
                          MMSTSampler, pbme_density_matrix)
    return GaussianWavePacketParams, MappingInitParams, MMSTSampler, pbme_density_matrix


def _load_model():
    from ..models import TullyModel, TullyParams
    return TullyModel(TullyParams.defaults("dual"))


# ──────────────────────────────────────────────────────────────────────────────
# KDE utilities
# ──────────────────────────────────────────────────────────────────────────────

def _pilot_bandwidth(
    sigma_R_0: float,
    sigma_P_0: float,
    wabs: NDArray,
) -> Tuple[float, float]:
    """
    IC-resolution-anchored Silverman bandwidth for the PBME erf-KDE.

    h_axis = 0.9 · N_eff^{-1/6} · σ_axis(0)

    Rationale: σ(0) is the natural scale of the initial phase-space patch
    carried by each trajectory.  Fine quantum structure (Stueckelberg
    fringes, branching crests) develops on scales ≲ σ(0) during the
    dynamics; anchoring to σ(0) preserves these features rather than
    blurring them with the growing cloud width σ(t) ≫ σ(0).
    """
    wsum = float(wabs.sum())
    if wsum <= 0.0:
        return 1.0, 1.0
    N_eff = wsum**2 / float((wabs**2).sum())
    sv = 0.9 * max(N_eff, 10.0) ** (-1.0 / 6.0)
    return max(sv * sigma_R_0, 1e-6), max(sv * sigma_P_0, 1e-6)


def _abramson_lambda(
    Rt: NDArray,
    Pt: NDArray,
    Rg: NDArray,
    Pg: NDArray,
    h_R: float,
    h_P: float,
    alpha: float = 0.5,
    lam_clip: Tuple[float, float] = (0.15, 3.0),
) -> NDArray:
    """
    Per-trajectory Abramson scale λ_q from a smoothed-count pilot.

    λ_q = (f̃(z_q) / G)^{-α},   G = geometric mean of f̃

    where f̃ is a Gaussian-smoothed histogram (sign-agnostic trajectory
    count only, not the signed Wigner weights).  λ < 1 in dense regions
    (sharper kernel) and λ > 1 in sparse tails (wider kernel).

    Clip range [0.15, 3.0] prevents degenerate kernels at extremes.
    """
    nR = len(Rg); nP = len(Pg)
    dR = float(Rg[1] - Rg[0]); dP = float(Pg[1] - Pg[0])
    R0_ = float(Rg[0]);          P0_ = float(Pg[0])
    cA  = dR * dP
    RE  = np.concatenate([[R0_ - 0.5*dR], Rg + 0.5*dR])
    PE  = np.concatenate([[P0_ - 0.5*dP], Pg + 0.5*dP])
    count, _, _ = np.histogram2d(Rt, Pt, bins=[RE, PE])
    sig_pilot   = (max(1.0, h_R / dR), max(1.0, h_P / dP))
    pilot       = gaussian_filter(count.astype(float), sigma=sig_pilot)
    pilot       = pilot / max(1e-30, float(count.sum()) * cA)
    pilot       = np.maximum(pilot, 1e-30)
    iR = np.clip(((Rt - R0_) / dR + 0.5).astype(int), 0, nR - 1)
    iP = np.clip(((Pt - P0_) / dP + 0.5).astype(int), 0, nP - 1)
    f_tilde = pilot[iR, iP]
    log_G   = float(np.mean(np.log(f_tilde)))
    G       = np.exp(log_G)
    lam     = (f_tilde / G) ** (-alpha)
    return np.clip(lam, lam_clip[0], lam_clip[1])


def _erf_kde(
    Rt: NDArray,
    Pt: NDArray,
    carrier: NDArray,
    Rg: NDArray,
    Pg: NDArray,
    wsum: float,
    h_R: float,
    h_P: float,
    lam: NDArray,
    n_sigma_truncate: float = 4.0,
    chunk_size: int = 4096,
) -> NDArray:
    """
    Erf cell-integrated 2D Gaussian KDE on a rectangular grid.

    Each trajectory q deposits its signed carrier c_q via:

        m_{ij}^(q) = ½[erf(…)−erf(…)]_R × ½[erf(…)−erf(…)]_P

    with per-trajectory bandwidth  h_{R,q} = h_R · λ_q,  h_{P,q} = h_P · λ_q.

    The cell masses sum to exactly 1 per trajectory (erf completeness), so
    total mass is conserved.  Negative Wigner regions survive faithfully
    because carrier can be negative.
    """
    n_traj = len(Rt); nR = len(Rg); nP = len(Pg)
    dR = float(Rg[1] - Rg[0]); dP = float(Pg[1] - Pg[0]); cA = dR * dP
    R0_ = float(Rg[0]); P0_ = float(Pg[0])
    R_edges = np.concatenate([[R0_ - 0.5*dR], Rg + 0.5*dR])
    P_edges = np.concatenate([[P0_ - 0.5*dP], Pg + 0.5*dP])
    h_R_q   = h_R * lam;  h_P_q = h_P * lam
    inv2hR  = 1.0 / (np.sqrt(2.0) * h_R_q)
    inv2hP  = 1.0 / (np.sqrt(2.0) * h_P_q)
    max_hR  = h_R * float(lam.max()); max_hP = h_P * float(lam.max())
    hfR     = max(1, int(np.ceil(n_sigma_truncate * max_hR / dR)))
    hfP     = max(1, int(np.ceil(n_sigma_truncate * max_hP / dP)))
    ir_off  = np.arange(-hfR, hfR + 1, dtype=np.int64)
    ip_off  = np.arange(-hfP, hfP + 1, dtype=np.int64)
    cellR   = np.ceil(n_sigma_truncate * h_R_q / dR).astype(np.int64)
    cellP   = np.ceil(n_sigma_truncate * h_P_q / dP).astype(np.int64)
    inv_ZcA = 1.0 / (wsum * cA)
    contrib = carrier * inv_ZcA
    ic      = np.floor((Rt - R0_) / dR + 0.5).astype(np.int64)
    jc      = np.floor((Pt - P0_) / dP + 0.5).astype(np.int64)
    rho     = np.zeros((nR, nP), dtype=np.float64)

    for c0 in range(0, n_traj, chunk_size):
        c1 = min(n_traj, c0 + chunk_size); m = c1 - c0
        ic_ = ic[c0:c1]; jc_ = jc[c0:c1]
        Rk  = Rt[c0:c1]; Pk  = Pt[c0:c1]; wc = contrib[c0:c1]
        invR = inv2hR[c0:c1, None]; invP = inv2hP[c0:c1, None]
        cR_  = cellR[c0:c1, None];  cP_  = cellP[c0:c1, None]
        ia   = ic_[:, None] + ir_off[None, :]
        ja   = jc_[:, None] + ip_off[None, :]
        vi   = (ia >= 0) & (ia < nR) & (np.abs(ir_off)[None, :] <= cR_)
        vj   = (ja >= 0) & (ja < nP) & (np.abs(ip_off)[None, :] <= cP_)
        isa  = np.clip(ia, 0, nR - 1); jsa = np.clip(ja, 0, nP - 1)
        uRlo = (R_edges[isa]     - Rk[:, None]) * invR
        uRhi = (R_edges[isa + 1] - Rk[:, None]) * invR
        uPlo = (P_edges[jsa]     - Pk[:, None]) * invP
        uPhi = (P_edges[jsa + 1] - Pk[:, None]) * invP
        mR   = 0.5 * (_scipy_erf(uRhi) - _scipy_erf(uRlo)) * vi
        mP   = 0.5 * (_scipy_erf(uPhi) - _scipy_erf(uPlo)) * vj
        cv   = wc[:, None, None] * mR[:, :, None] * mP[:, None, :]
        ii   = np.broadcast_to(isa[:, :, None], (m, ir_off.size, ip_off.size)).ravel()
        jj   = np.broadcast_to(jsa[:, None, :], (m, ir_off.size, ip_off.size)).ravel()
        np.add.at(rho, (ii, jj), cv.ravel())
    return rho


# ──────────────────────────────────────────────────────────────────────────────
# PBME runner
# ──────────────────────────────────────────────────────────────────────────────

def run_pbme(
    P0:      float,
    t_saves: list,
    solver_q,                    # QCLEGridSolver (provides output grid)
    n_traj:  int   = N_TRAJ_DEFAULT,
    dt:      float = 1.0,
) -> Tuple:
    """
    PBME trajectory dynamics with focused MMST initial conditions.

    Focused MMST (γ = 1/2):
      active state  :  r₀² + p₀² = 2ħ(1+γ) = 3ħ,  random angle θ₀
      inactive state:  r₁² + p₁² = 2ħγ      = ħ,   random angle θ₁

    This gives σ₀₀(0) = 1, σ₁₁(0) = 0 trajectory-wise → (ρ₀₀, ρ₁₁) = (1,0)
    without signed weights.  ESS = N exactly; every trajectory has w = 1.

    Density estimation uses the IC-resolution-anchored adaptive erf-KDE
    (_erf_kde with _abramson_lambda) to faithfully capture Stueckelberg
    fringes and negative Wigner regions.

    Parameters
    ----------
    P0       : initial carrier momentum [a.u.]
    t_saves  : snapshot times
    solver_q : QCLEGridSolver — provides the shared (R, P) output grid
    n_traj   : number of trajectories (default 80 000)
    dt       : nominal timestep [a.u.]

    Returns
    -------
    snaps  : dict  – {t_save: (t, A, C, bR, bI)} on solver_q.R × solver_q.P
    pop_t  : NDArray
    pop_d  : NDArray  (n_saves, 2)
    tr_t   : NDArray
    tr_arr : NDArray  (n_steps+1, 8)
    """
    (GaussianWavePacketParams, MappingInitParams,
     MMSTSampler, pbme_density_matrix) = _load_sampler()
    PBMEMIntDynamics, PBMEMIntParams, pack_z = _load_dynamics()
    model = _load_model()

    sR_ = sigR(P0);  sP_ = sigP(P0)
    rng = np.random.default_rng(42)
    dyn = PBMEMIntDynamics(model, PBMEMIntParams(mass=MASS, hbar=HBAR))
    sampler = MMSTSampler(
        GaussianWavePacketParams(R0=[R0], P0=[P0], sigma_R=[sR_], hbar=HBAR),
        MappingInitParams(nstates=2, init_state=0, hbar=HBAR, gamma=0.5),
    )
    samples = sampler.sample_focused(n_traj, rng=rng, random_angles=True)
    w = np.ones(n_traj, dtype=float)
    z = np.asarray(pack_z(samples.R, samples.P, samples.r, samples.p), dtype=float)
    ws = float(np.sum(w))

    print(f"  [PBME] n_traj={n_traj}, mode=FOCUSED (γ=1/2, random angles, w=1)")
    print(f"  [PBME] erf cell-integrated KDE, IC-resolution pilot + Abramson α=0.5")

    _, aux0 = pbme_density_matrix(
        z[:, 2:4], z[:, 4:6], weights=w, hbar=HBAR, normalize=False, return_aux=True)
    trace_raw = aux0['trace_raw']
    ws_eff    = ws * trace_raw
    print(f"  [PBME] trace_raw(t=0)={trace_raw:.6f}  ws_eff={ws_eff:.1f}")

    def _pops(z_):
        rho = pbme_density_matrix(z_[:, 2:4], z_[:, 4:6], weights=w,
                                   hbar=HBAR, normalize=True)
        return float(rho[0, 0].real), float(rho[1, 1].real)

    tmax = max(t_saves)
    n    = int(np.ceil(tmax / dt))
    dta  = tmax / n
    pe   = max(1, n // 200)
    sav  = {int(round(t / dta)): t for t in t_saves}

    # ── T/R projection ────────────────────────────────────────────────────
    R_c   = 3.0 * sR_
    N_eff = float(n_traj * trace_raw)
    print(f"  [PBME] spatial cut R_c = 3·σ_R(0) = {R_c:.3f} a.u.")

    def _tr(z_) -> NDArray:
        out = np.zeros(8, dtype=np.float64)
        Rq  = z_[:, 0]; Pq = z_[:, 1]
        s00 = (z_[:, 2]**2 + z_[:, 4]**2 - HBAR) / (2.0 * HBAR)
        s11 = (z_[:, 3]**2 + z_[:, 5]**2 - HBAR) / (2.0 * HBAR)
        Pp  = Pq > 0.0;  Pn = Pq < 0.0
        Rp  = Rq > R_c;  Rn = Rq < R_c
        out[0] = float((s00*(w*Pp)).sum()) / N_eff
        out[1] = float((s11*(w*Pp)).sum()) / N_eff
        out[2] = float((s00*(w*Pn)).sum()) / N_eff
        out[3] = float((s11*(w*Pn)).sum()) / N_eff
        out[4] = float((s00*(w*Rp)).sum()) / N_eff
        out[5] = float((s11*(w*Rp)).sum()) / N_eff
        out[6] = float((s00*(w*Rn)).sum()) / N_eff
        out[7] = float((s11*(w*Rn)).sum()) / N_eff
        return out

    # ── Trajectory cache for density snapshots ───────────────────────────
    cR: Dict = {}; cP: Dict = {}
    cs0: Dict = {}; cs1: Dict = {}; cs01r: Dict = {}; cs01i: Dict = {}

    def _cache(tn, z_):
        r_ = z_[:, 2:4]; p_ = z_[:, 4:6]
        cR[tn]    = z_[:, 0].copy(); cP[tn]   = z_[:, 1].copy()
        cs0[tn]   = (0.5 * (r_[:,0]**2 + p_[:,0]**2 - HBAR) / HBAR).copy()
        cs1[tn]   = (0.5 * (r_[:,1]**2 + p_[:,1]**2 - HBAR) / HBAR).copy()
        cs01r[tn] = ((r_[:,0]*r_[:,1] + p_[:,0]*p_[:,1]) / (2*HBAR)).copy()
        cs01i[tn] = ((p_[:,0]*r_[:,1] - r_[:,0]*p_[:,1]) / (2*HBAR)).copy()

    # ── Time loop ─────────────────────────────────────────────────────────
    p0i, p1i = _pops(z)
    pop_t  = [0.0]; pop_d  = [[p0i, p1i]]
    tr_arr = [_tr(z)]; tr_t = [0.0]

    tw = time.perf_counter()
    for s in range(1, n + 1):
        z = np.asarray(dyn.step(z, dta), dtype=float)
        tr_arr.append(_tr(z)); tr_t.append(s * dta)
        if s % pe == 0:
            p0_, p1_ = _pops(z)
            pop_t.append(s * dta); pop_d.append([p0_, p1_])
        if s in sav:
            tn = sav[s]; _cache(tn, z)
            p0_, p1_ = _pops(z)
            print(f"  [PBME] t={s*dta:.0f}: pop=({p0_:.4f},{p1_:.4f})")
    print(f"  [PBME] traj done {time.perf_counter()-tw:.1f}s, building densities…")

    # ── KDE density estimation for each snapshot ──────────────────────────
    Rg  = solver_q.R; Pg = solver_q.P
    dRg = float(Rg[1] - Rg[0]); dPg = float(Pg[1] - Pg[0])
    wabs = np.abs(w)
    snaps: Dict = {}

    for tn in sorted(sav.values()):
        Rt_ = cR[tn]; Pt_ = cP[tn]
        hR, hP = _pilot_bandwidth(sR_, sP_, wabs)
        print(f"  [PBME] t={tn}: pilot hR={hR:.4f} hP={hP:.4f}  "
              f"(σ_R(0)={sR_:.4f} σ_P(0)={sP_:.4f})")
        lam = _abramson_lambda(Rt_, Pt_, Rg, Pg, hR, hP)
        print(f"  [PBME]   λ ∈ [{lam.min():.2f}, "
              f"{np.median(lam):.2f}, {lam.max():.2f}]")
        # Liouville trace (carrier = w, normalised by ws, not ws_eff)
        trace_liou = _erf_kde(Rt_, Pt_, w,           Rg, Pg, ws,     hR, hP, lam)
        # Diagonal elements (carrier = w·σ, normalised by ws_eff = ws·trace_raw)
        A  = _erf_kde(Rt_, Pt_, w*cs0[tn],   Rg, Pg, ws_eff, hR, hP, lam)
        C  = _erf_kde(Rt_, Pt_, w*cs1[tn],   Rg, Pg, ws_eff, hR, hP, lam)
        bR_ = _erf_kde(Rt_, Pt_, w*cs01r[tn], Rg, Pg, ws_eff, hR, hP, lam)
        bI_ = _erf_kde(Rt_, Pt_, w*cs01i[tn], Rg, Pg, ws_eff, hR, hP, lam)
        # Rescale to Liouville trace
        raw   = A + C; scale = np.ones_like(raw)
        nz    = np.abs(raw) > 1e-15
        scale[nz] = trace_liou[nz] / raw[nz]
        scale = np.clip(scale, -5.0, 5.0)
        A *= scale; C *= scale; bR_ *= scale; bI_ *= scale
        tr_int = float((A + C).sum() * dRg * dPg)
        nf     = float(np.mean(trace_liou < 0))
        print(f"  [PBME] t={tn}: integral={tr_int:.4f}  neg_frac={nf*100:.1f}%")
        snaps[tn] = (tn, A, C, bR_, bI_)

    print(f"  [PBME] densities done {time.perf_counter()-tw:.1f}s total")
    return (snaps,
            np.array(pop_t), np.array(pop_d),
            np.array(tr_t), np.array(tr_arr))


# ──────────────────────────────────────────────────────────────────────────────
# KDE bandwidth diagnostic
# ──────────────────────────────────────────────────────────────────────────────

def check_kde_smoothing(
    P0:       float,
    t_target: Optional[float] = None,
    n_traj:   int = N_TRAJ_DEFAULT,
    out_dir:  Optional[str] = None,
    h_factors: tuple = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0),
) -> str:
    """
    Bandwidth-sensitivity diagnostic for the adaptive erf-KDE.

    Sweeps h_factor over the given range and produces three figures:
      kde_check_P0XXX_t<t>_2d.png         side-by-side 2D density maps
      kde_check_P0XXX_t<t>_1d.png         R- and P-slices at the peak
      kde_check_P0XXX_t<t>_invariants.png mass / peak / std vs h_factor

    Returns the output file stem.
    """
    import matplotlib.pyplot as plt
    from ..config import METHOD_COLOR, FIG_WIDE, FIG_1x3, save_pub

    if out_dir is None:
        import os; out_dir = os.getcwd()
    import os; os.makedirs(out_dir, exist_ok=True)

    if t_target is None:
        t_target = int(2 * MASS * abs(R0) / P0)

    sR_, sP_ = sigR(P0), sigP(P0)
    print(f"\n{'='*60}")
    print(f"  KDE diagnostic — P0={P0}, t={t_target}, N={n_traj}")
    print(f"  σ_R(0)={sR_:.4f},  σ_P(0)={sP_:.4f}")
    print(f"{'='*60}")

    PBMEMIntDynamics, PBMEMIntParams, pack_z = _load_dynamics()
    (GaussianWavePacketParams, MappingInitParams,
     MMSTSampler, _) = _load_sampler()
    model = _load_model()

    rng  = np.random.default_rng(42)
    dyn  = PBMEMIntDynamics(model, PBMEMIntParams(mass=MASS, hbar=HBAR))
    sampler = MMSTSampler(
        GaussianWavePacketParams(R0=[R0], P0=[P0], sigma_R=[sR_], hbar=HBAR),
        MappingInitParams(nstates=2, init_state=0, hbar=HBAR, gamma=0.5),
    )
    samples = sampler.sample_focused(n_traj, rng=rng, random_angles=True)
    w = np.ones(n_traj, dtype=float)
    z = np.asarray(pack_z(samples.R, samples.P, samples.r, samples.p), dtype=float)
    n_steps = int(t_target / 1.0)
    print(f"  Propagating {n_steps} steps…")
    for _ in range(n_steps):
        z = np.asarray(dyn.step(z, 1.0), dtype=float)

    R_t, P_t = z[:, 0], z[:, 1]
    s00 = (z[:, 2]**2 + z[:, 4]**2 - HBAR) / (2.0 * HBAR)
    s11 = (z[:, 3]**2 + z[:, 5]**2 - HBAR) / (2.0 * HBAR)
    carrier_trace = s00 + s11

    h_R0, h_P0 = _pilot_bandwidth(sR_, sP_, w)
    h_max_factor = max(h_factors); cap_lam_max = 3.0
    pad_R = 4.0 * h_max_factor * cap_lam_max * h_R0
    pad_P = 4.0 * h_max_factor * cap_lam_max * h_P0
    Rg = np.linspace(float(R_t.min()) - pad_R, float(R_t.max()) + pad_R, 320)
    Pg = np.linspace(float(P_t.min()) - pad_P, float(P_t.max()) + pad_P, 320)
    cell = float((Rg[1]-Rg[0]) * (Pg[1]-Pg[0]))
    ws_eff = float(np.sum(w))

    densities: dict = {}
    diag: dict = {'h_factor': [], 'h_R': [], 'h_P': [],
                  'mass': [], 'peak': [], 'std': []}
    for f in h_factors:
        hR_f, hP_f = f * h_R0, f * h_P0
        lam_f = _abramson_lambda(R_t, P_t, Rg, Pg, hR_f, hP_f)
        rho   = _erf_kde(R_t, P_t, w * carrier_trace, Rg, Pg, ws_eff, hR_f, hP_f, lam_f)
        densities[f] = rho
        diag['h_factor'].append(f);  diag['h_R'].append(hR_f); diag['h_P'].append(hP_f)
        diag['mass'].append(float(rho.sum() * cell))
        diag['peak'].append(float(rho.max()))
        diag['std'].append(float(rho.std()))
        print(f"    h={f:>4.3f}: mass={diag['mass'][-1]:.6f}  peak={diag['peak'][-1]:.4f}")

    base = os.path.join(out_dir, f"kde_check_P0{int(P0):03d}_t{int(t_target)}")
    vmax = max(float(np.max(d)) for d in densities.values())
    fig, axes = plt.subplots(1, len(h_factors),
                             figsize=(3.0 * len(h_factors), 3.6),
                             constrained_layout=True)
    if len(h_factors) == 1: axes = [axes]
    for ax, f in zip(axes, h_factors):
        im = ax.pcolormesh(Rg, Pg, densities[f].T, cmap="Reds",
                           vmin=0, vmax=vmax, shading="auto")
        ax.set_title(rf"$h_f={f}$")
        ax.set_xlabel(r"$R$  [a.u.]")
        if f == h_factors[0]: ax.set_ylabel(r"$P$  [a.u.]")
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(rf"PBME KDE bandwidth sweep — P₀={P0}, t={t_target}, N={n_traj}")
    save_pub(fig, base + "_2d"); plt.close(fig)
    print(f"  -> {base}_2d.{{pdf,png}}")
    return base
