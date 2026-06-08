#!/usr/bin/env python3
"""
qcle_vs_pbme.cli.sweep
==============================
Diabatic-state population and coherence comparison: SE / QCLE / PBME
for the 1D Tully Dual Avoided Crossing (DAC) model.

Conventions
-----------
The wavepacket starts on diabat 0 (V_11 = 0 at large |R|) with positive
P_0.  Diabat 1 is the upper electronic state (V_22 = E_0 = 0.05 at
large |R|).  All "populations" below mean integrated *electronic-state*
populations on diabat λ:

    ρ̄_λλ(t) = ∫∫ ρ_λλ(R, P, t) dR dP

These are NOT spatial transmission/reflection probabilities — they
include both forward-moving (P > 0) and backward-moving (P < 0)
components.  For the spatially-resolved channel-resolved transmission
T_λ and reflection R_λ probabilities, see figure (3a).

Produces
--------
  1.  ABSOLUTE figure  — 2 panels: ρ̄₁₁(t→∞) vs P₀ (asymptotic upper-
                        diabat population, NOT transmission) and
                        Δρ̄₁₁ = method − SE  vs P₀.
  2.  RELATIVE figure  — 2 panels: ρ̄₁₁ ratio (upper diabat) and ρ̄₀₀
                        ratio (lower / initial diabat) vs P₀, both vs
                        SE; small-ref regulariser keeps P₀ = 5 in.
  3.  ASYMPTOTIC RATIOS — 3-panel summary: ρ̄₀₀-ratio, ρ̄₁₁-ratio, and
                        asymptotic-trace check, all per-P₀ from a 20 %
                        window average.
  3a. CHANNEL-RESOLVED T/R — 4-panel figure: T₀, T₁, R₀, R₁ vs P₀,
                        defined by momentum projection at t = t_final
                        (T_λ = ∫_{P>0} ρ_λλ dRdP, R_λ = ∫_{P<0} ρ_λλ
                        dRdP).  These are the true spatial-flow
                        channels (Tully Fig. 5 style), distinct from
                        the integrated electronic populations in (1)
                        and (2).  T₀+T₁+R₀+R₁ = 1.
  4.  ABSOLUTE dynamics — per-P₀ panels of ρ_00(t), ρ_11(t)         (full curves
                        plus endpoint window-mean markers).
  5.  RELATIVE dynamics — per-P₀ panels of ρ₁₁(t)/ρ̄₁₁_SE(∞)  (rescaled,
                        endpoint diamond per method = window-mean ratio).
  6.  ABSOLUTE-DIFF dynamics — per-P₀ panels of ρ₁₁ᵐᵉᵗʰᵒᵈ(t) − ρ₁₁_SE(t)
                        (endpoint markers = window-mean asymptotic error).
  7.  RELATIVE-DIFF dynamics — per-P₀ panels of (ρ₁₁ᵐᵉᵗʰᵒᵈ(t) −
                        ρ₁₁_SE(t)) / ρ̄₁₁_SE(∞).
  8.  Coherence Re/Im(ρ₀₁)(t) for selected P₀.

PBME sampling: FOCUSED MMST initial conditions (γ = 1/2; radii =
√(2ℏ(1+γ)) on the active state and √(2ℏγ) on the inactive state,
random angles).  This gives exactly (1, 0) initial diabatic
populations trajectory-wise and unit weights — no signed-weight
cancellation.

The sweep saves per-P₀ NPZ files so long runs can be done in stages.
Re-running skips P₀ values that already have saved results (delete the
NPZ to recompute).

Usage:
  python qcle_vs_pbme.cli.sweep                 # full sweep
  python qcle_vs_pbme.cli.sweep --p0 40         # single P0
  python qcle_vs_pbme.cli.sweep --plot          # render only
  python qcle_vs_pbme.cli.sweep --outdir mydir  # output dir
"""
import os, sys, time, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================================
# Publication-quality figure styling
# ----------------------------------------------------------------------------
# One global rcParams block — every plt.subplots() in this file inherits it.
# Switch FIG_MODE to "talk" before generating slide figures.
#
# Conventions:
#   * Times serif at 11 pt (journal) / Helvetica sans at 15 pt (talk).
#   * Inward minor ticks on all four sides — physics-journal convention.
#   * Wong colour-blind safe palette (Nat. Methods 8, 441):
#       SE = black,   QCLE = blue,   PBME = vermillion.
#   * Linestyle per method is stable across every figure: SE solid,
#     QCLE dashed, PBME dash-dotted; markers o / s / ^.
#   * Save: 300 dpi PNG + PDF vector by default.
# ============================================================================
FIG_MODE = "journal"   # "journal" | "talk"

_PALETTE = {
    "black":      "#000000",  "blue":       "#0072B2",
    "vermillion": "#D55E00",  "green":      "#009E73",
    "orange":     "#E69F00",  "purple":     "#CC79A7",
    "skyblue":    "#56B4E9",  "yellow":     "#F0E442",
}
METHOD_COLOR = {"SE": _PALETTE["black"], "QCLE": _PALETTE["blue"],
                "PBME": _PALETTE["vermillion"], "GP-PBME": _PALETTE["green"]}
METHOD_LS    = {"SE": "-",  "QCLE": "--", "PBME": "-.", "GP-PBME": ":"}
METHOD_MK    = {"SE": "o",  "QCLE": "s",  "PBME": "^",  "GP-PBME": "D"}

def _apply_rcparams(mode: str = "journal") -> None:
    base = {
        "axes.linewidth":        0.9,
        "axes.axisbelow":        True,
        "xtick.direction":       "in",   "ytick.direction":       "in",
        "xtick.top":             True,   "ytick.right":           True,
        "xtick.minor.visible":   True,   "ytick.minor.visible":   True,
        "xtick.major.width":     0.9,    "ytick.major.width":     0.9,
        "xtick.minor.width":     0.6,    "ytick.minor.width":     0.6,
        "xtick.major.size":      4.0,    "ytick.major.size":      4.0,
        "xtick.minor.size":      2.2,    "ytick.minor.size":      2.2,
        "xtick.major.pad":       3.5,    "ytick.major.pad":       3.5,
        "legend.frameon":        False,
        "legend.handlelength":   1.8,    "legend.handletextpad":  0.5,
        "legend.columnspacing":  1.2,    "legend.labelspacing":   0.3,
        "lines.linewidth":       1.6,    "lines.markersize":      4.5,
        "lines.markeredgewidth": 0.0,
        "errorbar.capsize":      2.5,
        "mathtext.fontset":      "cm",   "mathtext.default":      "regular",
        "savefig.dpi":           300,    "savefig.bbox":          "tight",
        "savefig.pad_inches":    0.05,
        "figure.dpi":            120,    "figure.facecolor":      "white",
        "axes.prop_cycle": matplotlib.cycler(color=[
            _PALETTE["black"],  _PALETTE["blue"],    _PALETTE["vermillion"],
            _PALETTE["green"],  _PALETTE["orange"],  _PALETTE["purple"],
            _PALETTE["skyblue"], _PALETTE["yellow"]]),
    }
    if mode == "talk":
        base.update({
            "font.family":       "sans-serif",
            "font.sans-serif":   ["Helvetica", "Arial", "Liberation Sans",
                                  "DejaVu Sans"],
            "font.size":         15.0,  "axes.titlesize":    16.0,
            "axes.labelsize":    16.0,  "xtick.labelsize":   13.5,
            "ytick.labelsize":   13.5,  "legend.fontsize":   13.5,
            "figure.titlesize":  17.0,  "lines.linewidth":    2.1,
            "axes.linewidth":     1.1,  "xtick.major.width":  1.1,
            "ytick.major.width":  1.1,  "xtick.major.size":   5.0,
            "ytick.major.size":   5.0,
        })
    else:   # "journal"
        base.update({
            "font.family":       "serif",
            "font.serif":        ["Times New Roman", "Nimbus Roman",
                                  "Liberation Serif", "DejaVu Serif",
                                  "STIXGeneral"],
            "font.size":         11.0,  "axes.titlesize":    12.0,
            "axes.labelsize":    12.0,  "xtick.labelsize":   10.5,
            "ytick.labelsize":   10.5,  "legend.fontsize":   10.5,
            "figure.titlesize":  13.0,
        })
    plt.rcParams.update(base)

_apply_rcparams(FIG_MODE)

# Journal-aware figure sizes (inches, w × h).
_FIG_SINGLE_COL = (3.50, 2.80)   # JCP/PRL single column
_FIG_DOUBLE_COL = (7.00, 5.00)   # standard 2-column journal width
_FIG_WIDE       = (10.0, 4.20)   # short-aspect 1-row panels
_FIG_1x2        = (9.50, 4.20)
_FIG_2x2        = (9.50, 7.00)
_FIG_1x3        = (12.0, 4.20)
_FIG_4x2        = (9.50, 11.0)

def _save_pub(fig, stem: str, *, save_pdf: bool = False, dpi: int = 300) -> None:
    """Save a figure. PNG is default; PDF is optional for dense plots."""
    fig.savefig(stem + ".png", dpi=dpi, bbox_inches="tight")
    if save_pdf:
        fig.savefig(stem + ".pdf", bbox_inches="tight")

from qcle_vs_pbme.models import TullyModel, TullyParams
from qcle_vs_pbme.mint import PBMEMIntDynamics, PBMEMIntParams, pack_z
from qcle_vs_pbme.sampling import (
    GaussianWavePacketParams,
    MappingInitParams,
    MMSTSampler,
    pbme_density_matrix,
)
from qcle_vs_pbme.qcle_grid import QCLEGridSolver, QCLEGridParams
from qcle_vs_pbme.config import PBME_N_TRAJ_DEFAULT

# ================================================================
#  Physical constants
# ================================================================
MASS = 2000.0
HBAR = 1.0
R0   = -15.0

# Default trajectory count (item 8: 40000 across the pipeline).
N_TRAJ_DEFAULT = PBME_N_TRAJ_DEFAULT


def sigR(P0):
    return HBAR / (2. * P0 / 20.)

def sigP(P0):
    return P0 / 20.


# ================================================================
#  Grid / time parameters per P0
# ================================================================
def case_params(P0):
    """
    Grid and timestep parameters per P0.  Same logic as before:
    Rmin from min(IC-tail, reflected-tail), Rmax from transmitted-tail
    coverage, dt from min(quantum, adv_R, force_P) CFL.
    """
    safety = 0.5

    A_DAC, B_DAC = 0.10, 0.28
    C_DAC, D_DAC = 0.015, 0.06
    GAP_MAX      = 0.05
    F22_max      = A_DAC * np.sqrt(2.0 * B_DAC / np.e)
    F12_max      = C_DAC * np.sqrt(2.0 * D_DAC / np.e)
    F_max_DAC    = max(F22_max, F12_max)

    sR_ = sigR(P0)
    sP_ = sigP(P0)

    refine_lowP = (P0 <= 10.0)
    box_scale   = 2.0 if refine_lowP else 1.0
    dR_factor   = 6.0 if refine_lowP else 3.0
    dP_factor   = 8.0 if refine_lowP else 4.0

    v       = max(P0, 1.0) / MASS
    t_cross = abs(R0) / v
    t_final_uncapped = 3.0 * abs(R0) / v

    t_spread_char = 2.0 * MASS * sR_**2 / HBAR
    sR_tfinal     = sR_ * np.sqrt(1.0 + (t_final_uncapped / t_spread_char)**2)
    R_refl_center = abs(R0) - v * t_final_uncapped    # = -2|R0|

    Rmin_ic   = R0 - box_scale * 7.0 * sR_
    Rmin_refl = R_refl_center - 7.0 * sR_tfinal
    Rmin_target = min(Rmin_ic, Rmin_refl)

    sR_T_est = sR_ * np.sqrt(1.0 + (HBAR * (2.0*abs(R0)*MASS/max(P0,1.0))
                                    / (2.0*MASS*sR_**2))**2)
    Rmax_target = R0 + box_scale * (3.0*abs(R0) + 8.0 * sR_T_est)

    Rmin = float(np.floor(Rmin_target / 2.0) * 2.0)
    Rmax = float(np.ceil( Rmax_target / 2.0) * 2.0)

    if P0 < 100:
        Rmax = max(Rmax, 42.0 * box_scale)
    else:
        Rmax = max(Rmax, 22.0)

    Lx_R   = Rmax - Rmin
    nR_min = int(np.ceil(Lx_R / (sR_ / dR_factor)))
    nR_cap = 4096 if refine_lowP else 2048
    nR     = min(nR_cap, max(192, ((nR_min + 31) // 32) * 32))
    dR     = Lx_R / nR

    DV_max_DAC   = (A_DAC - 0.05) + C_DAC
    P_carrier    = P0 + 5.0 * sP_
    P_dynamic    = np.sqrt(P_carrier**2 + 2.0 * MASS * DV_max_DAC)
    P_kmax_se    = P_dynamic + 5.0 * sP_
    dR_se_kmax   = np.pi * HBAR / P_kmax_se
    dR_se_env    = sR_ / dR_factor
    dR_se_target = min(dR_se_kmax, dR_se_env)
    nR_se_min    = int(np.ceil(Lx_R / dR_se_target))
    nR_se_cap    = 16384 if refine_lowP else 8192
    nR_se        = min(nR_se_cap, max(nR, ((nR_se_min + 31) // 32) * 32))
    dR_se        = Lx_R / nR_se

    P_state1_max = np.sqrt(P0**2 + 2.0 * MASS * GAP_MAX)
    P_pad        = max(8.0 * sP_, 5.0)
    Pmin = min(-P_state1_max - P_pad, P0 - 8.0 * sP_)
    Pmax = max( P_state1_max + P_pad, P0 + 8.0 * sP_)
    nP_min = int(np.ceil((Pmax - Pmin) / (sP_ / dP_factor)))
    nP_cap = 1024 if refine_lowP else 512
    nP     = min(nP_cap, max(192, ((nP_min + 31) // 32) * 32))
    dP     = (Pmax - Pmin) / nP

    t_wrap_tx   = (Rmax - R0) / v
    t_wrap_refl = (abs(R0) - Rmin) / v

    assert t_wrap_refl > t_final_uncapped * 0.99, (
        f"P0={P0}: t_wrap_refl={t_wrap_refl:.0f} should exceed "
        f"t_final_uncapped={t_final_uncapped:.0f}; "
        f"Rmin={Rmin:.1f} is too shallow.")

    t_wrap  = min(t_wrap_tx, t_wrap_refl)
    t_final = t_final_uncapped
    if t_final > 0.70 * t_wrap:
        t_final = 0.70 * t_wrap

    P_max_active = max(abs(Pmin), abs(Pmax))
    dt_quantum   = 2.828 * HBAR / GAP_MAX
    dt_advR      = 2.828 * dR * MASS / (np.pi * P_max_active)
    dt_forceP    = 2.828 * dP / (np.pi * F_max_DAC)
    dt_dyn       = min(dt_quantum, dt_advR, dt_forceP)
    dt           = safety * dt_dyn
    binding      = ['quantum', 'adv_R', 'force_P'][
                       int(np.argmin([dt_quantum, dt_advR, dt_forceP]))]

    n_steps    = int(np.ceil(t_final / dt))
    save_every = max(1, n_steps // 300)

    return dict(
        t_final=t_final,
        Rmin=Rmin, Rmax=Rmax, nR=nR, dR=dR,
        nR_se=nR_se, dR_se=dR_se,
        Pmin=Pmin, Pmax=Pmax, nP=nP, dP=dP,
        dt=dt,
        dt_quantum=dt_quantum, dt_C5=dt_quantum,
        dt_advR=dt_advR, dt_forceP=dt_forceP,
        dt_binding=binding,
        dt_qcle=dt, dt_pbme=dt,
        n_steps=n_steps, n_steps_q=n_steps, n_steps_p=n_steps,
        save_every=save_every,
        sR=sR_, sP=sP_,
        R_refl_center=R_refl_center,
        sR_tfinal=sR_tfinal,
        t_wrap_tx=t_wrap_tx,
        t_wrap_refl=t_wrap_refl,
    )


# ================================================================
#  SE: split-operator TDSE
# ================================================================
def run_se(P0, cp):
    sR_      = cp['sR']
    nR       = cp['nR_se']
    dR       = cp['dR_se']
    Rmin_box = cp['Rmin']

    R     = Rmin_box + np.arange(nR) * dR
    model = TullyModel(TullyParams.defaults("dual"))
    U     = model.adiabatic_states(R)
    E     = model.adiabatic_energies(R)
    k     = 2 * np.pi * np.fft.fftfreq(nR, d=dR)

    sP_           = P0 / 20.0
    k_max         = np.pi / dR
    P_carrier     = P0 + 5.0 * sP_
    P_dyn         = np.sqrt(P_carrier**2 + 2.0 * MASS * 0.054)
    P_max_carrier = P_dyn + 5.0 * sP_
    if P_max_carrier > k_max:
        raise RuntimeError(
            f"SE FFT Nyquist k_max={k_max:.2f} < dynamic P_max={P_max_carrier:.2f} — "
            f"wavefunction will alias.  Increase nR_se."
        )

    dta = cp['dt']
    n   = int(np.ceil(cp['t_final'] / dta))
    pe  = max(1, n // 300)

    ph0 = np.exp(-1j * E[:, 0] * dta / (2 * HBAR))
    ph1 = np.exp(-1j * E[:, 1] * dta / (2 * HBAR))
    Tp  = np.exp(-1j * HBAR * k**2 * dta / (2 * MASS))

    gauss  = ((2*np.pi*sR_**2)**(-0.25)
               * np.exp(-(R - R0)**2 / (4*sR_**2) + 1j*P0*R / HBAR))
    norm0  = np.sqrt(float(np.sum(np.abs(gauss)**2) * dR))
    gauss /= norm0
    psi    = np.array([gauss, np.zeros_like(gauss)], dtype=complex)

    wall_margin_au    = Rmin_box - cp['R_refl_center']
    wall_margin_sigma = wall_margin_au / cp['sR_tfinal']
    print(f"  [SE]   grid {nR}×1  R∈[{Rmin_box:.1f},{Rmin_box+nR*dR:.1f}]  "
          f"dR={dR:.4f}  k_max={k_max:.1f}  carrier_max={P_max_carrier:.1f}")
    print(f"  [SE]   IC normalized: pre-norm ⟨ψ|ψ⟩ = {norm0**2:.6f} → 1.0")
    print(f"  [SE]   reflected centre @ t_final: R={cp['R_refl_center']:.1f} a.u.  "
          f"σ_R(t)={cp['sR_tfinal']:.2f} a.u.  "
          f"left-wall margin={wall_margin_au:.1f} a.u. = {wall_margin_sigma:.1f}σ")

    n_wall      = max(3, nR // 50)
    WALL_THRESH = 1e-6

    def vstep(p):
        p0, p1 = p[0], p[1]
        a0 = U[:,0,0]*p0 + U[:,1,0]*p1;  a1 = U[:,0,1]*p0 + U[:,1,1]*p1
        a0 *= ph0;  a1 *= ph1
        p0 = U[:,0,0]*a0 + U[:,0,1]*a1;  p1 = U[:,1,0]*a0 + U[:,1,1]*a1
        p0 = np.fft.ifft(np.fft.fft(p0) * Tp)
        p1 = np.fft.ifft(np.fft.fft(p1) * Tp)
        a0 = U[:,0,0]*p0 + U[:,1,0]*p1;  a1 = U[:,0,1]*p0 + U[:,1,1]*p1
        a0 *= ph0;  a1 *= ph1
        return np.array([U[:,0,0]*a0 + U[:,0,1]*a1,
                         U[:,1,0]*a0 + U[:,1,1]*a1])

    times  = [0.0]
    pops   = [[float(np.sum(np.abs(psi[i])**2) * dR) for i in (0, 1)]]
    rho01  = np.sum(psi[0] * np.conj(psi[1])) * dR
    coh_re = [float(np.real(rho01))]
    coh_im = [float(np.imag(rho01))]
    # Channel-resolved transmission and reflection — TWO projections,
    # 8 columns in order [T0_P, T1_P, R0_P, R1_P, T0_R, T1_R, R0_R, R1_R]:
    #   Momentum (P)  : T_P = ∫_{P>0} |ψ̃_λ|² dP,   R_P = ∫_{P<0} ...
    #   Spatial  (R)  : T_R = ∫_{R>R_c} |ψ_λ|² dR, R_R = ∫_{R<R_c} ...
    # Spatial cut R_c = 3·σ_R(0) past the seam centre (R = 0).  Tully DAC
    # has V_12 = C·exp(-D·R²) with D = 0.06; at R = 3·σ_R(0), |V_12|/|V_12|_0
    # has decayed by exp(-9·D·sR_²) so the wavepacket flux there is
    # dominated by free-streaming asymptotic motion, not residual seam
    # interaction.  The two projections answer different questions:
    # spatial = "where is the packet now"; momentum = "which way is it
    # moving".  They converge at t→∞ when the packet is freely streaming
    # far past the seam — divergence between them at intermediate t is
    # informative (e.g. mass at R > R_c with P < 0 = "transmitted then
    # reflected", not pure transmission).
    # Momentum-projection Parseval normaliser:
    #   |ψ̃_n|² = |fft(ψ)|² · dR/(nR·hbar)  →  Σ_n · dk = ∫|ψ̃|² dP
    P_axis_se  = HBAR * k                     # k = 2π·fftfreq(nR, d=dR)
    pos_mask_P = P_axis_se > 0
    neg_mask_P = P_axis_se < 0
    pweight    = dR / (nR * HBAR)
    R_c        = 3.0 * sR_                    # data-adaptive spatial cut
    pos_mask_R = R > R_c
    neg_mask_R = R < R_c
    print(f"  [SE]   T/R: spatial cut R_c = 3·σ_R(0) = {R_c:.3f} a.u.")
    def _se_TR(psi_):
        out = np.zeros(8, dtype=np.float64)
        for lam in (0, 1):
            # Momentum projection
            psi_k_sq = np.abs(np.fft.fft(psi_[lam]))**2 * pweight
            out[lam]     = float(psi_k_sq[pos_mask_P].sum())   # T_lam_P
            out[lam + 2] = float(psi_k_sq[neg_mask_P].sum())   # R_lam_P
            # Spatial projection
            amp_sq = np.abs(psi_[lam])**2 * dR
            out[lam + 4] = float(amp_sq[pos_mask_R].sum())     # T_lam_R
            out[lam + 6] = float(amp_sq[neg_mask_R].sum())     # R_lam_R
        return out
    # T/R: per-solver-step (maximum resolution).  Stored on its OWN time
    # grid `tr_times` because the populations/coherence are still on the
    # `pe`-spaced `times` grid.  This lets the dynamics plots stay fast
    # while T/R is fully resolved.
    TR        = [_se_TR(psi)]
    tr_times  = [0.0]

    for s in range(1, n + 1):
        psi = vstep(psi)
        # T/R every step
        TR.append(_se_TR(psi))
        tr_times.append(s * dta)
        # populations / coherence every pe steps (cheap downsample)
        if s % pe == 0 or s == n:
            t_now = s * dta
            times.append(t_now)
            pops.append([float(np.sum(np.abs(psi[i])**2) * dR) for i in (0, 1)])
            rho01 = np.sum(psi[0] * np.conj(psi[1])) * dR
            coh_re.append(float(np.real(rho01)))
            coh_im.append(float(np.imag(rho01)))

            amp_sq = np.abs(psi[0])**2 + np.abs(psi[1])**2
            lwall  = float(amp_sq[:n_wall].sum()  * dR)
            rwall  = float(amp_sq[-n_wall:].sum() * dR)
            total  = lwall + rwall
            if total > WALL_THRESH:
                print(f"  [SE]   WARNING t={t_now:.0f}: wall amplitude "
                      f"left={lwall:.2e}  right={rwall:.2e}  "
                      f"total={total:.2e} > {WALL_THRESH:.0e}")

    return (np.array(times), np.array(pops),
            np.array(coh_re), np.array(coh_im),
            np.array(tr_times), np.array(TR))


# ================================================================
#  QCLE: pseudospectral RK4
# ================================================================
def run_qcle(P0, cp):
    model  = TullyModel(TullyParams.defaults("dual"))
    solver = QCLEGridSolver(model, QCLEGridParams(
        R_min=cp['Rmin'], R_max=cp['Rmax'], n_R=cp['nR'],
        P_min=cp['Pmin'], P_max=cp['Pmax'], n_P=cp['nP'],
        mass=MASS, hbar=HBAR))

    cfl = solver.cfl_dt_max(P_max_active=float(max(abs(cp['Pmin']), abs(cp['Pmax']))))
    dta = cp['dt']

    wall_margin_au    = cp['Rmin'] - cp['R_refl_center']
    wall_margin_sigma = wall_margin_au / cp['sR_tfinal']
    print(f"  [QCLE] grid {cp['nR']}×{cp['nP']}  "
          f"R∈[{cp['Rmin']:.1f},{cp['Rmax']:.1f}]  "
          f"P∈[{cp['Pmin']:.1f},{cp['Pmax']:.1f}]  "
          f"dR={solver.dR:.4f}  dP={solver.dP:.4f}")
    print(f"  [QCLE] dt={dta:.4f} (binding={cp['dt_binding']})  "
          f"CFL_min={cfl['min']:.4f}  dt/CFL={dta/cfl['min']:.2%}")
    print(f"  [QCLE] reflected centre @ t_final: R={cp['R_refl_center']:.1f} a.u.  "
          f"σ_R(t)={cp['sR_tfinal']:.2f} a.u.  "
          f"left-wall margin={wall_margin_au:.1f} a.u. = {wall_margin_sigma:.1f}σ  "
          f"t_wrap_tx={cp['t_wrap_tx']:.0f}  t_wrap_refl={cp['t_wrap_refl']:.0f}")

    if dta > cfl['min']:
        raise RuntimeError(
            f"QCLE timestep {dta:.4f} exceeds RK4-CFL bound {cfl['min']:.4f}; "
            f"case_params dt computation is inconsistent with the solver."
        )

    n  = int(np.ceil(cp['t_final'] / dta))
    pe = max(1, n // 300)

    s0 = solver.initial_diabat_gaussian(R0=R0, P0=P0, sigma_R=cp['sR'], init_state=0)
    cA = solver.cell_area

    tr0_pre = float(np.sum(s0.A) * cA) + float(np.sum(s0.C) * cA)
    if tr0_pre > 0.0:
        s0.A *= 1.0 / tr0_pre
        s0.C *= 1.0 / tr0_pre
    print(f"  [QCLE] IC truncation removed: pre-norm Tr(ρ_W) = {tr0_pre:.6f} → 1.0")

    n_Rwall     = 2
    n_Pwall     = 2
    WALL_THRESH = 1e-6

    p0i, p1i = solver.populations(s0)
    times  = [0.0]
    pops   = [[p0i, p1i]]
    coh_re = [float(np.sum(s0.bR) * cA)]
    coh_im = [float(np.sum(s0.bI) * cA)]
    # Channel-resolved T/R — TWO projections (8 columns):
    #   [T0_P, T1_P, R0_P, R1_P,  T0_R, T1_R, R0_R, R1_R]
    # solver.P shape (n_P,), A and C shape (n_R, n_P).
    P_pos_mask = solver.P > 0.0
    P_neg_mask = solver.P < 0.0
    sR_        = cp['sR']
    R_c        = 3.0 * sR_                     # data-adaptive spatial cut
    R_pos_mask = solver.R > R_c
    R_neg_mask = solver.R < R_c
    print(f"  [QCLE] T/R: spatial cut R_c = 3·σ_R(0) = {R_c:.3f} a.u.")
    def _qcle_TR(state_):
        out = np.zeros(8, dtype=np.float64)
        # Momentum projection
        out[0] = float(state_.A[:, P_pos_mask].sum() * cA)   # T0_P
        out[1] = float(state_.C[:, P_pos_mask].sum() * cA)   # T1_P
        out[2] = float(state_.A[:, P_neg_mask].sum() * cA)   # R0_P
        out[3] = float(state_.C[:, P_neg_mask].sum() * cA)   # R1_P
        # Spatial projection
        out[4] = float(state_.A[R_pos_mask, :].sum() * cA)   # T0_R
        out[5] = float(state_.C[R_pos_mask, :].sum() * cA)   # T1_R
        out[6] = float(state_.A[R_neg_mask, :].sum() * cA)   # R0_R
        out[7] = float(state_.C[R_neg_mask, :].sum() * cA)   # R1_R
        return out
    TR        = [_qcle_TR(s0)]
    tr_times  = [0.0]

    state = s0.copy()
    for s in range(1, n + 1):
        state = solver.step(state, dta)
        # T/R every step
        TR.append(_qcle_TR(state))
        tr_times.append(s * dta)
        # populations / coherence on the pe-spaced grid (downsampled)
        if s % pe == 0 or s == n:
            t_now = s * dta
            p0, p1 = solver.populations(state)
            times.append(t_now)
            pops.append([p0, p1])
            coh_re.append(float(np.sum(state.bR) * cA))
            coh_im.append(float(np.sum(state.bI) * cA))

            tr      = state.A + state.C
            wall_Rl = float(tr[:n_Rwall,  :].sum() * cA)
            wall_Rr = float(tr[-n_Rwall:, :].sum() * cA)
            wall_Pb = float(tr[:,  :n_Pwall].sum() * cA)
            wall_Pt = float(tr[:, -n_Pwall:].sum() * cA)
            total   = wall_Rl + wall_Rr + wall_Pb + wall_Pt
            if total > WALL_THRESH:
                print(f"  [QCLE] WARNING t={t_now:.0f}: wall mass "
                      f"R_left={wall_Rl:.2e}  R_right={wall_Rr:.2e}  "
                      f"P_bot={wall_Pb:.2e}  P_top={wall_Pt:.2e}  "
                      f"total={total:.2e} > {WALL_THRESH:.0e}")

    return (np.array(times), np.array(pops),
            np.array(coh_re), np.array(coh_im),
            np.array(tr_times), np.array(TR))


# ================================================================
#  PBME / MInt — FOCUSED MMST sampling (item 5)
# ================================================================
def run_pbme(P0, cp, n_traj=N_TRAJ_DEFAULT):
    """
    PBME trajectory dynamics with FOCUSED initial conditions for the
    electronic mapping variables (item 5).

    Focused MMST (γ = 1/2):
        active state α = 0 :  r₀² + p₀² = 2ℏ(1+γ) = 3ℏ ,   random angle θ₀
        inactive state α=1 :  r₁² + p₁² = 2ℏγ      = ℏ  ,   random angle θ₁

    With γ = 1/2 the SEO diagonal estimator
        σ_λλ = (r_λ² + p_λ² − ℏ) / (2ℏ)
    evaluates to (1, 0) trajectory-wise at t = 0, so the initial diabatic
    populations are exactly (1, 0) without needing signed weights — every
    trajectory carries weight w = 1.  No ESS / cancellation bookkeeping;
    statistical noise comes only from finite N and the random angles.

    Note: focused sampling is not a formally exact representation of the
    SEO Wigner density — it constrains the radii to the on-shell circle
    for each state.  It is the standard MMST initial-condition
    prescription used by most PBME practitioners; sample_seo_signed
    (the signed-weight branch) gives the formal Wigner result with
    sign cancellation.

    Populations:  ρ_λλ(t) = (1/N) Σ_q σ_λλ(z_q(t))
    Coherence:    Re(ρ₀₁) = (1/N) Σ_q (r₀r₁+p₀p₁)/(2ℏ)
                  Im(ρ₀₁) = (1/N) Σ_q (p₀r₁−r₀p₁)/(2ℏ)
    """
    sR_ = cp['sR']
    rng = np.random.default_rng(42)
    model = TullyModel(TullyParams.defaults("dual"))
    dyn = PBMEMIntDynamics(model, PBMEMIntParams(mass=MASS, hbar=HBAR))
    sampler = MMSTSampler(
        GaussianWavePacketParams(R0=[R0], P0=[P0], sigma_R=[sR_], hbar=HBAR),
        MappingInitParams(nstates=2, init_state=0, hbar=HBAR, gamma=0.5))

    # --- FOCUSED sampling (item 5) ---
    samples = sampler.sample_focused(n_traj, rng=rng, random_angles=True)
    w = np.ones(n_traj, dtype=float)
    z = np.asarray(pack_z(samples.R, samples.P, samples.r, samples.p), dtype=float)

    dta = cp['dt']
    n   = int(np.ceil(cp['t_final'] / dta))
    pe  = max(1, n // 300)

    rho0, aux0 = pbme_density_matrix(
        z[:, 2:4], z[:, 4:6], weights=w, hbar=HBAR,
        normalize=True, return_aux=True)
    print(f"  [PBME] N={n_traj}  mode=FOCUSED  "
          f"trace_raw(t=0)={aux0['trace_raw']:.6f}  "
          f"ρ₀₀(0)={float(rho0[0,0].real):.6f}  ρ₁₁(0)={float(rho0[1,1].real):.6f}")

    def observables(z_):
        rho = pbme_density_matrix(
            z_[:, 2:4], z_[:, 4:6], weights=w, hbar=HBAR, normalize=True)
        return (float(rho[0, 0].real), float(rho[1, 1].real),
                float(rho[0, 1].real), float(rho[0, 1].imag))

    # Channel-resolved T/R — TWO projections (8 columns), trajectory counting:
    #   [T0_P, T1_P, R0_P, R1_P,  T0_R, T1_R, R0_R, R1_R]
    # With focused sampling w_q = 1, sums divided by N·trace_raw so all
    # four channels sum to 1 (under either projection).
    sR_ = cp['sR']
    R_c = 3.0 * sR_                          # data-adaptive spatial cut
    print(f"  [PBME] T/R: spatial cut R_c = 3·σ_R(0) = {R_c:.3f} a.u.")
    def _pbme_TR(z_, trace_raw_=1.0):
        out = np.zeros(8, dtype=np.float64)
        R_q = z_[:, 0]
        P_q = z_[:, 1]
        s00 = (z_[:, 2]**2 + z_[:, 4]**2 - HBAR) / (2.0 * HBAR)
        s11 = (z_[:, 3]**2 + z_[:, 5]**2 - HBAR) / (2.0 * HBAR)
        N_eff = float(n_traj * trace_raw_)
        # Momentum projection
        Pp = P_q > 0.0; Pn = P_q < 0.0
        out[0] = float((s00 * (w * Pp)).sum()) / N_eff   # T0_P
        out[1] = float((s11 * (w * Pp)).sum()) / N_eff   # T1_P
        out[2] = float((s00 * (w * Pn)).sum()) / N_eff   # R0_P
        out[3] = float((s11 * (w * Pn)).sum()) / N_eff   # R1_P
        # Spatial projection
        Rp = R_q > R_c; Rn = R_q < R_c
        out[4] = float((s00 * (w * Rp)).sum()) / N_eff   # T0_R
        out[5] = float((s11 * (w * Rp)).sum()) / N_eff   # T1_R
        out[6] = float((s00 * (w * Rn)).sum()) / N_eff   # R0_R
        out[7] = float((s11 * (w * Rn)).sum()) / N_eff   # R1_R
        return out

    trace_raw = float(aux0['trace_raw'])

    p0i, p1i, cri, cii = observables(z)
    times  = [0.0]
    pops   = [[p0i, p1i]]
    coh_re = [cri]
    coh_im = [cii]
    TR        = [_pbme_TR(z, trace_raw)]
    tr_times  = [0.0]

    for s in range(1, n + 1):
        z = np.asarray(dyn.step(z, dta), dtype=float)
        # T/R every step (cheap: one Python-level reduction over 40k traj)
        TR.append(_pbme_TR(z, trace_raw))
        tr_times.append(s * dta)
        # populations / coherence on the pe-spaced grid (downsampled)
        if s % pe == 0 or s == n:
            p0, p1, cr, ci = observables(z)
            times.append(s * dta)
            pops.append([p0, p1])
            coh_re.append(cr)
            coh_im.append(ci)

    return (np.array(times), np.array(pops),
            np.array(coh_re), np.array(coh_im),
            np.array(tr_times), np.array(TR))


# ================================================================
#  Run one P0 case, save NPZ
# ================================================================
def run_and_save(P0, out_dir, n_traj=N_TRAJ_DEFAULT):
    path = os.path.join(out_dir, f"sweep_P0_{P0:06.1f}.npz")
    if os.path.exists(path):
        print(f"  [skip] P0={P0} already in {path}")
        return path

    cp = case_params(P0)

    wall_margin_au    = cp['Rmin'] - cp['R_refl_center']
    wall_margin_sigma = wall_margin_au / cp['sR_tfinal']
    print(f"\n{'='*72}")
    print(f"  P0={P0:g}  sR={cp['sR']:.4f}  sP={cp['sP']:.4f}  "
          f"T={cp['t_final']:.0f}")
    print(f"  grid={cp['nR']}×{cp['nP']}  R=[{cp['Rmin']:.1f},{cp['Rmax']:.1f}]  "
          f"P=[{cp['Pmin']:.1f},{cp['Pmax']:.1f}]")
    print(f"  dR={cp['dR']:.4f}  dP={cp['dP']:.4f}  "
          f"dt={cp['dt']:.4f} (binding={cp['dt_binding']})")
    print(f"  reflected centre @ t_final: R={cp['R_refl_center']:.1f} a.u.  "
          f"σ_R(t)={cp['sR_tfinal']:.2f} a.u.  "
          f"left-wall margin={wall_margin_au:.1f} a.u. = {wall_margin_sigma:.1f}σ")
    print(f"  t_wrap_tx={cp['t_wrap_tx']:.0f}  t_wrap_refl={cp['t_wrap_refl']:.0f}")
    print(f"  PBME: focused sampling, n_traj={n_traj}")
    print(f"{'='*72}")

    t0 = time.perf_counter()
    se_t, se_p, se_cr, se_ci, se_tr_t, se_TR = run_se(P0, cp)
    print(f"  [SE]   {time.perf_counter()-t0:.1f}s  "
          f"ρ₀₀={se_p[-1,0]:.4f}  ρ₁₁={se_p[-1,1]:.4f}  "
          f"trace_drift={abs(se_p[-1].sum()-1):.2e}  "
          f"T₀ᴾ={se_TR[-1,0]:.4f} T₁ᴾ={se_TR[-1,1]:.4f} "
          f"R₀ᴾ={se_TR[-1,2]:.4f} R₁ᴾ={se_TR[-1,3]:.4f} | "
          f"T₀ᴿ={se_TR[-1,4]:.4f} T₁ᴿ={se_TR[-1,5]:.4f} "
          f"R₀ᴿ={se_TR[-1,6]:.4f} R₁ᴿ={se_TR[-1,7]:.4f}")

    t0 = time.perf_counter()
    qc_t, qc_p, qc_cr, qc_ci, qc_tr_t, qc_TR = run_qcle(P0, cp)
    print(f"  [QCLE] {time.perf_counter()-t0:.1f}s  "
          f"ρ₀₀={qc_p[-1,0]:.4f}  ρ₁₁={qc_p[-1,1]:.4f}  "
          f"trace_drift={abs(qc_p[-1].sum()-1):.2e}  "
          f"T₀ᴾ={qc_TR[-1,0]:.4f} T₁ᴾ={qc_TR[-1,1]:.4f} "
          f"R₀ᴾ={qc_TR[-1,2]:.4f} R₁ᴾ={qc_TR[-1,3]:.4f} | "
          f"T₀ᴿ={qc_TR[-1,4]:.4f} T₁ᴿ={qc_TR[-1,5]:.4f} "
          f"R₀ᴿ={qc_TR[-1,6]:.4f} R₁ᴿ={qc_TR[-1,7]:.4f}")

    t0 = time.perf_counter()
    pb_t, pb_p, pb_cr, pb_ci, pb_tr_t, pb_TR = run_pbme(P0, cp, n_traj=n_traj)
    print(f"  [PBME] {time.perf_counter()-t0:.1f}s  "
          f"ρ₀₀={pb_p[-1,0]:.4f}  ρ₁₁={pb_p[-1,1]:.4f}  "
          f"trace_drift={abs(pb_p[-1].sum()-1):.2e}  "
          f"T₀ᴾ={pb_TR[-1,0]:.4f} T₁ᴾ={pb_TR[-1,1]:.4f} "
          f"R₀ᴾ={pb_TR[-1,2]:.4f} R₁ᴾ={pb_TR[-1,3]:.4f} | "
          f"T₀ᴿ={pb_TR[-1,4]:.4f} T₁ᴿ={pb_TR[-1,5]:.4f} "
          f"R₀ᴿ={pb_TR[-1,6]:.4f} R₁ᴿ={pb_TR[-1,7]:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(path,
        P0=P0, t_final=cp['t_final'], n_traj=n_traj,
        sampling_mode="focused",
        nR=cp['nR'], nP=cp['nP'], Pmin=cp['Pmin'], Pmax=cp['Pmax'],
        se_t=se_t,     se_pops=se_p,   se_coh_re=se_cr, se_coh_im=se_ci,
        se_tr_t=se_tr_t, se_TR=se_TR,
        qcle_t=qc_t,   qcle_pops=qc_p, qcle_coh_re=qc_cr, qcle_coh_im=qc_ci,
        qcle_tr_t=qc_tr_t, qcle_TR=qc_TR,
        pbme_t=pb_t,   pbme_pops=pb_p, pbme_coh_re=pb_cr, pbme_coh_im=pb_ci,
        pbme_tr_t=pb_tr_t, pbme_TR=pb_TR,
    )
    print(f"  -> {path}")
    return path


# ================================================================
#  Load all saved results
# ================================================================
def load_sweep(out_dir):
    files = sorted(glob.glob(os.path.join(out_dir, "sweep_P0_*.npz")))
    runs = []
    for f in files:
        d = dict(np.load(f, allow_pickle=True))
        runs.append(d)
    runs.sort(key=lambda d: float(d['P0']))
    return runs


# ================================================================
#  Plotting helpers
# ================================================================
def _interp_to_se_grid(t_se, t_method, vals_method):
    """np.interp `vals_method` (sampled at t_method) onto t_se."""
    return np.interp(t_se, t_method, vals_method)


# ----------------------------------------------------------------
#  ASYMPTOTIC-WINDOW averaging
# ----------------------------------------------------------------
# We define the "asymptote" as the mean of the observable over the last
# 20 % of the run, t ∈ [0.8·t_final, t_final].  For Tully DAC at the
# horizons used here the wavepacket has fully cleared the seam by 0.8·T
# in every P₀ case (the seam is at R ≈ 0; the wavepacket centre at
# t = 0.8·T sits at R = R₀ + 0.8·T·v ≈ R₀ + 0.8·3·|R₀| = +1.4·|R₀| =
# +21 a.u., well past the coupling region for D = 0.06).
#
# Window-averaging instead of single-endpoint sampling (i) stabilises
# against any residual Stueckelberg ripple in the populations after
# crossing — a single t = T sample is exposed to whatever fringe phase
# happens to land there, while a 20 % window averages over many fringe
# periods — and (ii) gives a natural error bar via the within-window
# standard deviation that we plot as a vertical errorbar on the
# summary figure.
_ASYMPTOTIC_WINDOW_FRAC: float = 0.20


def _window_mean_std(t, vals, frac=_ASYMPTOTIC_WINDOW_FRAC):
    """
    Mean and std of `vals` over the last `frac` of the time grid.

    Returns (mean, std, n_pts).  std is the within-window sample std
    (ddof=1 if n_pts ≥ 2, else 0.0) — it captures fringe-amplitude
    residuals after the wavepacket has cleared the seam, NOT a
    Monte-Carlo statistical error (those would need an ensemble of
    independent runs).
    """
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(vals, dtype=np.float64)
    if t.size == 0:
        return float('nan'), float('nan'), 0
    t_max = float(t[-1])
    t_lo = (1.0 - frac) * t_max
    mask = t >= t_lo
    if not mask.any():
        # Fallback: last point only
        return float(v[-1]), 0.0, 1
    sub = v[mask]
    n = int(sub.size)
    mean = float(np.mean(sub))
    std = float(np.std(sub, ddof=1)) if n >= 2 else 0.0
    return mean, std, n


def _window_diff_std(t_a, vals_a, t_b, vals_b,
                     frac=_ASYMPTOTIC_WINDOW_FRAC):
    """
    Std of the *difference* (vals_a − vals_b) over the asymptotic window,
    properly accounting for covariance:

        Var[A − B] = Var[A] + Var[B] − 2 Cov[A, B]

    Both series are interpolated onto a common reference time grid (the
    intersection of the two grids' window samples) before differencing,
    so the covariance is computed at matched times.  This matters because
    Stueckelberg fringes are driven by the same physics in both methods
    and are highly correlated — without the covariance term the std of
    the difference is overestimated by ~√2.
    """
    t_a = np.asarray(t_a, dtype=np.float64)
    v_a = np.asarray(vals_a, dtype=np.float64)
    t_b = np.asarray(t_b, dtype=np.float64)
    v_b = np.asarray(vals_b, dtype=np.float64)
    if t_a.size == 0 or t_b.size == 0:
        return float('nan')
    # Build a common reference grid: the points of t_a that fall in the
    # asymptotic window AND in the support of t_b.
    t_max = min(float(t_a[-1]), float(t_b[-1]))
    t_lo  = (1.0 - frac) * max(float(t_a[-1]), float(t_b[-1]))
    mask_a = (t_a >= t_lo) & (t_a <= t_max)
    if not mask_a.any():
        return 0.0
    t_ref = t_a[mask_a]
    v_a_ref = v_a[mask_a]
    v_b_ref = np.interp(t_ref, t_b, v_b)
    diff = v_a_ref - v_b_ref
    n = int(diff.size)
    if n < 2:
        return 0.0
    return float(np.std(diff, ddof=1))


def asymptotic_observables(run, frac=_ASYMPTOTIC_WINDOW_FRAC):
    """
    Compute window-averaged ρ₀₀, ρ₁₁ at t→∞ for SE / QCLE / PBME on a
    single run.

    Returns a dict with shape-(3,) arrays under each of:
      'rho00', 'rho00_std', 'rho11', 'rho11_std'
    where index 0 = SE, 1 = QCLE, 2 = PBME.

    Also returns 'rho00_diff_std', 'rho11_diff_std' (shape (3,)) — the
    std of (method − SE) over the window, properly cov-corrected via
    _window_diff_std.  Index 0 (SE-vs-SE) is 0 by definition.
    """
    out = {}
    keys = [('se_t', 'se_pops'), ('qcle_t', 'qcle_pops'), ('pbme_t', 'pbme_pops')]
    for lam, key in [(0, 'rho00'), (1, 'rho11')]:
        means = []
        stds  = []
        diff_stds = []
        # SE reference series (index 0)
        t_se = np.asarray(run['se_t'])
        p_se = np.asarray(run['se_pops'])[:, lam]
        for j, (t_key, p_key) in enumerate(keys):
            t = np.asarray(run[t_key])
            p = np.asarray(run[p_key])[:, lam]
            m, s, _ = _window_mean_std(t, p, frac=frac)
            means.append(m); stds.append(s)
            if j == 0:
                diff_stds.append(0.0)              # SE vs SE = 0
            else:
                diff_stds.append(_window_diff_std(t, p, t_se, p_se, frac=frac))
        out[key]              = np.asarray(means,     dtype=np.float64)
        out[key + '_std']     = np.asarray(stds,      dtype=np.float64)
        out[key + '_diff_std']= np.asarray(diff_stds, dtype=np.float64)
    return out


def asymptotic_ratios(runs, frac=_ASYMPTOTIC_WINDOW_FRAC,
                      eps_floor: float = 1e-3):
    """
    Window-averaged ρ_λλ(∞) for every method, every P₀, plus the SE-
    referenced ratios:

        η_λλ^method(P₀) = mean_λλ^method / max(|mean_λλ^SE|, ε).

    Returns a dict with arrays:
      'P0'          : (n_runs,)
      'rho00_se',   'rho00_qcle',   'rho00_pbme'
      'rho11_se',   'rho11_qcle',   'rho11_pbme'
      'rho00_se_std', ... (likewise for std and for ρ_11)
      'eta00_qcle', 'eta00_pbme'        (ratios; SE's own is 1.0 by construction)
      'eta11_qcle', 'eta11_pbme'
      'small_ref_00', 'small_ref_11'    (boolean: SE asymptote below 10·ε)
      'frac', 'eps_floor'
    """
    P0s = np.array([float(r['P0']) for r in runs])
    bag = {'P0': P0s, 'frac': frac, 'eps_floor': eps_floor}
    method_names = ['se', 'qcle', 'pbme']

    for lam, key in [(0, 'rho00'), (1, 'rho11')]:
        means = np.zeros((3, len(runs)), dtype=np.float64)
        stds  = np.zeros((3, len(runs)), dtype=np.float64)
        diff_stds = np.zeros((3, len(runs)), dtype=np.float64)
        for j, r in enumerate(runs):
            obs = asymptotic_observables(r, frac=frac)
            means[:, j]     = obs[key]
            stds[:, j]      = obs[key + '_std']
            diff_stds[:, j] = obs[key + '_diff_std']
        for i, m in enumerate(method_names):
            bag[f'{key}_{m}']           = means[i]
            bag[f'{key}_{m}_std']       = stds[i]
            bag[f'{key}_{m}_diff_std']  = diff_stds[i]   # std of (method − SE)
        denom = np.maximum(np.abs(means[0]), eps_floor)
        bag[f'eta{key[3:]}_qcle'] = means[1] / denom
        bag[f'eta{key[3:]}_pbme'] = means[2] / denom
        # Std of η = std(method) / D  (treating D as ~constant; SE noise
        # is correlated with the numerator and inflates only the diff,
        # not the ratio itself).
        bag[f'eta{key[3:]}_qcle_std'] = stds[1] / denom
        bag[f'eta{key[3:]}_pbme_std'] = stds[2] / denom
        bag[f'small_ref_{key[3:]}']   = np.abs(means[0]) < eps_floor * 10
    return bag


# ----------------------------------------------------------------
#  ASYMPTOTIC plots: ABSOLUTE figure (item 1, 7)
#    Two panels: (a) ρ₁₁(∞) vs P₀,  (b) Δρ₁₁ = method − SE  vs P₀
# ----------------------------------------------------------------
def plot_population_transfer_absolute(runs, out_path,
                                       frac=_ASYMPTOTIC_WINDOW_FRAC):
    """
    Asymptotic excited-state population and absolute error vs SE.
    Splits into TWO files (one per panel):
      - <out_path-stem>_panel_a.png : ρ̄_{λ'λ'}(t→∞) vs P₀
      - <out_path-stem>_panel_b.png : Δρ̄_{λ'λ'} = method − SE vs P₀
    """
    import os
    bag = asymptotic_ratios(runs, frac=frac)
    P0s = bag['P0']
    se_r11   = bag['rho11_se'];   qc_r11   = bag['rho11_qcle'];   pb_r11   = bag['rho11_pbme']
    se_r11_e = bag['rho11_se_std']; qc_r11_e = bag['rho11_qcle_std']; pb_r11_e = bag['rho11_pbme_std']
    stem, ext = os.path.splitext(out_path)

    # --- panel (a): asymptotic excited-state population ---
    fig, ax = plt.subplots(1, 1, figsize=_FIG_WIDE, constrained_layout=True)
    ax.errorbar(P0s, se_r11, yerr=se_r11_e, fmt='o-',  color=METHOD_COLOR['SE'],
                lw=2.2, ms=7, capsize=3, label='SE')
    ax.errorbar(P0s, qc_r11, yerr=qc_r11_e, fmt='s--', color=METHOD_COLOR['QCLE'],
                lw=1.8, ms=6, capsize=3, label='QCLE')
    ax.errorbar(P0s, pb_r11, yerr=pb_r11_e, fmt='^-.', color=METHOD_COLOR['PBME'],
                lw=1.8, ms=6, capsize=3, label='PBME')
    ax.set_xlabel(r'$P_0$  [a.u.]')
    ax.set_ylabel(r'$\bar\rho_{\lambda^\prime\lambda^\prime}$')
    ax.set_title(r'Asymptotic $\bar\rho_{\lambda^\prime\lambda^\prime}$ — Tully DAC')
    ax.legend()
    y_lo = min(-0.05, float(np.min([qc_r11.min(), pb_r11.min(), se_r11.min()])) - 0.05)
    y_hi = max( 1.05, float(np.max([qc_r11.max(), pb_r11.max(), se_r11.max()])) + 0.05)
    ax.set_ylim(y_lo, y_hi)
    ax.axhline(0, color='k', lw=0.5, alpha=0.4)
    pa = f"{stem}_panel_a{ext}"
    fig.savefig(pa, bbox_inches='tight');  plt.close(fig)
    print(f"  -> {pa}")

    # --- panel (b): absolute error vs SE ---
    qc_r11_diff = bag['rho11_qcle_diff_std']
    pb_r11_diff = bag['rho11_pbme_diff_std']
    fig, ax = plt.subplots(1, 1, figsize=_FIG_WIDE, constrained_layout=True)
    ax.errorbar(P0s, qc_r11 - se_r11, yerr=qc_r11_diff,
                fmt='s--', color=METHOD_COLOR['QCLE'], lw=1.8, ms=6, capsize=3,
                label=r'QCLE $-$ SE')
    ax.errorbar(P0s, pb_r11 - se_r11, yerr=pb_r11_diff,
                fmt='^-.', color=METHOD_COLOR['PBME'], lw=1.8, ms=6, capsize=3,
                label=r'PBME $-$ SE')
    ax.axhline(0, color='k', lw=0.8, alpha=0.5)
    ax.set_xlabel(r'$P_0$  [a.u.]')
    ax.set_ylabel(r'$\Delta\bar\rho_{\lambda^\prime\lambda^\prime}$')
    ax.set_title(r'Asymptotic error $\Delta\bar\rho_{\lambda^\prime\lambda^\prime}$ — Tully DAC')
    ax.legend()
    pb = f"{stem}_panel_b{ext}"
    fig.savefig(pb, bbox_inches='tight');  plt.close(fig)
    print(f"  -> {pb}")


# ----------------------------------------------------------------
#  ASYMPTOTIC plots: RELATIVE figure (item 1, 3, 4, 7)
#    Two panels: ratios of asymptotic diabatic populations vs SE.
#    Panel (a) = ρ̄₁₁ ratio (upper diabat),  panel (b) = ρ̄₀₀ ratio
#    (initial / lower diabat).  These are *electronic-state populations*,
#    not spatial transmission / reflection probabilities — for the
#    momentum-projected channel-resolved T_λ, R_λ see
#    plot_transmission_reflection.
# ----------------------------------------------------------------
def plot_population_transfer_relative(runs, out_path,
                                       eps_floor: float = 1e-3,
                                       small_ref_threshold: float = 1e-2,
                                       frac=_ASYMPTOTIC_WINDOW_FRAC):
    """
    Relative-to-SE comparison of asymptotic populations.
    Splits into TWO files (one per state):
      - <stem>_panel_lambdaprime.png : ρ̄_{λ'λ'} ratio  (state 1, excited)
      - <stem>_panel_lambda.png      : ρ̄_{λλ}   ratio  (state 0, ground)
    """
    import os
    bag = asymptotic_ratios(runs, frac=frac, eps_floor=eps_floor)
    P0s = bag['P0']
    stem, ext = os.path.splitext(out_path)

    state_data = [
        dict(
            key_suffix='lambdaprime',
            ylabel=r'$\bar\rho_{\lambda^\prime\lambda^\prime}^{\,\rm method}\,/\,'
                    r'\max(|\bar\rho_{\lambda^\prime\lambda^\prime}^{\,\rm SE}|,\,\varepsilon)$',
            smallref_label=r'$|\bar\rho_{\lambda^\prime\lambda^\prime}^{\,\rm SE}| < 10^{-2}$',
            title=r'Asymptotic $\bar\rho_{\lambda^\prime\lambda^\prime}$ ratio — Tully DAC',
            se=bag['rho11_se'],
            qc=bag['rho11_qcle'],     qc_std=bag['rho11_qcle_std'],
            pb=bag['rho11_pbme'],     pb_std=bag['rho11_pbme_std'],
            small_ref=bag['small_ref_11'],
        ),
        dict(
            key_suffix='lambda',
            ylabel=r'$\bar\rho_{\lambda\lambda}^{\,\rm method}\,/\,'
                    r'\max(|\bar\rho_{\lambda\lambda}^{\,\rm SE}|,\,\varepsilon)$',
            smallref_label=r'$|\bar\rho_{\lambda\lambda}^{\,\rm SE}| < 10^{-2}$',
            title=r'Asymptotic $\bar\rho_{\lambda\lambda}$ ratio — Tully DAC',
            se=bag['rho00_se'],
            qc=bag['rho00_qcle'],     qc_std=bag['rho00_qcle_std'],
            pb=bag['rho00_pbme'],     pb_std=bag['rho00_pbme_std'],
            small_ref=bag['small_ref_00'],
        ),
    ]

    for sd in state_data:
        denom  = np.maximum(np.abs(sd['se']), eps_floor)
        eta_qc = sd['qc'] / denom
        eta_pb = sd['pb'] / denom
        eta_qc_err = sd['qc_std'] / denom
        eta_pb_err = sd['pb_std'] / denom
        small_ref = sd['small_ref']
        ok = ~small_ref
        srlbl = sd['smallref_label']

        fig, ax = plt.subplots(1, 1, figsize=_FIG_WIDE, constrained_layout=True)
        ax.axhline(1.0, color=METHOD_COLOR['SE'], lw=2.0, alpha=0.7, label='SE')
        ax.plot(P0s, eta_qc, '--', color=METHOD_COLOR['QCLE'], lw=1.4, alpha=0.55)
        ax.plot(P0s, eta_pb, '-.', color=METHOD_COLOR['PBME'], lw=1.4, alpha=0.55)
        if np.any(ok):
            ax.errorbar(P0s[ok], eta_qc[ok], yerr=eta_qc_err[ok],
                        fmt='s', color=METHOD_COLOR['QCLE'], ms=8, capsize=3, label='QCLE')
            ax.errorbar(P0s[ok], eta_pb[ok], yerr=eta_pb_err[ok],
                        fmt='^', color=METHOD_COLOR['PBME'], ms=8, capsize=3, label='PBME')
        if np.any(small_ref):
            ax.errorbar(P0s[small_ref], eta_qc[small_ref], yerr=eta_qc_err[small_ref],
                        fmt='s', mfc='white', mec=METHOD_COLOR['QCLE'], mew=1.6, ms=8, capsize=3,
                        ecolor=METHOD_COLOR['QCLE'], label=f'QCLE, {srlbl}')
            ax.errorbar(P0s[small_ref], eta_pb[small_ref], yerr=eta_pb_err[small_ref],
                        fmt='^', mfc='white', mec=METHOD_COLOR['PBME'], mew=1.6, ms=8, capsize=3,
                        ecolor=METHOD_COLOR['PBME'], label=f'PBME, {srlbl}')

        ax.set_xlabel(r'$P_0$  [a.u.]')
        ax.set_ylabel(sd['ylabel'])
        ax.set_title(sd['title'])
        ax.legend(loc='best')
        out = f"{stem}_panel_{sd['key_suffix']}{ext}"
        fig.savefig(out, bbox_inches='tight');  plt.close(fig)
        print(f"  -> {out}")


# ----------------------------------------------------------------
#  DYNAMICS plots: existing absolute and rescaled views
# ----------------------------------------------------------------
def plot_population_dynamics(runs, out_path, frac=_ASYMPTOTIC_WINDOW_FRAC):
    """Per-P0 single-file figures of ρ_{λλ}(t), ρ_{λ'λ'}(t)."""
    import os
    stem, ext = os.path.splitext(out_path)
    for r in runs:
        P0 = float(r['P0'])
        obs = asymptotic_observables(r, frac=frac)
        fig, ax = plt.subplots(1, 1, figsize=_FIG_WIDE, constrained_layout=True)
        for jm, (lbl, tk, pk, c, ls, lw) in enumerate([
            ('SE',   r['se_t'],   r['se_pops'],   METHOD_COLOR['SE'], '-',  2.0),
            ('QCLE', r['qcle_t'], r['qcle_pops'], METHOD_COLOR['QCLE'], '--', 1.6),
            ('PBME', r['pbme_t'], r['pbme_pops'], METHOD_COLOR['PBME'], '-.', 1.4),
        ]):
            ax.plot(tk, pk[:, 0], ls, color=c, lw=lw,
                    label=rf'{lbl}, $\rho_{{\lambda\lambda}}$')
            ax.plot(tk, pk[:, 1], ls, color=c, lw=lw*0.6, alpha=0.7,
                    label=rf'{lbl}, $\rho_{{\lambda^\prime\lambda^\prime}}$')
            t_end = float(np.asarray(tk)[-1])
            ax.plot(t_end, obs['rho00'][jm], 'o', color=c, ms=7,
                    mec='black', mew=0.8, zorder=5)
            ax.plot(t_end, obs['rho11'][jm], 'D', color=c, ms=6,
                    mec='black', mew=0.8, alpha=0.85, zorder=5)
        ax.set_ylim(-0.1, 1.15)
        ax.legend(ncol=3, loc='best')
        ax.set_xlabel('Time [a.u.]')
        ax.set_ylabel(r'$\rho_{\lambda\lambda}$,  $\rho_{\lambda^\prime\lambda^\prime}$')
        ax.set_title(rf'Population dynamics,  $P_0 = {P0:g}$ — Tully DAC')
        out = f"{stem}_P0_{int(P0):06.1f}{ext}"
        fig.savefig(out, bbox_inches='tight');  plt.close(fig)
        print(f"  -> {out}")


def plot_population_dynamics_relative(runs, out_path,
                                       eps_floor: float = 1e-3,
                                       frac=_ASYMPTOTIC_WINDOW_FRAC):
    """Per-P0 single-file figures of η(t) = ρ_{λ'λ'}(t) / max(|ρ_{λ'λ'}^SE(∞)|, ε)."""
    import os
    stem, ext = os.path.splitext(out_path)
    for r in runs:
        P0 = float(r['P0'])
        obs = asymptotic_observables(r, frac=frac)
        ref_signed = obs['rho11'][0]
        denom = max(abs(ref_signed), eps_floor)
        fig, ax = plt.subplots(1, 1, figsize=_FIG_WIDE, constrained_layout=True)
        for jm, (lbl, tk, pk, c, ls, lw) in enumerate([
            ('SE',   r['se_t'],   r['se_pops'],   METHOD_COLOR['SE'], '-',  2.0),
            ('QCLE', r['qcle_t'], r['qcle_pops'], METHOD_COLOR['QCLE'], '--', 1.6),
            ('PBME', r['pbme_t'], r['pbme_pops'], METHOD_COLOR['PBME'], '-.', 1.4),
        ]):
            ax.plot(tk, pk[:, 1] / denom, ls, color=c, lw=lw, label=lbl)
            t_end = float(np.asarray(tk)[-1])
            eta_end = obs['rho11'][jm] / denom
            ax.plot(t_end, eta_end, 'D', color=c, ms=7,
                    mec='black', mew=0.8, zorder=5)
        ax.axhline(1.0, color='gray', lw=0.8, ls=':', alpha=0.6)
        ax.set_ylabel(r'$\rho_{\lambda^\prime\lambda^\prime}(t)\,/\,'
                      r'\max(|\rho_{\lambda^\prime\lambda^\prime}^{\rm SE}(\infty)|,\varepsilon)$')
        ax.set_title(rf'Rescaled $\rho_{{\lambda^\prime\lambda^\prime}}(t)$,'
                     rf'  $P_0 = {P0:g}$ — Tully DAC')
        ax.legend(loc='best')
        ax.set_xlabel('Time [a.u.]')
        out = f"{stem}_P0_{int(P0):06.1f}{ext}"
        fig.savefig(out, bbox_inches='tight');  plt.close(fig)
        print(f"  -> {out}")


# ----------------------------------------------------------------
#  DYNAMICS ERROR plots (item 6, 7): difference of method − SE during dynamics
#    ABSOLUTE-DIFF: ρ_method(t) − ρ_SE(t)
#    RELATIVE-DIFF: (ρ_method(t) − ρ_SE(t)) / max(|ρ_SE(∞)|, ε)
# ----------------------------------------------------------------
def plot_dynamics_difference_absolute(runs, out_path,
                                       frac=_ASYMPTOTIC_WINDOW_FRAC):
    """
    Per-P₀ panels of ρ₁₁_method(t) − ρ₁₁_SE(t) versus time.

    QCLE and PBME are interpolated onto the SE time grid before
    differencing.  Endpoint markers show the window-mean asymptotic
    error Δρ̄₁₁ = ρ̄₁₁_method − ρ̄₁₁_SE on each curve at t = t_final.
    """
    import os
    stem, ext = os.path.splitext(out_path)
    for r in runs:
        P0   = float(r['P0'])
        t_se = np.asarray(r['se_t'])
        p_se = np.asarray(r['se_pops'])[:, 1]
        qc_on_se = _interp_to_se_grid(t_se, np.asarray(r['qcle_t']),
                                       np.asarray(r['qcle_pops'])[:, 1])
        pb_on_se = _interp_to_se_grid(t_se, np.asarray(r['pbme_t']),
                                       np.asarray(r['pbme_pops'])[:, 1])
        d_qc = qc_on_se - p_se
        d_pb = pb_on_se - p_se

        fig, ax = plt.subplots(1, 1, figsize=_FIG_WIDE, constrained_layout=True)
        ax.plot(t_se, d_qc, '--', color=METHOD_COLOR['QCLE'], lw=1.6, label=r'QCLE $-$ SE')
        ax.plot(t_se, d_pb, '-.', color=METHOD_COLOR['PBME'], lw=1.6, label=r'PBME $-$ SE')
        obs = asymptotic_observables(r, frac=frac)
        d_qc_inf = obs['rho11'][1] - obs['rho11'][0]
        d_pb_inf = obs['rho11'][2] - obs['rho11'][0]
        t_end = float(t_se[-1])
        ax.plot(t_end, d_qc_inf, 's', color=METHOD_COLOR['QCLE'], ms=7, mec='black', mew=0.8, zorder=5)
        ax.plot(t_end, d_pb_inf, '^', color=METHOD_COLOR['PBME'], ms=7, mec='black', mew=0.8, zorder=5)
        ax.axhline(0, color='k', lw=0.6, alpha=0.5)
        ymax = float(max(np.max(np.abs(d_qc)), np.max(np.abs(d_pb)), 1e-3)) * 1.15
        ax.set_ylim(-ymax, ymax)
        ax.legend(loc='best')
        ax.set_xlabel('Time [a.u.]')
        ax.set_ylabel(r'$\Delta\rho_{\lambda^\prime\lambda^\prime}(t)$')
        ax.set_title(rf'$\Delta\rho_{{\lambda^\prime\lambda^\prime}}(t)$,'
                     rf'  $P_0 = {P0:g}$ — Tully DAC')
        out = f"{stem}_P0_{int(P0):06.1f}{ext}"
        fig.savefig(out, bbox_inches='tight');  plt.close(fig)
        print(f"  -> {out}")


def plot_dynamics_difference_relative(runs, out_path,
                                       eps_floor: float = 1e-3,
                                       frac=_ASYMPTOTIC_WINDOW_FRAC):
    """
    Per-P₀ panels of relative error of the time-dependent transfer:

        Δη(t) = (ρ₁₁_method(t) − ρ₁₁_SE(t)) / max(|ρ₁₁_SE(∞)|, ε)

    Normalisation to the SE asymptote (rather than to ρ_SE(t)) keeps the
    magnitude finite at early times when ρ_SE(t) ≈ 0 but transfer is
    just beginning, and gives the same scaling everywhere — a 5%
    relative error means 0.05·ρ_SE(∞) absolute deviation regardless of
    when in the dynamics it occurs.

    Endpoint markers show η_method − 1 (the window-mean relative
    asymptotic error per method).

    Includes P₀ = 5 via the ε floor (item 4).
    """
    import os
    stem, ext = os.path.splitext(out_path)
    for r in runs:
        P0    = float(r['P0'])
        t_se  = np.asarray(r['se_t'])
        p_se  = np.asarray(r['se_pops'])[:, 1]
        obs   = asymptotic_observables(r, frac=frac)
        ref   = obs['rho11'][0]
        denom = max(abs(ref), eps_floor)

        qc_on_se = _interp_to_se_grid(t_se, np.asarray(r['qcle_t']),
                                       np.asarray(r['qcle_pops'])[:, 1])
        pb_on_se = _interp_to_se_grid(t_se, np.asarray(r['pbme_t']),
                                       np.asarray(r['pbme_pops'])[:, 1])
        rel_qc = (qc_on_se - p_se) / denom
        rel_pb = (pb_on_se - p_se) / denom

        fig, ax = plt.subplots(1, 1, figsize=_FIG_WIDE, constrained_layout=True)
        ax.plot(t_se, rel_qc, '--', color=METHOD_COLOR['QCLE'], lw=1.6, label='QCLE')
        ax.plot(t_se, rel_pb, '-.', color=METHOD_COLOR['PBME'], lw=1.6, label='PBME')
        rel_qc_inf = (obs['rho11'][1] - ref) / denom
        rel_pb_inf = (obs['rho11'][2] - ref) / denom
        t_end = float(t_se[-1])
        ax.plot(t_end, rel_qc_inf, 's', color=METHOD_COLOR['QCLE'], ms=7, mec='black', mew=0.8, zorder=5)
        ax.plot(t_end, rel_pb_inf, '^', color=METHOD_COLOR['PBME'], ms=7, mec='black', mew=0.8, zorder=5)
        ax.axhline(0, color='k', lw=0.6, alpha=0.5)
        ax.legend(loc='best')
        ax.set_xlabel('Time [a.u.]')
        ax.set_ylabel(r'$\Delta\rho_{\lambda^\prime\lambda^\prime}(t)\,/\,'
                      r'\max(|\rho_{\lambda^\prime\lambda^\prime}^{\rm SE}(\infty)|,\varepsilon)$')
        ax.set_title(rf'Rescaled $\Delta\rho_{{\lambda^\prime\lambda^\prime}}(t)$,'
                     rf'  $P_0 = {P0:g}$ — Tully DAC')
        out = f"{stem}_P0_{int(P0):06.1f}{ext}"
        fig.savefig(out, bbox_inches='tight');  plt.close(fig)
        print(f"  -> {out}")


# ----------------------------------------------------------------
#  ASYMPTOTIC-RATIOS summary figure
# ----------------------------------------------------------------
def plot_asymptotic_ratios(runs, out_path,
                            frac=_ASYMPTOTIC_WINDOW_FRAC,
                            eps_floor: float = 1e-3,
                            small_ref_threshold: float = 1e-2):
    """
    Asymptotic ratios and trace check.  Splits into THREE files:
      - <stem>_panel_lambda.png      : ρ̄_{λλ}   ratio
      - <stem>_panel_lambdaprime.png : ρ̄_{λ'λ'} ratio
      - <stem>_panel_trace.png       : ρ̄_{λλ} + ρ̄_{λ'λ'}
    """
    import os
    bag = asymptotic_ratios(runs, frac=frac, eps_floor=eps_floor)
    P0s = bag['P0']
    stem, ext = os.path.splitext(out_path)

    panels = [
        dict(
            suffix='lambda',
            ylabel=r'$\bar\rho_{\lambda\lambda}^{\,\rm method}\,/\,'
                    r'\max(|\bar\rho_{\lambda\lambda}^{\,\rm SE}|,\varepsilon)$',
            srlbl=r'$|\bar\rho_{\lambda\lambda}^{\,\rm SE}| < 10^{-2}$',
            title=r'Asymptotic $\bar\rho_{\lambda\lambda}$ ratio — Tully DAC',
            eta_qc=bag['eta00_qcle'], eta_pb=bag['eta00_pbme'],
            eta_qc_err=bag['eta00_qcle_std'], eta_pb_err=bag['eta00_pbme_std'],
            small_ref=bag['small_ref_00'],
        ),
        dict(
            suffix='lambdaprime',
            ylabel=r'$\bar\rho_{\lambda^\prime\lambda^\prime}^{\,\rm method}\,/\,'
                    r'\max(|\bar\rho_{\lambda^\prime\lambda^\prime}^{\,\rm SE}|,\varepsilon)$',
            srlbl=r'$|\bar\rho_{\lambda^\prime\lambda^\prime}^{\,\rm SE}| < 10^{-2}$',
            title=r'Asymptotic $\bar\rho_{\lambda^\prime\lambda^\prime}$ ratio — Tully DAC',
            eta_qc=bag['eta11_qcle'], eta_pb=bag['eta11_pbme'],
            eta_qc_err=bag['eta11_qcle_std'], eta_pb_err=bag['eta11_pbme_std'],
            small_ref=bag['small_ref_11'],
        ),
    ]

    for pd in panels:
        ok = ~pd['small_ref']
        small_ref = pd['small_ref']
        fig, ax = plt.subplots(1, 1, figsize=_FIG_WIDE, constrained_layout=True)
        ax.axhline(1.0, color=METHOD_COLOR['SE'], lw=2.0, alpha=0.7, label='SE')
        ax.plot(P0s, pd['eta_qc'], '--', color=METHOD_COLOR['QCLE'], lw=1.4, alpha=0.5)
        ax.plot(P0s, pd['eta_pb'], '-.', color=METHOD_COLOR['PBME'], lw=1.4, alpha=0.5)
        if np.any(ok):
            ax.errorbar(P0s[ok], pd['eta_qc'][ok], yerr=pd['eta_qc_err'][ok],
                        fmt='s', color=METHOD_COLOR['QCLE'], ms=8, capsize=3, label='QCLE')
            ax.errorbar(P0s[ok], pd['eta_pb'][ok], yerr=pd['eta_pb_err'][ok],
                        fmt='^', color=METHOD_COLOR['PBME'], ms=8, capsize=3, label='PBME')
        if np.any(small_ref):
            ax.errorbar(P0s[small_ref], pd['eta_qc'][small_ref],
                        yerr=pd['eta_qc_err'][small_ref],
                        fmt='s', mfc='white', mec=METHOD_COLOR['QCLE'], mew=1.6, ms=8, capsize=3,
                        ecolor=METHOD_COLOR['QCLE'], label=f"QCLE, {pd['srlbl']}")
            ax.errorbar(P0s[small_ref], pd['eta_pb'][small_ref],
                        yerr=pd['eta_pb_err'][small_ref],
                        fmt='^', mfc='white', mec=METHOD_COLOR['PBME'], mew=1.6, ms=8, capsize=3,
                        ecolor=METHOD_COLOR['PBME'], label=f"PBME, {pd['srlbl']}")
        ax.set_xlabel(r'$P_0$  [a.u.]')
        ax.set_ylabel(pd['ylabel'])
        ax.set_title(pd['title'])
        ax.legend(loc='best')
        out = f"{stem}_panel_{pd['suffix']}{ext}"
        fig.savefig(out, bbox_inches='tight');  plt.close(fig)
        print(f"  -> {out}")

    # --- trace panel ---
    tr_se   = bag['rho00_se']   + bag['rho11_se']
    tr_qc   = bag['rho00_qcle'] + bag['rho11_qcle']
    tr_pb   = bag['rho00_pbme'] + bag['rho11_pbme']
    tr_se_e = np.zeros_like(P0s)
    tr_qc_e = np.zeros_like(P0s)
    tr_pb_e = np.zeros_like(P0s)
    for j, r in enumerate(runs):
        for ee, t_key, p_key in [
            (tr_se_e, 'se_t',   'se_pops'),
            (tr_qc_e, 'qcle_t', 'qcle_pops'),
            (tr_pb_e, 'pbme_t', 'pbme_pops'),
        ]:
            t = np.asarray(r[t_key])
            p = np.asarray(r[p_key])
            tr_t = p[:, 0] + p[:, 1]
            _, s, _ = _window_mean_std(t, tr_t, frac=frac)
            ee[j] = s

    fig, ax = plt.subplots(1, 1, figsize=_FIG_WIDE, constrained_layout=True)
    ax.errorbar(P0s, tr_se, yerr=tr_se_e, fmt='o-',  color=METHOD_COLOR['SE'],
                lw=2.0, ms=7, capsize=3, label='SE')
    ax.errorbar(P0s, tr_qc, yerr=tr_qc_e, fmt='s--', color=METHOD_COLOR['QCLE'],
                lw=1.6, ms=6, capsize=3, label='QCLE')
    ax.errorbar(P0s, tr_pb, yerr=tr_pb_e, fmt='^-.', color=METHOD_COLOR['PBME'],
                lw=1.6, ms=6, capsize=3, label='PBME')
    ax.axhline(1.0, color='k', lw=0.6, alpha=0.4, ls=':')
    ax.set_xlabel(r'$P_0$  [a.u.]')
    ax.set_ylabel(r'$\bar\rho_{\lambda\lambda} + \bar\rho_{\lambda^\prime\lambda^\prime}$')
    ax.set_title('Trace conservation — Tully DAC')
    ax.legend()
    tr_all = np.concatenate([tr_se, tr_qc, tr_pb])
    span = float(np.max(np.abs(tr_all - 1.0))) + 1e-6
    pad  = max(span * 0.5, 5e-4)
    ax.set_ylim(1.0 - span - pad, 1.0 + span + pad)
    out_tr = f"{stem}_panel_trace{ext}"
    fig.savefig(out_tr, bbox_inches='tight');  plt.close(fig)
    print(f"  -> {out_tr}")


# ----------------------------------------------------------------
#  TRUE TRANSMISSION / REFLECTION (channel-resolved, momentum-projected)
# ----------------------------------------------------------------
def plot_transmission_reflection(runs, out_path,
                                   frac=_ASYMPTOTIC_WINDOW_FRAC):
    """
    Channel-resolved transmission / reflection probabilities, vs P₀.

    Definitions (momentum projection at t = t_final):
        T_λ = ∫_{P > 0} dP ∫ dR  ρ_λλ(R, P, t_final)
        R_λ = ∫_{P < 0} dP ∫ dR  ρ_λλ(R, P, t_final)

    with λ ∈ {0, 1} the diabatic state index.  These four channels sum
    to 1 by construction (within numerical / sampling error).  The
    initial condition is on diabat 0 with P_0 > 0, so for moderate-to-
    high P₀ we expect T_0 + T_1 ≫ R_0 + R_1 (Tully DAC has weak
    reflection in the regime swept here).

    We use the same window-mean asymptote as the diabatic-population
    figures (last `frac` of each run) so all "asymptotic" panels in the
    pipeline use a consistent definition.

    Method-specific projection:
      SE   :  ∫|ψ̃_λ(P)|² dP via FFT of ψ_λ(R, t).
      QCLE :  half-plane sum over (R, P) grid, dP-weighted.
      PBME :  trajectory counting, σ_λλ(z_q) summed over q with sgn(P_q),
              divided by N·trace_raw to keep T_0+T_1+R_0+R_1 = 1 exactly.

    Layout: 2 × 2 grid.  Top row = transmission (T_0, T_1); bottom row
    = reflection (R_0, R_1).  In each panel SE/QCLE/PBME plotted vs P₀
    with window-mean errorbars.

    Backwards-compatibility: NPZ files written before T/R was added
    don't have the keys.  We skip the figure with a clear message in
    that case.
    """
    # Check that all runs have the new keys
    missing = [float(r['P0']) for r in runs if ('se_tr_t' not in r) or ('se_TR' not in r) or (np.asarray(r['se_TR']).shape[1] < 8)]
    if missing:
        print("  [skip] plot_transmission_reflection: "
              f"T/R full schema (per-step time + 8 columns) missing in NPZs "
              f"for P0 ∈ {missing}.  Delete the NPZ files and re-run the "
              f"sweep (without --plot) to populate.")
        return

    P0s = np.array([float(r['P0']) for r in runs])
    n   = len(runs)

    # Per-method per-channel window-mean and std.
    # TR arrays are shape (n_save, 8) in column order
    #   [T0_P, T1_P, R0_P, R1_P,  T0_R, T1_R, R0_R, R1_R]
    # This summary uses cols 0..3 (momentum projection) only.
    # The spatial-projection summary lives in plot_transmission_reflection_spatial.
    chan_means = {m: np.zeros((n, 4)) for m in ('se', 'qcle', 'pbme')}
    chan_stds  = {m: np.zeros((n, 4)) for m in ('se', 'qcle', 'pbme')}
    for j, r in enumerate(runs):
        for m, t_key, tr_key in [
            ('se',   'se_tr_t',   'se_TR'),
            ('qcle', 'qcle_tr_t', 'qcle_TR'),
            ('pbme', 'pbme_tr_t', 'pbme_TR'),
        ]:
            t  = np.asarray(r[t_key])
            TR = np.asarray(r[tr_key])
            for ch in range(4):
                m_, s_, _ = _window_mean_std(t, TR[:, ch], frac=frac)
                chan_means[m][j, ch] = m_
                chan_stds[m][j,  ch] = s_

    import os
    stem, ext = os.path.splitext(out_path)
    panel_info = [
        # (channel_idx, suffix, ylabel, title)
        (0, 'T_lambda',
         r'$T_\lambda$',
         r'Asymptotic $T_\lambda^{(P)}$ — Tully DAC'),
        (1, 'T_lambdaprime',
         r'$T_{\lambda^\prime}$',
         r'Asymptotic $T_{\lambda^\prime}^{(P)}$ — Tully DAC'),
        (2, 'R_lambda',
         r'$R_\lambda$',
         r'Asymptotic $R_\lambda^{(P)}$ — Tully DAC'),
        (3, 'R_lambdaprime',
         r'$R_{\lambda^\prime}$',
         r'Asymptotic $R_{\lambda^\prime}^{(P)}$ — Tully DAC'),
    ]

    for ch, suffix, ylabel, title in panel_info:
        fig, ax = plt.subplots(1, 1, figsize=_FIG_WIDE, constrained_layout=True)
        ax.errorbar(P0s, chan_means['se'][:,   ch], yerr=chan_stds['se'][:,   ch],
                    fmt='o-',  color=METHOD_COLOR['SE'], lw=2.0, ms=7, capsize=3, label='SE')
        ax.errorbar(P0s, chan_means['qcle'][:, ch], yerr=chan_stds['qcle'][:, ch],
                    fmt='s--', color=METHOD_COLOR['QCLE'], lw=1.6, ms=6, capsize=3, label='QCLE')
        ax.errorbar(P0s, chan_means['pbme'][:, ch], yerr=chan_stds['pbme'][:, ch],
                    fmt='^-.', color=METHOD_COLOR['PBME'], lw=1.6, ms=6, capsize=3, label='PBME')
        ax.set_xlabel(r'$P_0$  [a.u.]')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.axhline(0, color='k', lw=0.5, alpha=0.4)
        ax.legend(loc='best')
        out = f"{stem}_panel_{suffix}{ext}"
        fig.savefig(out, bbox_inches='tight');  plt.close(fig)
        print(f"  -> {out}")

    # Sanity print: do the four channels sum to 1?
    for m in ('se', 'qcle', 'pbme'):
        tot_m = chan_means[m].sum(axis=1)
        max_dev = float(np.max(np.abs(tot_m - 1.0)))
        print(f"      [T/R sum check, {m:>4}]: max |Σ_ch − 1| = {max_dev:.3e}")


# ----------------------------------------------------------------
#  TRUE T/R — spatial projection summary  (asymptotic, 4-panel)
# ----------------------------------------------------------------
def plot_transmission_reflection_spatial(runs, out_path,
                                            frac=_ASYMPTOTIC_WINDOW_FRAC):
    """
    Channel-resolved T/R via SPATIAL projection at R_c = 3·σ_R(0):

        T_λ = ∫_{R > R_c} ρ_λλ dR dP    (right of cut)
        R_λ = ∫_{R < R_c} ρ_λλ dR dP    (left of cut)

    Same layout and machinery as plot_transmission_reflection (the
    momentum-projection sister), reading TR columns 4..7 instead of 0..3.

    At t = t_final the wavepacket has cleared the seam, so this
    SHOULD agree with the momentum-projection version to within
    sampling / grid error.  Disagreement at this point is a real
    diagnostic — it would mean that mass is sitting *to the right of
    R_c* but *moving leftward* (e.g. transmitted-then-reflected from
    the box wall), which is unphysical for the unbounded problem and
    indicates the simulation horizon has saturated the box.
    """
    missing = [float(r['P0']) for r in runs if ('se_tr_t' not in r) or ('se_TR' not in r) or (np.asarray(r['se_TR']).shape[1] < 8)]
    if missing:
        print(f"  [skip] plot_transmission_reflection_spatial: "
              f"T/R full schema (per-step time + 8 columns) missing in NPZs "
              f"for P0 ∈ {missing}.  Delete the NPZ files and re-run the "
              f"sweep (without --plot) to populate.")
        return

    P0s = np.array([float(r['P0']) for r in runs])
    n   = len(runs)

    chan_means = {m: np.zeros((n, 4)) for m in ('se', 'qcle', 'pbme')}
    chan_stds  = {m: np.zeros((n, 4)) for m in ('se', 'qcle', 'pbme')}
    for j, r in enumerate(runs):
        for m, t_key, tr_key in [
            ('se',   'se_tr_t',   'se_TR'),
            ('qcle', 'qcle_tr_t', 'qcle_TR'),
            ('pbme', 'pbme_tr_t', 'pbme_TR'),
        ]:
            t  = np.asarray(r[t_key])
            TR = np.asarray(r[tr_key])
            for ch in range(4):
                m_, s_, _ = _window_mean_std(t, TR[:, 4 + ch], frac=frac)  # cols 4..7
                chan_means[m][j, ch] = m_
                chan_stds[m][j,  ch] = s_

    import os
    stem, ext = os.path.splitext(out_path)
    panel_info = [
        (0, 'T_lambda',
         r'$T_\lambda$',
         r'Asymptotic $T_\lambda^{(R)}$ — Tully DAC'),
        (1, 'T_lambdaprime',
         r'$T_{\lambda^\prime}$',
         r'Asymptotic $T_{\lambda^\prime}^{(R)}$ — Tully DAC'),
        (2, 'R_lambda',
         r'$R_\lambda$',
         r'Asymptotic $R_\lambda^{(R)}$ — Tully DAC'),
        (3, 'R_lambdaprime',
         r'$R_{\lambda^\prime}$',
         r'Asymptotic $R_{\lambda^\prime}^{(R)}$ — Tully DAC'),
    ]
    for ch, suffix, ylabel, title in panel_info:
        fig, ax = plt.subplots(1, 1, figsize=_FIG_WIDE, constrained_layout=True)
        ax.errorbar(P0s, chan_means['se'][:,   ch], yerr=chan_stds['se'][:,   ch],
                    fmt='o-',  color=METHOD_COLOR['SE'], lw=2.0, ms=7, capsize=3, label='SE')
        ax.errorbar(P0s, chan_means['qcle'][:, ch], yerr=chan_stds['qcle'][:, ch],
                    fmt='s--', color=METHOD_COLOR['QCLE'], lw=1.6, ms=6, capsize=3, label='QCLE')
        ax.errorbar(P0s, chan_means['pbme'][:, ch], yerr=chan_stds['pbme'][:, ch],
                    fmt='^-.', color=METHOD_COLOR['PBME'], lw=1.6, ms=6, capsize=3, label='PBME')
        ax.set_xlabel(r'$P_0$  [a.u.]')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.axhline(0, color='k', lw=0.5, alpha=0.4)
        ax.legend(loc='best')
        out = f"{stem}_panel_{suffix}{ext}"
        fig.savefig(out, bbox_inches='tight');  plt.close(fig)
        print(f"  -> {out}")

    for m in ('se', 'qcle', 'pbme'):
        tot_m = chan_means[m].sum(axis=1)
        max_dev = float(np.max(np.abs(tot_m - 1.0)))
        print(f"      [T/R-spatial sum check, {m:>4}]: max |Σ_ch − 1| = {max_dev:.3e}")


# ----------------------------------------------------------------
#  TIME-RESOLVED T/R DYNAMICS  (per-P₀ panels, both projections)
# ----------------------------------------------------------------
def plot_transmission_reflection_dynamics(runs, out_dir):
    """
    Per-P₀ time-resolved T_λ(t), R_λ(t) for SE / QCLE / PBME, with
    BOTH momentum and spatial projections side-by-side.

    Writes ONE figure per P₀ (filename `TR_dynamics_P0_XXX.npz.png`)
    rather than a single mega-figure: at 8 P₀ values × 4 channels × 2
    projections that would be 64 panels of 1" height each, unreadable.

    Per-figure layout: 4 rows × 2 cols.
        Rows: T_0, T_1, R_0, R_1
        Cols: momentum projection (P > 0 vs P < 0)
              spatial  projection (R > R_c vs R < R_c, R_c = 3·σ_R(0))

    All four channels sum to 1 by construction.

    The two projections agree at t → ∞ once the packet has cleared
    the seam.  Disagreement at intermediate times is a real physical
    signal: spatial = "where is the packet now"; momentum = "which
    way is it moving".  A trajectory at R > R_c with P < 0 is a
    "transmitted-then-reflected" pathway.

    `out_dir` is a directory path; the function writes one PNG per P₀.
    """
    missing = [float(r['P0']) for r in runs if ('se_tr_t' not in r) or ('se_TR' not in r) or (np.asarray(r['se_TR']).shape[1] < 8)]
    if missing:
        print(f"  [skip] plot_transmission_reflection_dynamics: "
              f"T/R full schema (per-step time + 8 columns) missing in NPZs "
              f"for P0 ∈ {missing}.  Delete the NPZ files and re-run the "
              f"sweep (without --plot) to populate.")
        return

    panels = [
        # (row, ch_idx_P, ch_idx_R, ylabel)
        (0, 0, 4, r'$T_\lambda$'),
        (1, 1, 5, r'$T_{\lambda^\prime}$'),
        (2, 2, 6, r'$R_\lambda$'),
        (3, 3, 7, r'$R_{\lambda^\prime}$'),
    ]
    method_specs = [
        ('SE',   'se_tr_t',   'se_TR',   METHOD_COLOR['SE'], '-',  2.0),
        ('QCLE', 'qcle_tr_t', 'qcle_TR', METHOD_COLOR['QCLE'], '--', 1.5),
        ('PBME', 'pbme_tr_t', 'pbme_TR', METHOD_COLOR['PBME'], '-.', 1.4),
    ]

    paths = []
    for r in runs:
        P0      = float(r['P0'])
        t_cross = float(MASS * abs(R0) / max(P0, 1.0))

        fig, axes = plt.subplots(4, 2, figsize=_FIG_4x2, constrained_layout=True,
                                  sharex=True)
        for row, ch_P, ch_R, ylabel in panels:
            for col, ch in enumerate([ch_P, ch_R]):
                ax = axes[row, col]
                for lbl, t_key, tr_key, c, ls, lw in method_specs:
                    t  = np.asarray(r[t_key])
                    TR = np.asarray(r[tr_key])
                    ax.plot(t, TR[:, ch], ls, color=c, lw=lw, label=lbl)
                ax.axvline(t_cross, color='k', lw=0.7, alpha=0.4, ls=':')
                ax.axhline(0, color='k', lw=0.4, alpha=0.4)
                ax.set_ylabel(ylabel)
                if row == 3:
                    ax.set_xlabel('Time [a.u.]')
                if (row, col) == (0, 0):
                    ax.legend(loc='best')
                if row == 0:
                    proj = (r'momentum projection' if col == 0
                            else r'spatial projection')
                    ax.set_title(proj)

        fig.suptitle(rf'Transmission and reflection dynamics,'
                     rf'  $P_0 = {P0:g}$ — Tully DAC')
        out_path = os.path.join(out_dir,
                                f'transmission_reflection_dynamics_P0_{P0:06.1f}.png')
        fig.savefig(out_path, bbox_inches='tight');  plt.close(fig)
        print(f"  -> {out_path}")
        paths.append(out_path)
    return paths


# ----------------------------------------------------------------
#  Coherence
# ----------------------------------------------------------------
def plot_coherence(runs, P0_list, out_path):
    """
    Re(ρ_{λλ'})(t) and Im(ρ_{λλ'})(t) for selected P₀ values.
    Writes ONE file per (P₀, kind):
      <stem>_P0_NNN_re.png  : Re(ρ_{λλ'})(t)
      <stem>_P0_NNN_im.png  : Im(ρ_{λλ'})(t)
    """
    import os
    sel = [r for r in runs if float(r['P0']) in P0_list]
    if not sel:
        print(f"  [warn] no data for P0 in {P0_list}");  return
    stem, ext = os.path.splitext(out_path)

    for r in sel:
        P0 = float(r['P0'])
        for suffix, se_c, qc_c, pb_c, ylabel, title_quantity in [
            ('re',
             r['se_coh_re'], r['qcle_coh_re'], r['pbme_coh_re'],
             r'$\mathrm{Re}\,\rho_{\lambda\lambda^\prime}$',
             r'$\mathrm{Re}\,\rho_{\lambda\lambda^\prime}(t)$'),
            ('im',
             r['se_coh_im'], r['qcle_coh_im'], r['pbme_coh_im'],
             r'$\mathrm{Im}\,\rho_{\lambda\lambda^\prime}$',
             r'$\mathrm{Im}\,\rho_{\lambda\lambda^\prime}(t)$'),
        ]:
            fig, ax = plt.subplots(1, 1, figsize=_FIG_WIDE, constrained_layout=True)
            ax.plot(r['se_t'],   se_c, '-',  color=METHOD_COLOR['SE'], lw=2.0, label='SE')
            ax.plot(r['qcle_t'], qc_c, '--', color=METHOD_COLOR['QCLE'], lw=1.6, label='QCLE')
            ax.plot(r['pbme_t'], pb_c, '-.', color=METHOD_COLOR['PBME'], lw=1.4, label='PBME')
            ax.axhline(0, color='k', lw=0.4, alpha=0.5)
            ax.legend()
            ax.set_xlabel('Time [a.u.]')
            ax.set_ylabel(ylabel)
            ax.set_title(rf'{title_quantity},  $P_0 = {P0:g}$ — Tully DAC')
            out = f"{stem}_P0_{int(P0):06.1f}_{suffix}{ext}"
            fig.savefig(out, bbox_inches='tight');  plt.close(fig)
            print(f"  -> {out}")


# ================================================================
#  Main
# ================================================================
# Item 2: include P0 = 75
ALL_P0       = [5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 75.0, 100.0]
COHERENCE_P0 = [10.0, 30.0, 50.0]


def _parse_args(argv):
    """Tiny CLI parser: --p0 X, --plot, --outdir D."""
    p0  = None
    plot_only = False
    outdir = None
    it = iter(argv[1:])
    for a in it:
        if a == '--p0':
            p0 = float(next(it))
        elif a == '--plot':
            plot_only = True
        elif a == '--outdir':
            outdir = next(it)
        elif a in ('-h', '--help'):
            print(__doc__);  sys.exit(0)
    return dict(p0=p0, plot_only=plot_only, outdir=outdir)


def main(argv=None):
    if argv is None:
        argv = sys.argv

    args = _parse_args(argv)

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    os.environ.setdefault("QCLE_FFT_WORKERS", "8")

    if args['outdir']:
        out_dir = args['outdir']
    else:
        out_dir = 'sweep_results'
    os.makedirs(out_dir, exist_ok=True)

    print(f"{'='*72}")
    print(f"  Tully DAC SE/QCLE/PBME sweep")
    print(f"  P0 values     : {ALL_P0}")
    print(f"  PBME mode     : focused MMST (γ = 1/2)")
    print(f"  PBME n_traj   : {N_TRAJ_DEFAULT}")
    print(f"  output        : {out_dir}")
    print(f"{'='*72}\n")

    if not args['plot_only']:
        if args['p0'] is not None:
            try:
                run_and_save(args['p0'], out_dir)
            except Exception as e:
                print(f"  [ERROR] P0={args['p0']}: {e}")
                import traceback;  traceback.print_exc()
        else:
            for P0 in ALL_P0:
                try:
                    run_and_save(P0, out_dir)
                except Exception as e:
                    print(f"  [ERROR] P0={P0}: {e}")
                    import traceback;  traceback.print_exc()

    runs = load_sweep(out_dir)
    if not runs:
        print("  [warn] no NPZs found, nothing to plot")
        return

    print(f"\n{'='*72}")
    print(f"  Rendering plots ({len(runs)} P0 values)")
    print(f"{'='*72}")

    # Asymptotic (item 1, 7)
    plot_population_transfer_absolute(runs,
        os.path.join(out_dir, 'population_transfer_absolute.png'))
    plot_population_transfer_relative(runs,
        os.path.join(out_dir, 'population_transfer_relative.png'))

    # Asymptotic-ratios summary (point-wise, both ρ₀₀ and ρ₁₁, plus trace)
    plot_asymptotic_ratios(runs,
        os.path.join(out_dir, 'asymptotic_ratios.png'))

    # Channel-resolved T/R — momentum projection summary (asymptotic vs P₀)
    plot_transmission_reflection(runs,
        os.path.join(out_dir, 'transmission_reflection_momentum.png'))

    # Channel-resolved T/R — spatial projection summary (asymptotic vs P₀)
    plot_transmission_reflection_spatial(runs,
        os.path.join(out_dir, 'transmission_reflection_spatial.png'))

    # Channel-resolved T/R — time-resolved per-P₀ panels (both projections)
    # Writes one figure per P₀ into out_dir.
    plot_transmission_reflection_dynamics(runs, out_dir)

    # Dynamics: full curves
    plot_population_dynamics(runs,
        os.path.join(out_dir, 'population_dynamics_absolute.png'))
    plot_population_dynamics_relative(runs,
        os.path.join(out_dir, 'population_dynamics_rescaled.png'))

    # Dynamics: differences method − SE during dynamics (item 6, 7)
    plot_dynamics_difference_absolute(runs,
        os.path.join(out_dir, 'dynamics_difference_absolute.png'))
    plot_dynamics_difference_relative(runs,
        os.path.join(out_dir, 'dynamics_difference_relative.png'))

    # Coherence
    plot_coherence(runs, COHERENCE_P0,
        os.path.join(out_dir, 'coherence.png'))


if __name__ == '__main__':
    main()
