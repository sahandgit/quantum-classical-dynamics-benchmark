"""
qcle_vs_pbme.visualization.populations
==========================================
Population dynamics and channel-resolved transmission / reflection
figures for the SE / QCLE / PBME comparison pipeline.

Public API
----------
plot_populations(P0, se_t, se_d, qcle_t, qcle_d, pbme_t, pbme_d,
                 t_saves, out_dir)
    Diabatic population ρ_{λλ}(t), ρ_{λ'λ'}(t) for all three methods.

plot_tr_dynamics(P0, se_t, se_tr, qcle_t, qcle_tr, pbme_t, pbme_tr,
                 t_saves, out_dir)
    Time-resolved T_λ(t), R_λ(t) via both momentum and spatial
    projections (4 rows × 2 cols layout).
"""

from __future__ import annotations

import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from ..config import (
    METHOD_COLOR, METHOD_LS,
    FIG_WIDE, FIG_4x2,
    save_pub,
)


# ──────────────────────────────────────────────────────────────────────────────
# Diabatic population dynamics
# ──────────────────────────────────────────────────────────────────────────────

def plot_populations(
    P0:      float,
    se_t:    NDArray,
    se_d:    NDArray,
    qcle_t:  NDArray,
    qcle_d:  NDArray,
    pbme_t:  NDArray,
    pbme_d:  NDArray,
    t_saves: list,
    out_dir: str,
) -> str:
    """
    Diabatic population ρ_{λλ}(t) and ρ_{λ'λ'}(t) for SE / QCLE / PBME.

    The active (lower) diabatic state is shown with a full-weight line;
    the excited state with 60 % weight so the signal-of-interest remains
    visually dominant.  Vertical dotted lines mark the snapshot times
    used by the phase-space figures.

    Parameters
    ----------
    P0           : carrier momentum label for the figure title
    se_t, se_d   : time array (n_t,) and population array (n_t, 2) for SE
    qcle_t, ...  : same for QCLE
    pbme_t, ...  : same for PBME
    t_saves      : snapshot times → vertical markers
    out_dir      : output directory

    Returns
    -------
    Path to the PNG file.
    """
    fig, ax = plt.subplots(figsize=FIG_WIDE)
    series = [
        ("SE",   se_t,   se_d),
        ("QCLE", qcle_t, qcle_d),
        ("PBME", pbme_t, pbme_d),
    ]
    for lbl, t, d in series:
        c  = METHOD_COLOR[lbl]
        ls = METHOD_LS[lbl]
        lw = plt.rcParams["lines.linewidth"]
        ax.plot(t, d[:, 0], ls, color=c, lw=lw,
                label=rf"{lbl},  $\rho_{{\lambda\lambda}}$")
        ax.plot(t, d[:, 1], ls, color=c, lw=lw * 0.6, alpha=0.65,
                label=rf"{lbl},  $\rho_{{\lambda^{{\prime}}\lambda^{{\prime}}}}$")
    for tv in t_saves:
        ax.axvline(tv, color="0.4", lw=0.6, alpha=0.5, ls=":")
    ax.set_xlabel(r"Time  [a.u.]")
    ax.set_ylabel(r"$\rho_{\lambda\lambda},\ \rho_{\lambda^{\prime}\lambda^{\prime}}$")
    ax.set_ylim(-0.08, 1.12)
    ax.set_title(rf"Diabatic populations — Tully DAC,  $P_0={int(P0)}$")
    ax.legend(ncol=3, loc="best")
    stem = os.path.join(out_dir, f"se_qcle_pbme_P0{int(P0):03d}_populations")
    save_pub(fig, stem); plt.close(fig)
    print(f"  -> {stem}.{{pdf,png}}")
    return stem + ".png"


# ──────────────────────────────────────────────────────────────────────────────
# Time-resolved channel-resolved T/R
# ──────────────────────────────────────────────────────────────────────────────

def plot_tr_dynamics(
    P0:      float,
    se_t:    NDArray,
    se_tr:   NDArray,
    qcle_t:  NDArray,
    qcle_tr: NDArray,
    pbme_t:  NDArray,
    pbme_tr: NDArray,
    t_saves: list,
    out_dir: str,
) -> str:
    """
    Time-resolved channel-resolved T_λ(t), R_λ(t) for SE / QCLE / PBME.

    Layout: 4 rows × 2 cols.
      Rows: T_0, T_1, R_0, R_1   (λ = initial diabat 0; λ' = upper diabat 1)
      Cols: momentum projection (P > 0 vs P < 0)
            spatial  projection (R > R_c vs R < R_c,  R_c = 3·σ_R(0))

    All four channels sum to 1 by construction.  The two projections agree
    at t → ∞ once the wavepacket has cleared the seam; disagreement at
    intermediate times is physically informative (spatial = "where is the
    wavepacket now"; momentum = "which way is it moving").

    Parameters
    ----------
    se_tr, qcle_tr, pbme_tr : NDArray of shape (n_steps, 8)
        T/R columns: [T0_P, T1_P, R0_P, R1_P, T0_R, T1_R, R0_R, R1_R]

    Returns
    -------
    Path to the PNG file.
    """
    panels = [
        # (row_idx, ch_P, ch_R, ylabel, title_suffix)
        (0, 0, 4, r"$T_0$",  r"transmitted on diabat 0"),
        (1, 1, 5, r"$T_1$",  r"transmitted on diabat 1"),
        (2, 2, 6, r"$R_0$",  r"reflected on diabat 0"),
        (3, 3, 7, r"$R_1$",  r"reflected on diabat 1"),
    ]
    fig, axes = plt.subplots(4, 2, figsize=FIG_4x2,
                             constrained_layout=True, sharex=True)
    methods = [
        ("SE",   se_t,   se_tr),
        ("QCLE", qcle_t, qcle_tr),
        ("PBME", pbme_t, pbme_tr),
    ]

    for row, ch_P, ch_R, ylabel, title_suffix in panels:
        for col, (ch, proj_label) in enumerate([
            (ch_P, r"momentum  ($P>0$ vs $P<0$)"),
            (ch_R, r"spatial  ($R>R_c$ vs $R<R_c$)"),
        ]):
            ax = axes[row, col]
            for lbl, t, tr in methods:
                ax.plot(t, tr[:, ch],
                        color=METHOD_COLOR[lbl],
                        ls=METHOD_LS[lbl],
                        lw=plt.rcParams["lines.linewidth"], label=lbl)
            for tv in t_saves:
                ax.axvline(tv, color="0.4", lw=0.6, alpha=0.5, ls=":")
            ax.axhline(0, color="0.5", lw=0.4)
            ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(f"{proj_label}\n{title_suffix}")
            else:
                ax.set_title(title_suffix)
            if row == 3:
                ax.set_xlabel(r"Time  [a.u.]")
            if (row, col) == (0, 0):
                ax.legend(loc="best")

    fig.suptitle(rf"Channel-resolved T\&R,  $P_0={int(P0)}$")
    stem = os.path.join(out_dir,
                        f"se_qcle_pbme_P0{int(P0):03d}_transmission_reflection")
    save_pub(fig, stem); plt.close(fig)
    print(f"  -> {stem}.{{pdf,png}}")
    return stem + ".png"
