"""
qcle_vs_pbme.config
=======================
Single source of truth for:

  * Physical constants (MASS, HBAR, R0)
  * Wavepacket helpers  (sigR, sigP)
  * Grid factory        (grid_params) — adaptive QCLE / Wigner grid
  * Phase-space view windows (VIEW)
  * Publication styling: Wong palette, rcParams, figure sizes
  * Shared save helper (save_pub)
  * Density-plot alpha (DENSITY_ALPHA)

Important correction
--------------------
The QCLE grid must contain both positive and negative momentum sectors and
must leave enough R-space for the reflected branch.  The earlier package grid
used P_min = max(-30, P0 - 8 sigma_P), which becomes strictly positive for
P0 = 20, 40, 100 and therefore removes the reflected P < 0 channel.  This
module uses an adaptive box based on the propagated packet width and on a
conservative Tully-DAC momentum bound.
"""

from __future__ import annotations

from typing import Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Physical constants  (atomic units)
# ──────────────────────────────────────────────────────────────────────────────
MASS: float = 2000.0
HBAR: float = 1.0
R0:   float = -15.0          # initial wavepacket centre (a.u.)
PBME_N_TRAJ_DEFAULT: int = 80_000

# ──────────────────────────────────────────────────────────────────────────────
# Wavepacket width helpers (Tully DAC convention: σ_R = ħ/(2·P₀/20))
# ──────────────────────────────────────────────────────────────────────────────
def sigR(P0: float) -> float:
    """Position width σ_R(0) of the initial Gaussian wavepacket."""
    return HBAR / (2.0 * P0 / 20.0)


def sigP(P0: float) -> float:
    """Momentum width σ_P(0) of the initial Gaussian wavepacket."""
    return P0 / 20.0


# ──────────────────────────────────────────────────────────────────────────────
# Phase-space grid factory
# ──────────────────────────────────────────────────────────────────────────────
def _round_up_to_multiple(n: int, m: int = 32) -> int:
    return int(((int(n) + m - 1) // m) * m)


def grid_params(
    P0: float,
    t_final: float | None = None,
    *,
    dR_factor: float | None = None,
    dP_factor: float | None = None,
) -> Tuple[float, float, int, float, float, int]:
    """
    Return ``(Rmin, Rmax, nR, Pmin, Pmax, nP)`` for the shared QCLE/Wigner grid.

    The grid is intentionally wider than the old package grid.

    * The momentum interval includes both the transmitted positive branch and
      the reflected negative branch.
    * The R interval includes the initial packet, transmitted packet, and the
      reflected branch with a spread estimate at ``t_final``.
    * The resolution is anchored to the initial packet widths, not to the final
      cloud width.

    Parameters
    ----------
    P0
        Initial carrier momentum.
    t_final
        Final propagation time.  If omitted, the package comparison convention
        ``2 * MASS * abs(R0) / P0`` is used, i.e. the second saved time in the
        driver.
    dR_factor, dP_factor
        Optional points-per-initial-width controls.  Defaults are stricter at
        low momentum because the packet is broader and evolves longer.
    """
    P0 = float(P0)
    if P0 <= 0.0:
        raise ValueError("P0 must be positive.")

    sR = sigR(P0)
    sP = sigP(P0)
    v = P0 / MASS

    if t_final is None:
        t_final = 2.0 * MASS * abs(R0) / P0
    t_final = float(t_final)

    refine_lowP = P0 <= 10.0
    if dR_factor is None:
        dR_factor = 6.0 if refine_lowP else 3.0
    if dP_factor is None:
        dP_factor = 8.0 if refine_lowP else 4.0

    # Free-packet spreading estimate in R.  This is only used to set a safe box.
    t_spread = 2.0 * MASS * sR**2 / HBAR
    sR_t = sR * np.sqrt(1.0 + (t_final / t_spread) ** 2)

    # Approximate locations of the transmitted and reflected packets at t_final.
    # Transmitted: R0 + v t.  Reflected after crossing: |R0| - v t.
    R_tx_center = R0 + v * t_final
    R_refl_center = abs(R0) - v * t_final

    Rmin_target = min(R0 - 7.0 * sR, R_refl_center - 7.0 * sR_t)
    Rmax_target = max(R0 + 7.0 * sR, R_tx_center + 7.0 * sR_t, 22.0)

    Rmin = float(np.floor(Rmin_target / 2.0) * 2.0)
    Rmax = float(np.ceil(Rmax_target / 2.0) * 2.0)

    # DAC-specific conservative momentum support.  GAP_MAX = 0.05 is the
    # asymptotic upper diabatic offset; the pad covers the initial packet tail.
    GAP_MAX = 0.05
    P_state_max = np.sqrt(P0**2 + 2.0 * MASS * GAP_MAX)
    P_pad = max(8.0 * sP, 5.0)
    Pmin = float(min(-P_state_max - P_pad, P0 - 8.0 * sP))
    Pmax = float(max( P_state_max + P_pad, P0 + 8.0 * sP))

    nR_min = int(np.ceil((Rmax - Rmin) / max(sR / dR_factor, 1e-12)))
    nP_min = int(np.ceil((Pmax - Pmin) / max(sP / dP_factor, 1e-12)))

    nR_cap = 4096 if refine_lowP else 2048
    nP_cap = 1024 if refine_lowP else 768

    nR = min(nR_cap, max(512, _round_up_to_multiple(nR_min)))
    nP = min(nP_cap, max(384, _round_up_to_multiple(nP_min)))

    return Rmin, Rmax, nR, Pmin, Pmax, nP


# ──────────────────────────────────────────────────────────────────────────────
# Per-P₀ phase-space view windows   {P0: [win_t1, win_t2]}
# Each win = (Rmin, Rmax, Pmin, Pmax) for the zoomed density panel.
# These remain zoom windows only; they are not the computational grid.
# ──────────────────────────────────────────────────────────────────────────────
VIEW: dict = {
    20:  [(-8,  8,  12.5, 32.5), ( 6, 22,  7.5, 27.5)],
    40:  [(-7,  7,  32,   48  ), ( 9, 21, 32,   48  )],
    100: [(-2.5,2.5,85,  115  ), (12.5,17.5,85, 115 )],
}

# ──────────────────────────────────────────────────────────────────────────────
# Density-plot transparency
# ──────────────────────────────────────────────────────────────────────────────
DENSITY_ALPHA: float = 0.78

# ──────────────────────────────────────────────────────────────────────────────
# Wong colour-blind safe palette  (Nat. Methods 8, 441, 2011)
# ──────────────────────────────────────────────────────────────────────────────
_PALETTE: dict = {
    "black":      "#000000",
    "blue":       "#0072B2",
    "vermillion": "#D55E00",
    "green":      "#009E73",
    "orange":     "#E69F00",
    "purple":     "#CC79A7",
    "skyblue":    "#56B4E9",
    "yellow":     "#F0E442",
}

METHOD_COLOR: dict = {
    "SE":      _PALETTE["black"],
    "QCLE":    _PALETTE["blue"],
    "PBME":    _PALETTE["vermillion"],
    "GP-PBME": _PALETTE["green"],
}
METHOD_LS: dict = {"SE": "-",  "QCLE": "--", "PBME": "-.", "GP-PBME": ":"}
METHOD_MK: dict = {"SE": "o",  "QCLE": "s",  "PBME": "^",  "GP-PBME": "D"}

# ──────────────────────────────────────────────────────────────────────────────
# Figure mode and rcParams
# ──────────────────────────────────────────────────────────────────────────────
FIG_MODE: str = "journal"   # "journal" | "talk"


def apply_rcparams(mode: str = "journal") -> None:
    """Apply publication-quality rcParams."""
    base: dict = {
        "axes.linewidth":        0.9,
        "axes.axisbelow":        True,
        "xtick.direction":       "in",    "ytick.direction":       "in",
        "xtick.top":             True,    "ytick.right":           True,
        "xtick.minor.visible":   True,    "ytick.minor.visible":   True,
        "xtick.major.width":     0.9,     "ytick.major.width":     0.9,
        "xtick.minor.width":     0.6,     "ytick.minor.width":     0.6,
        "xtick.major.size":      4.0,     "ytick.major.size":      4.0,
        "xtick.minor.size":      2.2,     "ytick.minor.size":      2.2,
        "xtick.major.pad":       3.5,     "ytick.major.pad":       3.5,
        "legend.frameon":        False,
        "legend.handlelength":   1.8,     "legend.handletextpad":  0.5,
        "legend.columnspacing":  1.2,     "legend.labelspacing":   0.3,
        "lines.linewidth":       1.6,     "lines.markersize":      4.5,
        "lines.markeredgewidth": 0.0,
        "errorbar.capsize":      2.5,
        "mathtext.fontset":      "cm",    "mathtext.default":      "regular",
        "savefig.dpi":           300,     "savefig.bbox":          "tight",
        "savefig.pad_inches":    0.05,
        "figure.dpi":            120,     "figure.facecolor":      "white",
        "axes.prop_cycle": matplotlib.cycler(color=[
            _PALETTE["black"],    _PALETTE["blue"],     _PALETTE["vermillion"],
            _PALETTE["green"],    _PALETTE["orange"],   _PALETTE["purple"],
            _PALETTE["skyblue"],  _PALETTE["yellow"],
        ]),
    }
    if mode == "talk":
        base.update({
            "font.family":        "sans-serif",
            "font.sans-serif":    ["Helvetica", "Arial", "Liberation Sans",
                                   "DejaVu Sans"],
            "font.size":          15.0,   "axes.titlesize":    16.0,
            "axes.labelsize":     16.0,   "xtick.labelsize":   13.5,
            "ytick.labelsize":    13.5,   "legend.fontsize":   13.5,
            "figure.titlesize":   17.0,   "lines.linewidth":    2.1,
            "axes.linewidth":      1.1,   "xtick.major.width":  1.1,
            "ytick.major.width":   1.1,   "xtick.major.size":   5.0,
            "ytick.major.size":    5.0,
        })
    else:
        base.update({
            "font.family":   "serif",
            "font.serif":    ["Times New Roman", "Nimbus Roman",
                              "Liberation Serif", "DejaVu Serif", "STIXGeneral"],
            "font.size":          11.0,   "axes.titlesize":    12.0,
            "axes.labelsize":     12.0,   "xtick.labelsize":   10.5,
            "ytick.labelsize":    10.5,   "legend.fontsize":   10.5,
            "figure.titlesize":   13.0,
        })
    plt.rcParams.update(base)


apply_rcparams(FIG_MODE)

# ──────────────────────────────────────────────────────────────────────────────
# Journal-standard figure sizes  (inches, w × h)
# ──────────────────────────────────────────────────────────────────────────────
FIG_SINGLE_COL = (3.50, 2.80)
FIG_DOUBLE_COL = (7.00, 5.00)
FIG_WIDE       = (10.0, 4.20)
FIG_1x2        = (9.50, 4.20)
FIG_2x2        = (9.50, 7.00)
FIG_1x3        = (12.0, 4.20)
FIG_1x4        = (13.0, 3.80)
FIG_3x4        = (13.5, 9.50)
FIG_4x2        = (9.50, 11.0)
FIG_1x3_MARG   = (12.0, 7.0)


# ──────────────────────────────────────────────────────────────────────────────
# Save helper
# ──────────────────────────────────────────────────────────────────────────────
def save_pub(fig: "plt.Figure", stem: str) -> None:
    """Save *fig* as both a vector PDF and a 300-dpi PNG."""
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    fig.savefig(stem + ".png", dpi=300, bbox_inches="tight")
