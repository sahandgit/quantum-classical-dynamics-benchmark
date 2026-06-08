"""
qcle_vs_pbme.visualization.phasespace
=========================================
Publication-quality phase-space density panels for SE / QCLE / PBME.

Separated 1×3 figures use an embedded-marginal layout for each method:

    [P-marginal] [main 2D panel] [colorbar]
    [  blank   ] [R-marginal   ] [ blank  ]

Design goals of this version
----------------------------
1. All three main 2D panels have identical sizes.
2. The colorbar sits in its own dedicated axis and never shrinks the main panel.
3. The P-axis label and P tick numbers live on the far-left side of the
   left marginal, not between the marginal and the main 2D panel.
4. The x-axis numbers of the left marginal are hidden, because those numbers
   are not essential and they visually collide with the lower marginal.
5. The R- and P-ranges remain visible and readable.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray

from ..config import (
    DENSITY_ALPHA,
    METHOD_COLOR,
    FIG_3x4,
    FIG_1x3_MARG,
    VIEW,
    save_pub,
)


# ──────────────────────────────────────────────────────────────────────────────
# Diabatic → adiabatic + trace/coherence decomposition
# ──────────────────────────────────────────────────────────────────────────────

def to_adiabatic(
    A: NDArray,
    C: NDArray,
    bR: NDArray,
    bI: NDArray,
    model,
    Rg: NDArray,
) -> Tuple[NDArray, NDArray, NDArray, NDArray]:
    """Return (total_trace, coherence_magnitude, Wigner_adiab_0, Wigner_adiab_1)."""
    U = model.adiabatic_states(Rg)
    u00 = U[:, 0, 0, None]
    u10 = U[:, 1, 0, None]
    u01 = U[:, 0, 1, None]
    u11 = U[:, 1, 1, None]

    Aad = u00 * u00 * A + 2 * u00 * u10 * bR + u10 * u10 * C
    Cad = u01 * u01 * A + 2 * u01 * u11 * bR + u11 * u11 * C
    re01 = u00 * u01 * A + (u00 * u11 + u10 * u01) * bR + u10 * u11 * C
    im01 = (u00 * u11 - u10 * u01) * bI
    coh2 = np.maximum(re01**2 + im01**2, 0.0)
    return A + C, np.sqrt(coh2), Aad, Cad


def _trapz(arr: NDArray, x: NDArray, axis: int) -> NDArray:
    fn = getattr(np, "trapezoid", None) or np.trapz
    return fn(arr, x, axis=axis)


def _draw_embedded_marginals(
    ax_r: "plt.Axes",
    ax_p: "plt.Axes",
    Rv: NDArray,
    Pv: NDArray,
    fl: NDArray,
    color: str,
    lw: float = 1.35,
    alpha_fill: float = 0.22,
) -> None:
    """
    Draw the embedded marginals around the main 2D panel.

    ax_r : bottom axis for the R-marginal ∫ρ_W dP
    ax_p : left axis for the P-marginal   ∫ρ_W dR plotted horizontally vs P
    """
    r_marg = _trapz(fl, Pv, axis=1)
    p_marg = _trapz(fl, Rv, axis=0)

    # ── Bottom R-marginal ───────────────────────────────────────────────
    ax_r.plot(Rv, r_marg, color=color, lw=lw)
    ax_r.fill_between(Rv, 0.0, np.where(r_marg >= 0.0, r_marg, 0.0),
                      color=color, alpha=alpha_fill)
    ax_r.fill_between(Rv, 0.0, np.where(r_marg < 0.0, r_marg, 0.0),
                      color=color, alpha=alpha_fill * 1.6,
                      hatch="//", edgecolor=color, linewidth=0.0)
    ax_r.axhline(0.0, color="k", lw=0.45, alpha=0.5)
    ax_r.set_xlabel(r"$R$  [a.u.]")
    ax_r.set_ylabel(r"$\int\! \rho_W\, dP$", fontsize="small", labelpad=2)
    ax_r.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_r.yaxis.set_major_locator(MaxNLocator(nbins=4))

    # ── Left P-marginal, vertical orientation ───────────────────────────
    ax_p.plot(p_marg, Pv, color=color, lw=lw)
    ax_p.fill_betweenx(Pv, 0.0, np.where(p_marg >= 0.0, p_marg, 0.0),
                       color=color, alpha=alpha_fill)
    ax_p.fill_betweenx(Pv, 0.0, np.where(p_marg < 0.0, p_marg, 0.0),
                       color=color, alpha=alpha_fill * 1.6,
                       hatch="//", edgecolor=color, linewidth=0.0)
    ax_p.axvline(0.0, color="k", lw=0.45, alpha=0.5)

    # The P axis belongs on the FAR LEFT of the left marginal.
    # This removes the collision between the main-panel P axis and the side profile.
    ax_p.set_ylabel(r"$P$  [a.u.]", labelpad=4)
    ax_p.tick_params(axis="y", labelleft=True, left=True, pad=2)
    ax_p.yaxis.set_major_locator(MaxNLocator(nbins=5))

    # The side marginal amplitude is only a profile scale.  Its numerical
    # x tick labels caused the collisions seen in the user's figure, so they
    # are deliberately suppressed while the formula label is kept at the top.
    ax_p.set_xlabel(r"$\int\! \rho_W\, dR$", fontsize="small", labelpad=3)
    ax_p.xaxis.set_label_position("top")
    ax_p.set_xticks([])
    ax_p.tick_params(axis="x", labeltop=False, top=False,
                     labelbottom=False, bottom=False)


# ──────────────────────────────────────────────────────────────────────────────
# Branch-sensitive projection diagnostics
# ──────────────────────────────────────────────────────────────────────────────

def _safe_smooth_2d(W: NDArray, sigma: float = 2.0) -> NDArray:
    """Gaussian smooth if SciPy is available; otherwise return the input."""
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(W, sigma=sigma)
    except Exception:
        return W


def _weighted_geometry(
    Rv: NDArray,
    Pv: NDArray,
    fl: NDArray,
) -> Tuple[float, float, float, float, NDArray, NDArray]:
    """
    Weighted phase-space geometry using |fl| as the geometry weight.

    Returns Rbar, Pbar, sigma_R, sigma_P, RR, PP.
    """
    RR, PP = np.meshgrid(Rv, Pv, indexing="ij")
    W = np.abs(np.asarray(fl, dtype=float))
    W = np.where(np.isfinite(W), W, 0.0)
    wsum = float(W.sum())

    if wsum <= 0.0:
        Rbar = float(0.5 * (Rv[0] + Rv[-1]))
        Pbar = float(0.5 * (Pv[0] + Pv[-1]))
        sigR = max(float(np.std(Rv)), 1e-12)
        sigP = max(float(np.std(Pv)), 1e-12)
        return Rbar, Pbar, sigR, sigP, RR, PP

    Wn = W / wsum
    Rbar = float(np.sum(Wn * RR))
    Pbar = float(np.sum(Wn * PP))
    sigR = float(np.sqrt(max(np.sum(Wn * (RR - Rbar) ** 2), 1e-18)))
    sigP = float(np.sqrt(max(np.sum(Wn * (PP - Pbar) ** 2), 1e-18)))
    return Rbar, Pbar, sigR, sigP, RR, PP


def _pca_axes_scaled(
    Rv: NDArray,
    Pv: NDArray,
    fl: NDArray,
) -> Tuple[float, float, float, float, NDArray]:
    """
    PCA axes in scaled coordinates u=(R-Rbar)/sigma_R, v=(P-Pbar)/sigma_P.
    """
    Rbar, Pbar, sigR, sigP, RR, PP = _weighted_geometry(Rv, Pv, fl)
    W = np.abs(np.asarray(fl, dtype=float))
    W = np.where(np.isfinite(W), W, 0.0)
    wsum = float(W.sum())
    if wsum <= 0.0:
        return Rbar, Pbar, sigR, sigP, np.eye(2)

    Wn = W / wsum
    u = (RR - Rbar) / sigR
    v = (PP - Pbar) / sigP
    C = np.array([
        [float(np.sum(Wn * u * u)), float(np.sum(Wn * u * v))],
        [float(np.sum(Wn * u * v)), float(np.sum(Wn * v * v))],
    ])
    evals, evecs = np.linalg.eigh(C)
    order = np.argsort(evals)[::-1]
    evecs = evecs[:, order]

    for j in range(2):
        if evecs[0, j] < 0.0:
            evecs[:, j] *= -1.0

    return Rbar, Pbar, sigR, sigP, evecs


def _detect_two_branch_peaks(
    Rv: NDArray,
    Pv: NDArray,
    fl: NDArray,
    *,
    smooth_sigma: float = 2.0,
    min_scaled_separation: float = 0.75,
    min_peak_ratio: float = 0.18,
    max_valley_ratio: float = 0.88,
) -> Tuple[bool, NDArray, Tuple[float, float], Tuple[float, float]]:
    """
    Detect two separated maxima in |fl|.

    Returns
    -------
    found : bool
        True only if there are two sufficiently separated maxima with a visible
        depression between them.
    e : ndarray shape (2,)
        Branch-separation direction in scaled coordinates.
    peak_a, peak_b : tuple
        Physical peak coordinates (R, P).

    This deliberately avoids drawing a misleading dashed line for a single
    elongated packet.  If the two-peak test fails, no branch line is drawn.
    """
    W0 = np.abs(np.asarray(fl, dtype=float))
    W0 = np.where(np.isfinite(W0), W0, 0.0)
    if float(W0.max()) <= 0.0:
        return False, np.array([1.0, 0.0]), (np.nan, np.nan), (np.nan, np.nan)

    W = _safe_smooth_2d(W0, sigma=smooth_sigma)
    Rbar, Pbar, sigR, sigP, RR, PP = _weighted_geometry(Rv, Pv, W)

    i1 = np.unravel_index(int(np.argmax(W)), W.shape)
    R1, P1 = float(RR[i1]), float(PP[i1])
    h1 = float(W[i1])

    dist = np.sqrt(((RR - R1) / sigR) ** 2 + ((PP - P1) / sigP) ** 2)
    Wmasked = W.copy()
    Wmasked[dist < min_scaled_separation] = -np.inf

    if not np.isfinite(Wmasked).any():
        return False, np.array([1.0, 0.0]), (R1, P1), (np.nan, np.nan)

    i2 = np.unravel_index(int(np.argmax(Wmasked)), Wmasked.shape)
    R2, P2 = float(RR[i2]), float(PP[i2])
    h2 = float(W[i2])

    if h2 < min_peak_ratio * h1:
        return False, np.array([1.0, 0.0]), (R1, P1), (R2, P2)

    # Valley test along the line segment between the two candidate maxima.
    nline = 80
    rs = np.linspace(R1, R2, nline)
    ps = np.linspace(P1, P2, nline)
    ir = np.clip(np.searchsorted(Rv, rs), 1, len(Rv) - 1)
    ip = np.clip(np.searchsorted(Pv, ps), 1, len(Pv) - 1)
    ir = np.where(np.abs(Rv[ir] - rs) < np.abs(Rv[ir - 1] - rs), ir, ir - 1)
    ip = np.where(np.abs(Pv[ip] - ps) < np.abs(Pv[ip - 1] - ps), ip, ip - 1)
    vals = W[ir, ip]

    if vals.size > 10:
        valley = float(np.min(vals[5:-5]))
    else:
        valley = float(np.min(vals))

    if valley > max_valley_ratio * min(h1, h2):
        return False, np.array([1.0, 0.0]), (R1, P1), (R2, P2)

    du = (R2 - R1) / sigR
    dv = (P2 - P1) / sigP
    norm = float(np.sqrt(du * du + dv * dv))
    if norm <= 1e-14:
        return False, np.array([1.0, 0.0]), (R1, P1), (R2, P2)

    e = np.array([du / norm, dv / norm], dtype=float)
    if e[0] < 0.0:
        e *= -1.0

    return True, e, (R1, P1), (R2, P2)


def _moving_average(y: NDArray, width: int = 7) -> NDArray:
    y = np.asarray(y, dtype=float)
    if width <= 1 or y.size < width:
        return y.copy()
    if width % 2 == 0:
        width += 1
    pad = width // 2
    yp = np.pad(y, pad_width=pad, mode="edge")
    ker = np.ones(width, dtype=float) / float(width)
    return np.convolve(yp, ker, mode="valid")


def _rotated_profile(
    Rv: NDArray,
    Pv: NDArray,
    fl: NDArray,
    Rbar: float,
    Pbar: float,
    sigR: float,
    sigP: float,
    e: NDArray,
    *,
    nbins: int = 180,
    use_abs: bool = True,
) -> Tuple[NDArray, NDArray]:
    """
    Approximate m(s)=∫rho(s,eta)deta from gridded phase-space data.

    The histogram weights include dR*dP and are divided by ds, so the curve is
    a branch-coordinate marginal, not a purely normalized plotting profile.
    """
    RR, PP = np.meshgrid(Rv, Pv, indexing="ij")
    s = e[0] * (RR - Rbar) / sigR + e[1] * (PP - Pbar) / sigP

    weights = np.abs(fl) if use_abs else fl
    weights = np.where(np.isfinite(weights), weights, 0.0)

    dR = float(np.mean(np.diff(Rv))) if len(Rv) > 1 else 1.0
    dP = float(np.mean(np.diff(Pv))) if len(Pv) > 1 else 1.0
    weights = weights * dR * dP

    s_flat = s.ravel()
    w_flat = weights.ravel()
    finite = np.isfinite(s_flat) & np.isfinite(w_flat)
    s_flat = s_flat[finite]
    w_flat = w_flat[finite]

    if s_flat.size == 0:
        return np.linspace(-1.0, 1.0, nbins), np.zeros(nbins)

    smin = float(np.percentile(s_flat, 0.5))
    smax = float(np.percentile(s_flat, 99.5))
    if not np.isfinite(smin) or not np.isfinite(smax) or smax <= smin:
        smin, smax = float(s_flat.min()), float(s_flat.max())
    if smax <= smin:
        smin, smax = -1.0, 1.0

    edges = np.linspace(smin, smax, nbins + 1)
    prof, _ = np.histogram(s_flat, bins=edges, weights=w_flat)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ds = float(edges[1] - edges[0])
    if ds > 0.0:
        prof = prof / ds

    return centers, prof


def _branch_score(s: NDArray, prof: NDArray) -> float:
    """Bimodality score used only when no reliable two-peak pair is detected."""
    y = np.asarray(prof, dtype=float)
    if y.size < 9 or np.nanmax(y) <= 0.0:
        return 0.0
    ys = _moving_average(y, width=9)
    ymax = float(np.max(ys))
    if ymax <= 0.0:
        return 0.0

    loc = np.where((ys[1:-1] > ys[:-2]) & (ys[1:-1] >= ys[2:]))[0] + 1
    if loc.size < 2:
        return 0.0

    order = loc[np.argsort(ys[loc])[::-1]]
    n = ys.size
    best = 0.0
    for a_i in range(min(order.size, 8)):
        for b_i in range(a_i + 1, min(order.size, 10)):
            i = int(order[a_i])
            j = int(order[b_i])
            if abs(i - j) < max(4, n // 25):
                continue
            lo, hi = sorted((i, j))
            valley = float(np.min(ys[lo:hi + 1]))
            hsmall = float(min(ys[i], ys[j]))
            sep = abs(float(s[i] - s[j])) / max(float(s[-1] - s[0]), 1e-12)
            contrast = max(hsmall - valley, 0.0) / ymax
            best = max(best, contrast * sep)
    return best


def _choose_projection_axis(
    Rv: NDArray,
    Pv: NDArray,
    fl: NDArray,
) -> Tuple[NDArray, float, float, float, float, bool, Tuple[float, float], Tuple[float, float]]:
    """
    Choose a projection axis for branch visualization.

    Priority:
      1. use the line connecting two detected peaks in |rho|;
      2. otherwise use the PCA direction whose |rho| marginal is more bimodal.

    The returned boolean says whether the axis comes from two reliable peaks.
    """
    Rbar, Pbar, sigR, sigP, evecs = _pca_axes_scaled(Rv, Pv, fl)
    found, e_peak, peak_a, peak_b = _detect_two_branch_peaks(Rv, Pv, fl)

    if found:
        return e_peak, Rbar, Pbar, sigR, sigP, True, peak_a, peak_b

    s0, m0 = _rotated_profile(Rv, Pv, fl, Rbar, Pbar, sigR, sigP, evecs[:, 0], use_abs=True)
    s1, m1 = _rotated_profile(Rv, Pv, fl, Rbar, Pbar, sigR, sigP, evecs[:, 1], use_abs=True)
    e = evecs[:, 1] if _branch_score(s1, m1) > _branch_score(s0, m0) else evecs[:, 0]
    return e, Rbar, Pbar, sigR, sigP, False, peak_a, peak_b


def _draw_branch_segment(
    ax: "plt.Axes",
    found: bool,
    peak_a: Tuple[float, float],
    peak_b: Tuple[float, float],
    color: str,
) -> None:
    """
    Draw a dashed segment only when two reliable maxima were detected.

    This replaces the earlier infinite PCA line, which could be misleading for
    a single elongated packet.
    """
    if not found:
        return

    R1, P1 = peak_a
    R2, P2 = peak_b
    if not all(np.isfinite([R1, P1, R2, P2])):
        return

    ax.plot([R1, R2], [P1, P2], color=color, lw=1.6, ls="--", alpha=0.95)
    ax.plot([R1, R2], [P1, P2],
            linestyle="none", marker="o", ms=3.2,
            color=color, mec="white", mew=0.55)



# ──────────────────────────────────────────────────────────────────────────────
# Main plotting entry point
# ──────────────────────────────────────────────────────────────────────────────

def plot_phasespace(
    P0: float,
    solq,
    modq,
    Rtd: NDArray,
    se_sn: Dict,
    qcle_sn: Dict,
    pbme_sn: Dict,
    t_saves: list,
    out_dir: str,
) -> List[str]:
    """
    Generate all phase-space comparison figures.

    Produces
    --------
    1. Combined 3×4 figure (methods × {t1_diag, t1_off, t2_diag, t2_off}).
    2. Separated 1×3 figures with embedded left/bottom marginals and a fixed
       colorbar column for each method so the main panel sizes stay identical.
    """
    from ..dynamics.se import wigner_transform

    wins = VIEW.get(int(P0))
    Rg = solq.R
    Pg = solq.P
    Qtr = max(10.0, 5.0 * (1.0 / (2.0 * P0 / 20.0)))

    # ── Compute all fields ────────────────────────────────────────────────
    fld: Dict = {}
    for t in t_saves:
        _, psi = se_sn[t]
        A, C, bR, bI = wigner_transform(psi, Rtd, Rg, Pg, Qtr=Qtr)
        fld[("SE", t)] = to_adiabatic(A, C, bR, bI, modq, Rg)
        _, st = qcle_sn[t]
        fld[("QCLE", t)] = to_adiabatic(st.A, st.C, st.bR, st.bI, modq, Rg)
        _, Ap, Cp, bRp, bIp = pbme_sn[t]
        fld[("PBME", t)] = to_adiabatic(Ap, Cp, bRp, bIp, modq, Rg)

    meths = ["SE", "QCLE", "PBME"]

    # ── View masks and per-method colour scales ──────────────────────────
    view_masks: Dict = {}
    for cp, t in enumerate(t_saves[:2]):
        win = wins[cp] if wins else None
        Rm = (Rg >= win[0]) & (Rg <= win[1]) if win else np.ones(len(Rg), bool)
        Pm = (Pg >= win[2]) & (Pg <= win[3]) if win else np.ones(len(Pg), bool)
        view_masks[t] = (Rm, Pm)

    row_vmxT: Dict = {}
    row_vmxC: Dict = {}
    for meth in meths:
        vT, vC = [], []
        for t in t_saves:
            tr, coh, _, _ = fld[(meth, t)]
            Rm, Pm = view_masks[t]
            vT.append(np.max(np.abs(tr[np.ix_(Rm, Pm)])))
            vC.append(np.max(coh[np.ix_(Rm, Pm)]))
        row_vmxT[meth] = max(max(vT), 1e-12)
        row_vmxC[meth] = max(max(vC), 1e-12)

    outs: List[str] = []

    # ════════════════════════════════════════════════════════════════════════
    # Figure 1: combined 3×4 overview
    # ════════════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(3, 4, figsize=FIG_3x4, constrained_layout=True)

    for row, meth in enumerate(meths):
        vmxT = row_vmxT[meth]
        vmxC = row_vmxC[meth]
        for cp, t in enumerate(t_saves[:2]):
            tr, coh, _, _ = fld[(meth, t)]
            Rm, Pm = view_masks[t]
            if not (Rm.any() and Pm.any()):
                for s in range(2):
                    axes[row, cp * 2 + s].set_visible(False)
                continue
            Rv = Rg[Rm]
            Pv = Pg[Pm]
            RR, PP = np.meshgrid(Rv, Pv, indexing="xy")

            for sub, (fl, vm, vM, cm) in enumerate([
                (tr[np.ix_(Rm, Pm)], -vmxT, vmxT, "RdBu_r"),
                (coh[np.ix_(Rm, Pm)], 0.0, vmxC, "Reds"),
            ]):
                ax = axes[row, cp * 2 + sub]
                cf = ax.contourf(RR, PP, fl.T,
                                 levels=np.linspace(vm, vM, 51),
                                 cmap=cm, vmin=vm, vmax=vM,
                                 extend="both", alpha=DENSITY_ALPHA)
                if row == 2:
                    ax.set_xlabel(r"$R$  [a.u.]")
                else:
                    ax.tick_params(axis="x", labelbottom=False)
                if sub == 0 and cp == 0:
                    ax.set_ylabel(rf"$\mathbf{{{meth}}}$" + "\n" + r"$P$  [a.u.]")
                elif sub == 0:
                    ax.set_ylabel(r"$P$  [a.u.]")
                else:
                    ax.tick_params(axis="y", labelleft=False)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
                kind = r"Tr$\,\rho_W$" if sub == 0 else r"$|\rho_{\lambda\lambda^{\prime}}|$"
                ax.set_title(rf"{kind},  $t = {t:.0f}$  a.u.")
                cb = plt.colorbar(cf, ax=ax, fraction=0.046, pad=0.02)
                cb.ax.tick_params(labelsize=plt.rcParams["xtick.labelsize"] - 1)

    print("  [plot] Per-row absolute maxima (view window):")
    for m in meths:
        print(f"    {m:6s}  vmxT={row_vmxT[m]:.4f}  vmxC={row_vmxC[m]:.4f}")
    fig.suptitle(r"Phase-space density:  $\mathbf{SE}\ \ /\ \mathbf{QCLE}\ \ /\ \mathbf{PBME}$")
    stem = os.path.join(out_dir, f"se_qcle_pbme_P0{int(P0):03d}_phasespace")
    save_pub(fig, stem)
    plt.close(fig)
    print(f"  -> {stem}.{{pdf,png}}")
    outs.append(stem + ".png")

    # ════════════════════════════════════════════════════════════════════════
    # Figure 2: separated 1×3 panels with embedded marginals + fixed cbar
    # ════════════════════════════════════════════════════════════════════════
    KINDS = [
        ("tr", "RdBu_r", r"Tr$\,\rho_W$", "diag"),
        ("coh", "Reds", r"$|\rho_{\lambda\lambda^{\prime}}|$", "offdiag"),
    ]

    for t in t_saves[:2]:
        for which, cmap, latex, key_short in KINDS:
            fig = plt.figure(figsize=FIG_1x3_MARG)
            outer = GridSpec(1, 3, figure=fig, wspace=0.32)

            for col, meth in enumerate(meths):
                vmxT = row_vmxT[meth]
                vmxC = row_vmxC[meth]
                tr, coh, _, _ = fld[(meth, t)]
                Rm, Pm = view_masks[t]
                if not (Rm.any() and Pm.any()):
                    continue

                Rv = Rg[Rm]
                Pv = Pg[Pm]
                RR, PP = np.meshgrid(Rv, Pv, indexing="xy")

                if which == "tr":
                    fl = tr[np.ix_(Rm, Pm)]
                    vm = -vmxT
                    vM = vmxT
                else:
                    fl = coh[np.ix_(Rm, Pm)]
                    vm = 0.0
                    vM = vmxC

                # Fixed internal geometry ensures identical main-panel sizes.
                sg = outer[0, col].subgridspec(
                    2, 3,
                    width_ratios=[1.65, 4.00, 0.20],
                    height_ratios=[4.00, 1.25],
                    wspace=0.08,
                    hspace=0.12,
                )
                ax_p = fig.add_subplot(sg[0, 0])
                ax_main = fig.add_subplot(sg[0, 1], sharey=ax_p)
                cax = fig.add_subplot(sg[0, 2])
                ax_blank_left = fig.add_subplot(sg[1, 0])
                ax_r = fig.add_subplot(sg[1, 1], sharex=ax_main)
                ax_blank_right = fig.add_subplot(sg[1, 2])
                ax_blank_left.axis("off")
                ax_blank_right.axis("off")

                cf = ax_main.contourf(RR, PP, fl.T,
                                      levels=np.linspace(vm, vM, 51),
                                      cmap=cmap, vmin=vm, vmax=vM,
                                      extend="both", alpha=DENSITY_ALPHA)
                cb = fig.colorbar(cf, cax=cax)
                cb.locator = MaxNLocator(nbins=6)
                cb.update_ticks()
                cb.ax.tick_params(labelsize=plt.rcParams["xtick.labelsize"] - 1)

                # Main panel: the P scale is carried by the left marginal.
                # Do not draw P tick labels or the P label here; otherwise they
                # collide with the side profile.
                ax_main.set_title(rf"$\mathbf{{{meth}}}$" + "\n" + rf"{latex},  $t = {t:.0f}$  a.u.")
                ax_main.set_xlim(Rv[0], Rv[-1])
                ax_main.set_ylim(Pv[0], Pv[-1])
                ax_main.tick_params(axis="x", labelbottom=False)
                ax_main.tick_params(axis="y", left=False, labelleft=False,
                                    right=True, labelright=False)
                ax_main.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax_main.yaxis.set_major_locator(MaxNLocator(nbins=5))

                _draw_embedded_marginals(
                    ax_r, ax_p, Rv, Pv, fl,
                    color=METHOD_COLOR[meth],
                    lw=1.4,
                )

                # Left marginal styling.  Keep the P tick labels here.
                ax_p.set_ylim(Pv[0], Pv[-1])
                ax_p.invert_xaxis()  # puts the lobe against the main panel
                ax_p.tick_params(axis="y", labelleft=True,
                                 labelsize=plt.rcParams["ytick.labelsize"] - 1,
                                 pad=2)
                ax_p.tick_params(axis="x", labelbottom=False, labeltop=False)

                # Bottom marginal styling
                ax_r.tick_params(axis="x", labelbottom=True,
                                 labelsize=plt.rcParams["xtick.labelsize"] - 1, pad=2)
                ax_r.tick_params(axis="y", labelsize=plt.rcParams["ytick.labelsize"] - 1, pad=2)
                ax_r.set_xlim(Rv[0], Rv[-1])

            stem = os.path.join(
                out_dir,
                f"phasespace_P0{int(P0):03d}_t{int(t):05d}_{key_short}",
            )
            save_pub(fig, stem)
            plt.close(fig)
            print(f"  -> {stem}.{{pdf,png}}")
            outs.append(stem + ".png")

    # ════════════════════════════════════════════════════════════════════════
    # Figure 3: branch-sensitive projection diagnostics
    # ════════════════════════════════════════════════════════════════════════
    #
    # This figure keeps the P-marginal next to the 2D density and adds a
    # branch-coordinate marginal below.  Dashed segments are drawn only if two
    # reliable density maxima are detected in |rho|; otherwise no possibly
    # misleading branch line is drawn.
    for t in t_saves[:2]:
        for which, cmap, latex, key_short in KINDS:
            fig = plt.figure(figsize=(12.0, 6.4))
            outer = GridSpec(1, 3, figure=fig, wspace=0.36)

            for col, meth in enumerate(meths):
                vmxT = row_vmxT[meth]
                vmxC = row_vmxC[meth]
                tr, coh, _, _ = fld[(meth, t)]
                Rm, Pm = view_masks[t]
                if not (Rm.any() and Pm.any()):
                    continue

                Rv = Rg[Rm]
                Pv = Pg[Pm]
                RR, PP = np.meshgrid(Rv, Pv, indexing="xy")

                if which == "tr":
                    fl = tr[np.ix_(Rm, Pm)]
                    vm = -vmxT
                    vM = vmxT
                else:
                    fl = coh[np.ix_(Rm, Pm)]
                    vm = 0.0
                    vM = vmxC

                # Layout per method:
                # top-left: P marginal; top-middle: 2D density; top-right: cbar
                # bottom-middle: branch-coordinate marginal.
                sg = outer[0, col].subgridspec(
                    2, 3,
                    width_ratios=[1.45, 4.0, 0.20],
                    height_ratios=[4.0, 1.35],
                    wspace=0.10,
                    hspace=0.22,
                )
                ax_p = fig.add_subplot(sg[0, 0])
                ax2d = fig.add_subplot(sg[0, 1], sharey=ax_p)
                cax = fig.add_subplot(sg[0, 2])
                ax_blank_left = fig.add_subplot(sg[1, 0])
                axm = fig.add_subplot(sg[1, 1])
                ax_blank_right = fig.add_subplot(sg[1, 2])
                ax_blank_left.axis("off")
                ax_blank_right.axis("off")

                cf = ax2d.contourf(
                    RR, PP, fl.T,
                    levels=np.linspace(vm, vM, 51),
                    cmap=cmap, vmin=vm, vmax=vM,
                    extend="both", alpha=DENSITY_ALPHA,
                )
                cb = fig.colorbar(cf, cax=cax)
                cb.locator = MaxNLocator(nbins=6)
                cb.update_ticks()
                cb.ax.tick_params(labelsize=plt.rcParams["xtick.labelsize"] - 1)

                color = METHOD_COLOR[meth]

                # Keep the ordinary P marginal in the branch diagnostic figure.
                dummy_ax_r = fig.add_subplot(sg[1, 1], frameon=False)
                dummy_ax_r.set_visible(False)
                # Draw only the P marginal manually, not the R marginal.
                p_marg = _trapz(fl, Rv, axis=0)
                ax_p.plot(p_marg, Pv, color=color, lw=1.35)
                ax_p.fill_betweenx(Pv, 0.0, np.where(p_marg >= 0.0, p_marg, 0.0),
                                   color=color, alpha=0.22)
                ax_p.fill_betweenx(Pv, 0.0, np.where(p_marg < 0.0, p_marg, 0.0),
                                   color=color, alpha=0.35, hatch="//",
                                   edgecolor=color, linewidth=0.0)
                ax_p.axvline(0.0, color="k", lw=0.45, alpha=0.5)
                ax_p.set_ylabel(r"$P$  [a.u.]", labelpad=4)
                ax_p.set_xlabel(r"$\int\! \rho_W\,dR$", fontsize="small", labelpad=3)
                ax_p.xaxis.set_label_position("top")
                ax_p.set_xticks([])
                ax_p.tick_params(axis="x", labeltop=False, top=False,
                                 labelbottom=False, bottom=False)
                ax_p.tick_params(axis="y", labelleft=True,
                                 labelsize=plt.rcParams["ytick.labelsize"] - 1,
                                 pad=2)
                ax_p.yaxis.set_major_locator(MaxNLocator(nbins=5))
                ax_p.set_ylim(Pv[0], Pv[-1])
                ax_p.invert_xaxis()

                e, Rbar, Pbar, sigR_, sigP_, found_pair, peak_a, peak_b = _choose_projection_axis(
                    Rv, Pv, fl
                )
                _draw_branch_segment(ax2d, found_pair, peak_a, peak_b, color)

                ax2d.set_title(
                    rf"$\mathbf{{{meth}}}$" + "\n" +
                    rf"{latex}, $t={t:.0f}$ a.u."
                )
                ax2d.set_xlabel(r"$R$  [a.u.]")
                ax2d.set_xlim(Rv[0], Rv[-1])
                ax2d.set_ylim(Pv[0], Pv[-1])
                ax2d.tick_params(axis="y", left=False, labelleft=False,
                                 right=True, labelright=False)
                ax2d.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax2d.yaxis.set_major_locator(MaxNLocator(nbins=5))

                s_abs, m_abs = _rotated_profile(
                    Rv, Pv, fl, Rbar, Pbar, sigR_, sigP_, e, use_abs=True
                )
                s_signed, m_signed = _rotated_profile(
                    Rv, Pv, fl, Rbar, Pbar, sigR_, sigP_, e, use_abs=False
                )

                axm.plot(s_abs, m_abs, color=color, lw=1.7)
                axm.fill_between(s_abs, 0.0, m_abs, color=color, alpha=0.20)

                axm.plot(s_signed, m_signed, color="k", lw=1.05, ls="--")
                axm.fill_between(
                    s_signed, 0.0,
                    np.where(m_signed >= 0.0, m_signed, 0.0),
                    color="0.20", alpha=0.12,
                )
                axm.fill_between(
                    s_signed, 0.0,
                    np.where(m_signed < 0.0, m_signed, 0.0),
                    color="0.20", alpha=0.24, hatch="//",
                    edgecolor="0.20", linewidth=0.0,
                )
                axm.axhline(0.0, color="k", lw=0.5, alpha=0.6)
                axm.set_xlabel(r"branch coordinate $s$  (solid $|\rho_W|$, dashed signed $\rho_W$)")
                axm.set_ylabel(r"$m(s)$")
                axm.xaxis.set_major_locator(MaxNLocator(nbins=5))
                axm.yaxis.set_major_locator(MaxNLocator(nbins=4))

            stem = os.path.join(
                out_dir,
                f"phasespace_P0{int(P0):03d}_t{int(t):05d}_{key_short}_branching",
            )
            save_pub(fig, stem)
            plt.close(fig)
            print(f"  -> {stem}.{{pdf,png}}")
            outs.append(stem + ".png")

    return outs
