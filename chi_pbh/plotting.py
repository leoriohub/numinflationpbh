"""Publication-ready plotting helpers for all manuscript figures (300 DPI PNG)."""

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects

from .constants import BOUNDS_DIR, FIGURES_DIR

# Paul Tol colorblind-safe palette
TOL = {
    "blue": "#4477AA",
    "red": "#CC3311",
    "green": "#228833",
    "yellow": "#EE8866",
    "teal": "#44BB99",
    "purple": "#AA3377",
    "grey": "#666666",
    "dark": "#222222",
}

PAPER_RCPARAMS = {
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 11,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "serif",
    "axes.grid": False,
}


def _save_fig(fig, output_path, dpi=300):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _V_shape(x, a, b, c=0.77):
    """Dimensionless Jordan-frame potential V(x) / V0 (paper Eq. 1)."""
    x = np.asarray(x, dtype=float)
    lnx = np.log(np.maximum(x, 1e-30))
    num = (1.0 + a * lnx**2) * x**4
    den = (1.0 + c * (1.0 + b * lnx) * x**2) ** 2
    return num / den


def _draw_pbh_bounds(ax, label_fontsize=5, right_limit=1e8,
                     label_positions=None, bounds_dir=BOUNDS_DIR):
    """Draw bradkav/PBHbounds constraint bands on ``ax``."""
    label_positions = label_positions or {}

    colors_dict = {
        "EGB": "#EE7733",
        "femto-lensing": "#EEDD88",
        "GRB-parallax": "#FFAABB",
        "HSC": "#44BB99",
        "Kepler": "#AA3377",
        "MACHO": "#666666",
        "EROS": "#4477AA",
        "OGLE hc": "#CC6677",
        "LIGO O1-O3": "#33BBEE",
        "Eri-II": "#228833",
        "Planck": "#222222",
    }

    datasets = [
        ("EGB", "EGRB.txt", TOL["yellow"], 0.08, (8e-19, 5e-3, 65)),
        ("GRB-parallax", "GRB-parallax.txt", TOL["yellow"], 0.08, (1e-13, 0.08, 0)),
        ("HSC", "HSC.txt", TOL["teal"], 0.08, (3e-9, 4e-2, 0)),
        ("Kepler", "K.txt", TOL["purple"], 0.08, (2e-8, 0.4, 0)),
        ("MACHO", "M.txt", TOL["grey"], 0.08, (0.5, 0.5, 0)),
        ("EROS", "EROS.txt", TOL["blue"], 0.08, (1.5e-3, 0.15, 0)),
        ("LIGO O1-O3", "LIGO-SGWB-O1-O2-O3.txt", TOL["purple"], 0.08, (2.0, 0.025, -20)),
        ("OGLE hc", "OGLE-highcadence.txt", "#CC6677", 0.08, (1e-7, 2e-2, 0)),
        ("Eri-II", "UFdwarfs.txt", TOL["green"], 0.08, (2e4, 0.3, 0)),
        ("Planck", "CMB.txt", TOL["dark"], 0.08, (2e3, 1.5e-3, 0)),
    ]

    if not os.path.exists(bounds_dir):
        raise FileNotFoundError(f"PBHbounds directory not found: {bounds_dir}")

    for label, fname, color_default, alpha, pos in datasets:
        color = colors_dict.get(label, color_default)
        path = os.path.join(bounds_dir, fname)
        if not os.path.exists(path):
            continue
        data = np.loadtxt(path, comments="#")
        m_b, f_b = data[:, 0], data[:, 1]
        sort_idx = np.argsort(m_b)
        m_b, f_b = m_b[sort_idx], f_b[sort_idx]

        if label == "EGB":
            m_b, f_b = m_b[2:], f_b[2:]
            if len(m_b) < 2:
                continue
            log_m1, log_m2 = np.log10(m_b[0]), np.log10(m_b[1])
            log_f1, log_f2 = np.log10(f_b[0]), np.log10(f_b[1])
            slope = (log_f2 - log_f1) / (log_m2 - log_m1)
            f_left = 10 ** (log_f1 + slope * (np.log10(1e-19) - log_m1))
            m_b = np.insert(m_b, 0, 1e-19)
            f_b = np.insert(f_b, 0, f_left)
        elif label == "Eri-II" and m_b[-1] < right_limit and len(m_b) >= 2:
            log_m1, log_m2 = np.log10(m_b[-2]), np.log10(m_b[-1])
            log_f1, log_f2 = np.log10(f_b[-2]), np.log10(f_b[-1])
            slope = (log_f2 - log_f1) / (log_m2 - log_m1)
            f_right = 10 ** (log_f2 + slope * (np.log10(right_limit) - log_m2))
            m_b = np.append(m_b, right_limit)
            f_b = np.append(f_b, f_right)

        ax.plot(m_b, f_b, color=color, lw=0.8)
        ax.fill_between(m_b, f_b, 10.0, color=color, alpha=alpha, lw=0)
        tx, ty, rot = label_positions.get(label, pos)
        ax.text(
            tx, ty, label, color=color, fontsize=label_fontsize,
            rotation=rot, ha="center", va="center", zorder=10,
            path_effects=[path_effects.withStroke(linewidth=1.5, foreground="white")],
        )


def plot_full_potential(a, b, c=0.77, x_c=0.784, x_range=(0.01, 10.0),
                        output_path=os.path.join(FIGURES_DIR, "full_potential.png")):
    """Fig. 1: Full Jordan-frame potential V(x)/V0 vs x = phi/mu."""
    x_grid = np.logspace(np.log10(x_range[0]), np.log10(x_range[1]), 5000)
    with plt.rc_context(PAPER_RCPARAMS):
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        ax.plot(x_grid, _V_shape(x_grid, a, b, c), color=TOL["blue"], lw=1.2)
        ax.axvline(x_c, color=TOL["grey"], ls=":", lw=1.3, alpha=1.0)
        ax.set_xlabel(r"$x = \phi/\mu$")
        ax.set_ylabel(r"$\hat{V}(x)$")
        ax.set_xlim(*x_range)
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        return _save_fig(fig, output_path)


def plot_pbh_abundance(M, f_pbh, output_path, label_positions=None):
    """Figs. 3-5: PBH mass function f(M) = Omega_PBH/Omega_DM against observational bounds."""
    mask = np.isfinite(M) & np.isfinite(f_pbh) & (M > 0) & (f_pbh > 0)
    M, f_pbh = M[mask], f_pbh[mask]
    if len(M) < 3:
        raise ValueError("Too few valid points for PBH abundance plot.")

    with plt.rc_context(PAPER_RCPARAMS):
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        _draw_pbh_bounds(ax, label_fontsize=5,
                         label_positions=label_positions)
        ax.loglog(M, f_pbh, "-.", color=TOL["red"], lw=1.5)
        ax.set_xlabel(r"$M / M_\odot$")
        ax.set_ylabel(r"$\Omega_{\mathrm{PBH}} / \Omega_{\mathrm{DM}}$")
        ax.set_xlim(1e-19, 1e8)
        # Explicit ticks: matplotlib's default log locator changed in 3.11.
        ax.set_xticks([10.0**e for e in range(-19, 8, 4)])
        ax.set_ylim(1e-4, 1.0)
        ax.grid(True, alpha=0.2, color="gray", which="both", ls="--")
        fig.tight_layout()
        return _save_fig(fig, output_path)


def plot_stall_vs_roll(paper_run, matched_run,
                       output_path=os.path.join(FIGURES_DIR, "fig_stall_vs_roll.png")):
    """Fig. 8 (Appendix A): chi(N) and log10(eps_1(N)) for printed vs inflection-matched."""
    with plt.rc_context(PAPER_RCPARAMS):
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(3.4, 4.2), sharex=True, gridspec_kw=dict(hspace=0.05)
        )

        # Top: canonical field chi(N)
        ax1.plot(
            matched_run["N"][: matched_run["end_idx"] + 1],
            matched_run["chi"][: matched_run["end_idx"] + 1],
            color=TOL["blue"], lw=1.4, label=r"inflection-matched ($N\approx 89$)",
        )
        ax1.plot(
            paper_run["N"][: paper_run["end_idx"] + 1],
            paper_run["chi"][: paper_run["end_idx"] + 1],
            color=TOL["red"], lw=1.4, ls="--", label="published",
        )
        ax1.axvline(matched_run["N_total"], color=TOL["blue"], ls=":", lw=0.8, alpha=0.6)
        stall_chi = float(paper_run["chi"][paper_run["end_idx"]])
        ax1.annotate(
            "field stalls",
            xy=(paper_run["N_total"] - 10, stall_chi),
            xytext=(paper_run["N_total"] - 40, stall_chi + 2.0),
            fontsize=7, color=TOL["red"],
            arrowprops=dict(arrowstyle="->", color=TOL["red"], lw=0.7),
        )
        ax1.set_ylabel(r"$\chi / M_\mathrm{Pl}$")
        ax1.set_ylim(-0.5, 8.8)
        ax1.legend(fontsize=6, loc="upper right", frameon=False)

        # Bottom: log10(eps_1)
        eps_floor = 1e-15
        ax2.plot(
            matched_run["N"][: matched_run["end_idx"] + 1],
            np.log10(np.clip(matched_run["epsH"][: matched_run["end_idx"] + 1], eps_floor, None)),
            color=TOL["blue"], lw=1.4,
        )
        ax2.plot(
            paper_run["N"][: paper_run["end_idx"] + 1],
            np.log10(np.clip(paper_run["epsH"][: paper_run["end_idx"] + 1], eps_floor, None)),
            color=TOL["red"], lw=1.4, ls="--",
        )
        ax2.axhline(0, color="grey", lw=0.6, alpha=0.5)
        ax2.text(
            paper_run["N_total"] - 80, -5,
            r"$\varepsilon_1 < 1$ (never ends)",
            fontsize=7, color=TOL["red"],
        )
        ax2.set_ylabel(r"$\log_{10}\varepsilon_1$")
        ax2.set_xlabel(r"$N$ (e-folds from start)")
        ax2.set_ylim(-16, 2)

        return _save_fig(fig, output_path)
