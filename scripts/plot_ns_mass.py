#!/usr/bin/env python3
"""Fig. 5: n_s at k_pivot against the peak mass on x_c = 0.776, c = 0.80.

configs/ns_mass_points.jsonl holds the ~100 configurations of the line: N_star
moves the peak and beta is retuned at each point to keep f_PBH ~ 0.1.  Their
n_s comes from the same production run as Table I.  By default the stored n_s
is plotted; --recompute N refits n_s for every N-th point with
chi_pbh.pbh.cmb_observables and reports the largest difference from the stored
value (~1e-3, the numerical precision of the fit).
The stars are read from outputs/results/table1.json (run scripts/plot_mass_function.py first).
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from chi_pbh.constants import BOUNDS_DIR, FIGURES_DIR, RESULTS_DIR, ROOT_DIR
from chi_pbh.pbh import cmb_observables
from chi_pbh.plotting import PAPER_RCPARAMS, TOL

TRACE = os.path.join(ROOT_DIR, "configs", "ns_mass_points.jsonl")
# Spectral index from the public chains, each with BICEP/Keck 2018 and r free
# (Table II).
CMB = [((0.9656, 0.0043), TOL["blue"], "Planck", 1e5),
       ((0.9675, 0.0073), TOL["green"], "ACT", 1e7)]


def config_of(r):
    return {"model_params": {"lambda_0": 2.23e-07, "xi_0": 7.55, "c": r["c"]},
            "inflection": {"x_c": r["x_c"], "beta": r["beta"]},
            "ics": {"x0": r["chi0"], "y0": -1e-4},
            "pipeline": {"N_star": r["N_star"], "k_pivot_phys": 0.05}, "zeta_c": r["zeta_c"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recompute", type=int, default=0, metavar="N",
                    help="recompute n_s for every N-th point (0: use stored values)")
    a = ap.parse_args()
    R = sorted((json.loads(l) for l in open(TRACE)), key=lambda r: r["M_peak"])
    if a.recompute:
        d = [abs(cmb_observables(config_of(r))["n_s"] - r["n_s"]) for r in R[::a.recompute]]
        print(f"recomputed {len(d)} points, max |delta n_s| = {max(d):.1e}")
    stars = json.load(open(os.path.join(RESULTS_DIR, "table1.json")))

    plt.rcParams.update(PAPER_RCPARAMS)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ev = np.loadtxt(os.path.join(BOUNDS_DIR, "EGRB.txt"), comments="#")
    ev = ev[np.argsort(ev[:, 0])]
    (lm1, lf1), (lm2, lf2) = np.log(ev[-2:])
    M_ev = float(np.exp(lm2 + (0.0 - lf2) * (lm2 - lm1) / (lf2 - lf1)))   # EGB excludes f_PBH = 1 below
    ax.axvspan(1e-20, M_ev, facecolor="none", edgecolor=TOL["grey"], hatch="///", lw=0, zorder=0)
    ax.text(np.sqrt(1e-18 * M_ev), 0.94, "EGB", rotation=90, ha="center", va="center",
            fontsize=6, color=TOL["grey"], bbox=dict(fc="white", ec="none", pad=1.0))
    for lo, hi, lab in [(M_ev, 1e-12, "asteroid"), (1e-6, 1e-2, "sub-solar"), (0.5, 100, "stellar")]:
        ax.axvspan(lo, hi, color="#BBBBBB", alpha=0.25, lw=0, zorder=0)
        ax.text(np.sqrt(lo * hi), 0.873, lab, ha="center", fontsize=6, color=TOL["grey"])
    for (mu, sd), col, lab, xcol in CMB:
        ax.axhspan(mu - 2 * sd, mu + 2 * sd, color=col, alpha=0.08, lw=0, zorder=1)
        ax.plot([xcol, xcol], [mu - 2 * sd, mu + 2 * sd], color=col, lw=1.2, solid_capstyle="butt", zorder=4)
        ax.plot([xcol, xcol], [mu - sd, mu + sd], color=col, lw=4.0, solid_capstyle="butt", zorder=4)
        ax.plot([xcol], [mu], "o", ms=3.2, mfc="white", mec=col, mew=0.9, zorder=5)
        ax.text(xcol, mu - 2 * sd - 0.002, lab, ha="center", va="top", fontsize=6, color=col)
    ax.plot([r["M_peak"] for r in R], [r["n_s"] for r in R], "-o", ms=1.8, lw=1.0,
            color=TOL["red"], zorder=3, label=r"$x_c=0.776,\ c=0.80$")
    ax.scatter([s["M_peak"] for s in stars.values()], [s["n_s"] for s in stars.values()],
               marker="*", s=70, color="white", ec=TOL["dark"], lw=0.7, zorder=5, label="Table I")
    ax.set(xscale="log", xlim=(1e-18, 1e9), ylim=(0.87, 0.99),
           xlabel=r"$M_{\rm peak}\ [M_\odot]$", ylabel=r"$n_s$")
    # Explicit ticks: matplotlib's default log locator changed in 3.11.
    ax.set_xticks([10.0**e for e in range(-16, 9, 4)])
    ax.legend(loc="lower left", bbox_to_anchor=(0.08, 0.07), frameon=False, borderaxespad=0.2)
    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    out = os.path.join(FIGURES_DIR, "fig_ns_mass.png")
    fig.savefig(out, dpi=600)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
