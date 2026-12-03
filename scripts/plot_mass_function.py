#!/usr/bin/env python3
"""Figs. 2-4 and the Table I numbers for the three PBH configurations.

For each configuration: the MS power spectrum on the config k grid, rescaled
to A_s = 2.1e-9 at k_pivot, gives f(M), f_PBH and M_peak (Eqs. 6-9).

n_s and alpha_s are the values of the production run behind the paper, stored
in the "cmb" block of each config (Tables I and II use them).  A fresh fit
(--recompute-ns: one MS run on 500 modes in [0.005, 0.5] Mpc^-1 and a quadratic
fit of ln P_S) agrees with them to ~1e-3 in n_s, the numerical precision of the
fit; the printed n_s carries three digits.

f_PBH is sensitive to the last digits of beta near the trapping edge and to
numerical detail at the ~20% level, so it is quoted to one figure.
"""

import argparse
import json
import os

from chi_pbh.constants import CONFIGS_DIR, FIGURES_DIR, RESULTS_DIR, NumpyJSONEncoder
from chi_pbh.model import load_config
from chi_pbh.pbh import cmb_observables, mass_function
from chi_pbh.plotting import plot_pbh_abundance

# Fig. 3 keeps the OGLE hc label at its default anchor; Figs. 2 and 4 centre it
# on the OGLE band.
WINDOWS = [
    ("Stellar", "stellar", "fig_fm_stellar.png", {"OGLE hc": (3e-6, 4e-3, 0)}),
    ("Sub-solar", "subsolar", "fig_fm_subsolar.png", None),
    ("Asteroid", "asteroid", "fig_fm_asteroid.png", {"OGLE hc": (3e-6, 4e-3, 0)}),
]


# Table II: n_s from the public chains, each with BICEP/Keck 2018 and r free.
NS_DATA = [("Planck", 0.9656, 0.0043), ("ACT", 0.9675, 0.0073), ("ACT-LB", 0.9749, 0.0067),
           ("P-ACT", 0.9710, 0.0037), ("P-ACT-LB", 0.9741, 0.0033)]


def run(fig_dir=FIGURES_DIR, results_dir=RESULTS_DIR, backend="fortran", plot=True,
        recompute_ns=False):
    os.makedirs(results_dir, exist_ok=True)
    rows = {}
    print(f"{'Window':<10}{'beta':>14}{'N_star':>9}{'M_peak [Msun]':>15}{'f_PBH':>7}{'n_s':>7}{'alpha_s':>9}")
    for label, name, fig, label_pos in WINDOWS:
        cfg = load_config(os.path.join(CONFIGS_DIR, name + ".json"))
        mf = mass_function(cfg, backend=backend)
        cmb = dict(cfg["cmb"])
        rows[name] = dict(beta=cfg["inflection"]["beta"], N_star=cfg["pipeline"]["N_star"],
                          M_peak=mf["M_peak"], f_PBH=mf["f_PBH"], **cmb)
        print(f"{label:<10}{cfg['inflection']['beta']:>14.5e}{cfg['pipeline']['N_star']:>9.2f}"
              f"{mf['M_peak']:>15.2e}{mf['f_PBH']:>7.2f}{cmb['n_s']:>7.3f}{cmb['alpha_s']:>9.4f}")
        if recompute_ns:
            fresh = cmb_observables(cfg, backend=backend)
            rows[name]["n_s_recomputed"] = fresh["n_s"]
            print(f"  recomputed n_s = {fresh['n_s']:.4f} (stored {cmb['n_s']:.4f}, "
                  f"delta {fresh['n_s'] - cmb['n_s']:+.1e})")
        if plot:
            out = plot_pbh_abundance(mf["M"], mf["f"], os.path.join(fig_dir, fig),
                                     label_positions=label_pos)
            print(f"  saved {out}")
    ns = rows["asteroid"]["n_s"]
    print(f"\nTable II: distance of the asteroid n_s = {ns:.3f} below each data set")
    for lab, mu, sd in NS_DATA:
        print(f"  {lab:<9}{mu:.4f} +- {sd:.4f}   {(mu - ns) / sd:.1f} sigma")
    path = os.path.join(results_dir, "table1.json")
    with open(path, "w") as f:
        json.dump(rows, f, indent=2, cls=NumpyJSONEncoder)
    print(f"saved {path}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["fortran", "numba"], default="fortran")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--recompute-ns", action="store_true",
                    help="also refit n_s from a fresh MS run and report the difference")
    a = ap.parse_args()
    run(backend=a.backend, plot=not a.no_plot, recompute_ns=a.recompute_ns)


if __name__ == "__main__":
    main()
