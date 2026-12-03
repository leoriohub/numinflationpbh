#!/usr/bin/env python3
"""Fig. 1: the potential V(x)/V_0 for x_c = 0.776, c = 0.80, beta = -2.6e-3."""

import os

from chi_pbh.constants import FIGURES_DIR
from chi_pbh.model import inflection_parameters
from chi_pbh.plotting import plot_full_potential

X_C, C, BETA = 0.776, 0.80, -2.6e-3


def main():
    a, b = inflection_parameters(X_C, C, beta=BETA)
    out = plot_full_potential(a, b, c=C, x_c=X_C,
                              output_path=os.path.join(FIGURES_DIR, "full_potential.png"))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
