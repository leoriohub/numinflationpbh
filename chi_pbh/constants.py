"""Physical and cosmological constants used in the CHI PBH analysis."""

import json
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS_DIR = os.path.join(ROOT_DIR, "configs")
BOUNDS_DIR = os.path.join(ROOT_DIR, "data", "PBHbounds", "bounds")
OUTPUTS_DIR = os.path.join(ROOT_DIR, "outputs")
FIGURES_DIR = os.path.join(OUTPUTS_DIR, "figures")
RESULTS_DIR = os.path.join(OUTPUTS_DIR, "results")

# Code-unit time scaling factor: T = S * t (natural Planck units M_P = 1)
S = 5e-5

# CMB pivot convention (paper Sec. III)
K_PIVOT_DEFAULT = 0.05  # Mpc^-1
NS_WINDOW_DEFAULT = 3.0

# PBH formation & dark-matter fraction parameters (paper Sec. III, Eqs. 6-8)
GAMMA_DEFAULT = 0.4        # horizon-collapse efficiency
K_EQ_DEFAULT = 0.0104      # Mpc^-1, comoving wavenumber at matter-radiation equality
M_EQ_DEFAULT = 3.0e17      # M_sun, horizon mass at matter-radiation equality
OMEGA_DM_EQ = 0.42         # dark-matter share of the energy density at equality (paper Eq. 9)

# CMB normalization and spectral-index fit (paper Sec. 4.3, Table I)
AS_TARGET = 2.1e-9         # P_R rescaled to this value at k_pivot
CMB_FIT_RANGE = (0.005, 0.5)   # Mpc^-1, fit window for n_s and alpha_s
CMB_MODES = 500            # log-spaced MS modes in the fit window
CMB_BG_STEPS = 120000      # background output steps for the n_s run
CMB_T_MAX = 3000.0         # background integration time for the n_s run


class NumpyJSONEncoder(json.JSONEncoder):
    """JSON encoder converting NumPy arrays and scalars to Python built-ins."""

    def default(self, obj):
        import numpy as np

        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)
