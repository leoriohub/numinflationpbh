"""Critical Higgs Inflation model (Ezquiaga, Garcia-Bellido & Ruiz Morales 2018).

All quantities use natural Planck units (M_P = 1).
ODE variables:
    x = chi   (canonical Einstein-frame inflaton field)
    y = dx/dT (field velocity in code time T = S * t)
    z = H / S (scaled Hubble rate)
    n = ln(a) (log scale factor)
"""

import json
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

from .constants import S as DEFAULT_S


def inflection_parameters(x_c, c, beta=1e-5):
    """Analytic inflection-point solution (a, b) for fixed (x_c, c, beta).

    Solves V'(x_c) = V''(x_c) = 0 exactly for beta = 0, and detunes
    b = (1 - beta) * b_exact for beta != 0 (paper Eqs. 3-5).
    """
    lnx = np.log(x_c)
    x2 = x_c**2
    denom = 1 + c * x2 + 2 * lnx - 4 * lnx**2
    a = 4 / denom
    b_exact = (
        2 * (1 + c * x2 + 4 * lnx + 2 * c * x2 * lnx) / (c * x2 * denom)
    )
    return float(a), float((1 - beta) * b_exact)


class InflationModel:
    """Base class for single-field inflationary models in code units."""

    def __init__(self, name, S=DEFAULT_S):
        self.name = name
        self.S = S
        self.v0 = None
        self._x0 = None
        self.y0 = None
        self.Ai = 1e-5
        self.T_max = 5000.0
        self.bg_steps = 10000

    @property
    def x0(self):
        return self._x0

    @x0.setter
    def x0(self, value):
        self._x0 = value

    def f(self, x):
        raise NotImplementedError

    def dfdx(self, x):
        raise NotImplementedError

    def d2fdx2(self, x):
        raise NotImplementedError

    def get_initial_conditions(self):
        """Return [x0, y0, z0, n0] satisfying the Friedmann constraint."""
        zi = np.sqrt(self.y0**2 / 6 + (self.v0 * self.f(self.x0) / (3 * self.S**2)))
        Ni = np.log(self.Ai)
        return [self.x0, self.y0, zi, Ni]


class EzquiagaCHIModel(InflationModel):
    """Critical Higgs Inflation model with one-loop RG-running couplings.

    The Jordan-frame potential shape is (paper Eq. 1):
        V(x) / V0 = x^4 (1 + a ln^2 x) / [1 + c (1 + b ln x) x^2]^2,  x = phi / mu.

    Background and perturbation ODEs are integrated in the canonically
    normalized Einstein-frame field chi via a numerical x <-> chi spline.
    """

    def __init__(
        self,
        lambda_0=2.23e-7,
        b_lambda=1.2e-6,
        xi_0=7.55,
        b_xi=11.5,
        c=0.77,
        n_grid=5000,
    ):
        super().__init__("Ezquiaga CHI")
        self.lambda_0 = lambda_0
        self.b_lambda = b_lambda
        self.xi_0 = xi_0
        self.b_xi = b_xi
        self.a = b_lambda / lambda_0
        self.b = b_xi / xi_0
        self.c = c
        self.mu_sq = c / xi_0
        self.mu = np.sqrt(self.mu_sq)

        self._build_splines(n_grid)

        self._V0 = self.lambda_0 * self.mu**4 / 4
        self._V_asympt = self._V0 * self.a / (self.b * self.c) ** 2
        self.v0 = self._V_asympt

        self.x0 = 8.0
        self.y0 = -1e-4
        self.T_max = 1000.0
        self.bg_steps = 5000

    def _build_splines(self, n_grid):
        x_min = 1e-10
        x_max = 50000.0
        x_grid = np.logspace(np.log10(x_min), np.log10(x_max), n_grid)

        xi = self.xi_0 + self.b_xi * np.log(x_grid)
        mu2 = self.mu_sq
        inner = xi + 6 * (xi + self.b_xi / 2) ** 2
        numerator = np.sqrt(1 + mu2 * x_grid**2 * inner)
        denominator = np.clip(1 + xi * mu2 * x_grid**2, 1e-100, None)
        dchi_dx = numerator / denominator * self.mu

        chi_vals = cumulative_trapezoid(dchi_dx, x_grid, initial=0.0)

        self._chi_spline = PchipInterpolator(x_grid, chi_vals, extrapolate=False)
        self._dchi_dx_analytic = PchipInterpolator(x_grid, dchi_dx, extrapolate=False)

        x_valid = chi_vals > 0
        if not np.any(x_valid):
            raise RuntimeError("chi(x) did not produce positive values")
        self._x_spline = PchipInterpolator(
            chi_vals[x_valid], x_grid[x_valid], extrapolate=False
        )
        self._chi_min = float(chi_vals[x_valid][0])
        self._chi_max = float(chi_vals[-1])

    def _x_of_chi(self, chi):
        chi_a = np.maximum(np.asarray(chi, dtype=float), self._chi_min)
        chi_a = np.minimum(chi_a, self._chi_max)
        return self._x_spline(chi_a)

    def _dx_dchi(self, chi, x):
        dchi_dx = self._dchi_dx_analytic(np.asarray(x, dtype=float))
        return 1.0 / np.clip(dchi_dx, 1e-100, None)

    def _d2x_dchi2(self, chi, x, dx_dchi):
        dchi_dx = self._dchi_dx_analytic(np.asarray(x, dtype=float))
        d2chi_dx2 = self._compute_d2chi_dx2(np.asarray(x, dtype=float))
        return -d2chi_dx2 / np.clip(dchi_dx**3, 1e-100, None)

    def _compute_d2chi_dx2(self, x):
        xs = np.asarray(x, dtype=float)
        xi = self.xi_0 + self.b_xi * np.log(np.clip(xs, 1e-100, None))
        mu2 = self.mu_sq
        dxi = self.b_xi / xs
        S_term = 1 + mu2 * xs**2 * (xi + 6 * (xi + self.b_xi / 2) ** 2)
        dS = (
            mu2 * 2 * xs * (xi + 6 * (xi + self.b_xi / 2) ** 2)
            + mu2 * xs**2 * (dxi + 12 * (xi + self.b_xi / 2) * dxi)
        )
        F = 1 + xi * mu2 * xs**2
        dF = dxi * mu2 * xs**2 + xi * mu2 * 2 * xs
        sqrt_S = np.sqrt(np.clip(S_term, 1e-100, None))
        ddpsi = (dS / (2 * sqrt_S) * F - sqrt_S * dF) / F**2
        return ddpsi * self.mu

    def _V(self, x):
        xs = np.clip(np.asarray(x, dtype=float), 1e-30, None)
        lnx = np.log(xs)
        with np.errstate(divide="ignore", invalid="ignore"):
            num = (1 + self.a * lnx**2) * xs**4
            den = (1 + self.c * (1 + self.b * lnx) * xs**2) ** 2
            result = num / den
        if np.ndim(result) > 0:
            result[~np.isfinite(result)] = 0.0
        elif not np.isfinite(result):
            result = 0.0
        return result

    def _dVdx(self, x):
        xs = np.clip(np.asarray(x, dtype=float), 1e-30, None)
        lnx = np.log(xs)
        A = 1 + self.a * lnx**2
        B = 1 + self.b * lnx
        D = 1 + self.c * B * xs**2
        dA = 2 * self.a * lnx / xs
        dD = self.c * xs * (2 * B + self.b)

        dnum = dA * xs**4 + A * 4 * xs**3
        dden = 2 * D * dD

        with np.errstate(divide="ignore", invalid="ignore"):
            result = (dnum * D**2 - A * xs**4 * dden) / D**4
        if np.ndim(result) > 0:
            result[~np.isfinite(result)] = 0.0
        elif not np.isfinite(result):
            result = 0.0
        return result

    def _d2Vdx2(self, x):
        xs = np.clip(np.asarray(x, dtype=float), 1e-30, None)
        lnx = np.log(xs)
        x2 = xs**2
        A = 1 + self.a * lnx**2
        B = 1 + self.b * lnx
        D = 1 + self.c * B * x2

        dA = 2 * self.a * lnx / xs
        d2A = 2 * self.a * (1 - lnx) / x2
        dD = self.c * xs * (2 * B + self.b)
        d2D = self.c * (2 * B + 3 * self.b)

        num = A * xs**4
        dnum = dA * xs**4 + A * 4 * xs**3
        d2num = d2A * xs**4 + 2 * dA * 4 * xs**3 + A * 12 * x2

        den = D**2
        dden = 2 * D * dD
        d2den = 2 * (dD**2 + D * d2D)

        with np.errstate(divide="ignore", invalid="ignore"):
            result = (
                (d2num * den - num * d2den) * den
                - 2 * (dnum * den - num * dden) * dden
            ) / den**3
        if np.ndim(result) > 0:
            result[~np.isfinite(result)] = 0.0
        elif not np.isfinite(result):
            result = 0.0
        return result

    def _norm(self):
        return (self.b * self.c) ** 2 / self.a

    def f(self, chi):
        x = self._x_of_chi(np.asarray(chi, dtype=float))
        return self._V(x) * self._norm()

    def dfdx(self, chi):
        chi_a = np.asarray(chi, dtype=float)
        x = self._x_of_chi(chi_a)
        dx_dchi = self._dx_dchi(chi_a, x)
        dVdx = self._dVdx(x)
        return dVdx * dx_dchi * self._norm()

    def d2fdx2(self, chi):
        chi_a = np.asarray(chi, dtype=float)
        x = self._x_of_chi(chi_a)
        dx_dchi = self._dx_dchi(chi_a, x)
        d2x_dchi2 = self._d2x_dchi2(chi_a, x, dx_dchi)
        dVdx = self._dVdx(x)
        d2Vdx2 = self._d2Vdx2(x)
        return (d2Vdx2 * dx_dchi**2 + dVdx * d2x_dchi2) * self._norm()


def load_config(path):
    """Load a JSON configuration file."""
    with open(path) as fh:
        return json.load(fh)


def model_from_config(cfg):
    """Build an EzquiagaCHIModel from a configuration dict.

    Supports both raw RG coefficients (paper_printed.json) and the exact
    inflection-point parametrization (when an ``inflection`` block is present).
    """
    params = cfg.get("model_params", {})
    inflection = cfg.get("inflection", {})
    ics = cfg.get("ics", {})

    model = EzquiagaCHIModel(
        lambda_0=params.get("lambda_0", 2.23e-7),
        b_lambda=params.get("b_lambda", 1.2e-6),
        xi_0=params.get("xi_0", 7.55),
        b_xi=params.get("b_xi", 11.5),
        c=params.get("c", 0.77),
        n_grid=params.get("n_grid", 5000),
    )

    x_c = inflection.get("x_c")
    if x_c is not None:
        beta = inflection.get("beta", 1e-5)
        a_new, b_new = inflection_parameters(x_c, params.get("c", 0.77), beta)
        model.a = a_new
        model.b = b_new
        model.v0 = model._V0 * model.a / (model.b * model.c) ** 2

    if "x0" in ics:
        model.x0 = float(ics["x0"])
    if "y0" in ics:
        model.y0 = float(ics["y0"])

    return model
