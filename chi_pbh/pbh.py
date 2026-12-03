"""PBH abundance (paper Eqs. 6-9) and CMB observables (n_s, alpha_s) at the pivot."""

import numpy as np
from scipy.special import erfc

from .constants import (
    AS_TARGET,
    CMB_BG_STEPS,
    CMB_FIT_RANGE,
    CMB_MODES,
    CMB_T_MAX,
    GAMMA_DEFAULT,
    K_EQ_DEFAULT,
    K_PIVOT_DEFAULT,
    M_EQ_DEFAULT,
    OMEGA_DM_EQ,
)
from .model import model_from_config
from .pspectrum import run_pspectrum_pipeline


def mass_from_k(k_phys, gamma=GAMMA_DEFAULT, k_eq=K_EQ_DEFAULT, M_eq=M_EQ_DEFAULT):
    """PBH mass at reentry in solar masses, Eq. (7)."""
    return gamma * M_eq * (k_eq / np.asarray(k_phys, dtype=float)) ** 2


def beta_f_press_schechter(P_S, zeta_c):
    """Collapse fraction at reentry, Eq. (6)."""
    ps = np.asarray(P_S, dtype=float)
    return erfc(zeta_c / np.sqrt(2.0 * np.clip(ps, 1e-300, None)))


def f_of_M(beta_f, M, gamma=GAMMA_DEFAULT, M_eq=M_EQ_DEFAULT):
    """Fraction of the dark matter per ln M, Eqs. (8)-(9):
    f = beta_eq / Omega_DM^eq with beta_eq = gamma^(1/2) (M_eq/M)^(1/2) beta_f."""
    M = np.clip(np.asarray(M, dtype=float), 1e-300, None)
    return np.asarray(beta_f) * np.sqrt(gamma * M_eq / M) / OMEGA_DM_EQ


def interpolate_As(k_phys, P_S, k_pivot=K_PIVOT_DEFAULT):
    """P_S at k_pivot, log-log interpolated."""
    k = np.asarray(k_phys, dtype=float)
    ps = np.asarray(P_S, dtype=float)
    ok = np.isfinite(ps) & (ps > 1e-30)
    k, ps = k[ok], ps[ok]
    o = np.argsort(k)
    return float(np.exp(np.interp(np.log(k_pivot), np.log(k[o]), np.log(ps[o]))))


def mass_function(cfg, backend="fortran"):
    """f(M) of a configuration: MS spectrum on the config k grid, rescaled to
    A_s = 2.1e-9 at k_pivot, then Eqs. (6)-(9).  Returns M, f(M), f_PBH, M_peak."""
    p = cfg["pipeline"]
    res = run_pspectrum_pipeline(
        model_from_config(cfg), k_min=p["k_min"], k_max=p["k_max"], num_k=p["num_k"],
        k_pivot_phys=p["k_pivot_phys"], N_star=p["N_star"], backend=backend)
    if res["status"] != "success":
        raise RuntimeError(res.get("message"))
    k, ps = np.asarray(res["k_phys"], float), np.asarray(res["P_S"], float)
    ok = np.isfinite(ps) & (ps > 0)
    k, ps = k[ok], ps[ok]
    ps = ps * AS_TARGET / interpolate_As(k, ps, p["k_pivot_phys"])
    M = mass_from_k(k)
    f = f_of_M(beta_f_press_schechter(ps, cfg["zeta_c"]), M)
    o = np.argsort(M)
    M, f = M[o], f[o]
    return dict(M=M, f=f, f_PBH=float(np.trapezoid(f, np.log(M))),
                M_peak=float(M[np.argmax(f)]), k=k, P_S=ps)


def cmb_observables(cfg, backend="fortran", n_modes=CMB_MODES):
    """n_s and alpha_s at k_pivot: one MS run on n_modes log-spaced modes in
    [0.005, 0.5] Mpc^-1 with the fine background (120000 steps, T_max 3000),
    and a quadratic fit of ln P_S in ln(k/k_pivot)."""
    p = cfg["pipeline"]
    kp = p["k_pivot_phys"]
    grid = np.logspace(np.log10(CMB_FIT_RANGE[0]), np.log10(CMB_FIT_RANGE[1]), n_modes)
    res = run_pspectrum_pipeline(
        model_from_config(cfg), k_phys_grid=grid, k_pivot_phys=kp, N_star=p["N_star"],
        T_max=CMB_T_MAX, bg_steps=CMB_BG_STEPS, backend=backend)
    if res["status"] != "success":
        raise RuntimeError(res.get("message"))
    k, ps = np.asarray(res["k_phys"], float), np.asarray(res["P_S"], float)
    q = np.polyfit(np.log(k / kp), np.log(ps), 2)
    return dict(n_s=float(1 + q[1]), alpha_s=float(2 * q[0]))
