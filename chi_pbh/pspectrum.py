"""Primordial scalar and tensor power spectrum pipeline for Critical Higgs Inflation."""

import time
import numpy as np

from .background import (
    find_end_of_inflation,
    get_derived_quantities,
    run_background_simulation,
)
from .constants import K_PIVOT_DEFAULT, S as DEFAULT_S
from .model import model_from_config
from .ms_solver import HAVE_FORTRAN, solve_ms_grid


def ensure_k_pivot(k_grid, k_pivot_phys, rtol=1e-6):
    """Ensure ``k_pivot_phys`` is explicitly present in ``k_grid``."""
    if np.any(np.isclose(k_grid, k_pivot_phys, rtol=rtol, atol=0.0)):
        pivot_idx = int(np.where(np.isclose(k_grid, k_pivot_phys, rtol=rtol, atol=0.0))[0][0])
        return k_grid, pivot_idx
    k_grid = np.sort(np.append(k_grid, k_pivot_phys))
    pivot_idx = int(np.where(k_grid == k_pivot_phys)[0][0])
    return k_grid, pivot_idx


def get_k_pivot_code(bg_sol, derived_bg, end_idx, N_star, N_total=None):
    """Compute code-unit wavenumber ``k_code = a * z`` at pivot exit ``N_total - N_star``."""
    if N_total is None:
        N_total = float(derived_bg["N"][end_idx])
    if N_total < N_star:
        return None, None, None
    N_pivot = N_total - N_star
    N_arr = derived_bg["N"]
    z_pivot = float(np.interp(N_pivot, N_arr, bg_sol[2]))
    a_pivot = float(np.exp(np.interp(N_pivot, N_arr, bg_sol[3])))
    k_pivot_code = a_pivot * z_pivot
    pivot_idx = int(np.argmin(np.abs(N_arr - N_pivot)))
    return k_pivot_code, pivot_idx, N_total


def run_pspectrum_pipeline(
    model,
    *,
    k_min=1e-10,
    k_max=1e20,
    num_k=1000,
    k_phys_grid=None,
    k_pivot_phys=K_PIVOT_DEFAULT,
    N_star=56.0,
    k_start_factor=100.0,
    T_max=None,
    bg_steps=None,
    backend="auto",
):
    """Solve background + Mukhanov-Sasaki equations and return physical P_S(k), P_T(k)."""
    t0 = time.time()
    _T_max = float(T_max if T_max is not None else model.T_max)
    _bg_steps = int(bg_steps if bg_steps is not None else model.bg_steps)
    T_span_bg = np.linspace(0.0, _T_max, _bg_steps)

    bg_sol = run_background_simulation(model, T_span_bg)
    derived_bg = get_derived_quantities(bg_sol, model)

    end_idx = find_end_of_inflation(derived_bg["epsH"])
    ended = end_idx != -1
    if not ended:
        end_idx = len(derived_bg["epsH"]) - 1

    # Fractional eps_H = 1 crossing for smooth N_total
    epsH = derived_bg["epsH"]
    N = derived_bg["N"]
    N_total_frac = float(N[end_idx])
    if 0 < end_idx < len(epsH) and epsH[end_idx] > 1.0 >= epsH[end_idx - 1]:
        frac = (1.0 - epsH[end_idx - 1]) / (epsH[end_idx] - epsH[end_idx - 1])
        if 0.0 <= frac <= 1.0:
            N_total_frac = float(N[end_idx - 1] + frac * (N[end_idx] - N[end_idx - 1]))

    k_pivot_code, pivot_bg_idx, N_total = get_k_pivot_code(
        bg_sol, derived_bg, end_idx, N_star, N_total=N_total_frac
    )
    if k_pivot_code is None:
        return {
            "status": "error",
            "message": f"Total e-folds ({N_total_frac:.2f}) < N_star ({N_star}).",
        }

    if k_phys_grid is not None and len(k_phys_grid) > 0:
        k_phys_grid = np.asarray(k_phys_grid, dtype=float)
    else:
        k_phys_grid = np.logspace(np.log10(k_min), np.log10(k_max), int(num_k))
    k_phys_grid, pivot_k_idx = ensure_k_pivot(k_phys_grid, k_pivot_phys)
    k_code_grid = k_pivot_code * (k_phys_grid / k_pivot_phys)

    chosen_backend = ("fortran" if HAVE_FORTRAN else "numba") if backend == "auto" else backend
    P_S, P_T, start_indices = solve_ms_grid(
        bg_sol, T_span_bg, end_idx, k_code_grid, model,
        k_start_factor=k_start_factor, backend=chosen_backend,
    )

    elapsed = time.time() - t0
    return {
        "status": "success",
        "k_phys": k_phys_grid,
        "k_code": k_code_grid,
        "P_S": P_S,
        "P_T": P_T,
        "start_idx": start_indices,
        "bg_sol": bg_sol,
        "derived_bg": derived_bg,
        "end_idx": end_idx,
        "metadata": {
            "ended": ended,
            "N_total": float(N_total),
            "N_star": float(N_star),
            "N_pivot": float(N_total - N_star),
            "k_pivot_phys": float(k_pivot_phys),
            "k_pivot_code": float(k_pivot_code),
            "pivot_bg_idx": int(pivot_bg_idx),
            "pivot_k_idx": int(pivot_k_idx),
            "backend": chosen_backend,
            "elapsed_s": round(elapsed, 2),
        },
    }
