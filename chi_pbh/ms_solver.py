"""Mukhanov-Sasaki perturbation grid solver (Fortran OpenMP primary, Numba DP5 fallback)."""

import os
import sys
import numpy as np
from scipy.interpolate import CubicSpline

from .constants import ROOT_DIR

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False
    prange = range

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]

        def wrapper(fn):
            return fn

        return wrapper


# Attempt to import the compiled Fortran OpenMP extension
_fort = None
HAVE_FORTRAN = False
_fortran_dir = os.path.join(ROOT_DIR, "fortran")
try:
    import ms_solver_fort as _fort
    HAVE_FORTRAN = True
except ImportError:
    _orig_path = list(sys.path)
    try:
        if _fortran_dir not in sys.path:
            sys.path.insert(0, _fortran_dir)
        import ms_solver_fort as _fort
        HAVE_FORTRAN = True
    except ImportError:
        HAVE_FORTRAN = False
    finally:
        sys.path = _orig_path


@njit(cache=True)
def _spline_eval_at_index(t, t_grid, i, a, b, c, d):
    dt = t - t_grid[i]
    return a[i] + dt * (b[i] + dt * (c[i] + dt * d[i]))


@njit(cache=True)
def _find_crossing_index(log_az, target_start, end_idx):
    min_val = 1e300
    start_idx = 0
    for idx in range(end_idx):
        val = abs(log_az[idx] - target_start)
        if val < min_val:
            min_val = val
            start_idx = idx
    return start_idx


def build_background_splines(bg_sol, T_span_bg, model):
    """Build cubic spline coefficient tuples for [x, y, z, n, f, dfdx, d2fdx2]."""
    splines = []
    for i in range(bg_sol.shape[0]):
        s = CubicSpline(T_span_bg, bg_sol[i], bc_type="not-a-knot", extrapolate=True)
        splines.append((s.x, s.c[3].copy(), s.c[2].copy(), s.c[1].copy(), s.c[0].copy()))

    x_bg = bg_sol[0]
    for vals in (
        [model.f(x) for x in x_bg],
        [model.dfdx(x) for x in x_bg],
        [model.d2fdx2(x) for x in x_bg],
    ):
        arr = np.asarray(vals, dtype=float)
        s = CubicSpline(T_span_bg, arr, bc_type="not-a-knot", extrapolate=True)
        splines.append((s.x, s.c[3].copy(), s.c[2].copy(), s.c[1].copy(), s.c[0].copy()))
    return splines


def _pack_spline_coefs(bg_coefs):
    """Pack spline coefficient tuples into Fortran column-major (5, n_var, n_pts)."""
    n_var = len(bg_coefs)
    n_pts = len(bg_coefs[0][0])
    bc = np.zeros((5, n_var, n_pts), dtype=np.float64, order="F")
    for i, (t, a, b, c, d) in enumerate(bg_coefs):
        bc[0, i, :] = t
        bc[1, i, : n_pts - 1] = a
        bc[2, i, : n_pts - 1] = b
        bc[3, i, : n_pts - 1] = c
        bc[4, i, : n_pts - 1] = d
    return bc


@njit(cache=True)
def _rhs_eval(vars_8, T, bc, k_rel, ni, S, v0):
    t_grid = bc[0][0]
    i = np.searchsorted(t_grid, T) - 1
    i = max(0, min(i, len(t_grid) - 2))

    y = _spline_eval_at_index(T, t_grid, i, bc[1][1], bc[1][2], bc[1][3], bc[1][4])
    z = _spline_eval_at_index(T, t_grid, i, bc[2][1], bc[2][2], bc[2][3], bc[2][4])
    n_rel = _spline_eval_at_index(T, t_grid, i, bc[3][1], bc[3][2], bc[3][3], bc[3][4]) - ni
    df_val = _spline_eval_at_index(T, t_grid, i, bc[5][1], bc[5][2], bc[5][3], bc[5][4])
    d2f_val = _spline_eval_at_index(T, t_grid, i, bc[6][1], bc[6][2], bc[6][3], bc[6][4])

    Si2 = 1.0 / (S * S)
    v0_dfdx = v0 * df_val * Si2
    dydT = -3.0 * z * y - v0_dfdx
    k2a2 = k_rel * k_rel * np.exp(-2.0 * n_rel)
    m2 = (
        2.5 * y * y
        + 2.0 * y * dydT / z
        + 2.0 * z * z
        + 0.5 * y * y * y * y / (z * z)
        - v0 * d2f_val * Si2
        - k2a2
    )
    v, vT, u, uT, h, hT, g, gT = vars_8
    return np.array([
        vT, -z * vT + v * m2,
        uT, -z * uT + u * m2,
        hT, -z * hT - h * (k2a2 - 2.0 * z * z + 0.5 * y * y),
        gT, -z * gT - g * (k2a2 - 2.0 * z * z + 0.5 * y * y),
    ])


@njit(cache=True)
def _integrate_dp5(
    y0, T_start, T_end, output_t, bc, k_rel, ni, S, v0,
    h_init=1e-2, rtol=1e-8, atol=1e-10, max_steps=200000,
):
    """Dormand-Prince 5(4) adaptive ODE integrator (Hairer, Norsett & Wanner 1993)."""
    a21 = 0.2
    a31 = 3 / 40
    a32 = 9 / 40
    a41 = 44 / 45
    a42 = -56 / 15
    a43 = 32 / 9
    a51 = 19372 / 6561
    a52 = -25360 / 2187
    a53 = 64448 / 6561
    a54 = -212 / 729
    a61 = 9017 / 3168
    a62 = -355 / 33
    a63 = 46732 / 5247
    a64 = 49 / 176
    a65 = -5103 / 18656
    b1 = 35 / 384
    b2 = 0
    b3 = 500 / 1113
    b4 = 125 / 192
    b5 = -2187 / 6784
    b6 = 11 / 84
    c2 = 0.2
    c3 = 0.3
    c4 = 0.8
    c5 = 8 / 9
    d1 = 5179 / 57600
    d2 = 0
    d3 = 7571 / 16695
    d4 = 393 / 640
    d5 = -92097 / 339200
    d6 = 187 / 2100
    d7 = 1 / 40

    n_out = len(output_t)
    out = np.zeros((8, n_out))
    y = y0.copy()
    t = T_start
    h = min(h_init, (T_end - T_start) / 10.0)
    step = 0
    err_prev = 0.0
    oi = 0
    yp = y.copy()
    tp = t
    f0 = _rhs_eval(y, t, bc, k_rel, ni, S, v0)

    while t < T_end and step < max_steps and oi < n_out:
        if t + h > T_end:
            h = T_end - t

        k1 = f0
        k2 = _rhs_eval(y + h * a21 * k1, t + h * c2, bc, k_rel, ni, S, v0)
        k3 = _rhs_eval(y + h * (a31 * k1 + a32 * k2), t + h * c3, bc, k_rel, ni, S, v0)
        k4 = _rhs_eval(y + h * (a41 * k1 + a42 * k2 + a43 * k3), t + h * c4, bc, k_rel, ni, S, v0)
        k5 = _rhs_eval(y + h * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4), t + h * c5, bc, k_rel, ni, S, v0)
        k6 = _rhs_eval(y + h * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5), t + h, bc, k_rel, ni, S, v0)

        y_new = y + h * (b1 * k1 + b2 * k2 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6)
        f0 = _rhs_eval(y_new, t + h, bc, k_rel, ni, S, v0)
        y4 = y + h * (d1 * k1 + d2 * k2 + d3 * k3 + d4 * k4 + d5 * k5 + d6 * k6 + d7 * f0)

        ym = np.maximum(np.abs(y_new), np.abs(y))
        sc = atol + rtol * ym
        err = np.sqrt(np.mean(((y_new - y4) / sc) ** 2))

        if err <= 1.0:
            yp, tp = y, t
            y, t = y_new, t + h

            while oi < n_out and output_t[oi] <= t:
                theta = (output_t[oi] - tp) / h
                out[:, oi] = yp + theta * (y - yp)
                oi += 1

            if err > 0:
                fac = (
                    ((1 / err) ** 0.14 * (err_prev / err) ** 0.08)
                    if err_prev > 0
                    else (1 / err) ** 0.2
                )
                h *= min(5.0, max(0.1, fac))
            err_prev = err
        else:
            if err > 0:
                h *= max(0.1, 0.8 * (1 / err) ** 0.25)

        h = max(h, 1e-8)
        step += 1

    while oi < n_out:
        out[:, oi] = y
        oi += 1
    return out


@njit(parallel=True, cache=True)
def _solve_grid_parallel_numba(
    k_codes, bg_sol_1, bg_sol_2, bg_sol_3, T_span_bg, end_idx, k_start_factor,
    bc, S, v0,
):
    n_modes = len(k_codes)
    P_S_arr = np.zeros(n_modes)
    P_T_arr = np.zeros(n_modes)
    start_idx_arr = np.zeros(n_modes, dtype=np.int64)

    y_end = bg_sol_1[end_idx]
    z_end = bg_sol_2[end_idx]
    n_end = bg_sol_3[end_idx]
    epsH_end = max(y_end**2 / (2.0 * z_end**2), 1e-30)
    log_az = bg_sol_3 + np.log(np.maximum(bg_sol_2, 1e-300))

    for i in prange(n_modes):
        k_code = k_codes[i]
        target_start = np.log(k_code) - np.log(k_start_factor)
        start_idx = _find_crossing_index(log_az, target_start, end_idx)

        ni = bg_sol_3[start_idx]
        t_start = T_span_bg[start_idx]
        t_end = T_span_bg[end_idx]

        k_rel = k_code * np.exp(-ni)
        zc = bc[2]
        t_grid = zc[0]
        s_idx = np.searchsorted(t_grid, t_start) - 1
        s_idx = max(0, min(s_idx, len(t_grid) - 2))
        dt = t_start - t_grid[s_idx]
        zi_eval = zc[1][s_idx] + dt * (zc[2][s_idx] + dt * (zc[3][s_idx] + dt * zc[4][s_idx]))

        yv = zi_eval / k_rel
        vi = 1.0 / np.sqrt(2.0 * k_rel)
        y0_init = np.array([
            vi, k_rel / np.sqrt(2.0 * k_rel) * yv,
            yv * vi, -k_rel / np.sqrt(2.0 * k_rel) * (1 - yv * yv),
            vi, k_rel / np.sqrt(2.0 * k_rel) * yv,
            yv * vi, -k_rel / np.sqrt(2.0 * k_rel) * (1 - yv * yv),
        ])

        output_t = np.array([t_end])
        ms_sol = _integrate_dp5(y0_init, t_start, t_end, output_t, bc, k_rel, ni, S, v0)

        v_f, u_f, h_f, g_f = ms_sol[0, 0], ms_sol[2, 0], ms_sol[4, 0], ms_sol[6, 0]

        n_rel_end = n_end - ni
        inv_A2 = np.exp(-2.0 * n_rel_end)
        zeta2 = (v_f**2 + u_f**2) * inv_A2 * (S**2) / (2.0 * epsH_end)
        P_S_arr[i] = (k_rel**3 * zeta2) / (2.0 * np.pi**2)
        h2 = (h_f**2 + g_f**2) * inv_A2 * (S**2)
        P_T_arr[i] = 4.0 * (k_rel**3 * h2) / (np.pi**2)
        start_idx_arr[i] = start_idx

    return P_S_arr, P_T_arr, start_idx_arr


def solve_ms_grid(
    bg_sol, T_span_bg, end_idx, k_codes, model,
    k_start_factor=100.0, backend="auto", bg_coefs=None,
):
    """Integrate the Mukhanov-Sasaki equations over a grid of comoving k-modes.

    Parameters
    ----------
    backend : {"auto", "fortran", "numba"}
        "auto" uses the compiled Fortran OpenMP solver when available and
        falls back to the parallel Numba DP5 solver otherwise.
    """
    if backend == "auto":
        backend = "fortran" if HAVE_FORTRAN else "numba"

    S = float(model.S)
    v0 = float(model.v0)
    if bg_coefs is None:
        bg_coefs = build_background_splines(bg_sol, T_span_bg, model)

    k_codes = np.asarray(k_codes, dtype=np.float64)

    if backend == "fortran":
        if not HAVE_FORTRAN:
            raise RuntimeError(
                "Fortran MS solver not compiled. Build it with `make -C fortran` "
                "or pass backend='numba'."
            )
        bc_arr = _pack_spline_coefs(bg_coefs)
        return _fort.solve_ms_grid(
            k_codes,
            bc_arr,
            np.asarray(bg_sol[0], dtype=np.float64),
            np.asarray(bg_sol[1], dtype=np.float64),
            np.asarray(bg_sol[2], dtype=np.float64),
            np.asarray(bg_sol[3], dtype=np.float64),
            np.asarray(T_span_bg, dtype=np.float64),
            int(end_idx),
            float(k_start_factor),
            S,
            v0,
            0.0,
            1,  # spline-based potential derivatives (EzquiagaCHIModel)
        )

    if backend == "numba":
        return _solve_grid_parallel_numba(
            k_codes,
            np.asarray(bg_sol[1], dtype=np.float64),
            np.asarray(bg_sol[2], dtype=np.float64),
            np.asarray(bg_sol[3], dtype=np.float64),
            np.asarray(T_span_bg, dtype=np.float64),
            int(end_idx),
            float(k_start_factor),
            bg_coefs,
            S,
            v0,
        )

    raise ValueError(f"Unknown backend '{backend}'. Choose 'auto', 'fortran', or 'numba'.")
