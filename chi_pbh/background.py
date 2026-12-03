"""Exact numerical background ODE integration (adapted from numinflation)."""

import numpy as np
from scipy.integrate import solve_ivp

from .constants import S as DEFAULT_S


# Integrator settings of the paper runs (inf_dyn_background.BG_SOLVER in the
# analysis code).
BG_SOLVER = dict(method="LSODA", rtol=1e-10, atol=1e-12)

def run_background_simulation(model, T_span):
    """
    Integrates the background field equations (phi, phi_dot, H) over physical time T.
    
    The system maps the specific potential geometry V(phi) into the
    exact dynamic background evaluation, avoiding analytical slow-roll approximations.
    """
    phi0, y0, zi, Ni = model.get_initial_conditions()
    v0 = model.v0
    S = model.S

    def bg_derivs(T, var):
        [x, y, z, n] = var
        dxdT = y
        dydT = -3*z*y - v0*model.dfdx(x)/S**2 
        dzdT = -0.5*y**2
        dndT = z # d(ln A)/dT = H = z
        return [dxdT, dydT, dzdT, dndT]

    # Stop shortly after inflation ends instead of always running to
    # T_span[-1].  The post-inflation oscillations are never used (the MS
    # solver stops at the end of inflation), and integrating hundreds of
    # time units of them is slow and eventually unstable: the Friedmann
    # constraint, which this system does not enforce, drifts until H
    # crosses zero and the solver crawls.
    #
    # Each upward crossing of eps_H = 1 stops the integration; we then
    # continue for `tail` (twice the window find_end_of_inflation averages
    # over) and stop for good if eps_H stayed >= 1 on average, i.e. this was
    # the end of inflation and not a transient USR spike.  Unfilled output
    # points repeat the last state so the array stays aligned with T_span.
    def eps_up(T, var):
        return var[1]**2 - 2.0 * var[2]**2          # eps_H = 1  <=>  y^2 = 2 z^2
    eps_up.terminal = True
    eps_up.direction = 1

    def h_zero(T, var):
        return var[2]
    h_zero.terminal = True
    h_zero.direction = -1

    T_span = np.asarray(T_span, dtype=float)
    n_out = len(T_span)
    tail = 2.0 * max(20, int(n_out * 0.05)) * (T_span[-1] - T_span[0]) / max(n_out - 1, 1)
    opts = dict(BG_SOLVER, max_step=np.inf)

    cols, t_now, state, done = [], T_span[0], np.array([phi0, y0, zi, Ni], float), False
    first = True
    while not done and t_now < T_span[-1]:
        sel = (T_span >= t_now) if first else (T_span > t_now)
        sol = solve_ivp(bg_derivs, (t_now, T_span[-1]), state, t_eval=T_span[sel],
                        events=[eps_up, h_zero], **opts)
        first = False
        cols.append(sol.y)
        if sol.status != 1 or sol.t_events[1].size:            # reached T_max, or H = 0
            break
        t_now, state = sol.t_events[0][0], sol.y_events[0][0]   # eps_H crossed 1
        t_stop = min(t_now + tail, T_span[-1])
        sel = (T_span > t_now) & (T_span <= t_stop)
        sol2 = solve_ivp(bg_derivs, (t_now, t_stop), state, t_eval=T_span[sel],
                         events=[h_zero], **opts)
        cols.append(sol2.y)
        if sol2.y.shape[1]:
            eps = sol2.y[1]**2 / (2.0 * sol2.y[2]**2)
            done = bool(np.mean(eps) >= 1.0) or sol2.status == 1
        t_now = sol2.t[-1] if sol2.t.size else t_stop
        state = sol2.y[:, -1] if sol2.y.shape[1] else state
        if sol2.status == 1:
            break

    y = np.concatenate([c for c in cols if c.shape[1]], axis=1)
    if y.shape[1] < n_out:
        y = np.concatenate([y, np.repeat(y[:, -1:], n_out - y.shape[1], axis=1)], axis=1)
    return y


def get_derived_quantities(sol_data, model):
    """Extract e-folds N, Hubble-flow parameters eps1/eps2, and slow-roll estimates."""
    x, y, z, n = sol_data
    v0 = model.v0
    S = model.S
    Ni = model.get_initial_conditions()[3]

    N = n - Ni

    with np.errstate(divide="ignore", invalid="ignore"):
        epsH = y**2 / (2 * z**2)
        yz = y * z
        yz_safe = np.where(yz >= 0, np.maximum(yz, 1e-30), np.minimum(yz, -1e-30))
        etaH = -(-3 * z * y - v0 * model.dfdx(x) / S**2) / yz_safe

        eps1 = epsH
        log_eps1 = np.log(np.where(eps1 > 0, eps1, np.nan))
        eps2 = np.gradient(log_eps1, N)

        ns = 1 + 2 * etaH - 4 * epsH
        r = 16 * epsH
        Ps = (S * z) ** 2 / (8 * np.pi**2 * epsH)
        Pt = 2 * (S * z) ** 2 / (np.pi**2)

    return {
        "N": N,
        "epsH": epsH,
        "etaH": etaH,
        "eps1": eps1,
        "eps2": eps2,
        "ns": ns,
        "r": r,
        "Ps": Ps,
        "Pt": Pt,
        "n": n,
    }


def find_end_of_inflation(epsH, window_frac=0.05):
    """Find the index where eps_H permanently crosses 1 (end of inflation).

    Returns -1 if inflation never starts or never ends within the integration.
    """
    window = max(20, int(len(epsH) * window_frac))

    start_idx = -1
    for idx, eps in enumerate(epsH):
        if eps < 1.0:
            start_idx = idx
            break
    if start_idx == -1:
        return -1

    candidates = [
        i for i in range(start_idx + 1, len(epsH))
        if epsH[i - 1] < 1.0 and epsH[i] >= 1.0
    ]
    if not candidates:
        return -1

    for idx in candidates:
        end = min(idx + window, len(epsH))
        if np.mean(epsH[idx:end]) >= 1.0:
            return idx

    if epsH[-1] >= 1.0:
        for idx in range(len(epsH) - 1, start_idx - 1, -1):
            if epsH[idx] < 1.0:
                return idx + 1

    return -1


def compute_ps_sr(bg_sol, end_idx, S=DEFAULT_S):
    """Compute slow-roll horizon-crossing power spectrum P_S(k) in code units."""
    _, y, z, n = bg_sol
    epsH = y**2 / (2 * z**2)
    k_cu = np.exp(n[: end_idx + 1]) * z[: end_idx + 1] * S
    e = epsH[: end_idx + 1]
    P_S = np.where(
        np.isfinite(e) & (e > 0),
        (S * z[: end_idx + 1]) ** 2 / (8 * np.pi**2 * e),
        np.nan,
    )
    return k_cu, P_S, e
