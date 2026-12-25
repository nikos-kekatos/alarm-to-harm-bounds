#!/usr/bin/env python3
"""Worst-case time to harm under amplitude- AND ramp-limited attacks (LP).

Attack set (onset at k = 0, a_{-1} = 0):
    |a_k| <= rho,   |a_k - a_{k-1}| <= r * dt
The ramp limit models a control channel whose commands are rate-limited
(EMS/AGC ramp limits, IEEE 1547 DER ramp rates) or an attacker who stays under a
rate monitor.  It does NOT model the plant's own generation-rate constraint,
which saturates the defending controller as well and makes the plant nonlinear.

For x0 = 0 the attack support a_t* = max_a y_t is an LP:
    max  sum_{k<t} g_{t-1-k} a_k + d a_t   s.t. the constraints above.
Because a zero prefix is admissible, a_t* is non-decreasing in t (an attack can
be delayed), so T_hit is found by bisection.  With an initial box X0 the
x0 term is additive and independent of a, so
    max y_t = x0_upper_t + a_t*   (the set is symmetric in a),
and T_hit(X0) <= T_hit(0) is found by a scan below T_hit(0).
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import diags, vstack, csr_matrix


def _ramp_rows(m, step):
    """A_ub, b_ub for |a_k - a_{k-1}| <= step, k = 0..m-1, with a_{-1} = 0."""
    D = diags([np.ones(m), -np.ones(m - 1)], [0, -1], shape=(m, m), format="csr")
    A = vstack([D, -D], format="csr")
    b = np.full(2 * m, step)
    return A, b


def attack_support(g, d, rho, ramp_step, t):
    """Max of y_t over admissible attacks; returns (value, attack a_0..a_t)."""
    m = t + 1
    c = np.zeros(m)
    if t > 0:
        c[:t] = g[t - 1::-1][:t]          # coefficient of a_k is g_{t-1-k}
    c[t] = d
    if ramp_step is None or ramp_step >= 2 * rho:
        a = rho * np.where(c >= 0, 1.0, -1.0)
        return float(c @ a), a
    A, b = _ramp_rows(m, ramp_step)
    res = linprog(-c, A_ub=A, b_ub=b, bounds=[(-rho, rho)] * m, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return float(-res.fun), res.x


def T_hit(g, d, rho, ramp_step, theta, n_max, x0_upper=None):
    """First step t <= n_max with max y_t >= theta; returns (t or None, attack).

    x0_upper[t] = max over X0 of the free response (from time_to_harm.x0_support)."""
    val = lambda t: attack_support(g, d, rho, ramp_step, t)

    def first_at_least(level):
        """Smallest t with attack support >= level (monotone), or None."""
        if val(n_max)[0] < level:
            return None
        lo, hi = -1, n_max
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if val(mid)[0] >= level:
                hi = mid
            else:
                lo = mid
        return hi

    t0 = first_at_least(theta)
    if x0_upper is None:
        return (None, None) if t0 is None else (t0, val(t0)[1])
    # x0 can only make harm earlier; it adds at most M, so harm needs
    # attack support >= theta - M, which bounds the scan from below.
    M = float(np.max(x0_upper[: n_max + 1]))
    t_lb = first_at_least(theta - M)
    if t_lb is None:
        return None, None
    upper = t0 if t0 is not None else n_max
    for t in range(t_lb, upper + 1):
        vt, at = val(t)
        if x0_upper[t] + vt >= theta:
            return t, at
    return None, None
