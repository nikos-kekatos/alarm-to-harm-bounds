#!/usr/bin/env python3
"""Exact worst-case time-to-harm for an LTI plant under box-bounded attacks.

For x+ = Ad x + Ed a, x0 = 0, |a_k| <= rho, and an output y_t = l x_t + d a_t,
the largest value any admissible attack can drive y_t to is the support function

    h_t = rho * ( |d| + sum_{j=0}^{t-1} |l Ad^j Ed| ),

attained by the bang-bang attack a_k = rho * sign(l Ad^{t-1-k} Ed).  The set
{y_t} is symmetric, so the two-sided unsafe set |y| >= theta is reached at

    T_hit = min{ t : h_t >= theta }.

This is exact (no over-approximation) because the unsafe set is a pair of
half-spaces in y and the attack set is a box; zonotopes or LPs are only needed
once the monitor adds constraints on the attack (L2) or the plant is nonlinear.  The witness attack is
returned and re-simulated, so every T_hit is backed by a concrete trajectory.

INITIAL UNCERTAINTY.  With x0 in the box X0 = {c + diag(r) e : |e|_inf <= 1}
the support function gains the exact term

    max_{x0 in X0} +-(l Ad^t x0) = +-(l Ad^t c) + sum_i |(l Ad^t)_i| r_i ,

so T_hit stays exact (a box is a zonotope; the support function of a Minkowski
sum is the sum of support functions).  h_t is then no longer monotone in t (the
x0 term decays), but T_hit is still the first crossing.  The witness picks
x0 = c +- r * sign(l Ad^t).

With attack-independent detection latency delta and response time tau,
delta* = T_hit - tau  (one forward pass, no bisection).
"""
import numpy as np
import lfc


def impulse(Ad, Ed, l, n_steps):
    """g_j = l Ad^j Ed, j = 0..n_steps-1."""
    g = np.empty(n_steps)
    v = Ed.copy()
    for j in range(n_steps):
        g[j] = l @ v
        v = Ad @ v
    return g


def free_response(Ad, l, n_steps):
    """L_t = l Ad^t, t = 0..n_steps (rows)."""
    L = np.empty((n_steps + 1, Ad.shape[0]))
    v = l.copy()
    for t in range(n_steps + 1):
        L[t] = v
        v = v @ Ad
    return L


def x0_support(L, c, r):
    """(upper, lower) support of l Ad^t x0 over the box X0, for every t."""
    mid = L @ c
    spread = np.abs(L) @ r
    return mid + spread, mid - spread


def worst_case_T_hit(g, d, rho, theta, dt, x0_sup=None):
    """Return (T_hit_seconds or None, step index, sign of the side hit).

    x0_sup = (upper, lower) arrays from x0_support, or None for x0 = 0."""
    att = rho * (abs(d) + np.concatenate(([0.0], np.cumsum(np.abs(g)))))
    if x0_sup is None:
        up, lo = att, -att
    else:
        n = att.size
        up, lo = x0_sup[0][:n] + att, x0_sup[1][:n] - att
    hit = (up >= theta) | (lo <= -theta)
    idx = np.flatnonzero(hit)
    if idx.size == 0:
        return None, None, None
    t = int(idx[0])
    return t * dt, t, (1.0 if up[t] >= theta else -1.0)


def step_T_hit(g, d, rho, theta, dt):
    """Time to harm under the naive constant attack a = +rho or -rho."""
    y = rho * (d + np.concatenate(([0.0], np.cumsum(g))))
    idx = np.flatnonzero(np.abs(y) >= theta)
    if idx.size == 0:
        return None
    return int(idx[0]) * dt


def witness(g, d, rho, t, side=1.0, L=None, c=None, r=None):
    """Bang-bang attack a_0..a_t (and extreme x0, if a box is given) attaining
    the support on the given side at step t."""
    a = np.empty(t + 1)
    for k in range(t):
        a[k] = side * rho * (np.sign(g[t - 1 - k]) if g[t - 1 - k] != 0 else 1.0)
    a[t] = side * rho * (np.sign(d) if d != 0 else 1.0)
    x0 = None
    if L is not None:
        x0 = c + side * r * np.sign(L[t])
    return a, x0


def check_witness(Ad, Ed, l, d, a, theta, x0=None):
    xs = lfc.simulate(Ad, Ed, a[:-1], x0)
    y = l @ xs[-1] + d * a[-1]
    return bool(abs(y) >= theta - 1e-9), float(y)
