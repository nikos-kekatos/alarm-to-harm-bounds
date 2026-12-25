#!/usr/bin/env python3
"""Heating-time bound of the temperature alarm with a proven bound on the integrals of |h(t)|.

h(t) = C exp(At) E is the impulse response from one inverter to one line flow. On a grid step of length d,
let I be the signed integral of h, which the matrix exponential gives without quadrature, and let L bound |h'|.
If h has no zero in the step, the integral of |h| is |I|. If it has one, |h| <= L d there, so the integral is at
most L d^2. The integral of |h| is therefore at most max(|I|, L d^2) in every step. L and the tail come from the
modal form h(t) = sum_i c_i exp(lambda_i t). The reactive-power states reachable by an attack are bounded in the
same way, and the condition after the isolation is checked between grid points with a derivative bound.
All bounds are inflated by a relative 1e-9 for rounding. Output: results/e5_thermal_bound_certified.json
"""
import json, math, os, sys
import numpy as np
from scipy.linalg import expm
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plant  # noqa: E402
RES = os.path.join(HERE, "..", "..", "results")
DT, ALARM, T_END, INFL = 2.0, 65.0, 60.0, 1 + 1e-9


def abs_integral(A, E, C, d):
    """Elementwise upper bound and grid value of the integral of |C exp(At) E| over [0, inf)."""
    n, m = E.shape
    M = np.zeros((n + m, n + m)); M[:n, :n] = A; M[:n, n:] = E
    Md = expm(M * d); Ad, V = Md[:n, :n], Md[:n, n:].copy()
    lam, X = np.linalg.eig(A); Xi = np.linalg.inv(X)
    assert np.linalg.norm(X @ np.diag(lam) @ Xi - A) < 1e-10 * np.linalg.norm(A) and lam.real.max() < 0
    c = np.abs(np.einsum("ri,im->rmi", C @ X, Xi @ E))        # |c_i| per (row, input, mode)
    ub = np.zeros((C.shape[0], m)); grid = np.zeros_like(ub)
    for j in range(int(round(T_END / d))):
        I = np.abs(C @ V); L = c @ (np.abs(lam) * np.exp(lam.real * j * d))
        ub += np.maximum(I, L * d * d); grid += I; V = Ad @ V
    ub += c @ (np.exp(lam.real * T_END) / -lam.real)
    return ub * INFL, grid


def run(rho, d):
    m = plant.Model("A1", 5.0, tau_th_min=10.0); m.set_box_A1(rho); B = plant.Base.get()
    r = np.maximum(-m.a_lo, m.a_hi); iq = m.iq; A = m.A[np.ix_(iq, iq)]; E = m.E[iq]
    other = [i for i in range(m.A.shape[0]) if i not in set(np.arange(m.A.shape[0])[iq])]
    assert np.all(m.A[np.ix_(iq, other)] == 0)
    w, g = [], []
    for key in ("Pl", "Ql"):
        C, D = m.C[key]; assert np.all(C[:, other] == 0)
        u, v = abs_integral(A, E, C[:, iq], d)
        w.append((u @ r + np.abs(D) @ r) * INFL); g.append(v @ r + np.abs(D) @ r)
    P0, Q0, kap = np.abs(B["P0"]), np.abs(B["Q0"]), B["kap"]
    U = ((P0 + w[0]) ** 2 + (Q0 + w[1]) ** 2) * INFL; Tu = (plant.T_AMB + kap * U) * INFL
    ok = Tu > plant.T_MAX; h = np.full(len(Tu), np.inf)
    h[ok] = m.tth * np.log((Tu[ok] - ALARM) / (Tu[ok] - plant.T_MAX)) / INFL
    l = int(np.argmin(h)); G = float(h[l] - DT)
    # after the isolation: dq(t) = exp(At) dq0 with |dq0| <= rq
    rq = abs_integral(A, E, np.eye(len(A)), d)[0] @ r
    lam, X = np.linalg.eig(A); Xi = np.linalg.inv(X); s = 0.01; umax = 0.0; M = np.eye(len(A)); As = expm(A * s)
    def flow(F, M, t):
        lip = np.abs(np.einsum("ri,im->rmi", F @ X, Xi)) @ (np.abs(lam) * np.exp(lam.real * t))
        return (np.abs(F @ M) + s * lip) @ rq * INFL
    for j in range(int(T_END / s)):
        u = plant.T_AMB + kap * ((P0 + flow(B["FPq"], M, j * s)) ** 2 + (Q0 + flow(B["FQq"], M, j * s)) ** 2)
        umax = max(umax, float(u.max())); M = As @ M
    tail = lambda F: np.abs(np.einsum("ri,im->rmi", F @ X, Xi)) @ np.exp(lam.real * T_END) @ rq * INFL
    umax = max(umax, float((plant.T_AMB + kap * ((P0 + tail(B["FPq"])) ** 2 + (Q0 + tail(B["FQq"])) ** 2)).max()))
    return dict(rho=rho, step_s=d, line=str(B["lines"][l]), dP=float(w[0][l]), dQ=float(w[1][l]), dP_grid=float(g[0][l]),
                dQ_grid=float(g[1][l]), Tu=float(Tu[l]), heating_s=float(h[l]), B_s=G,
                budget_iso_s=(math.ceil(G / DT) - 1) * DT, T_after_isolation_max=umax)


if __name__ == "__main__":
    rows = [run(rho, d) for rho in (0.35, 0.4) for d in (0.02, 0.002)]
    json.dump(dict(rows=rows), open(os.path.join(RES, "e5_thermal_bound_certified.json"), "w"), indent=1)
    for r in rows: print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
