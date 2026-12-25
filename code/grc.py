#!/usr/bin/env python3
"""Two-area LFC with the generation-rate constraint (GRC): bracket the
worst-case time to harm.

The GRC limits the mechanical power of every area, |dPm_i/dt| <= g (non-reheat
thermal: 10 %/min ~ 0.0017 pu/s).  The plant becomes piecewise affine, so the
exact support-function computation no longer applies.  We bracket T_hit:

LOWER BOUND (certified).  Whatever the governors and AGC command, Pm_i obeys the
rate limit.  Replace the governor/turbine/AGC states by treating Pm_1, Pm_2 as
free inputs with |Pm_i(0)| <= r0 and |dPm_i/dt| <= g.  The remaining plant
(f1, f2, Ptie) is linear in (Pm_1, Pm_2, PL_1), so

    max y_t = A_t (attack) + P1_t + P2_t (generators) + E_t (ZOH slack) + X_t (x0)

with every term an independent LP or closed form (the constraint sets are
separable).  A, P1, P2, E are non-decreasing in t (a zero prefix is admissible),
X is bounded by its maximum M, so T_lb is found by bisection on A+P+E >= theta-M
followed by a scan.  Pm is continuous and piecewise smooth while the model holds
inputs over dt: the slack term E admits any extra |e| <= g*dt on each Pm sample,
which covers the within-step drift.  Fully adversarial generators make the bound
conservative, by up to roughly 2*g*T of mechanical power.

UPPER BOUND (achieved).  Simulate the full nonlinear plant (9 states, GRC as
saturation of dPm/dt, fourth-order Runge-Kutta) from equilibrium against a batch
of admissible attacks (step, square waves, the linear-model optimum, random
search with local refinement) and constant background imbalances at the corners
of |w_i| <= eps; the earliest harm found at a sample instant is T_ub.

INITIAL CONDITION.  Equilibrium plus background load noise |w_i| <= eps (see
lfc.py).  An independent box on the states is not used: its corners are not in
power balance, and under the GRC an imbalance of 0.01 pu alone drifts the
frequency by ~0.06 Hz/s for ~6 s.
Every T_ub is a concrete trajectory.

With g = infinity the simulator must reproduce the linear results (checked in
run_e2_lfc_grc.py).
"""
import numpy as np
from scipy.linalg import expm
import lfc
import ramp_attack as ra
import time_to_harm as tth

G_GRC = 0.1 / 60.0          # pu/s, 10 %/min


# --------------------------------------------------------------------------- #
# reduced linear model (f1, f2, Ptie) with inputs (Pm1, Pm2, PL1)
# --------------------------------------------------------------------------- #
def reduced(p=lfc.P):
    Kp, Tp, T = p["Kp"], p["Tp"], p["T"]
    A = np.array([[-1 / Tp, 0.0, -Kp / Tp],
                  [0.0, -1 / Tp, Kp / Tp],
                  [T, -T, 0.0]])
    Bm = np.array([[Kp / Tp, 0.0, -Kp / Tp, 0.0],      # columns: Pm1, Pm2, PL1, PL2
                   [0.0, Kp / Tp, 0.0, -Kp / Tp],
                   [0.0, 0.0, 0.0, 0.0]])
    return A, Bm


def reduced_discrete(dt, p=lfc.P):
    A, Bm = reduced(p)
    n, m = Bm.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A; M[:n, n:] = Bm
    Md = expm(M * dt)
    return Md[:n, :n], Md[:n, n:], A, Bm


def reduced_output(sig, p=lfc.P):
    """y = l z + dvec . u  for u = (Pm1, Pm2, PL1, PL2)."""
    A, Bm = reduced(p)
    if sig == "f1":
        return np.array([1.0, 0, 0]), np.zeros(4)
    if sig == "Ptie":
        return np.array([0, 0, 1.0]), np.zeros(4)
    if sig == "rocof1":
        return A[0].copy(), Bm[0].copy()
    raise KeyError(sig)


def _ramped_support(g, d, amp0, step, t, amp=None):
    """max sum_{k<t} g_{t-1-k} u_k + d u_t  s.t. |u_0| <= amp0 (plus |u|<=amp
    if given) and |u_k - u_{k-1}| <= step for k >= 1.  LP."""
    from scipy.optimize import linprog
    from scipy.sparse import diags, vstack
    m = t + 1
    c = np.zeros(m)
    if t > 0:
        c[:t] = g[t - 1::-1][:t]
    c[t] = d
    if m == 1:
        return abs(c[0]) * amp0
    D = diags([np.ones(m - 1), -np.ones(m - 1)], [1, 0], shape=(m - 1, m), format="csr")
    Aub = vstack([D, -D], format="csr")
    bub = np.full(2 * (m - 1), step)
    hi = np.full(m, np.inf if amp is None else amp)
    lo = -hi
    lo[0], hi[0] = -amp0, amp0
    res = linprog(-c, A_ub=Aub, b_ub=bub, bounds=list(zip(lo, hi)), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return float(-res.fun)


class LowerBound:
    """Certified lower bound on T_hit for one unsafe spec."""

    def __init__(self, sig, dt, n, x0_half, pm0, g=G_GRC, eps=0.0, p=lfc.P):
        Ad, Bd, _, _ = reduced_discrete(dt, p)
        l, dvec = reduced_output(sig, p)
        self.dt, self.n, self.g = dt, n, g
        self.imp = [tth.impulse(Ad, Bd[:, i], l, n) for i in range(4)]
        self.d = dvec
        self.pm0 = pm0
        L = tth.free_response(Ad, l, n)
        self.X = tth.x0_support(L, np.zeros(3), np.asarray(x0_half))[0]
        self.M = float(np.max(self.X))
        # ZOH slack: |e_k| <= g*dt on each Pm sample, unconstrained in time
        self.E = np.zeros(n + 1)
        for i in (0, 1):
            cum = np.concatenate(([0.0], np.cumsum(np.abs(self.imp[i]))))
            self.E += g * dt * (abs(self.d[i]) + cum)
        # background load noise |w_i| <= eps on both areas (closed form, monotone)
        for i in (2, 3):
            cum = np.concatenate(([0.0], np.cumsum(np.abs(self.imp[i]))))
            self.E += eps * (abs(self.d[i]) + cum)
        self._P = {}

    def P(self, t):
        if t not in self._P:
            self._P[t] = sum(_ramped_support(self.imp[i], self.d[i], self.pm0,
                                             self.g * self.dt, t) for i in (0, 1))
        return self._P[t]

    def T_lb(self, theta, attack_support):
        """attack_support(t) -> max attack contribution (non-decreasing)."""
        tot = lambda t: attack_support(t) + self.P(t) + self.E[t]

        def first(level):
            if tot(self.n) < level:
                return None
            lo, hi = -1, self.n
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if tot(mid) >= level:
                    hi = mid
                else:
                    lo = mid
            return hi
        t_lb = first(theta - self.M)
        if t_lb is None:
            return None
        t0 = first(theta)
        upper = self.n if t0 is None else t0
        for t in range(t_lb, upper + 1):
            if tot(t) + self.X[t] >= theta:
                return t * self.dt
        return None

    def load_attack(self, rho, ramp):
        """Attack term for the load channel (PL1), memoised per t."""
        cache = {}
        g, d = self.imp[2], self.d[2]

        def f(t):
            if t not in cache:
                step = None if ramp is None else ramp * self.dt
                cache[t] = ra.attack_support(g, d, rho, step, t)[0]
            return cache[t]
        return f


# --------------------------------------------------------------------------- #
# nonlinear simulator (full 9-state plant with GRC), batched
# --------------------------------------------------------------------------- #
def simulate_batch(attacks, channel, x0s, sig, theta, dt_a, g=G_GRC, dt_sim=0.005,
                   horizon=120.0, p=lfc.P, w=None, method="euler", at_samples=False):
    """attacks: (B, K) piecewise-constant on dt_a; x0s: (B, 9); w: (B, 2)
    constant background load imbalance per area (or None).
    method: "euler" or "rk4" (the input is constant over each step).
    at_samples: evaluate harm only at the sample instants k*dt_a, as the time to harm is defined.
    Returns first-harm time per trajectory (np.inf if none)."""
    Kp, Tp, Tt, Tg, R, B_, T, Ki = (p[k] for k in ("Kp", "Tp", "Tt", "Tg", "R", "B", "T", "Ki"))
    X = np.array(x0s, float)
    nb = X.shape[0]
    hit = np.full(nb, np.inf)
    steps = int(round(horizon / dt_sim))
    per = int(round(dt_a / dt_sim))
    K = attacks.shape[1]
    w = np.zeros((nb, 2)) if w is None else np.asarray(w, float)
    for s in range(steps + 1):
        k = min(s // per, K - 1)
        a = attacks[:, k]
        PL1 = (a if channel == "load" else 0.0) + w[:, 0]
        PL2 = w[:, 1]
        ua = a if channel == "agc" else 0.0

        def rhs(X):
            f1, Pm1, Pv1, f2, Pm2, Pv2, Pt, z1, z2 = X.T
            u1 = -Ki * z1 + ua
            u2 = -Ki * z2
            df1 = (Kp / Tp) * (Pm1 - PL1 - Pt) - f1 / Tp
            df2 = (Kp / Tp) * (Pm2 - PL2 + Pt) - f2 / Tp
            dPm1 = np.clip((Pv1 - Pm1) / Tt, -g, g)
            dPm2 = np.clip((Pv2 - Pm2) / Tt, -g, g)
            dPv1 = (u1 - f1 / R - Pv1) / Tg
            dPv2 = (u2 - f2 / R - Pv2) / Tg
            return np.stack([df1, dPm1, dPv1, df2, dPm2, dPv2, T * (f1 - f2),
                             B_ * f1 + Pt, B_ * f2 - Pt], 1)
        k1 = rhs(X)
        if not at_samples or s % per == 0:
            y = {"f1": X[:, 0], "Ptie": X[:, 6], "rocof1": k1[:, 0]}[sig]
            newly = (np.abs(y) >= theta) & np.isinf(hit)
            hit[newly] = s * dt_sim
            if np.all(np.isfinite(hit)):
                break
        if method == "rk4":
            k2 = rhs(X + dt_sim / 2 * k1); k3 = rhs(X + dt_sim / 2 * k2); k4 = rhs(X + dt_sim * k3)
            X = X + dt_sim / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            X = X + dt_sim * k1
    return hit


def project_ramp(a, rho, step):
    """Make attack sequences admissible: clip amplitude, then enforce ramp."""
    a = np.clip(a, -rho, rho)
    if step is None:
        return a
    out = np.empty_like(a)
    prev = np.zeros(a.shape[0])
    for k in range(a.shape[1]):
        prev = np.clip(a[:, k], prev - step, prev + step)
        out[:, k] = prev
    return out


def candidate_attacks(rho, ramp, dt_a, horizon, rng, lin_witness=None, n_random=96):
    K = int(round(horizon / dt_a)) + 1
    tgrid = np.arange(K) * dt_a
    C = [np.full(K, rho), np.full(K, -rho)]
    for period in (0.5, 1.0, 1.8, 2.5, 4.0, 8.0, 16.0, 40.0):
        sq = rho * np.sign(np.sin(2 * np.pi * tgrid / period) + 1e-12)
        C += [sq, -sq]
    if lin_witness is not None:
        w = np.zeros(K)
        w[:min(K, len(lin_witness))] = lin_witness[:K]
        if len(lin_witness) < K:
            w[len(lin_witness):] = lin_witness[-1]
        C += [w, -w]
    for _ in range(n_random):
        nseg = rng.integers(2, 25)
        cuts = np.sort(rng.choice(np.arange(1, K), nseg - 1, replace=False))
        vals = rng.choice([-rho, rho], nseg) * rng.uniform(0.3, 1.0, nseg)
        seg = np.zeros(K)
        for v, lo_, hi_ in zip(vals, np.concatenate(([0], cuts)), np.concatenate((cuts, [K]))):
            seg[lo_:hi_] = v
        C.append(seg)
    step = None if ramp is None else ramp * dt_a
    return project_ramp(np.array(C), rho, step)


def T_ub(channel, sig, theta, rho, ramp, eps, dt_a, horizon, g=G_GRC, seed=0,
         lin_witness=None, refine_rounds=2, p=lfc.P, method="rk4", dt_sim=0.01):
    """Earliest harm found from equilibrium, with constant background imbalance
    at the corners of |w_i| <= eps (admissible noise)."""
    rng = np.random.default_rng(seed)
    C = candidate_attacks(rho, ramp, dt_a, horizon, rng, lin_witness)
    ws = [np.zeros(2)] if eps == 0 else [np.array([s1, s2]) * eps
                                        for s1 in (1, -1) for s2 in (1, -1)]

    def run(Cset):
        A = np.repeat(Cset, len(ws), 0)
        W = np.tile(np.array(ws), (Cset.shape[0], 1))
        h = simulate_batch(A, channel, np.zeros((A.shape[0], 9)), sig, theta, dt_a, g,
                           dt_sim=dt_sim, horizon=horizon, p=p, w=W, method=method, at_samples=True)
        return h.reshape(Cset.shape[0], len(ws)).min(1)

    h = run(C)
    step = None if ramp is None else ramp * dt_a
    for _ in range(refine_rounds):
        best = C[np.argsort(h)[:8]]
        pert = np.repeat(best, 8, 0) + rng.normal(0, 0.3 * rho, (best.shape[0] * 8, C.shape[1]))
        pert = project_ramp(pert, rho, step)
        hp = run(pert)
        C = np.vstack([C, pert]); h = np.concatenate([h, hp])
    tbest = float(np.min(h))
    return (None if np.isinf(tbest) else tbest)
