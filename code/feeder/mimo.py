#!/usr/bin/env python3
"""Multi-input versions of the time-to-harm and slack computations.

code/time_to_harm.py, code/ramp_attack.py and code/slack.py are written for one
attack channel.  The feeder has one channel per compromised inverter, so this
module carries the same arguments over to a vector attack a_k in a box
[lo, hi] (0 in the box) and checks itself against the single-channel code
(tests at the bottom; `python mimo.py`).

  L1.  y_t = sum_{k<t} H_{t-1-k} a_k + D a_t,  H_j = c Ad^j Bd (row vector).
       The support over the box separates per channel and per step:
           h_t = sum_i [ max(D_i lo_i, D_i hi_i) + sum_{j<t} max(H_ji lo_i, H_ji hi_i) ],
       non-decreasing in t, so T_hit = first t with h_t >= margin is exact.
       Ramp limits |a_ik - a_i,k-1| <= r_i dt keep the LP separable per channel,
       so the support is a sum of ramp_attack.attack_support values.
  L2.  Silence of a conjunction of linear threshold monitors couples the
       channels, so feasible(s, gap) is one LP over all channels (HiGHS).
       Monotonicity in s and gap is the zero-prefix / delay argument of slack.py,
       which holds because 0 is in the box and x0 = 0 (equilibrium).
  Certified.  CertifiedSlack of slack.py with a vector input: free x0 in a box
       over R_inf (reach_box, geometric tail bound, 1.5 margin), silence on a
       window of K samples, harm at K + gap.
"""
import os
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack, diags, hstack as sphstack

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import ramp_attack as ra          # noqa: E402

FAILURES = []
LP_TIME_LIMIT = 120.0     # s per LP and method; on failure the check counts as harm feasible


# --------------------------------------------------------------------------- #
# impulse responses
# --------------------------------------------------------------------------- #
def impulse_rows(Ad, Bd, C, N):
    """H[j] = C Ad^j Bd, j = 0..N-1; C has shape (rows, nx).  Returns (N, rows, nin)."""
    H = np.empty((N, C.shape[0], Bd.shape[1]))
    V = Bd.copy()
    for j in range(N):
        H[j] = C @ V
        V = Ad @ V
    return H


def free_rows(Ad, C, N):
    """L[t] = C Ad^t, t = 0..N.  Returns (N+1, rows, nx)."""
    L = np.empty((N + 1, C.shape[0], Ad.shape[0]))
    V = C.copy()
    for t in range(N + 1):
        L[t] = V
        V = V @ Ad
    return L


# --------------------------------------------------------------------------- #
# L1: box support, witness, step attack, ramp support
# --------------------------------------------------------------------------- #
def box_support(H, D, lo, hi):
    """h_t, t = 0..N for one output row: H (N, nin), D (nin,)."""
    per = np.maximum(H * lo, H * hi).sum(axis=1)
    d0 = float(np.maximum(D * lo, D * hi).sum())
    return d0 + np.concatenate(([0.0], np.cumsum(per)))


def first_hit(h, margin):
    idx = np.flatnonzero(h >= margin)
    return int(idx[0]) if idx.size else None


def box_witness(H, D, lo, hi, t):
    """Attack a_0..a_t (shape (t+1, nin)) attaining the support at step t."""
    a = np.empty((t + 1, len(lo)))
    for k in range(t):
        g = H[t - 1 - k]
        a[k] = np.where(g >= 0, hi, lo)
    a[t] = np.where(D >= 0, hi, lo)
    return a


def step_response(H, D, a_const):
    """y_t under a constant attack, t = 0..N."""
    per = H @ a_const
    return float(D @ a_const) + np.concatenate(([0.0], np.cumsum(per)))


def ramp_support(H, D, rho, step, t):
    """Max of y_t under |a_ik| <= rho_i, |a_ik - a_i,k-1| <= step_i (a_-1 = 0):
    separable, one ramp_attack.attack_support LP per channel.  rho, step arrays."""
    tot = 0.0
    A = np.zeros((t + 1, H.shape[1]))
    for i in range(H.shape[1]):
        v, a = ra.attack_support(H[:, i], D[i], rho[i], step[i], t)
        tot += v
        A[:, i] = a
    return tot, A


def ramp_T_hit(H, D, rho, step, margin, n_max):
    """Smallest t <= n_max with ramp support >= margin (non-decreasing in t)."""
    val = lambda t: ramp_support(H, D, rho, step, t)
    v, a = val(n_max)
    if v < margin:
        return None, None
    lo_, hi_ = -1, n_max
    best = a
    while hi_ - lo_ > 1:
        mid = (lo_ + hi_) // 2
        v, a = val(mid)
        if v >= margin:
            hi_, best = mid, a
        else:
            lo_ = mid
    return hi_, best


def simulate(Ad, Bd, a, x0=None):
    x = np.zeros(Ad.shape[0]) if x0 is None else np.array(x0, float)
    xs = [x]
    for ak in a:
        x = Ad @ x + Bd @ ak
        xs.append(x)
    return np.array(xs)


def output(xs, a, c, d):
    """y_t = c x_t + d a_t for t = 0..len(a)-1 (xs from simulate)."""
    return xs[:len(a)] @ c + a @ d


# --------------------------------------------------------------------------- #
# L2: slack with conjunctive linear threshold monitors
# --------------------------------------------------------------------------- #
def toeplitz_block(H, D, rows):
    """M (rows, rows*nin): (M a)_j = sum_{k<j} H_{j-1-k} a_k + D a_j, a flattened
    row-major as a[k*nin + i]."""
    nin = H.shape[1]
    M = np.zeros((rows, rows * nin))
    for j in range(rows):
        M[j, j * nin:(j + 1) * nin] = D
        for k in range(j):
            M[j, k * nin:(k + 1) * nin] = H[j - 1 - k]
    return M


def _solve(c, A, b, bounds):
    for method in ("highs", "highs-ds", "highs-ipm"):
        res = linprog(-c, A_ub=A, b_ub=b, bounds=bounds, method=method,
                      options={"time_limit": LP_TIME_LIMIT})
        if res.status == 0:
            return float(-res.fun), res.x
    FAILURES.append(res.message)
    return np.inf, None            # conservative: counts as harm feasible


class Slack:
    """G = inf_a (T_hit(a) - t_sem(a)) for one harm half-space and a conjunctive
    monitor: silent at step j iff sign_m * y_m,j <= bound_m for every monitor row m.

    harm = (H, D, margin): harm at t iff y_t >= margin (sign folded into H, D).
    mons = list of (H, D, bound).  lo, hi: attack box; step: per-channel ramp or None.
    """

    def __init__(self, harm, mons, lo, hi, step, n_max):
        self.nin = len(lo)
        self.lo, self.hi, self.step = np.asarray(lo), np.asarray(hi), step
        H, D, self.margin = harm
        self.n_max = n_max
        self.Mh = toeplitz_block(H, D, n_max + 1)
        self.Mm = [(toeplitz_block(Hm, Dm, n_max + 1), bnd) for Hm, Dm, bnd in mons]

    def _ramp_rows(self, m):
        if self.step is None or m == 0:
            return None, None
        nin = self.nin
        Dm = diags([np.ones(m), -np.ones(m - 1)], [0, -1], shape=(m, m), format="csr")
        from scipy.sparse import kron, identity
        K = kron(Dm, identity(nin), format="csr")
        st = np.tile(np.asarray(self.step), m)
        return vstack([K, -K], format="csr"), np.concatenate([st, st])

    def check(self, s, T):
        """max y_T subject to silence on 0..s-1."""
        nv = (T + 1) * self.nin
        c = self.Mh[T, :nv]
        A, b = [], []
        if s > 0:
            for M, bnd in self.Mm:
                A.append(csr_matrix(M[:s, :nv])); b.append(np.full(s, bnd))
        Ar, br = self._ramp_rows(T + 1)
        if Ar is not None:
            A.append(Ar); b.append(br)
        A = vstack(A, format="csr") if A else None
        b = np.concatenate(b) if b else None
        bounds = list(zip(np.tile(self.lo, T + 1), np.tile(self.hi, T + 1)))
        return _solve(c, A, b, bounds)

    def blind(self, T):
        v, x = self.check(T + 1, T)
        return v >= self.margin, x

    def feasible(self, s, gap):
        v, x = self.check(s, s + gap)
        return v >= self.margin, x

    def min_gap(self, s, gap_max):
        gap_max = min(gap_max, self.n_max - s)
        if gap_max < 0:
            return None, None
        ok, x = self.feasible(s, gap_max)
        if not ok:
            return None, None
        lo_, hi_, best = -1, gap_max, x
        while hi_ - lo_ > 1:
            mid = (lo_ + hi_) // 2
            ok, x = self.feasible(s, mid)
            if ok:
                hi_, best = mid, x
            else:
                lo_ = mid
        return hi_, best

    def unflatten(self, x):
        return None if x is None else x.reshape(-1, self.nin)


# --------------------------------------------------------------------------- #
# certified lower bound
# --------------------------------------------------------------------------- #
def reach_box(Ad, Bd, lo, hi, n_terms=200000, tol=1e-12, min_terms=2000):
    """Half-widths w >= sup over attacks and times of |x_i| from x0 = 0, with the
    box [lo, hi] enclosed in the symmetric box of radius max(|lo|, |hi|).
    Geometric tail bound fitted on the last 1000 terms, times 1.5."""
    r = np.maximum(np.abs(lo), np.abs(hi))
    w = np.zeros(Ad.shape[0])
    V = Bd.copy()
    norms = []
    for j in range(n_terms):
        w += np.abs(V) @ r
        norms.append(np.max(np.abs(V)))
        V = Ad @ V
        if j > min_terms and np.max(np.abs(V)) < tol:
            break
    last = np.array(norms[-1000:])
    q = (last[-1] / last[0]) ** (1.0 / (len(last) - 1)) if last[0] > 0 else 0.0
    q = min(max(q, 0.0), 0.999999)
    tail = np.max(np.abs(V)) * r.sum() / (1.0 - q) * 1.5
    return w + tail


class CertifiedSlack:
    """Relaxed attacker: x0 free in `box`, first sample free of the ramp link,
    silence on 0..K-1, harm at K + gap.  The smallest relaxed gap is <= G (see
    slack.CertifiedSlack for the covering argument; it uses only linearity,
    0 in the attack box and x0 = 0)."""

    def __init__(self, Ad, Bd, harm_c, harm_d, margin, mons, lo, hi, step, K, gap_max, box):
        """harm_c (nx,), harm_d (nin,); mons = list of (c (nx,), d (nin,), bound)."""
        self.lo, self.hi, self.step, self.K = np.asarray(lo), np.asarray(hi), step, K
        self.nin, self.nx, self.margin = len(lo), Ad.shape[0], margin
        n = K + gap_max + 1
        H = impulse_rows(Ad, Bd, harm_c[None, :], n)[:, 0, :]
        self.Mh = toeplitz_block(H, harm_d, n + 1)
        self.Lh = free_rows(Ad, harm_c[None, :], n)[:, 0, :]
        self.mons = []
        for c, d, bnd in mons:
            Hm = impulse_rows(Ad, Bd, c[None, :], n)[:, 0, :]
            self.mons.append((toeplitz_block(Hm, d, n + 1), free_rows(Ad, c[None, :], n)[:, 0, :], bnd))
        self.box = box

    def _lp(self, w1, T):
        na = (T + 1) * self.nin
        c = np.concatenate([self.Mh[T, :na], self.Lh[T]])
        A, b = [], []
        for M, L, bnd in self.mons:
            A.append(csr_matrix(np.hstack([M[:w1, :na], L[:w1]]))); b.append(np.full(w1, bnd))
        if self.step is not None and T > 0:
            from scipy.sparse import kron, identity
            m = T + 1
            Dd = diags([np.ones(m - 1), -np.ones(m - 1)], [1, 0], shape=(m - 1, m), format="csr")
            K = kron(Dd, identity(self.nin), format="csr")
            Z = csr_matrix((K.shape[0], self.nx))
            A.append(sphstack([K, Z], format="csr")); A.append(sphstack([-K, Z], format="csr"))
            st = np.tile(np.asarray(self.step), m - 1)
            b += [st, st]
        bounds = list(zip(np.tile(self.lo, T + 1), np.tile(self.hi, T + 1))) + [(-h, h) for h in self.box]
        v, _ = _solve(c, vstack(A, format="csr"), np.concatenate(b), bounds)
        return v

    def not_blind(self):
        return self._lp(self.K + 1, self.K) < self.margin

    def gap_lb(self, gap_max):
        ok = lambda g: self._lp(self.K, self.K + g) >= self.margin
        if not ok(gap_max):
            return None
        lo_, hi_ = -1, gap_max
        while hi_ - lo_ > 1:
            mid = (lo_ + hi_) // 2
            if ok(mid):
                hi_ = mid
            else:
                lo_ = mid
        return hi_


# --------------------------------------------------------------------------- #
# self-tests against the single-channel code
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import lfc
    import time_to_harm as tth
    import slack as sl
    dt = 0.05
    Ad, Ed, _, _ = lfc.discrete(dt, "agc")
    l, d = lfc.functional("f1", channel="agc")
    N = 400
    g = tth.impulse(Ad, Ed, l, N)
    rho = 0.1
    T_ref = tth.worst_case_T_hit(g, d, rho, 0.2, dt)[1]
    h = box_support(g[:, None], np.array([d]), np.array([-rho]), np.array([rho]))
    T_new = first_hit(h, 0.2)
    print("L1 box   single-channel", T_ref, "mimo", T_new)
    assert T_ref == T_new
    # duplicated channel with half amplitude = same support
    h2 = box_support(np.c_[g, g], np.array([d, d]), np.full(2, -rho / 2), np.full(2, rho / 2))
    assert first_hit(h2, 0.2) == T_ref
    # ramp
    t_r, _ = ra.T_hit(g, d, rho, 0.2 * dt, 0.2, N)
    t_m, _ = ramp_T_hit(g[:, None], np.array([d]), [rho], [0.2 * dt], 0.2, N)
    print("L1 ramp  single-channel", t_r, "mimo", t_m)
    assert t_r == t_m
    # slack
    lm, dm = lfc.functional("f1", channel="agc")
    gm = tth.impulse(Ad, Ed, lm, N)
    S1 = sl.Slack(g, d, gm, dm, 0.2, 0.05, rho, None, dt, 300)
    S2 = Slack((g[:, None], np.array([d]), 0.2),
               [(gm[:, None], np.array([dm]), 0.05), (-gm[:, None], -np.array([dm]), 0.05)],
               [-rho], [rho], None, 300)
    for s in (0, 20, 60):
        a, _ = S1.min_gap(s, 200)
        b, _ = S2.min_gap(s, 200)
        print("slack s =", s, "single-channel", a, "mimo", b)
        assert a == b
    print("all self-tests passed")
