#!/usr/bin/env python3
"""Detection-aware latency budget: evidence-to-harm slack (L2).

Monitor: a threshold property on a measured linear signal m_t = l_m x_t + d_m a_t,
silent while |m_t| <= theta_m.  Semantic latency t_sem(a) = first t with
|m_t| > theta_m.  Harm: |y_t| >= theta.

Slack (before subtracting the response time tau):

    G = inf_a ( T_hit(a) - t_sem(a) ).

Define feasible(s, gap): some admissible attack is silent on 0..s-1 and has
|y_{s+gap}| >= theta.  Then G = min over s of the smallest feasible gap
(an attack whose real t_sem is later than s only lowers its own gap, which is
counted at its own s).  With x0 = 0 a zero prefix is admissible and silent, so
feasible(s, gap) implies feasible(s+1, gap): the smallest gap is non-increasing
in s and G is its limit.  We evaluate it at s = S and report it at several
smaller s to show the plateau.

BLIND MONITOR.  If some admissible attack is silent on 0..T AND harmful at T,
harm happens before any alarm and G = -inf: no detection latency helps.  By the
same prefix argument it suffices to check one large T.

Each check is one LP over a_0..a_{s+gap} (amplitude, optional ramp, silence
constraints); the harm side is symmetric in a, so max y suffices.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import toeplitz
from scipy.sparse import diags, vstack, csr_matrix

FAILURES = []   # LPs on which every HiGHS method failed (treated conservatively)


def response_matrix(g, d, rows):
    """M with (M a)_j = sum_{k<j} g_{j-1-k} a_k + d a_j for j = 0..rows-1,
    acting on a_0..a_{rows-1}."""
    col = np.concatenate(([d], g[:rows - 1]))
    row = np.zeros(rows); row[0] = d
    return toeplitz(col, row)


def _lp_max(c, A_ub, b_ub, nvar, rho, step):
    A_list, b_list = [], []
    if A_ub is not None:
        A_list.append(csr_matrix(A_ub)); b_list.append(b_ub)
    if step is not None and nvar > 0:
        D = diags([np.ones(nvar), -np.ones(nvar - 1)], [0, -1], shape=(nvar, nvar), format="csr")
        A_list += [D, -D]; b_list += [np.full(nvar, step)] * 2
    A = vstack(A_list, format="csr") if A_list else None
    b = np.concatenate(b_list) if b_list else None
    for method in ("highs", "highs-ds", "highs-ipm"):
        res = linprog(-c, A_ub=A, b_ub=b, bounds=[(-rho, rho)] * nvar, method=method)
        if res.status == 0:
            return float(-res.fun), res.x
    # All methods failed numerically (a = 0 is always feasible, so this is not
    # true infeasibility).  Report +inf: the check counts as "harm feasible",
    # which can only make the slack smaller, i.e. the conservative direction.
    FAILURES.append(res.message)
    return np.inf, None


class Slack:
    def __init__(self, g_harm, d_harm, g_mon, d_mon, theta, theta_m, rho, step, dt, n_max):
        self.gh, self.dh, self.gm, self.dm = g_harm, d_harm, g_mon, d_mon
        self.theta, self.theta_m, self.rho, self.step, self.dt = theta, theta_m, rho, step, dt
        self.n_max = n_max
        self.Mm = response_matrix(g_mon, d_mon, n_max + 1)    # monitor rows
        self.Mh = response_matrix(g_harm, d_harm, n_max + 1)  # harm rows

    def _check(self, s, T):
        """max y_T subject to silence on 0..s-1; variables a_0..a_T."""
        nvar = T + 1
        c = self.Mh[T, :nvar]
        if s > 0:
            S = self.Mm[:s, :nvar]
            A = np.vstack([S, -S]); b = np.full(2 * s, self.theta_m)
        else:
            A, b = None, None
        return _lp_max(c, A, b, nvar, self.rho, self.step)

    def blind(self, T):
        """Is some attack silent on 0..T and harmful at T?"""
        v, a = self._check(T + 1, T)
        return v >= self.theta, a

    def feasible(self, s, gap):
        v, a = self._check(s, s + gap)
        return v >= self.theta, a

    def min_gap(self, s, gap_max):
        """Smallest gap in 0..gap_max feasible at s (steps), or None.

        feasible(s, g) => feasible(s, g+1): an attack silent on 0..s-1 with harm
        at s+g, delayed by one step, is silent on 0..s and harmful at s+g+1, so
        it is also silent on 0..s-1.  Hence bisection on g."""
        gap_max = min(gap_max, self.n_max - s)
        if gap_max < 0:
            return None, None
        ok, a = self.feasible(s, gap_max)
        if not ok:
            return None, None
        lo, hi, best = -1, gap_max, a
        while hi - lo > 1:
            mid = (lo + hi) // 2
            ok, a = self.feasible(s, mid)
            if ok:
                hi, best = mid, a
            else:
                lo = mid
        return hi, best


# --------------------------------------------------------------------------- #
# Certified lower bound: free initial state in an outer box of R_inf + window
# --------------------------------------------------------------------------- #
def reach_box(Ad, Ed, rho, n_terms=20000, tol=1e-12):
    """Half-widths h_i >= sup over all attacks and times of |x_i| from x0 = 0
    (box over the closure of the reachable set R_inf).

    h_i = rho * sum_j |e_i^T Ad^j Ed|.  The sum is truncated after J terms and
    the tail is bounded rigorously with a Lyapunov norm: P solves
    Ad^T P Ad - P = -I, so ||Ad x||_P <= lam ||x||_P with
    lam = sqrt(1 - 1/lambda_max(P)) < 1, and
    |e_i^T Ad^j Ed| <= ||e_i||_{P^-1} ||Ad^j Ed||_P <= ||e_i||_{P^-1} lam^(j-J) ||Ad^J Ed||_P.
    Hence the tail is at most rho ||e_i||_{P^-1} ||Ad^J Ed||_P / (1 - lam)."""
    from scipy.linalg import solve_discrete_lyapunov
    n = Ad.shape[0]
    P = solve_discrete_lyapunov(Ad.T, np.eye(n))
    lam = np.sqrt(1.0 - 1.0 / np.max(np.linalg.eigvalsh(P)))
    Pinv_diag = np.sqrt(np.diag(np.linalg.inv(P)))      # ||e_i||_{P^-1}
    h = np.zeros(n)
    v = Ed.copy()
    for j in range(n_terms):
        h += np.abs(v) * rho
        v = Ad @ v
        if j > 2000 and np.max(np.abs(v)) < tol:
            break
    vP = float(np.sqrt(v @ P @ v))                       # ||Ad^J Ed||_P
    return h + rho * Pinv_diag * vP / (1.0 - lam)


class CertifiedSlack:
    """Lower bound on G and certified 'not blind' verdicts.

    Relaxed attacker: free initial state x0 in the box B >= R_inf, free first
    sample (no ramp link to a_{-1}), silence required on 0..K-1 only, harm at
    K + gap.  Every true attack with t_sem = s and harm at s + gap is covered:
      * s >= K: start the relaxed problem at time s - K; the true state there
        lies in R_inf within B;
      * s < K: prefix it with K - s zeros from x0 = 0 (in B, silent).
    So the smallest relaxed gap is <= G.  If no relaxed attack is silent on
    0..T and harmful at T (T = K), no true attack is ever harmful while silent.
    """

    def __init__(self, Ad, Ed, lh, dh, lm, dm, theta, theta_m, rho, step, K, gap_max, box):
        self.theta, self.theta_m, self.rho, self.step, self.K = theta, theta_m, rho, step, K
        n_max = K + gap_max + 1
        gh = _imp(Ad, Ed, lh, n_max); gm = _imp(Ad, Ed, lm, n_max)
        self.Mh = response_matrix(gh, dh, n_max + 1)
        self.Mm = response_matrix(gm, dm, n_max + 1)
        self.Lh = _free(Ad, lh, n_max); self.Lm = _free(Ad, lm, n_max)
        self.box = box
        self.nx = Ad.shape[0]

    def _lp(self, w1, T):
        """max y_T over (a_0..a_T, x0) with silence on 0..w1-1."""
        na, nx = T + 1, self.nx
        c = np.concatenate([self.Mh[T, :na], self.Lh[T]])
        S = np.hstack([self.Mm[:w1, :na], self.Lm[:w1]])
        A = [csr_matrix(np.vstack([S, -S]))]; b = [np.full(2 * w1, self.theta_m)]
        if self.step is not None and na > 1:
            D = diags([np.ones(na - 1), -np.ones(na - 1)], [1, 0], shape=(na - 1, na), format="csr")
            Z = csr_matrix((na - 1, nx))
            A += [vstack([D, -D]).tocsr()]
            A[-1] = csr_matrix(np.hstack([A[-1].toarray(), np.zeros((2 * (na - 1), nx))]))
            b += [np.full(2 * (na - 1), self.step)]
        bounds = [(-self.rho, self.rho)] * na + [(-h, h) for h in self.box]
        Aub = vstack(A, format="csr"); bub = np.concatenate(b)
        for method in ("highs", "highs-ds", "highs-ipm"):
            res = linprog(-c, A_ub=Aub, b_ub=bub, bounds=bounds, method=method)
            if res.status == 0:
                return float(-res.fun)
        FAILURES.append(res.message)
        return np.inf                       # conservative: counts as harm feasible

    def not_blind(self):
        return self._lp(self.K + 1, self.K) < self.theta

    def gap_lb(self, gap_max):
        """Smallest relaxed gap by LINEAR SCAN from 0.

        With x0 free in B the zero-prefix argument of Lemma lem:mono does not
        apply (A x0 need not lie in B), so relaxed feasibility need not be
        monotone in gap and bisection could overshoot."""
        for g in range(gap_max + 1):
            if self._lp(self.K, self.K + g) >= self.theta:
                return g
        return None


def _imp(Ad, Ed, l, n):
    g = np.empty(n); v = Ed.copy()
    for j in range(n):
        g[j] = l @ v; v = Ad @ v
    return g


def _free(Ad, l, n):
    L = np.empty((n + 1, Ad.shape[0])); v = l.copy()
    for t in range(n + 1):
        L[t] = v; v = v @ Ad
    return L


# --------------------------------------------------------------------------- #
# Background disturbance |w_i| <= eps (added 2026-11-15, experiment E3-eps)
# --------------------------------------------------------------------------- #
# The same model as e2_lfc_ramp.json and e2_lfc_grc.json: bounded load noise on
# both areas at every step, starting from equilibrium.  The noise is chosen by
# the adversary together with the attack (worst case over both), so the slack
# can only shrink and blindness can only grow relative to eps = 0.  The noise
# sequences are extra LP variables; they are box-bounded and NOT ramp-limited.
# Monotonicity (Lemma lem:mono) still holds: a zero attack and zero noise prefix
# from x0 = 0 is admissible and silent, so the delay arguments are unchanged.
# With eps = 0 the classes above are used unchanged.
NOISE_CHANNELS = ("load", "load2")
LPSTATS = dict(max_vars=0, max_rows=0, n_lp=0)


def _note(nvar, nrows):
    LPSTATS["max_vars"] = max(LPSTATS["max_vars"], nvar)
    LPSTATS["max_rows"] = max(LPSTATS["max_rows"], nrows)
    LPSTATS["n_lp"] += 1


def _solve(c, A, b, bounds):
    for method in ("highs", "highs-ds", "highs-ipm"):
        res = linprog(-c, A_ub=A, b_ub=b, bounds=bounds, method=method)
        if res.status == 0:
            return float(-res.fun), res.x
    FAILURES.append(res.message)
    return np.inf, None                       # conservative: counts as harm feasible


def _ramp_block(na, ncols, step):
    """|a_k - a_{k-1}| <= step, k = 0..na-1, a_{-1} = 0, on the first na columns."""
    D = diags([np.ones(na), -np.ones(na - 1)], [0, -1], shape=(na, na), format="csr")
    Z = csr_matrix((na, ncols - na))
    from scipy.sparse import hstack
    B = hstack([D, Z], format="csr")
    return vstack([B, -B], format="csr"), np.full(2 * na, step)


class SlackEps:
    """Slack with attack a (|a| <= rho, optional ramp) and noise w_1, w_2 (|w| <= eps).

    noise = [(g_harm_w, d_harm_w, g_mon_w, d_mon_w) for each noise channel]."""

    def __init__(self, g_harm, d_harm, g_mon, d_mon, noise, eps, theta, theta_m, rho, step,
                 dt, n_max):
        self.theta, self.theta_m, self.rho, self.step, self.dt = theta, theta_m, rho, step, dt
        self.eps, self.n_max = eps, n_max
        self.Mm = [response_matrix(g_mon, d_mon, n_max + 1)]
        self.Mh = [response_matrix(g_harm, d_harm, n_max + 1)]
        for ghw, dhw, gmw, dmw in noise:
            self.Mh.append(response_matrix(ghw, dhw, n_max + 1))
            self.Mm.append(response_matrix(gmw, dmw, n_max + 1))

    def _check(self, s, T):
        na = T + 1
        nb = len(self.Mh)
        c = np.concatenate([M[T, :na] for M in self.Mh])
        ncols = nb * na
        A, b = [], []
        if s > 0:
            S = np.hstack([M[:s, :na] for M in self.Mm])
            A.append(csr_matrix(np.vstack([S, -S]))); b.append(np.full(2 * s, self.theta_m))
        if self.step is not None:
            Ar, br = _ramp_block(na, ncols, self.step)
            A.append(Ar); b.append(br)
        Aub = vstack(A, format="csr") if A else None
        bub = np.concatenate(b) if b else None
        bounds = [(-self.rho, self.rho)] * na + [(-self.eps, self.eps)] * (ncols - na)
        _note(ncols, 0 if Aub is None else Aub.shape[0])
        v, x = _solve(c, Aub, bub, bounds)
        return v, (None if x is None else x[:na])

    def blind(self, T):
        v, a = self._check(T + 1, T)
        return v >= self.theta, a

    def feasible(self, s, gap):
        v, a = self._check(s, s + gap)
        return v >= self.theta, a

    min_gap = Slack.min_gap


def reach_box_eps(Ad, Ed, rho, Ew_list, eps):
    """Box over R_inf of attack + noise: the sum of the per-input boxes (each with
    its own Lyapunov tail bound).  Sound because the reachable set of a sum of
    independent inputs is the Minkowski sum and the box of a Minkowski sum is the
    sum of the boxes."""
    h = reach_box(Ad, Ed, rho)
    for Ew in Ew_list:
        h = h + reach_box(Ad, Ew, eps)
    return h


class CertifiedSlackEps(CertifiedSlack):
    """CertifiedSlack with noise variables on the K + gap window and x0 in the
    box over R_inf of attack + noise (reach_box_eps)."""

    def __init__(self, Ad, Ed, lh, dh, lm, dm, theta, theta_m, rho, step, K, gap_max, box,
                 Ew_list, dh_w, dm_w, eps):
        super().__init__(Ad, Ed, lh, dh, lm, dm, theta, theta_m, rho, step, K, gap_max, box)
        n_max = K + gap_max + 1
        self.eps = eps
        self.Mhw, self.Mmw = [], []
        for Ew, dhw, dmw in zip(Ew_list, dh_w, dm_w):
            self.Mhw.append(response_matrix(_imp(Ad, Ew, lh, n_max), dhw, n_max + 1))
            self.Mmw.append(response_matrix(_imp(Ad, Ew, lm, n_max), dmw, n_max + 1))

    def _lp(self, w1, T):
        na, nx, nw = T + 1, self.nx, len(self.Mhw)
        ncols = na * (1 + nw) + nx
        c = np.concatenate([self.Mh[T, :na]] + [M[T, :na] for M in self.Mhw] + [self.Lh[T]])
        S = np.hstack([self.Mm[:w1, :na]] + [M[:w1, :na] for M in self.Mmw] + [self.Lm[:w1]])
        A = [csr_matrix(np.vstack([S, -S]))]; b = [np.full(2 * w1, self.theta_m)]
        if self.step is not None and na > 1:
            # free first sample: ramp only between consecutive attack samples
            D = diags([np.ones(na - 1), -np.ones(na - 1)], [1, 0], shape=(na - 1, na), format="csr")
            from scipy.sparse import hstack
            B = hstack([D, csr_matrix((na - 1, ncols - na))], format="csr")
            A.append(vstack([B, -B], format="csr")); b.append(np.full(2 * (na - 1), self.step))
        bounds = ([(-self.rho, self.rho)] * na + [(-self.eps, self.eps)] * (na * nw)
                  + [(-h, h) for h in self.box])
        Aub = vstack(A, format="csr"); bub = np.concatenate(b)
        _note(ncols, Aub.shape[0])
        v, _ = _solve(c, Aub, bub, bounds)
        return v
