#!/usr/bin/env python3
"""Post-mitigation evidence-to-harm slack.

MITIGATION MODEL.  Mitigation disconnects the attacker: from the mitigation
instant on, a_k = 0.  The nominal controllers stay in the loop and the
background disturbance |w| <= eps continues.  Harm is any crossing |y_T| >=
theta, before OR after mitigation, over the infinite horizon.  This replaces
the assumption "mitigation, once effective, prevents harm" of the original
Theorem thm:harm by a computed condition.

Mitigation takes effect at t_sem + D + tau.  The attack is active on the
samples k with k*dt < t_sem + D + tau, i.e. on s + ceil((D + tau)/dt) samples
after the alarm sample s is included.  Let

  post(s, g): some admissible attack (and disturbance) is silent on 0..s-1,
              is zero from sample s+g on, and has |y_T| >= theta for some T.

g_post = min over s of the smallest g with post(s, g).  Harm is avoided for
every attack iff ceil((D+tau)/dt) < g_post, i.e. D + tau <= (g_post - 1) dt, so

  sigma_post = (g_post - 1) * dt - tau,     Pr[harm | c] <= Pr[D > sigma_post].

g_post = 0 means that an attack that is silent until the alarm and then
removed at the alarm sample still causes harm: no detection latency and no
response, however fast, prevents it ("committed" class, sigma_post = -inf).
Consistency: sigma_post <= the slack of e3_slack*.json (an attack that keeps
running up to its harm sample is one of the attacks counted here).

post(s, g) is monotone in g for unlimited ramp: an attacker may set its extra
samples to zero, which is admissible.  (With a ramp limit a voluntary drop to
zero may violate the ramp, so ramp-limited classes are not treated here.)

TWO COMPUTATIONS per class (unlimited ramp, eps in {0, 0.005}):
  * achieved (UPPER bound on g_post): x0 = 0, silent prefix s = S_ACH samples.
    post(s, g) is also non-increasing in s (zero-prefix argument), so the
    smallest g at one s is >= g_post.  The LP witness is re-simulated.
  * relaxed (LOWER bound on g_post): x0 free in the box B over R_inf of attack
    + noise (slack.reach_box / reach_box_eps), silence only on a window of K
    samples, attack zero from K+g on (argument of Theorem thm:cert).
For each g, harm is checked at every T >= K (T < K is the blindness check,
certified separately in e3_slack*.json).  T values whose closed-form upper
bound (no silence constraints) is below theta are skipped; the remaining T
are LPs.  Beyond T_BIG a Lyapunov tail bound shows no crossing (checked and
recorded per row).

Usage: python3 postmit.py --eps 0 --out ../results/e7_postmit_eps0.json [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import linprog

import lfc
import slack as sm
import time_to_harm as tth
from run_e3_slack import DT, MONITORS

HERE = os.path.dirname(os.path.abspath(__file__))
P = dict(lfc.P, Ki=0.2)
K_REL_S = 10.0     # relaxed silence window (any K >= 1 gives a valid lower bound)
S_ACH_S = 30.0     # silent prefix of the achieved computation (as the longest prefix of e3_slack)
H_BIG = 4000       # samples after mitigation covered by explicit bounds (200 s)
SRC = {0.0: "e3_slack.json", 0.005: "e3_slack_eps005.json"}
FAIL = []


def _imp(Ad, Ein, l, n):
    g = np.empty(n); v = Ein.copy()
    for j in range(n):
        g[j] = l @ v; v = Ad @ v
    return g


def _resp(g, d, rows, cols):
    """Rows 0..rows-1, columns 0..cols-1 of slack.response_matrix(g, d, .)."""
    M = np.zeros((rows, cols))
    for k in range(cols):
        if k < rows:
            M[k, k] = d
            M[k + 1:, k] = g[:rows - k - 1]
    return M


def _free(Ad, l, n):
    L = np.empty((n + 1, Ad.shape[0])); v = l.copy()
    for t in range(n + 1):
        L[t] = v; v = v @ Ad
    return L


class Post:
    """Data for one class. relaxed=True: x0 in box, else x0 = 0."""

    def __init__(self, ch, msig, mth, sig, th, rho, eps, W, gmax, relaxed):
        self.th, self.mth, self.rho, self.eps, self.W = th, mth, rho, eps, W
        self.relaxed = relaxed
        Ad, Ed, _, _ = lfc.discrete(DT, ch, P)
        self.Ad, self.Ed = Ad, Ed
        n = W + gmax + H_BIG + 2
        self.n = n
        lh, dh = lfc.functional(sig, P, ch); lm, dm = lfc.functional(msig, P, ch)
        self.lh = lh
        self.Mh = _resp(_imp(Ad, Ed, lh, n), dh, n + 1, W + gmax)       # rows 0..n, cols < W+gmax
        self.Mm = sm.response_matrix(_imp(Ad, Ed, lm, W + 1), dm, W + 1)
        self.noise = []
        Ews = []
        if eps > 0:
            for nch in sm.NOISE_CHANNELS:
                _, Ew, _, _ = lfc.discrete(DT, nch, P)
                Ews.append(Ew)
                lhw, dhw = lfc.functional(sig, P, nch); lmw, dmw = lfc.functional(msig, P, nch)
                gw = _imp(Ad, Ew, lhw, n)
                self.noise.append((_resp(gw, dhw, n + 1, W), abs(dhw),
                                   np.concatenate(([0.0], np.cumsum(np.abs(gw)))),
                                   sm.response_matrix(_imp(Ad, Ew, lmw, W + 1), dmw, W + 1)))
        if relaxed:
            self.box = (sm.reach_box(Ad, Ed, rho) if eps == 0
                        else sm.reach_box_eps(Ad, Ed, rho, Ews, eps))
            self.Lh = _free(Ad, lh, n); self.Lm = _free(Ad, lm, W)
        self.Ews = Ews
        self.verified = {}
        self.last_dual = np.inf

    # closed-form upper bound of |y_T| ignoring the silence constraints
    def ub(self, g):
        na = self.W + g
        T = np.arange(self.n + 1)
        v = self.rho * np.abs(self.Mh[:, :na]).sum(1)
        for _, ad, cum, _ in self.noise:      # full noise support at T: |d| + sum_{j<T} |g_j|
            v = v + self.eps * (ad + cum[T])
        if self.relaxed:
            v = v + np.abs(self.Lh) @ self.box
        return v

    def tail_ok(self, g):
        """Lyapunov bound: no |y_T| >= theta for T > n (= W + g + H_BIG and beyond)."""
        Ad = self.Ad
        Pm = solve_discrete_lyapunov(Ad.T, np.eye(Ad.shape[0]))
        lam = np.sqrt(1.0 - 1.0 / np.max(np.linalg.eigvalsh(Pm)))
        Pn = lambda x: float(np.sqrt(x @ Pm @ x))
        lPinv = float(np.sqrt(self.lh @ np.linalg.inv(Pm) @ self.lh))
        x0n = 0.0
        if self.relaxed:
            x0n = sum(b * Pn(e) for b, e in zip(self.box, np.eye(Ad.shape[0])))
        # state at mitigation m = W + g; then free response j = n - m >= H_BIG steps
        xm = x0n + (self.rho * Pn(self.Ed) + sum(self.eps * Pn(E) for E in self.Ews)) / (1 - lam)
        j = self.n - (self.W + g)
        attack_part = lPinv * lam ** j * xm
        # noise after mitigation: sup over all T of its contribution (full R_inf support)
        noise_inf = 0.0
        for _, ad, cum, _ in self.noise:
            noise_inf += self.eps * (ad + cum[-1])
        if self.eps > 0:   # tail of the noise impulse sum beyond n
            for E in self.Ews:
                noise_inf += self.eps * lPinv * Pn(np.linalg.matrix_power(Ad, self.n) @ E) / (1 - lam)
        return attack_part + noise_inf < self.th, attack_part + noise_inf

    def lp(self, g, T):
        """max y_T over attack a_0..a_{W+g-1} (zero after), silent on 0..W-1."""
        W = self.W; na = W + g
        nwv = W if self.eps > 0 else 0            # noise samples inside the window are variables
        c = [self.Mh[T, :na]]
        const = 0.0
        S = [np.hstack([self.Mm[:W, :W], np.zeros((W, na - W))])]
        for Mhw, ad, cum, Mmw in self.noise:
            c.append(Mhw[T, :nwv])
            # free noise after the window: |d| + sum_{j=0}^{T-1-nwv} |g_j|
            const += self.eps * (ad + cum[T - nwv])
            S.append(Mmw[:W, :nwv])
        bounds = [(-self.rho, self.rho)] * na + [(-self.eps, self.eps)] * (nwv * len(self.noise))
        if self.relaxed:
            c.append(self.Lh[T]); S.append(self.Lm[:W]); bounds += [(-h, h) for h in self.box]
        c = np.concatenate(c); S = np.hstack(S)
        A = np.vstack([S, -S]); b = np.full(2 * W, self.mth)
        for method in ("highs", "highs-ds", "highs-ipm"):
            res = linprog(-c, A_ub=A, b_ub=b, bounds=bounds, method=method)
            if res.status == 0:
                v = float(-res.fun) + const
                if v < self.th:     # 'no harm' verdict: re-check by weak duality
                    self.last_dual = dual_bound(c, A, b, bounds, res) + const * (1 + 1e-12)
                return v, res.x[:na]
        FAIL.append(res.message)
        return np.inf, None

    def feasible(self, g):
        u = self.ub(g)
        # closed-form skip: rigorous if u[T] plus its rounding error stays below theta
        Ts = [T for T in range(self.W, self.n + 1) if u[T] * (1 + 1e-9) >= self.th]
        Ts.sort(key=lambda T: -u[T])
        worst = 0.0
        for T in Ts:
            self.last_dual = np.inf
            v, a = self.lp(g, T)
            if v >= self.th:
                return True, T, a
            worst = max(worst, self.last_dual)
        self.verified[g] = dict(n_lp=len(Ts), max_dual_bound=worst, ok=bool(worst < self.th))
        return False, None, None

    def g_post(self, gmax):
        """Smallest g in 0..gmax with post(W, g), by bisection (monotone in g)."""
        ok, T, a = self.feasible(gmax)
        if not ok:
            return None, None, None
        lo, hi, best = -1, gmax, (T, a)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            ok, T, a = self.feasible(mid)
            if ok:
                hi, best = mid, (T, a)
            else:
                lo = mid
        return hi, best[0], best[1]


def dual_bound(c, A, b, bounds, res):
    """Rigorous upper bound on max c^T x s.t. A x <= b, |x_i| <= u_i, from the
    solver's dual y >= 0 (weak duality): b^T y + sum_i |c - A^T y|_i u_i, plus
    a forward rounding-error bound for the float evaluation (gamma_n)."""
    y = np.maximum(-np.asarray(res.ineqlin.marginals, float), 0.0)
    u = np.array([hi for _, hi in bounds], float)
    r = c - A.T @ y
    val = float(b @ y + np.abs(r) @ u)
    n = A.shape[0] + A.shape[1] + 2
    gam = n * 2.0 ** -53 / (1 - n * 2.0 ** -53)
    err = gam * float(np.abs(b) @ y + (np.abs(c) + np.abs(A).T @ y) @ u) * 2
    return val + err


def simulate_witness(ch, msig, mth, sig, th, a, n_after=4000):
    Ad, Ed, _, _ = lfc.discrete(DT, ch, P)
    lm, dm = lfc.functional(msig, P, ch); lh, dh = lfc.functional(sig, P, ch)
    aa = np.concatenate([a, np.zeros(n_after)])
    xs = lfc.simulate(Ad, Ed, aa)
    m = xs[:-1] @ lm + dm * aa; y = xs[:-1] @ lh + dh * aa
    viol = np.nonzero(np.abs(m) > mth + 1e-9)[0]
    hit = np.nonzero(np.abs(y) >= th - 1e-7)[0]
    return (int(viol[0]) if len(viol) else None, int(hit[0]) if len(hit) else None,
            float(np.abs(y).max()))


def run_row(r):
    t0 = time.time(); nf0 = len(FAIL)
    mon = next(m for m in MONITORS if m[2] == r["monitor"])
    msig, mth = mon[0], mon[1]
    eps = r.get("eps", 0.0) or 0.0
    g_old = int(round(r["slack"] / DT))          # achieved slack (samples) of e3_slack*
    gmax = g_old + 1                              # post(s, g_old+1) holds (see header)
    out = dict(channel=r["channel"], monitor=r["monitor"], signal=r["signal"], theta=r["theta"],
               rho=r["rho"], eps=eps, T_hit_L1=r["T_hit_L1"], slack_old=r["slack"],
               slack_lb_old=r.get("slack_lb"))
    # achieved (upper bound on g_post), x0 = 0
    # post(s, round(T_hit/dt) + 1) holds at every s (zero prefix, then the time-to-harm witness)
    gmax_a = max(gmax, int(round(r["T_hit_L1"] / DT)) + 1)
    A = Post(r["channel"], msig, mth, r["signal"], r["theta"], r["rho"], eps,
             int(round(S_ACH_S / DT)), gmax_a, relaxed=False)
    gu, Tu, au = A.g_post(gmax_a)
    out["g_post_ub"] = gu
    if gu is not None and eps == 0:
        tv, th_, peak = simulate_witness(r["channel"], msig, mth, r["signal"], r["theta"], au)
        out["witness"] = dict(t_sem=tv * DT if tv is not None else None,
                              t_harm=th_ * DT if th_ is not None else None,
                              mitigation=(A.W + gu) * DT, peak=round(peak, 4))
    okA, tbA = A.tail_ok(gu if gu is not None else gmax_a)
    # relaxed (lower bound on g_post), x0 in box
    R = Post(r["channel"], msig, mth, r["signal"], r["theta"], r["rho"], eps,
             int(round(K_REL_S / DT)), gmax, relaxed=True)
    gl, Tl, _ = R.g_post(gmax)
    okR, tbR = R.tail_ok(0)
    out["g_post_lb"] = gl
    # the lower bound rests on 'no harm' at g_lb - 1 (monotone in g); report its dual re-check
    vchk = R.verified.get(gl - 1) if gl is not None and gl >= 1 else None
    out["lb_dual_check"] = vchk
    out["tail_ok"] = bool(okA and okR); out["tail_bound"] = [round(tbA, 6), round(tbR, 6)]
    for k, g in (("sigma_post_ub", gu), ("sigma_post_lb", gl)):
        out[k] = None if g is None else (g - 1) * DT      # before subtracting tau; g = 0 -> -dt
    out["committed_lb"] = gl == 0       # relaxed says harm may be unavoidable even at D+tau=0
    out["committed_ub"] = gu == 0       # a concrete attack makes harm unavoidable at D+tau=0
    out["lp_failures"] = len(FAIL) - nf0
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    rows = json.load(open(os.path.join(HERE, "..", "results", SRC[args.eps])))["rows"]
    rows = [r for r in rows if r["ramp"] is None and not r["blind"] and r.get("slack") is not None]
    if args.only:
        idx = [int(i) for i in args.only.split(",")]
        rows = [rows[i] for i in idx]
    print(f"{len(rows)} rows, eps={args.eps}", flush=True)
    t0 = time.time()
    res = []
    if args.workers > 1:
        with Pool(min(args.workers, 4)) as pool:
            for i, o in enumerate(pool.imap(run_row, rows)):
                res.append(o); print(i, o["monitor"], o["signal"], o["theta"], o["rho"],
                                     o["slack_old"], o["sigma_post_lb"], o["sigma_post_ub"], o["wall_s"], flush=True)
    else:
        for i, r in enumerate(rows):
            o = run_row(r); res.append(o)
            print(i, o["monitor"], o["signal"], o["theta"], o["rho"], o["slack_old"],
                  o["sigma_post_lb"], o["sigma_post_ub"], o["wall_s"], flush=True)
    meta = dict(script="code/postmit.py", date="2026-11-15", eps=args.eps, dt=DT,
                K_rel_s=K_REL_S, s_ach_s=S_ACH_S, H_big_samples=H_BIG,
                mitigation="attacker disconnected (a=0) from t_sem + D + tau on; controllers and noise continue",
                sigma_post="(g_post - 1) * dt before subtracting tau",
                wall_s=round(time.time() - t0, 1))
    json.dump(dict(meta=meta, rows=res), open(args.out, "w"), indent=1)
    print("done", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
