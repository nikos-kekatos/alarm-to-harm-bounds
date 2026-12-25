#!/usr/bin/env python3
"""Slack under disconnection for persistence monitors.

A persistence monitor raises its alarm only after k consecutive samples with
|m_j| > theta_m (k = 1 is the single-sample threshold monitor of the paper).
Silence on 0..s-1 is disjunctive (no k consecutive violating samples), so the
exact problem is a mixed-integer program.  A first MILP attempt (binaries per
sample, 10 s prefix) hit a 30 s time limit on a single harm sample, so this
script computes the ACHIEVED side only, with LPs:

  A sufficient pattern for persistence-silence is to force |m_j| <= theta_m on
  every k-th sample (offset o = 0..k-1, counted back from the last prefix sample)
  and leave the other samples free.  Every run of violating samples then has
  length <= k-1.  Each offset gives an LP with the same structure as postmit.Post
  (x0 = 0, eps = 0, unlimited ramp, attack zero from sample W + gamma on, harm
  |y_T| >= theta at some T >= 0).  Any LP solution with value >= theta is a
  witness; it is re-simulated (exact discrete-time) and checked for
  persistence-silence on 0..W-1 and for harm.

gamma_ub(k) = smallest gamma with a verified witness (search over gamma = 0, then
bisection up to the threshold monitor's achieved gamma, which is monotone for the
union over offsets because extra attack samples may be zero).  It is an UPPER
bound on gamma^+ of the persistence monitor: the persistence monitor leaves at most
(gamma_ub - 1) dt - tau.  A harm sample T < W with a silent prefix means the
persistence monitor is blind to the class.

Classes: the 6 classes that are not committed for the 0.05 Hz frequency threshold monitor
(results/e7_postmit_eps0.json, eps = 0, unlimited ramp), k in {1, 2, 3}.
Output: results/r3_kofn.json.  Usage: python3 r3_kofn.py [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import linprog

import lfc
import postmit as pm
import slack as sm
from run_e3_slack import DT, MONITORS

HERE = os.path.dirname(os.path.abspath(__file__))
P = pm.P
W = int(round(pm.S_ACH_S / DT))     # 600 samples, as the achieved computation of the paper
KS = [1, 2, 3]
MONITOR = "|Δf1| > 0.05 Hz"       # one frequency monitor
H_AFTER = 2400                      # harm searched up to 120 s after the prefix


class Prob:
    def __init__(self, ch, msig, mth, sig, th, rho, gmax):
        self.mth, self.th, self.rho, self.gmax = mth, th, rho, gmax
        Ad, Ed, _, _ = lfc.discrete(DT, ch, P)
        n = W + gmax + H_AFTER
        self.n = n
        lh, dh = lfc.functional(sig, P, ch); lm, dm = lfc.functional(msig, P, ch)
        self.Mh = pm._resp(pm._imp(Ad, Ed, lh, n), dh, n + 1, W + gmax)
        self.Mm = sm.response_matrix(pm._imp(Ad, Ed, lm, W + 1), dm, W + 1)[:W, :W]

    def ub(self, g):
        return self.rho * np.abs(self.Mh[:, :W + g]).sum(1)

    def lp(self, k, o, g, T):
        na = W + g
        idx = [j for j in range(W) if (W - 1 - j) % k == o]
        S = np.hstack([self.Mm[idx], np.zeros((len(idx), na - W))])
        A = np.vstack([S, -S]); b = np.full(2 * len(idx), self.mth)
        for method in ("highs", "highs-ds", "highs-ipm"):
            res = linprog(-self.Mh[T, :na], A_ub=A, b_ub=b, bounds=[(-self.rho, self.rho)] * na, method=method)
            if res.status == 0:
                return float(-res.fun), res.x
        return None, None

    def check(self, k, a, g):
        aa = np.zeros(W + self.gmax); aa[:W + g] = a[:W + g]
        m = self.Mm @ aa[:W]
        run = 0; longest = 0
        for v in np.abs(m) > self.mth + 1e-9:
            run = run + 1 if v else 0; longest = max(longest, run)
        y = self.Mh[:, :W + self.gmax] @ aa
        hit = np.nonzero(np.abs(y) >= self.th - 1e-9)[0]
        return longest < k, (int(hit[0]) if len(hit) else None), longest

    def witness(self, k, g):
        u = self.ub(g)
        Ts = [T for T in range(0, self.n + 1) if u[T] * (1 + 1e-9) >= self.th]
        Ts.sort(key=lambda T: -u[T])
        n_lp = 0
        for T in Ts:
            for o in range(k):
                v, a = self.lp(k, o, g, T); n_lp += 1
                if v is not None and v >= self.th - 1e-9:
                    silent, hit, longest = self.check(k, a, g)
                    if silent and hit is not None:
                        return dict(g=g, T=T, offset=o, harm_sample=hit, longest_violating_run=longest,
                                    blind=hit < W), n_lp
        return None, n_lp


def run_job(job):
    r, k = job
    t0 = time.time()
    mon = next(m for m in MONITORS if m[2] == r["monitor"])
    g_thr = r["g_post_ub"]
    pr = Prob(r["channel"], mon[0], mon[1], r["signal"], r["theta"], r["rho"], g_thr)
    out = dict(channel=r["channel"], monitor=r["monitor"], signal=r["signal"], theta=r["theta"], rho=r["rho"],
               k=k, g_thr_ub=g_thr, g_thr_lb=r["g_post_lb"])
    n_lp = 0
    w, n = pr.witness(k, 0); n_lp += n
    if w is not None:
        out.update(g_ub=0, committed=True, blind=w["blind"], witness=w, n_lp=n_lp, wall_s=round(time.time() - t0, 1))
        return out
    lo, hi, best = 0, g_thr, None
    w, n = pr.witness(k, hi); n_lp += n
    if w is None:
        out.update(g_ub=None, committed=False, blind=False, witness=None, n_lp=n_lp,
                   note="no witness even at the threshold monitor's gamma", wall_s=round(time.time() - t0, 1))
        return out
    best = w
    while hi - lo > 1:
        mid = (lo + hi) // 2
        w, n = pr.witness(k, mid); n_lp += n
        if w is not None:
            hi, best = mid, w
        else:
            lo = mid
    out.update(g_ub=hi, committed=False, blind=False, sigma_plus_ub_before_tau=round((hi - 1) * DT, 4),
               witness=best, n_lp=n_lp, wall_s=round(time.time() - t0, 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "r3_kofn.json"))
    args = ap.parse_args()
    post = json.load(open(os.path.join(HERE, "..", "results", "e7_postmit_eps0.json")))["rows"]
    cls = [r for r in post if not r["committed_ub"] and r["monitor"] == MONITOR]
    jobs = [(r, k) for r in cls for k in KS]
    if args.only:
        jobs = [jobs[int(i)] for i in args.only.split(",")]
    key = lambda o, k: (o["channel"], o["monitor"], o["signal"], o["theta"], o["rho"], k)
    part = args.out + ".partial.jsonl"
    res, done = [], set()
    if os.path.exists(part):
        for line in open(part):
            o = json.loads(line); res.append(o); done.add(key(o, o["k"]))
    todo = [j for j in jobs if key(j[0], j[1]) not in done]
    print(len(jobs), "jobs,", len(todo), "to do", flush=True)
    t0 = time.time()

    def emit(o):
        res.append(o); open(part, "a").write(json.dumps(o) + "\n")
        print(o["channel"], o["monitor"], o["signal"], o["theta"], o["rho"], "k", o["k"], "g_thr", o["g_thr_ub"],
              "g_ub", o["g_ub"], "committed", o["committed"], "blind", o["blind"], o["wall_s"], flush=True)
    if args.workers > 1:
        with Pool(min(args.workers, 4)) as pool:
            for o in pool.imap_unordered(run_job, todo):
                emit(o)
    else:
        for j in todo:
            emit(run_job(j))
    summ = {}
    for k in KS:
        R = [o for o in res if o["k"] == k]
        summ[str(k)] = dict(n=len(R), committed=sum(o["committed"] for o in R), blind=sum(o["blind"] for o in R),
                            g_ub_lt_thr=sum(1 for o in R if o["g_ub"] is not None and o["g_ub"] < o["g_thr_ub"]),
                            g_ub_eq_thr=sum(1 for o in R if o["g_ub"] is not None and o["g_ub"] == o["g_thr_ub"]),
                            no_witness=sum(1 for o in R if o["g_ub"] is None),
                            credit_counts_ub={f"{t:g}": sum(1 for o in R if o["g_ub"] is not None and (o["g_ub"] - 1) * DT > t + 1e-9)
                                              for t in (0.0, 0.1, 0.5, 1.0)})
    meta = dict(script="code/r3_kofn.py", date="2026-11-15", W=W, dt=DT, ks=KS, h_after=H_AFTER, wall_s=round(time.time() - t0, 1),
                note="achieved side only (x0 = 0, eps = 0, unlimited ramp, 30 s prefix); persistence = k consecutive "
                     "violating samples; witnesses from the every-k-th-sample-silent LP pattern")
    json.dump(dict(meta=meta, summary=summ, rows=res), open(args.out, "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == "__main__":
    main()
