#!/usr/bin/env python3
"""Sensitivity analysis: windowed rate-of-change-of-frequency harm.

The primary harm definition of the paper uses the instantaneous derivative
df1/dt = l x + d a, which includes the direct feedthrough of a load attack.  ROCOF
relays evaluate the rate over a measurement window.  Here harm is redefined as

    y_k = (f1_k - f1_{k-W}) / (W dt),   W dt in {0.5 s, 0.1 s},

with f1 = 0 before onset (equilibrium start).  y is linear in the attack: its
impulse response is g_w[m] = (g_f[m] - g_f[m-W] 1(m >= W)) / (W dt) and it has
no feedthrough.  For the relaxed problems (x0 free in the box over R_inf) the free
response is (L_f[t] - L_f[t-W]) / (W dt), valid for t >= W; every relaxed harm
sample is T >= K >= W, so the past before the relaxed window is never needed and
the relaxation arguments of Thm. thm:cert and of postmit.py hold unchanged.  The
Lyapunov tail bound uses |y| <= (|f1_T| + |f1_{T-W}|) / (W dt).

For every ROCOF class of the primary sweep (eps = 0, unlimited ramp, rho in
{0.1, 0.3}, both channels, four monitors, theta in {0.5, 1.0} Hz/s) and each W:
  * T_hit: exact closed form (time_to_harm, support function), horizon 120 s;
    also for rho = 0.2 (Table tab:lfc-thit lists it);
  * blind: slack.Slack.blind at 30 s (achieved witness, exact if blind);
  * not blind: certified by the relaxation (K = 30 s, as certify_e3_slack.py);
  * slack under the effective-mitigation assumption: achieved at s = 30 s and
    relaxation lower bound (linear scan);
  * slack under disconnection: postmit.Post both sides (bisection on the
    achieved side, monotone in g for unlimited ramp; relaxed side by bisection as
    in postmit.py, with the weak-duality recheck of the 'no harm' verdict below
    the lower bound).

Output: results/s2_rocof_window.json.  Usage:
  python3 s2_rocof_window.py [--workers 4] [--windows 0.5,0.1]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

import lfc
import postmit as pm
import slack as sm
from run_e3_slack import DT, MONITORS, S_GRID_S, GAP_MAX_S

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
P = dict(lfc.P, Ki=0.2)
THETAS = [0.5, 1.0]
RHOS = [0.1, 0.3]
RHOS_THIT = [0.1, 0.2, 0.3]
HORIZON = 2400          # 120 s
K_CERT = 600            # 30 s, as certify_e3_slack.py


def wimp(g, W):
    gw = g.copy()
    gw[W:] -= g[:-W]
    return gw / (W * DT)


def wfree(L, W):
    Lw = np.full_like(L, np.nan)
    Lw[W:] = (L[W:] - L[:-W]) / (W * DT)
    return Lw


def thit(ch, rho, th, W):
    Ad, Ed, _, _ = lfc.discrete(DT, ch, P)
    lf, _ = lfc.functional("f1", P, ch)
    gw = wimp(pm._imp(Ad, Ed, lf, HORIZON + 1), W)
    h = rho * np.concatenate(([0.0], np.cumsum(np.abs(gw))))     # h_t, t = 0..HORIZON+1
    idx = np.nonzero(h >= th - 1e-12)[0]
    return None if len(idx) == 0 else int(idx[0])


class PostW(pm.Post):
    """postmit.Post with the windowed ROCOF harm output (eps = 0 only)."""

    def __init__(self, ch, msig, mth, th, rho, Wwin, Wsil, gmax, relaxed):
        super().__init__(ch, msig, mth, "f1", th, rho, 0.0, Wsil, gmax, relaxed)
        self.win = Wwin
        lf = self.lh
        gw = wimp(pm._imp(self.Ad, self.Ed, lf, self.n), Wwin)
        self.Mh = pm._resp(gw, 0.0, self.n + 1, Wsil + gmax)
        if relaxed:
            self.Lh = wfree(pm._free(self.Ad, lf, self.n), Wwin)

    def ub(self, g):
        v = super().ub(g)
        return np.nan_to_num(v, nan=np.inf)

    def tail_ok(self, g):
        Ad = self.Ad
        Pm = solve_discrete_lyapunov(Ad.T, np.eye(Ad.shape[0]))
        lam = np.sqrt(1.0 - 1.0 / np.max(np.linalg.eigvalsh(Pm)))
        Pn = lambda x: float(np.sqrt(x @ Pm @ x))
        lPinv = float(np.sqrt(self.lh @ np.linalg.inv(Pm) @ self.lh))
        x0n = sum(b * Pn(e) for b, e in zip(self.box, np.eye(Ad.shape[0]))) if self.relaxed else 0.0
        xm = x0n + self.rho * Pn(self.Ed) / (1 - lam)
        j = self.n - (self.W + g)
        part = 2.0 * lPinv * lam ** (j - self.win) * xm / (self.win * DT)
        return part < self.th, part

    def feasible(self, g):
        # harm samples T >= max(silence window, ROCOF window) only
        return super().feasible(g)


def sim_check(ch, msig, mth, th, Wwin, a, n_after=4000):
    Ad, Ed, _, _ = lfc.discrete(DT, ch, P)
    lm, dm = lfc.functional(msig, P, ch); lf, _ = lfc.functional("f1", P, ch)
    aa = np.concatenate([a, np.zeros(n_after)])
    xs = lfc.simulate(Ad, Ed, aa)
    m = xs[:-1] @ lm + dm * aa
    f = xs[:-1] @ lf
    fp = np.concatenate([np.zeros(Wwin), f[:-Wwin]])
    y = (f - fp) / (Wwin * DT)
    viol = np.nonzero(np.abs(m) > mth + 1e-9)[0]
    hit = np.nonzero(np.abs(y) >= th - 1e-7)[0]
    return (int(viol[0]) if len(viol) else None, int(hit[0]) if len(hit) else None, float(np.abs(y).max()))


def run_row(job):
    ch, mon, th, rho, wsec = job
    t0 = time.time()
    Wwin = int(round(wsec / DT))
    msig, mth, mname = mon
    out = dict(window_s=wsec, channel=ch, monitor=mname, signal="rocof1_win", theta=th, rho=rho)
    nf0 = len(sm.FAILURES); pf0 = len(pm.FAIL)
    T1 = thit(ch, rho, th, Wwin)
    out["T_hit"] = None if T1 is None else T1 * DT
    if T1 is None:
        out["verdict"] = "harmless"; out["wall_s"] = round(time.time() - t0, 1)
        return out
    Ad, Ed, _, _ = lfc.discrete(DT, ch, P)
    lf, _ = lfc.functional("f1", P, ch); lm, dm = lfc.functional(msig, P, ch)
    s_steps = [int(round(x / DT)) for x in S_GRID_S]
    n_max = s_steps[-1] + int(GAP_MAX_S / DT)
    gw = wimp(pm._imp(Ad, Ed, lf, n_max), Wwin)
    gm = pm._imp(Ad, Ed, lm, n_max)
    S = sm.Slack(gw, 0.0, gm, dm, th, mth, rho, None, DT, n_max)
    blind, ab = S.blind(s_steps[-1])
    out["blind"] = bool(blind)
    if blind:
        tv, thh, _ = sim_check(ch, msig, mth, th, Wwin, ab, n_after=0)
        out["blind_witness_sim"] = dict(t_viol=None if tv is None else tv * DT,
                                        t_harm=None if thh is None else thh * DT)
        out["verdict"] = "blind"
        out["lp_failures"] = len(sm.FAILURES) - nf0
        out["wall_s"] = round(time.time() - t0, 1)
        return out
    # effective-mitigation slack, achieved side (non-increasing in s)
    gmax = int(GAP_MAX_S / DT); gaps = {}
    for s in s_steps:
        g, _ = S.min_gap(s, gmax)
        gaps[f"{s * DT:g}"] = None if g is None else g * DT
        if g is not None:
            gmax = g
    out["gaps"] = gaps
    out["s0_matches_T_hit"] = gaps["0"] is not None and abs(gaps["0"] - T1 * DT) < 1e-9
    slack_ub = gaps[f"{s_steps[-1] * DT:g}"]
    out["slack"] = slack_ub
    # certified lower bound (relaxation, K = 30 s)
    box = sm.reach_box(Ad, Ed, rho)
    gub = int(round(slack_ub / DT))
    C = sm.CertifiedSlack(Ad, Ed, lf, 0.0, lm, dm, th, mth, rho, None, K_CERT, max(gub, 1), box)
    nC = K_CERT + max(gub, 1) + 1
    C.Mh = sm.response_matrix(wimp(pm._imp(Ad, Ed, lf, nC), Wwin), 0.0, nC + 1)
    C.Lh = wfree(pm._free(Ad, lf, nC), Wwin)
    out["not_blind_certified"] = bool(C.not_blind())
    out["slack_lb"] = (C.gap_lb(gub) * DT) if out["not_blind_certified"] else None
    # slack under disconnection
    g_old = gub
    gmax_p = g_old + 1
    gmax_a = max(gmax_p, T1 + 1)
    A = PostW(ch, msig, mth, th, rho, Wwin, int(round(pm.S_ACH_S / DT)), gmax_a, relaxed=False)
    gu, Tu, au = A.g_post(gmax_a)
    out["g_post_ub"] = gu
    if gu is not None:
        tv, thh, pk = sim_check(ch, msig, mth, th, Wwin, au)
        out["post_witness_sim"] = dict(t_sem=None if tv is None else tv * DT,
                                       t_harm=None if thh is None else thh * DT,
                                       mitigation=(A.W + gu) * DT, peak=round(pk, 4))
    okA, tbA = A.tail_ok(gu if gu is not None else gmax_a)
    R = PostW(ch, msig, mth, th, rho, Wwin, int(round(pm.K_REL_S / DT)), gmax_p, relaxed=True)
    gl, _, _ = R.g_post(gmax_p)
    okR, tbR = R.tail_ok(0)
    out["g_post_lb"] = gl
    out["lb_dual_check"] = R.verified.get(gl - 1) if gl is not None and gl >= 1 else None
    out["tail_ok"] = bool(okA and okR); out["tail_bound"] = [round(tbA, 6), round(tbR, 6)]
    out["sigma_post_lb"] = None if gl is None else (gl - 1) * DT
    out["sigma_post_ub"] = None if gu is None else (gu - 1) * DT
    out["committed_ub"] = gu == 0
    out["committed_lb"] = gl == 0
    out["verdict"] = "committed" if gu == 0 else "non-blind"
    out["lp_failures"] = len(sm.FAILURES) - nf0 + len(pm.FAIL) - pf0
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--windows", default="0.5,0.1")
    ap.add_argument("--only", default=None, help="comma-separated job indices (smoke test)")
    ap.add_argument("--out", default=os.path.join(RES, "s2_rocof_window.json"))
    args = ap.parse_args()
    wins = [float(x) for x in args.windows.split(",")]
    jobs = [(ch, mon, th, rho, w) for w in wins for ch in ("agc", "load") for mon in MONITORS
            for th in THETAS for rho in RHOS]
    if args.only:
        jobs = [jobs[int(i)] for i in args.only.split(",")]
    part = args.out + ".partial.jsonl"
    done = {}
    if os.path.exists(part) and not args.only:
        for line in open(part):
            o = json.loads(line)
            done[(o["window_s"], o["channel"], o["monitor"], o["theta"], o["rho"])] = o
    todo = [j for j in jobs if (j[4], j[0], j[1][2], j[2], j[3]) not in done]
    print(len(jobs), "jobs,", len(done), "resumed,", len(todo), "to do", flush=True)
    t0 = time.time(); res = list(done.values())
    with Pool(max(1, min(args.workers, 4))) as pool:
        for i, o in enumerate(pool.imap_unordered(run_row, todo)):
            res.append(o)
            if not args.only:
                open(part, "a").write(json.dumps(o) + "\n")
            print(i, o["window_s"], o["channel"], o["monitor"], o["theta"], o["rho"], o.get("T_hit"),
                  o["verdict"], o.get("slack_lb"), o.get("slack"), o.get("sigma_post_lb"),
                  o.get("sigma_post_ub"), o["wall_s"], flush=True)
    # T_hit table incl. rho = 0.2 (closed form, seconds)
    thits = []
    for w in wins:
        for ch in ("agc", "load"):
            for th in THETAS:
                for rho in RHOS_THIT:
                    t = thit(ch, rho, th, int(round(w / DT)))
                    thits.append(dict(window_s=w, channel=ch, theta=th, rho=rho,
                                      T_hit=None if t is None else t * DT))
    meta = dict(script="code/s2_rocof_window.py", date="2026-11-16", dt=DT, eps=0.0, ramp=None,
                harm="|(f1_k - f1_{k-W})/(W dt)| >= theta", windows_s=wins, K_cert=K_CERT,
                K_rel_s=pm.K_REL_S, s_ach_s=pm.S_ACH_S, wall_s=round(time.time() - t0, 1))
    if not args.only:
        json.dump(dict(meta=meta, thit=thits, rows=res), open(args.out, "w"), indent=1)
    print("done", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
