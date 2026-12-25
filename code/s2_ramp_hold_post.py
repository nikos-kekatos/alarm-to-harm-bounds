#!/usr/bin/env python3
"""Sensitivity analysis: slack under disconnection for slower attackers.

The primary slack under disconnection (postmit.py, Table tab:lfc-postmit) is computed
for an unlimited attack ramp.  This script recomputes it, at eps = 0, for

  (R) ramp-limited attacks |a_k - a_{k-1}| <= r dt, r in {0.2, 0.05} pu/s (a_{-1} = 0),
      on every harmful, non-blind ramp-limited class of e3_slack.json (both channels);
  (H) held setpoints on the setpoint (AGC) channel: a_k constant on blocks of
      H_s in {2, 4} s aligned to attack onset, on every harmful unlimited-ramp AGC
      class of e3_slack.json.

Disconnection sets a = 0 from the mitigation sample on; that drop is not an attacker
move, so it is not subject to the ramp or hold constraint.

(R), both sides.  post(s, g) is NOT monotone in g under a ramp limit (an attacker with
one more active sample cannot drop to zero voluntarily), so both sides use a LINEAR
SCAN in g.  The relaxed side (x0 free in the box over R_inf of the unlimited-ramp
attack, which contains the ramp-limited one; silence on K = 10 s; ramp between
consecutive attack samples, free first sample) gives gl = the first g at which the
relaxed problem is feasible: for every g < gl no true attack of the class is harmful,
whatever its alarm sample, so gl <= gamma^+_c.  The relaxed 'no harm' verdicts are
re-checked by weak duality (postmit.dual_bound).  The achieved side (x0 = 0, 30 s
silent prefix; the zero-prefix argument holds with a ramp limit because a_{-1} = 0)
scans from gl upward; its first feasible g is gu >= gamma^+_c, with a simulated
witness.  The scan is capped at G_CAP samples (sigma = (G_CAP) dt = 2.1 s): a class
whose relaxed problem is infeasible for all g <= G_CAP has sigma_lb >= 2.1 s, which
decides credit at every tau' <= 2 s of the paper.

(H), achieved side only.  Held setpoints are a subset of unlimited-ramp attacks, so the
unlimited-ramp lower bound of e7_postmit_eps0.json remains a sound lower bound.  The
achieved side (x0 = 0, 30 s silent prefix, which is a multiple of both hold lengths)
is a linear scan in g over block variables; a committed verdict here has a witness.
Blindness under the hold is checked by the achieved blindness LP at the H harm
samples 30 s - H_s + dt .. 30 s (all hold phases).

Output: results/s2_ramp_hold_post.json.  Usage:
  python3 s2_ramp_hold_post.py [--workers 4] [--parts R,H] [--only i,j]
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
RES = os.path.join(HERE, "..", "results")
P = pm.P
RAMPS = [0.2, 0.05]
HOLDS_S = [2.0, 4.0]
G_CAP = 42                    # sigma = (g - 1) dt; g > G_CAP  =>  sigma_lb >= G_CAP dt = 2.1 s
W_ACH = int(round(pm.S_ACH_S / DT))
W_REL = int(round(pm.K_REL_S / DT))


class PostR(pm.Post):
    """postmit.Post with a ramp limit on the attack samples (eps = 0)."""

    def __init__(self, *a, step, **kw):
        super().__init__(*a, **kw)
        assert self.eps == 0
        self.step = step

    def lp(self, g, T):
        W = self.W; na = W + g
        c = [self.Mh[T, :na]]
        S = [np.hstack([self.Mm[:W, :W], np.zeros((W, na - W))])]
        bounds = [(-self.rho, self.rho)] * na
        if self.relaxed:
            c.append(self.Lh[T]); S.append(self.Lm[:W]); bounds += [(-h, h) for h in self.box]
        c = np.concatenate(c); S = np.hstack(S)
        nc = S.shape[1]
        # ramp rows: a_k - a_{k-1}, k = 1..na-1; achieved side also |a_0| <= step (a_{-1} = 0)
        D = np.zeros((na - 1, nc))
        idx = np.arange(na - 1)
        D[idx, idx + 1] = 1.0; D[idx, idx] = -1.0
        rows = [S, -S, D, -D]; rhs = [np.full(2 * W, self.mth), np.full(2 * (na - 1), self.step)]
        if not self.relaxed:
            e0 = np.zeros((1, nc)); e0[0, 0] = 1.0
            rows += [e0, -e0]; rhs.append(np.full(2, self.step))
        A = np.vstack(rows); b = np.concatenate(rhs)
        for method in ("highs", "highs-ds", "highs-ipm"):
            res = linprog(-c, A_ub=A, b_ub=b, bounds=bounds, method=method)
            if res.status == 0:
                v = float(-res.fun)
                if v < self.th:
                    self.last_dual = pm.dual_bound(c, A, b, bounds, res)
                return v, res.x[:na]
        pm.FAIL.append(res.message)
        return np.inf, None

    def scan(self, g0, g1):
        """First g in g0..g1 with post(W, g), by linear scan; None if none."""
        for g in range(g0, g1 + 1):
            ok, T, a = self.feasible(g)
            if ok:
                return g, T, a
        return None, None, None


class PostH(pm.Post):
    """postmit.Post, achieved side, attack held constant on blocks of H samples from onset."""

    def __init__(self, *a, hold, **kw):
        super().__init__(*a, **kw)
        assert self.eps == 0 and not self.relaxed
        self.hold = hold

    def blocks(self, na):
        nb = -(-na // self.hold)
        Hm = np.zeros((na, nb))
        Hm[np.arange(na), np.arange(na) // self.hold] = 1.0
        return Hm

    def lp(self, g, T):
        W = self.W; na = W + g
        Hm = self.blocks(na)
        c = self.Mh[T, :na] @ Hm
        S = np.hstack([self.Mm[:W, :W], np.zeros((W, na - W))]) @ Hm
        A = np.vstack([S, -S]); b = np.full(2 * W, self.mth)
        bounds = [(-self.rho, self.rho)] * Hm.shape[1]
        for method in ("highs", "highs-ds", "highs-ipm"):
            res = linprog(-c, A_ub=A, b_ub=b, bounds=bounds, method=method)
            if res.status == 0:
                return float(-res.fun), Hm @ res.x
        pm.FAIL.append(res.message)
        return np.inf, None

    scan = PostR.scan


def hold_blind(ch, msig, mth, sig, th, rho, H):
    """Achieved blindness under a hold: some held attack silent on 0..T and harmful at T,
    T in W_ACH-H+1..W_ACH (every hold phase).  Returns (blind, T)."""
    Ad, Ed, _, _ = lfc.discrete(DT, ch, P)
    lh, dh = lfc.functional(sig, P, ch); lm, dm = lfc.functional(msig, P, ch)
    n = W_ACH + 1
    Mh = sm.response_matrix(pm._imp(Ad, Ed, lh, n), dh, n)
    Mm = sm.response_matrix(pm._imp(Ad, Ed, lm, n), dm, n)
    for T in range(W_ACH, W_ACH - H, -1):
        na = T + 1
        Hm = np.zeros((na, -(-na // H))); Hm[np.arange(na), np.arange(na) // H] = 1.0
        c = Mh[T, :na] @ Hm; S = Mm[:na, :na] @ Hm
        res = linprog(-c, A_ub=np.vstack([S, -S]), b_ub=np.full(2 * na, mth),
                      bounds=[(-rho, rho)] * Hm.shape[1], method="highs")
        if res.status == 0 and -res.fun >= th:
            return True, T
    return False, None


def key(r):
    return (r["part"], r["param"], r["channel"], r["monitor"], r["signal"], r["theta"], r["rho"])


def run_job(job):
    part, param, r = job
    t0 = time.time(); f0 = len(pm.FAIL)
    mon = next(m for m in MONITORS if m[2] == r["monitor"])
    msig, mth = mon[0], mon[1]
    ch, sig, th, rho = r["channel"], r["signal"], r["theta"], r["rho"]
    out = dict(part=part, param=param, channel=ch, monitor=r["monitor"], signal=sig, theta=th, rho=rho,
               T_hit_L1=r["T_hit_L1"], blind_unlimited=r["blind"] if part == "H" else None,
               slack_eff=r.get("slack"), slack_eff_lb=r.get("slack_lb"))
    if part == "R":
        step = param * DT
        g_old = int(round(r["slack"] / DT))
        gtop = min(g_old + 1, G_CAP + 1)
        R = PostR(ch, msig, mth, sig, th, rho, 0.0, W_REL, g_old + 1, relaxed=True, step=step)
        gl, _, _ = R.scan(0, gtop)
        okR, tbR = R.tail_ok(0)
        capped = gl is None or gl > G_CAP
        out["g_post_lb"] = gl
        out["lb_capped"] = bool(gl is None)
        out["lb_dual_check"] = R.verified.get(gl - 1) if gl is not None and gl >= 1 else (
            R.verified.get(gtop) if gl is None else None)
        out["lb_dual_ok_all"] = all(v["ok"] for v in R.verified.values())
        out["n_relaxed_no_harm_checked"] = len(R.verified)
        # achieved side
        gmax_a = max(g_old + 1, int(round(r["T_hit_L1"] / DT)) + 1)
        if gl is None:
            gu, Tu, au = None, None, None     # not scanned; gamma^+ <= g_old + 1 (effective-mitigation witness)
        else:
            A = PostR(ch, msig, mth, sig, th, rho, 0.0, W_ACH, gmax_a, relaxed=False, step=step)
            gu, Tu, au = A.scan(gl, min(gmax_a, gl + 60))
            okA, _ = A.tail_ok(gu if gu is not None else gmax_a)
            if gu is not None:
                tv, thh, pk = pm.simulate_witness(ch, msig, mth, sig, th, au)
                da = np.abs(np.diff(np.concatenate(([0.0], au))))
                out["witness"] = dict(t_sem=None if tv is None else tv * DT,
                                      t_harm=None if thh is None else thh * DT,
                                      mitigation=(A.W + gu) * DT, peak=round(pk, 4),
                                      max_step_over_limit=round(float(da.max() / step), 6))
        out["g_post_ub"] = gu
        out["g_post_ub_fallback"] = g_old + 1
        out["tail_ok"] = bool(okR)
        out["tail_bound_rel"] = round(tbR, 6)
        out["sigma_post_lb"] = (G_CAP * DT if gl is None else (gl - 1) * DT)
        out["sigma_post_lb_is_floor"] = bool(gl is None)
        out["sigma_post_ub"] = ((gu - 1) * DT if gu is not None else r["slack"])
        out["committed_lb"] = gl == 0
        out["committed_ub"] = gu == 0
    else:  # held setpoints, achieved side
        H = int(round(param / DT))
        b, Tb = hold_blind(ch, msig, mth, sig, th, rho, H)
        out["blind_hold_witness"] = bool(b)
        if not b:
            # scan g = 0..G_CAP+1: decides 'committed' and whether sigma_ub <= tau' for tau' <= 2 s
            A = PostH(ch, msig, mth, sig, th, rho, 0.0, W_ACH, G_CAP + 1, relaxed=False, hold=H)
            gu, Tu, au = A.scan(0, G_CAP + 1)
            out["g_post_ub"] = gu
            out["sigma_post_ub"] = None if gu is None else (gu - 1) * DT     # None: > G_CAP dt
            out["committed_ub"] = gu == 0
            if gu is not None:
                tv, thh, pk = pm.simulate_witness(ch, msig, mth, sig, th, au)
                out["witness"] = dict(t_sem=None if tv is None else tv * DT,
                                      t_harm=None if thh is None else thh * DT,
                                      mitigation=(A.W + gu) * DT, peak=round(pk, 4))
    out["lp_failures"] = len(pm.FAIL) - f0
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--parts", default="H,R")
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=os.path.join(RES, "s2_ramp_hold_post.json"))
    args = ap.parse_args()
    src = json.load(open(os.path.join(RES, "e3_slack.json")))["rows"]
    jobs = []
    parts = args.parts.split(",")
    if "H" in parts:
        for Hs in HOLDS_S:
            for r in src:
                if r["ramp"] is None and r["channel"] == "agc" and r.get("T_hit_L1") is not None:
                    jobs.append(("H", Hs, r))
    if "R" in parts:
        for rp in RAMPS:
            for r in src:
                if r["ramp"] == rp and r.get("T_hit_L1") is not None and not r["blind"]:
                    jobs.append(("R", rp, r))
    if args.only:
        jobs = [jobs[int(i)] for i in args.only.split(",")]
    part = args.out + ".partial.jsonl"
    done = {}
    if os.path.exists(part) and not args.only:
        for line in open(part):
            o = json.loads(line); done[key(o)] = o
    jk = lambda j: (j[0], j[1], j[2]["channel"], j[2]["monitor"], j[2]["signal"], j[2]["theta"], j[2]["rho"])
    todo = [j for j in jobs if jk(j) not in done]
    print(len(jobs), "jobs,", len(done), "resumed,", len(todo), "to do", flush=True)
    t0 = time.time(); res = list(done.values())
    with Pool(max(1, min(args.workers, 4))) as pool:
        for i, o in enumerate(pool.imap_unordered(run_job, todo)):
            res.append(o)
            if not args.only:
                open(part, "a").write(json.dumps(o) + "\n")
            print(i, o["part"], o["param"], o["channel"], o["monitor"], o["signal"], o["theta"], o["rho"],
                  o.get("slack_eff"), o.get("sigma_post_lb"), o.get("sigma_post_ub"), o["wall_s"], flush=True)
    meta = dict(script="code/s2_ramp_hold_post.py", date="2026-11-16", eps=0.0, dt=DT, ramps=RAMPS,
                holds_s=HOLDS_S, G_cap=G_CAP, sigma_lb_floor_s=G_CAP * DT, K_rel_s=pm.K_REL_S,
                s_ach_s=pm.S_ACH_S, wall_s=round(time.time() - t0, 1),
                note="sigma = (g-1) dt before subtracting tau; R: both sides by linear scan; "
                     "H: achieved side only, lower bound = unlimited-ramp lower bound (held attacks are a subset)")
    if not args.only:
        json.dump(dict(meta=meta, rows=res), open(args.out, "w"), indent=1)
    print("done", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
