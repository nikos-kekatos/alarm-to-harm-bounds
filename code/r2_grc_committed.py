#!/usr/bin/env python3
"""Committed classes under the generation-rate constraint.

The committed verdicts of e7_postmit_eps0.json come from witnesses on the linear
plant.  The GRC (|dPm_i/dt| <= g_GRC = 0.0017 pu/s, grc.G_GRC) is not in that
model.  For every class that is committed on the linear plant (eps = 0, unlimited
ramp) this script does two things.

(A) LINEAR WITNESS UNDER GRC.  Re-solve the achieved post(s, 0) problem of
    postmit.Post (x0 = 0, 30 s silent prefix, attack zero from the alarm sample
    on), take its witness, record the largest |Pm_{k+1}-Pm_k|/dt it needs, and
    simulate it on the nonlinear GRC plant (grc.simulate_batch dynamics, Euler,
    dt_sim = 5 ms).  Report whether the GRC trajectory stays silent before the
    alarm sample and reaches harm afterwards.

(B) RATE-CONSTRAINED SEARCH.  Add the linear constraints
    |Pm_i[k+1] - Pm_i[k]| <= c * g_GRC * dt, i = 1, 2, k = 0..W+H_GRC
    (Pm is linear in the attack because x0 = 0) to the same LP and search harm
    samples T in W..W+H_GRC.  A linear trajectory whose |dPm_i/dt| stays below
    g_GRC at all times is also a trajectory of the GRC plant, because the
    saturation never acts.  Every witness found is re-simulated exactly (ZOH on a
    5 ms grid) and counted only if it is silent before the alarm, harmful after
    it, and max |dPm_i/dt| <= g_GRC on the fine grid.  This is an achieved (upper-bound) side only: a class with no
    witness here is NOT shown to be uncommitted under GRC.

Output: results/r2_grc_committed.json.
Usage: python3 r2_grc_committed.py [--workers 3] [--only i,j]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import linprog

import grc
import lfc
import postmit as pm
from run_e3_slack import DT, MONITORS

HERE = os.path.dirname(os.path.abspath(__file__))
P = pm.P
W = int(round(pm.S_ACH_S / DT))     # 600 samples silent prefix
H_GRC = 400                         # harm searched up to 20 s after the alarm
C_MARGIN = 0.8                      # rate rows use 0.8 * g_GRC * dt
T_STRIDE = 2                        # harm samples checked every 0.1 s
LP_TIME_LIMIT = 60.0                # s per LP in part B; a time-out gives no witness
MAX_LP = 12                         # part B: only the MAX_LP harm samples with the largest unconstrained bound
DT_SIM = 0.001                      # Euler step of the nonlinear GRC simulation (part A)
DT_FINE = 0.005                     # exact ZOH grid for the inactive-GRC check (part B)


def sim_nl(channel, a, msig, mth, sig, th, g, n_after=H_GRC + 200):
    """Nonlinear GRC plant from equilibrium, attack piecewise constant on DT.
    Returns (first monitor violation [s], first harm [s], peak |y|)."""
    Kp, Tp, Tt, Tg, R, B_, T, Ki = (P[k] for k in ("Kp", "Tp", "Tt", "Tg", "R", "B", "T", "Ki"))
    aa = np.concatenate([a, np.zeros(n_after)])
    per = int(round(DT / DT_SIM))
    x = np.zeros(9)
    tv = th_ = None; peak = 0.0
    for s in range(len(aa) * per):
        ak = aa[s // per]
        f1, Pm1, Pv1, f2, Pm2, Pv2, Pt, z1, z2 = x
        PL1 = ak if channel == "load" else 0.0
        u1 = -Ki * z1 + (ak if channel == "agc" else 0.0)
        u2 = -Ki * z2
        df1 = (Kp / Tp) * (Pm1 - PL1 - Pt) - f1 / Tp
        df2 = (Kp / Tp) * (Pm2 + Pt) - f2 / Tp
        dPm1 = np.clip((Pv1 - Pm1) / Tt, -g, g)
        dPm2 = np.clip((Pv2 - Pm2) / Tt, -g, g)
        dPv1 = (u1 - f1 / R - Pv1) / Tg
        dPv2 = (u2 - f2 / R - Pv2) / Tg
        dPt = T * (f1 - f2)
        val = {"f1": f1, "Ptie": Pt, "ace1": B_ * f1 + Pt, "rocof1": df1}
        if s % per == 0:      # monitor and harm sampled on the DT grid, as in the LPs
            if tv is None and abs(val[msig]) > mth + 1e-9:
                tv = s * DT_SIM
            y = abs(val[sig]); peak = max(peak, y)
            if th_ is None and y >= th - 1e-7:
                th_ = s * DT_SIM
        x = x + DT_SIM * np.array([df1, dPm1, dPv1, df2, dPm2, dPv2, dPt, B_ * f1 + Pt, B_ * f2 - Pt])
    return tv, th_, peak


def rate_rows(channel, n_cols, n_rows):
    """Matrix R (2*n_rows x n_cols): R a = [Pm1 increments; Pm2 increments], x0 = 0."""
    Ad, Ed, _, _ = lfc.discrete(DT, channel, P)
    out = []
    for st in ("Pm1", "Pm2"):
        e = np.zeros(9); e[lfc.IX[st]] = 1.0
        h = pm._imp(Ad, Ed, e, n_rows + 1)           # Pm_k = sum_{j<k} h[k-1-j] a_j
        dh = np.concatenate(([h[0]], np.diff(h)))    # increment Pm_{k+1}-Pm_k = sum_j dh[k-j] a_j
        M = np.zeros((n_rows, n_cols))
        for j in range(n_cols):
            if j < n_rows:
                M[j:, j] = dh[:n_rows - j]
        out.append(M)
    return np.vstack(out)


def exact_check(channel, a, msig, mth, sig, th, g):
    """Exact linear (ZOH) trajectory on a 5 ms grid, attack held over DT.
    Returns (silent on samples 0..W-1, first harm sample on the DT grid,
    max |dPm_i/dt| = |Pv_i - Pm_i|/Tt over the fine grid).  If the max rate is
    below g the GRC never acts, so the trajectory is one of the GRC plant."""
    Adf, Edf, _, _ = lfc.discrete(DT_FINE, channel, P)
    per = int(round(DT / DT_FINE))
    aa = np.repeat(np.concatenate([a, np.zeros(H_GRC + 1)]), per)
    xs = lfc.simulate(Adf, Edf, aa)
    lm, dm = lfc.functional(msig, P, channel); lh, dh = lfc.functional(sig, P, channel)
    xc = xs[::per][:len(aa) // per]; ac = aa[::per]
    m = xc @ lm + dm * ac; y = xc @ lh + dh * ac
    silent = bool(np.all(np.abs(m[:W]) <= mth + 1e-9))
    hit = np.nonzero(np.abs(y[W:]) >= th - 1e-9)[0]
    Tt = P["Tt"]
    rate = max(np.abs(xs[:, lfc.IX["Pv1"]] - xs[:, lfc.IX["Pm1"]]).max(),
               np.abs(xs[:, lfc.IX["Pv2"]] - xs[:, lfc.IX["Pm2"]]).max()) / Tt
    return silent, (W + int(hit[0])) * DT if len(hit) else None, float(rate)


def max_rate(channel, a):
    Ad, Ed, _, _ = lfc.discrete(DT, channel, P)
    xs = lfc.simulate(Ad, Ed, np.concatenate([a, np.zeros(H_GRC)]))
    r = np.abs(np.diff(xs[:, [lfc.IX["Pm1"], lfc.IX["Pm2"]]], axis=0)).max() / DT
    return float(r)


def run_row(job):
    r, src = job
    t0 = time.time()
    mon = next(m for m in MONITORS if m[2] == r["monitor"])
    msig, mth = mon[0], mon[1]
    ch = r["channel"]
    A = pm.Post(ch, msig, mth, r["signal"], r["theta"], r["rho"], 0.0, W,
                int(round(src["T_hit_L1"] / DT)) + 1, relaxed=False)
    out = dict(channel=ch, monitor=r["monitor"], signal=r["signal"], theta=r["theta"], rho=r["rho"])
    # (A) linear witness at g = 0
    ok, T, a = A.feasible(0)
    out["lin_committed"] = bool(ok)
    if ok:
        out["lin_harm_s"] = T * DT
        out["lin_max_rate_pu_s"] = round(max_rate(ch, a), 5)
        out["lin_rate_over_grc"] = round(out["lin_max_rate_pu_s"] / grc.G_GRC, 1)
        out["lin_sign_switches"] = int(np.sum(np.diff(np.sign(a[np.abs(a) > 1e-9])) != 0))
        tv, th_, pk = sim_nl(ch, a, msig, mth, r["signal"], r["theta"], grc.G_GRC)
        # reaches harm at all on the GRC plant (silence not required; Euler, 1 ms)
        out["lin_witness_on_grc"] = dict(t_viol=tv, t_harm=th_, peak=round(pk, 4),
                                         harm=th_ is not None)
        tv0, th0, pk0 = sim_nl(ch, a, msig, mth, r["signal"], r["theta"], np.inf)
        out["sim_check_linear"] = dict(t_viol=tv0, t_harm=th0, peak=round(pk0, 4))
    # (B) rate-constrained LP at g = 0
    na = W
    R = rate_rows(ch, na, W + H_GRC)
    cap = C_MARGIN * grc.G_GRC * DT
    S = A.Mm[:W, :W]
    Aub = np.vstack([S, -S, R, -R])
    bub = np.concatenate([np.full(2 * W, mth), np.full(2 * R.shape[0], cap)])
    bounds = [(-r["rho"], r["rho"])] * na
    u = A.ub(0)
    Ts = [T for T in range(W, W + H_GRC + 1, T_STRIDE) if u[T] >= r["theta"]]
    Ts.sort(key=lambda T: -u[T])
    n_cand = len(Ts); Ts = Ts[:MAX_LP]
    found = None; n_lp = 0; best = 0.0; fails = 0
    for T in Ts:
        c = A.Mh[T, :na]
        res = linprog(-c, A_ub=Aub, b_ub=bub, bounds=bounds, method="highs",
                      options={"time_limit": LP_TIME_LIMIT})
        n_lp += 1
        if res.status != 0:      # failure or time limit: no witness from this T (achieved side only)
            fails += 1; continue
        v = -res.fun; best = max(best, v)
        if v >= r["theta"]:
            aw = res.x
            silent, t_harm, rate = exact_check(ch, aw, msig, mth, r["signal"], r["theta"], grc.G_GRC)
            okw = bool(silent and t_harm is not None and rate <= grc.G_GRC)
            if okw:
                found = dict(T_s=T * DT, t_harm=t_harm, max_rate_pu_s=round(rate, 6))
                break
            found_bad = dict(T_s=T * DT, silent=silent, t_harm=t_harm, max_rate=rate)
            out.setdefault("rejected_by_sim", []).append(found_bad)
    out["grc_committed_witness"] = found
    out["grc_committed"] = found is not None
    out["grc_lp"] = dict(n_lp=n_lp, n_T_candidates=n_cand, n_T_searched=len(Ts), best_value=round(best, 5), lp_failures_or_timeouts=fails)
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "r2_grc_committed.json"))
    args = ap.parse_args()
    post = json.load(open(os.path.join(HERE, "..", "results", "e7_postmit_eps0.json")))["rows"]
    src = json.load(open(os.path.join(HERE, "..", "results", "e3_slack.json")))["rows"]
    jobs = []
    for r in post:
        if not r["committed_ub"]:
            continue
        s = next(x for x in src if x["channel"] == r["channel"] and x["monitor"] == r["monitor"]
                 and x["signal"] == r["signal"] and x["theta"] == r["theta"] and x["rho"] == r["rho"]
                 and x["ramp"] is None)
        jobs.append((r, s))
    if args.only:
        jobs = [jobs[int(i)] for i in args.only.split(",")]
    part = args.out + ".partial.jsonl"
    done_keys = {}
    if os.path.exists(part):
        for line in open(part):
            o = json.loads(line); done_keys[(o["channel"], o["monitor"], o["signal"], o["theta"], o["rho"])] = o
    key = lambda r: (r["channel"], r["monitor"], r["signal"], r["theta"], r["rho"])
    todo = [j for j in jobs if key(j[0]) not in done_keys]
    print(len(jobs), "committed classes (linear, eps = 0)", flush=True)
    t0 = time.time(); res = list(done_keys.values())
    print(len(res), "rows resumed,", len(todo), "to do", flush=True)
    if args.workers > 1:
        with Pool(min(args.workers, 4)) as pool:
            for i, o in enumerate(pool.imap_unordered(run_row, todo)):
                res.append(o); open(part, "a").write(json.dumps(o) + "\n"); print(i, o["channel"], o["monitor"], o["signal"], o["theta"], o["rho"],
                                     o.get("lin_rate_over_grc"), o["lin_witness_on_grc"]["harm"] if "lin_witness_on_grc" in o else None,
                                     o["grc_committed"], o["wall_s"], flush=True)
    else:
        for i, j in enumerate(todo):
            o = run_row(j); res.append(o); open(part, "a").write(json.dumps(o) + "\n")
            print(i, o["channel"], o["monitor"], o["signal"], o["theta"], o["rho"],
                  o.get("lin_rate_over_grc"), o["lin_witness_on_grc"]["harm"] if "lin_witness_on_grc" in o else None,
                  o["grc_committed"], o["wall_s"], flush=True)
    meta = dict(script="code/r2_grc_committed.py", date="2026-11-15", g_grc=grc.G_GRC, W=W, H_grc=H_GRC,
                c_margin=C_MARGIN, T_stride=T_STRIDE, max_lp=MAX_LP, lp_time_limit=LP_TIME_LIMIT, dt=DT, dt_sim=DT_SIM, wall_s=round(time.time() - t0, 1),
                note="achieved side only; a class without a GRC witness is not shown uncommitted under GRC")
    json.dump(dict(meta=meta, rows=res), open(args.out, "w"), indent=1)
    print("done", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
