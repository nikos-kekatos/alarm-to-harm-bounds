#!/usr/bin/env python3
"""Margin witnesses of the committed classes replayed on the GRC plant.

The zero-margin committed witnesses (r2_grc_committed.py) lose silence in the 1 ms
Euler replay even WITHOUT the generation-rate constraint (sim_check_linear), because
their monitored samples sit exactly on the threshold.  The replay therefore cannot
attribute the loss of silence to the constraint.  Here, for every class that is
committed on the linear plant (eps = 0, unlimited ramp, 42 classes), we re-solve the
achieved post(W, 0) problem with the tightened silence bound |m| <= (1 - eta) theta_m,
eta in {0.1, 0.2}, as in r3_margin.py, and replay the witness with sim_nl of
r2_grc_committed.py (Euler, 1 ms, monitor and harm sampled every 0.05 s, monitor
threshold theta_m itself) twice:
  * g = inf  (linear plant, same integrator): is the witness silent before the alarm
    sample W and harmful afterwards?
  * g = G_GRC (rate-limited plant): first monitor violation, first harm, peak.
The attack is zero from sample W on (disconnection at the alarm, g = 0).

Output: results/s2_grc_margin.json.  Runtime: minutes.
Usage: python3 s2_grc_margin.py [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import grc
import postmit as pm
from r2_grc_committed import sim_nl
from run_e3_slack import DT, MONITORS

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
W = int(round(pm.S_ACH_S / DT))
ETAS = [0.1, 0.2]


def run_job(job):
    r, src, eta = job
    t0 = time.time()
    mon = next(m for m in MONITORS if m[2] == r["monitor"])
    msig, mth = mon[0], mon[1]
    A = pm.Post(r["channel"], msig, mth * (1 - eta), r["signal"], r["theta"], r["rho"], 0.0, W,
                int(round(src["T_hit_L1"] / DT)) + 1, relaxed=False)
    ok, T, a = A.feasible(0)
    out = dict(channel=r["channel"], monitor=r["monitor"], signal=r["signal"], theta=r["theta"],
               rho=r["rho"], eta=eta, lin_committed=bool(ok))
    if ok:
        a = a[:W]
        tv0, th0, pk0 = sim_nl(r["channel"], a, msig, mth, r["signal"], r["theta"], float("inf"))
        tv, th_, pk = sim_nl(r["channel"], a, msig, mth, r["signal"], r["theta"], grc.G_GRC)
        alarm = W * DT
        out["linear_euler"] = dict(t_viol=tv0, t_harm=th0, peak=round(pk0, 4),
                                   silent_before_alarm=tv0 is None or tv0 >= alarm - 1e-9,
                                   harm_after_alarm=th0 is not None and th0 >= alarm - 1e-9)
        out["grc"] = dict(t_viol=tv, t_harm=th_, peak=round(pk, 4),
                          silent_before_alarm=tv is None or tv >= alarm - 1e-9,
                          harm=th_ is not None)
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    post = json.load(open(os.path.join(RES, "e7_postmit_eps0.json")))["rows"]
    src = json.load(open(os.path.join(RES, "e3_slack.json")))["rows"]
    jobs = []
    for eta in ETAS:
        for r in post:
            if not r["committed_ub"]:
                continue
            s = next(x for x in src if x["channel"] == r["channel"] and x["monitor"] == r["monitor"]
                     and x["signal"] == r["signal"] and x["theta"] == r["theta"] and x["rho"] == r["rho"]
                     and x["ramp"] is None)
            jobs.append((r, s, eta))
    t0 = time.time()
    with Pool(max(1, min(args.workers, 4))) as pool:
        res = list(pool.imap_unordered(run_job, jobs))
    summ = {}
    for eta in ETAS:
        for ch in ("agc", "load"):
            R = [o for o in res if o["eta"] == eta and o["channel"] == ch and o["lin_committed"]]
            lin_ok = [o for o in R if o["linear_euler"]["silent_before_alarm"] and o["linear_euler"]["harm_after_alarm"]]
            g_sil = [o for o in R if o["grc"]["silent_before_alarm"]]
            viol = [o["grc"]["t_viol"] for o in R if o["grc"]["t_viol"] is not None]
            harm = [o["grc"]["t_harm"] for o in R if o["grc"]["harm"]]
            summ[f"{eta:g}_{ch}"] = dict(
                n=len(R), linear_euler_silent_and_harmful=len(lin_ok),
                linear_euler_silent=sum(o["linear_euler"]["silent_before_alarm"] for o in R),
                grc_silent_before_alarm=len(g_sil),
                grc_silent_and_harm_after_alarm=sum(1 for o in g_sil if o["grc"]["harm"]
                                                   and o["grc"]["t_harm"] >= W * DT - 1e-9),
                grc_viol_s_range=[min(viol), max(viol)] if viol else None,
                grc_harm=len(harm), grc_harm_s_range=[min(harm), max(harm)] if harm else None,
                grc_peak_max=max(o["grc"]["peak"] for o in R) if R else None)
    meta = dict(script="code/s2_grc_margin.py", date="2026-11-16", W=W, etas=ETAS, g_grc=grc.G_GRC,
                dt_sim=0.001, wall_s=round(time.time() - t0, 1),
                note="achieved post(W,0) witness with silence |m| <= (1-eta) theta_m, attack zero from W; "
                     "replayed with sim_nl (Euler 1 ms), monitor threshold theta_m; g=inf linear, g=G_GRC rate-limited")
    json.dump(dict(meta=meta, summary=summ, rows=res), open(os.path.join(RES, "s2_grc_margin.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
