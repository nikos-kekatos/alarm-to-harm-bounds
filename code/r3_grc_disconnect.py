#!/usr/bin/env python3
"""Committed witnesses replayed on the GRC plant WITH disconnection at the GRC alarm
.

r2_grc_committed.py (part A) replayed each linear committed witness open loop on
the rate-limited plant: the attack ran for its whole 30 s silent prefix, although
the GRC trajectory violates the monitor much earlier.  That replay shows harm
after an alarm under a continuing attack, which is not the disconnection model of
Def. def:postslack.

Here, for each of the 42 classes committed on the linear plant (eps = 0, unlimited
ramp), we
  1. re-solve the same achieved post(s, 0) LP as r2_grc_committed.run_row (x0 = 0,
     30 s silent prefix) to recover the linear witness a,
  2. simulate a on the nonlinear GRC plant (r2_grc_committed.sim_nl, Euler 1 ms,
     monitor and harm sampled on the 50 ms grid) to get the first violation
     sample k_v,
  3. set a_k = 0 for k >= k_v (disconnection at the alarm sample, gamma = 0) and
     simulate again.
If step 3 reaches harm, the truncated attack is a committed witness on the GRC
plant (silent before k_v by construction, zero from k_v on), up to the Euler
discretisation.  If it does not, this witness gives no evidence either way.

Output: results/r3_grc_disconnect.json.  Light (about 2-4 s per class).
Usage: python3 r3_grc_disconnect.py [--only i,j]
"""
import argparse
import json
import os
import time

import numpy as np

import grc
import postmit as pm
import r2_grc_committed as r2
from run_e3_slack import DT, MONITORS

HERE = os.path.dirname(os.path.abspath(__file__))


def run_row(r, src):
    t0 = time.time()
    mon = next(m for m in MONITORS if m[2] == r["monitor"])
    msig, mth = mon[0], mon[1]
    ch = r["channel"]
    A = pm.Post(ch, msig, mth, r["signal"], r["theta"], r["rho"], 0.0, r2.W,
                int(round(src["T_hit_L1"] / DT)) + 1, relaxed=False)
    out = dict(channel=ch, monitor=r["monitor"], signal=r["signal"], theta=r["theta"], rho=r["rho"])
    ok, T, a = A.feasible(0)
    out["lin_committed"] = bool(ok)
    if not ok:
        return out
    a = np.asarray(a)
    tv, th_, pk = r2.sim_nl(ch, a, msig, mth, r["signal"], r["theta"], grc.G_GRC)
    out["open_loop"] = dict(t_viol=tv, t_harm=th_, peak=round(pk, 4))
    if tv is None:
        out["disconnected"] = None
        return out
    kv = int(round(tv / DT))
    at = a.copy()
    at[kv:] = 0.0
    tv2, th2, pk2 = r2.sim_nl(ch, at, msig, mth, r["signal"], r["theta"], grc.G_GRC)
    out["disconnected"] = dict(alarm_sample=kv, alarm_s=round(kv * DT, 4), t_viol=tv2, t_harm=th2,
                               peak=round(pk2, 4), harm=th2 is not None,
                               harm_after_alarm_s=None if th2 is None else round(th2 - kv * DT, 4))
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "r3_grc_disconnect.json"))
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
    t0 = time.time()
    res = []
    for i, (r, s) in enumerate(jobs):
        o = run_row(r, s)
        res.append(o)
        print(i, o["channel"], o["monitor"], o["signal"], o["theta"], o["rho"], o.get("open_loop"),
              o.get("disconnected"), flush=True)
    summ = {}
    for ch in ("agc", "load"):
        R = [o for o in res if o["channel"] == ch and o.get("disconnected")]
        H = [o for o in R if o["disconnected"]["harm"]]
        summ[ch] = dict(n=len([o for o in res if o["channel"] == ch]), n_alarm_on_grc=len(R),
                        alarm_s_range=[min(o["disconnected"]["alarm_s"] for o in R), max(o["disconnected"]["alarm_s"] for o in R)] if R else None,
                        harm_after_disconnect=len(H),
                        harm_after_alarm_s_range=[min(o["disconnected"]["harm_after_alarm_s"] for o in H),
                                                  max(o["disconnected"]["harm_after_alarm_s"] for o in H)] if H else None,
                        peak_range_by_signal={sig: [min(o["disconnected"]["peak"] for o in R if o["signal"] == sig),
                                                    max(o["disconnected"]["peak"] for o in R if o["signal"] == sig)]
                                              for sig in sorted({o["signal"] for o in R})},
                        theta_by_signal={sig: sorted({o["theta"] for o in R if o["signal"] == sig}) for sig in sorted({o["signal"] for o in R})})
    meta = dict(script="code/r3_grc_disconnect.py", date="2026-11-15", g_grc=grc.G_GRC, W=r2.W, dt=DT,
                dt_sim=r2.DT_SIM, wall_s=round(time.time() - t0, 1),
                note="linear committed witness, attack zeroed at the first GRC monitor violation sample; Euler 1 ms")
    json.dump(dict(meta=meta, summary=summ, rows=res), open(args.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
