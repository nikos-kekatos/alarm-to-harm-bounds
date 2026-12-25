#!/usr/bin/env python3
"""Silence-margin sensitivity of the committed verdicts.

The worst-case witnesses sit exactly on the alarm threshold (123 of 124), which
assumes exact model and state knowledge and a noise-free monitored signal.  Here
the attacker must keep |m_j| <= (1 - delta) theta_m on the silent prefix, i.e. it
keeps a margin of delta theta_m to the threshold.  For every class that is
committed on the linear plant (eps = 0, unlimited ramp, 42 classes), we re-solve
the achieved post(W, 0) problem of postmit.Post (x0 = 0, 30 s prefix) with the
tightened silence bound and report whether a committed witness remains.

Output: results/r3_margin.json.  Usage: python3 r3_margin.py [--workers 4]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import postmit as pm
from run_e3_slack import DT, MONITORS

HERE = os.path.dirname(os.path.abspath(__file__))
W = int(round(pm.S_ACH_S / DT))
DELTAS = [0.1, 0.2]


def run_job(job):
    r, src, delta = job
    t0 = time.time()
    mon = next(m for m in MONITORS if m[2] == r["monitor"])
    A = pm.Post(r["channel"], mon[0], mon[1] * (1 - delta), r["signal"], r["theta"], r["rho"], 0.0, W,
                int(round(src["T_hit_L1"] / DT)) + 1, relaxed=False)
    ok, T, a = A.feasible(0)
    return dict(channel=r["channel"], monitor=r["monitor"], signal=r["signal"], theta=r["theta"], rho=r["rho"],
                delta=delta, committed=bool(ok), harm_sample=T, wall_s=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "r3_margin.json"))
    args = ap.parse_args()
    post = json.load(open(os.path.join(HERE, "..", "results", "e7_postmit_eps0.json")))["rows"]
    src = json.load(open(os.path.join(HERE, "..", "results", "e3_slack.json")))["rows"]
    jobs = []
    for d in DELTAS:
        for r in post:
            if not r["committed_ub"]:
                continue
            s = next(x for x in src if x["channel"] == r["channel"] and x["monitor"] == r["monitor"]
                     and x["signal"] == r["signal"] and x["theta"] == r["theta"] and x["rho"] == r["rho"]
                     and x["ramp"] is None)
            jobs.append((r, s, d))
    t0 = time.time()
    with Pool(min(args.workers, 4)) as pool:
        res = list(pool.imap_unordered(run_job, jobs))
    summ = {}
    for d in DELTAS:
        R = [o for o in res if o["delta"] == d]
        summ[f"{d:g}"] = dict(n=len(R), committed=sum(o["committed"] for o in R),
                              by_channel={ch: [sum(o["committed"] for o in R if o["channel"] == ch),
                                               sum(1 for o in R if o["channel"] == ch)] for ch in ("agc", "load")})
    meta = dict(script="code/r3_margin.py", date="2026-11-15", W=W, deltas=DELTAS, wall_s=round(time.time() - t0, 1),
                note="achieved side (x0 = 0, eps = 0, unlimited ramp); silence |m| <= (1 - delta) theta_m")
    json.dump(dict(meta=meta, summary=summ, rows=res), open(args.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
