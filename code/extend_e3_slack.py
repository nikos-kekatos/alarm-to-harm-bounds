#!/usr/bin/env python3
"""Extend E3 rows whose gap was still decreasing between s = 20 s and 30 s.

The gap is non-increasing in s, so the value at s = 30 s is an UPPER bound on
the slack (unsafe direction) unless it has levelled off.  For each such row,
evaluate s on S_EXT until two consecutive values agree, and record whether a
plateau was reached.  Updates results/e3_slack.json in place.
"""
import json
import os
import sys
import time
import lfc
import time_to_harm as tth
from slack import Slack
from run_e3_slack import DT, MONITORS

S_EXT_S = [45.0, 60.0, 90.0, 120.0]
HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "..", "results", "e3_slack.json")


def main():
    D = json.load(open(PATH))
    p = dict(lfc.P, Ki=0.2)
    todo = [r for r in D["rows"] if r.get("gaps") and not r.get("plateau_checked")
            and r["gaps"]["20"] != r["gaps"]["30"]]
    print(f"{len(todo)} rows to extend", flush=True)
    t0 = time.time()
    for r in todo:
        mon = next(m for m in MONITORS if m[2] == r["monitor"])
        gmax = int(round(r["gaps"]["30"] / DT))
        n_max = int(S_EXT_S[-1] / DT) + gmax + 1
        Ad, Ed, _, _ = lfc.discrete(DT, r["channel"], p)
        lm, dm = lfc.functional(mon[0], p, r["channel"])
        lh, dh = lfc.functional(r["signal"], p, r["channel"])
        S = Slack(tth.impulse(Ad, Ed, lh, n_max), dh, tth.impulse(Ad, Ed, lm, n_max), dm,
                  r["theta"], mon[1], r["rho"], None if r["ramp"] is None else r["ramp"] * DT,
                  DT, n_max)
        prev = r["gaps"]["30"]
        plateau = False
        for s_sec in S_EXT_S:
            g, _ = S.min_gap(int(round(s_sec / DT)), gmax)
            val = None if g is None else g * DT
            r["gaps"][f"{s_sec:g}"] = val
            if val is not None:
                gmax = g
            if val == prev:
                plateau = True
                break
            prev = val
        r["slack"] = prev if plateau else r["gaps"][f"{s_sec:g}"]
        r["plateau"] = plateau
        r["plateau_checked"] = True
        print(f"[{time.time()-t0:5.0f}s] {r['channel']} {r['monitor']} {r['signal']}>={r['theta']} "
              f"rho={r['rho']} ramp={r['ramp']}: {r['gaps']} plateau={plateau}", flush=True)
        json.dump(D, open(PATH, "w"), indent=1)
    for r in D["rows"]:
        if r.get("gaps") and "plateau" not in r:
            r["plateau"] = r["gaps"]["20"] == r["gaps"]["30"]
    json.dump(D, open(PATH, "w"), indent=1)
    print("not plateaued:", sum(1 for r in D["rows"] if r.get("gaps") and not r["plateau"]))


if __name__ == "__main__":
    main()
