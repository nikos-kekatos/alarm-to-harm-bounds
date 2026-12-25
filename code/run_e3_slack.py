#!/usr/bin/env python3
"""E3 (L2): evidence-to-harm slack for threshold monitors on the linear LFC.

For each monitor x harm spec x channel x rho x ramp:
  * blind check: an attack silent on 0..T_B and harmful at T_B (=> slack -inf);
  * smallest alarm-to-harm gap after s silent steps, s in S_GRID; the gap is
    non-increasing in s and its value at the largest s is the slack G
    (subtract the response time tau to get sigma_c).
Sanity: at s = 0 there is no silence constraint, so the gap must equal the L1
T_hit of e2_lfc_ramp.json (x0 scale 0); mismatches are counted.
Equilibrium start, no background noise.  Writes results/e3_slack.json.
"""
import json
import os
import time
import numpy as np
import lfc
import time_to_harm as tth
import slack as slack_mod
from slack import Slack
from run_e2_lfc import SPECS

DT = 0.05
S_GRID_S = [0.0, 5.0, 10.0, 20.0, 30.0]
GAP_MAX_S = 60.0
RHOS = [0.1, 0.3]
RAMPS = [None, 0.2, 0.05]
CHANNELS = ["agc", "load"]
MONITORS = [("f1", 0.05, "|Δf1| > 0.05 Hz"), ("f1", 0.10, "|Δf1| > 0.1 Hz"),
            ("ace1", 0.05, "|ACE1| > 0.05 pu"), ("Ptie", 0.02, "|ΔPtie| > 0.02 pu")]

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "e3_slack.json")
PARTIAL = os.path.join(HERE, "..", "results", "e3_slack.partial.jsonl")


def key(r):
    return (r["channel"], r["monitor"], r["signal"], r["theta"], r["rho"], r["ramp"])
LIN = json.load(open(os.path.join(HERE, "..", "results", "e2_lfc_ramp.json")))["rows"]


def l1(ch, sig, th, rho, ramp):
    return next(r["T_hit"] for r in LIN if r["channel"] == ch and r["signal"] == sig and
                r["theta"] == th and r["rho"] == rho and r["ramp"] == ramp and r.get("eps", r.get("x0_scale")) == 0.0)


def main():
    p = dict(lfc.P, Ki=0.2)
    s_steps = [int(round(x / DT)) for x in S_GRID_S]
    n_max = s_steps[-1] + int(GAP_MAX_S / DT)
    rows, mism, t0 = [], 0, time.time()
    done = {}
    if os.path.exists(PARTIAL):
        for line in open(PARTIAL):
            r = json.loads(line); done[key(r)] = r
    part = open(PARTIAL, "a")
    for ch in CHANNELS:
        Ad, Ed, _, _ = lfc.discrete(DT, ch, p)
        for msig, mth, mname in MONITORS:
            lm, dm = lfc.functional(msig, p, ch)
            gm = tth.impulse(Ad, Ed, lm, n_max)
            for sig, th in SPECS:
                lh, dh = lfc.functional(sig, p, ch)
                gh = tth.impulse(Ad, Ed, lh, n_max)
                for rho in RHOS:
                    for ramp in RAMPS:
                        T1 = l1(ch, sig, th, rho, ramp)
                        row = dict(channel=ch, monitor=mname, mon_signal=msig, theta_m=mth,
                                   signal=sig, theta=th, rho=rho, ramp=ramp, T_hit_L1=T1)
                        if key(row) in done:
                            rows.append(done[key(row)]); mism += bool(done[key(row)].get("mismatch_s0"))
                            continue
                        if T1 is None:
                            row.update(blind=False, gaps=None, slack=None, note="harmless (L1)")
                            rows.append(row); part.write(json.dumps(row) + "\n"); part.flush()
                            continue
                        step = None if ramp is None else ramp * DT
                        nfail0 = len(slack_mod.FAILURES)
                        S = Slack(gh, dh, gm, dm, th, mth, rho, step, DT, n_max)
                        blind, _ = S.blind(s_steps[-1])
                        gaps, gmax = {}, int(GAP_MAX_S / DT)
                        if not blind:
                            for s in s_steps:
                                g, _ = S.min_gap(s, gmax)
                                gaps[f"{s * DT:g}"] = None if g is None else g * DT
                                if g is not None:
                                    gmax = g          # non-increasing in s
                            if gaps["0"] is not None and abs(gaps["0"] - T1) > 1e-9:
                                mism += 1; row["mismatch_s0"] = True
                        row.update(blind=bool(blind), gaps=gaps or None,
                                   slack=(None if blind else gaps[f"{s_steps[-1] * DT:g}"]),
                                   lp_failures=len(slack_mod.FAILURES) - nfail0)
                        rows.append(row); part.write(json.dumps(row) + "\n"); part.flush()
                        print(f"[{time.time()-t0:5.0f}s] {ch:4} {mname:18} harm {sig}>={th:<4} "
                              f"rho={rho} ramp={ramp}: L1={T1} blind={blind} gaps={gaps}", flush=True)
    meta = dict(dt=DT, s_grid_s=S_GRID_S, gap_max_s=GAP_MAX_S, Ki=0.2,
                monitors=[m[2] for m in MONITORS],
                note="slack = alarm-to-harm gap at the largest s, before subtracting tau; "
                     "blind = harm possible with the monitor silent (slack -inf)")
    json.dump(dict(meta=meta, rows=rows), open(OUT, "w"), indent=1)
    nf = sum(r.get("lp_failures", 0) for r in rows)
    print(f"done: {len(rows)} rows; s=0 mismatches vs L1: {mism}; rows with LP failures "
          f"(treated conservatively): {sum(1 for r in rows if r.get('lp_failures'))}, total {nf}")


if __name__ == "__main__":
    main()
