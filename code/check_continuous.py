#!/usr/bin/env python3
"""Continuous-time crossing check for the sampled time-to-harm witnesses.

The theory evaluates harm at the sample instants.  For each worst-case witness
with unlimited ramp, no background imbalance and rho in {0.1, 0.3}, this script
integrates the continuous-time plant exactly under the zero-order-held attack
on a fine grid (H_SUB substeps per sample, exact matrix exponential) and finds
the first time |y(t)| >= theta.  It reports how much earlier the continuous
crossing is than the sampled one.  The result is an empirical observation for
these witnesses, not a bound.

It also recounts the slack cases with sigma_c <= 0 when harm is counted one
sample earlier (G_lb - dt - tau <= 0), for tau in {0, 0.1, 0.5} s.
Writes results/e2_continuous_check.json.
"""
import json
import os
import numpy as np
from scipy.linalg import expm
import lfc
import time_to_harm as tth
from run_e2_lfc import SPECS, CHANNELS

DT = 0.05
H_SUB = 200                    # 0.25 ms substeps
RHOS = [0.1, 0.3]
TAUS = [0.0, 0.1, 0.5]
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def main():
    p = dict(lfc.P, Ki=0.2)
    n = int(120.0 / DT)
    rows = []
    for ch in CHANNELS:
        Ad, Ed, A, E = lfc.discrete(DT, ch, p)
        h = DT / H_SUB
        M = np.zeros((A.shape[0] + 1, A.shape[0] + 1)); M[:-1, :-1] = A; M[:-1, -1] = E
        Mh = expm(M * h); Ah, Eh = Mh[:-1, :-1], Mh[:-1, -1]
        for sig, th in SPECS:
            l, d = lfc.functional(sig, p, ch)
            g = tth.impulse(Ad, Ed, l, n)
            for rho in RHOS:
                T, t, side = tth.worst_case_T_hit(g, d, rho, th, DT)
                if t is None:
                    continue
                a, _ = tth.witness(g, d, rho, t, side)
                x = np.zeros(A.shape[0]); t_cont = None
                for k in range(t + 1):
                    for j in range(H_SUB):
                        y = l @ x + d * a[k]
                        if abs(y) >= th - 1e-12:
                            t_cont = k * DT + j * h
                            break
                        x = Ah @ x + Eh * a[k]
                    if t_cont is not None:
                        break
                rows.append(dict(channel=ch, signal=sig, theta=th, rho=rho, T_sampled=T,
                                 T_continuous=t_cont,
                                 early_s=None if t_cont is None else T - t_cont))
    early = [r["early_s"] for r in rows if r["early_s"] is not None]
    S = json.load(open(os.path.join(RES, "e3_slack.json")))["rows"]
    nb = [r for r in S if r.get("T_hit_L1") is not None and not r["blind"]]
    counts = {str(tau): dict(sampled=sum(r["slack_lb"] - tau <= 1e-9 for r in nb),
                             one_sample=sum(r["slack_lb"] - DT - tau <= 1e-9 for r in nb))
              for tau in TAUS}
    out = dict(meta=dict(dt=DT, substep_s=DT / H_SUB, rhos=RHOS, eps=0, ramp=None),
               witnesses=rows, n=len(rows), max_early_s=max(early), n_beyond_one_sample=sum(e > DT for e in early),
               sigma_le_0_counts=counts, n_nonblind=len(nb))
    json.dump(out, open(os.path.join(RES, "e2_continuous_check.json"), "w"), indent=1)
    print(f"{len(rows)} witnesses; max early {max(early):.4f} s; beyond one sample: {out['n_beyond_one_sample']}")
    print("sigma<=0 counts (sampled / one-sample allowance):", counts)


if __name__ == "__main__":
    main()
