#!/usr/bin/env python3
"""Check the nonlinear falsifier against the exact linear time to harm.

With g = infinity the GRC simulator (fourth-order Runge-Kutta, 10 ms) must reproduce the
linear plant.  For every finite worst-case witness (unlimited ramp, eps = 0,
rho in {0.1, 0.3}) we simulate the witness and compare its first harm time with
the exact sampled T_hit.  Writes results/e2_grc_simcheck.json.
"""
import json
import os
import numpy as np
import lfc
import time_to_harm as tth
import grc
from run_e2_lfc import SPECS, CHANNELS

DT = 0.05
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = dict(lfc.P, Ki=0.2)
    n = int(120 / DT)
    rows = []
    for ch in CHANNELS:
        Ad, Ed, _, _ = lfc.discrete(DT, ch, p)
        for sig, th in SPECS:
            l, d = lfc.functional(sig, p, ch)
            g = tth.impulse(Ad, Ed, l, n)
            for rho in (0.1, 0.3):
                T, t, side = tth.worst_case_T_hit(g, d, rho, th, DT)
                if t is None:
                    continue
                a, _ = tth.witness(g, d, rho, t, side)
                A = np.array([np.concatenate([a, np.full(20, a[-1])])])
                hsim = float(grc.simulate_batch(A, ch, np.zeros((1, 9)), sig, th, DT,
                                                g=np.inf, dt_sim=0.01, horizon=T + 1.0, p=p,
                                                method="rk4", at_samples=True)[0])
                rows.append(dict(channel=ch, signal=sig, theta=th, rho=rho, T_linear=T,
                                 T_sim=hsim, diff_s=T - hsim))
    diffs = [r["diff_s"] for r in rows]
    out = dict(rows=rows, n=len(rows), max_early_s=max(diffs), max_late_s=-min(diffs),
               n_beyond_one_sample=sum(abs(x) > DT + 1e-9 for x in diffs))
    json.dump(out, open(os.path.join(HERE, "..", "results", "e2_grc_simcheck.json"), "w"), indent=1)
    print(f"{len(rows)} cases; sim early by up to {out['max_early_s']:.3f} s, late by up to "
          f"{out['max_late_s']:.3f} s; beyond one sample: {out['n_beyond_one_sample']}")


if __name__ == "__main__":
    main()
