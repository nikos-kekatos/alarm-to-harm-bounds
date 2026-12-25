#!/usr/bin/env python3
"""E2 with the generation-rate constraint: bracket [T_lb, T_ub] of the
worst-case time to harm (grc.py), against the linear no-GRC value.

Ki = 0.2, g = 10 %/min.  Initial condition: equilibrium plus background load
imbalance |w_i| <= eps on both areas, eps in EPSS.  T_lin is recomputed here
(linear plant, same attack set, same eps) so all three columns share one
initial-condition model.  Writes results/e2_lfc_grc.json.
"""
import json
import os
import sys
import time
import numpy as np
import lfc
import time_to_harm as tth
import ramp_attack as ra
import grc
from run_e2_lfc import SPECS, X0_NOMINAL

DT = 0.05
HORIZON = 120.0
RHOS = [0.1, 0.3]
RAMPS = [None, 0.2, 0.05, 0.01, 0.002]
CHANNELS = ["agc", "load"]
PM0 = 0.0                 # equilibrium: generators start at their set point
EPSS = [0.0, 0.005]       # pu background imbalance (0.005 pu = 10 MW)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "e2_lfc_grc.json")


def main():
    n = int(HORIZON / DT)
    x0_red = np.zeros(3)
    p = dict(lfc.P, Ki=0.2)
    rows = []
    t0 = time.time()
    for eps in EPSS:
      for sig, th in SPECS:
        LB = grc.LowerBound(sig, DT, n, x0_red, PM0, eps=eps, p=p)
        lb_agc = LB.T_lb(th, lambda t: 0.0)          # attack acts only through Pm1
        W = lfc.noise_support(sig, eps, DT, n, p)
        for ch in CHANNELS:
            Ad, Ed, _, _ = lfc.discrete(DT, ch, p)
            l, d = lfc.functional(sig, p, ch)
            g = tth.impulse(Ad, Ed, l, n)
            for rho in RHOS:
                for ramp in RAMPS:
                    lb = lb_agc if ch == "agc" else LB.T_lb(th, LB.load_attack(rho, ramp))
                    step = None if ramp is None else ramp * DT
                    tl, wit = ra.T_hit(g, d, rho, step, th, n, W if eps > 0 else None)
                    ub = grc.T_ub(ch, sig, th, rho, ramp, eps, DT, HORIZON,
                                  lin_witness=wit, p=p)
                    row = dict(eps=eps, channel=ch, signal=sig, theta=th, rho=rho, ramp=ramp,
                               T_lin=None if tl is None else tl * DT, T_lb=lb, T_ub=ub)
                    if lb is not None and ub is not None and lb > ub + DT + 1e-9:   # sampled vs continuous
                        row["inconsistent"] = True
                    rows.append(row)
                    print(f"[{time.time()-t0:6.0f}s] eps={eps} {ch:4} {sig:6} {th:<4} rho={rho} ramp={ramp}: "
                          f"lin={row['T_lin']} lb={lb} ub={ub}", flush=True)
    meta = dict(dt=DT, horizon=HORIZON, g_pu_per_s=grc.G_GRC, pm0=PM0, eps=EPSS, Ki=0.2,
                dt_sim=0.005, note="T_lb certified (adversarial rate-limited Pm); T_ub achieved by "
                "falsification on the nonlinear plant; T_lin linear no-GRC, same eps. Discrete T_hit is checked at samples; the continuous crossing can be "
                "up to one sample earlier.")
    json.dump(dict(meta=meta, rows=rows), open(OUT, "w"), indent=1)
    bad = [r for r in rows if r.get("inconsistent")]
    print(f"done: {len(rows)} rows, inconsistent lb>ub: {len(bad)}")


if __name__ == "__main__":
    main()
