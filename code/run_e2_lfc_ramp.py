#!/usr/bin/env python3
"""E2 (L1, LFC) with ramp-limited attacks.

Ki = 0.2.  Initial condition: equilibrium plus background load imbalance
|w_i| <= eps on both areas at all times (lfc.noise_support), the same model as
the GRC and slack experiments.  For each channel x unsafe spec x rho x ramp x
eps, the worst-case T_hit is computed by LP (ramp_attack.py) with the noise term
added (non-decreasing, closed form), and the optimal attack is re-simulated
together with the worst-case noise sequence.  The unlimited-ramp column must
equal the closed form of time_to_harm.py; this is checked.
Writes results/e2_lfc_ramp.json.
"""
import json
import os
import numpy as np
import lfc
import time_to_harm as tth
import ramp_attack as ra
from run_e2_lfc import SPECS, CHANNELS

DT = 0.05
HORIZON = 120.0
KI = 0.2
RHOS = [0.02, 0.05, 0.10, 0.20, 0.30]
# ramp limits on the attack, p.u./s; None = unlimited.  0.002 pu/s ~ 10 %/min.
RAMPS = [None, 1.0, 0.2, 0.05, 0.01, 0.002]
EPSS = [0.0, 0.005]        # background imbalance, p.u. (0.005 pu = 10 MW)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "e2_lfc_ramp.json")


def noise_witness(sig, eps, t, p):
    """Worst-case noise sequences (w1, w2), k = 0..t, maximising y_t (upper side)."""
    out = []
    for ch in ("load", "load2"):
        Ad, Ed, _, _ = lfc.discrete(DT, ch, p)
        l, d = lfc.functional(sig, p, ch)
        g = tth.impulse(Ad, Ed, l, max(t, 1))
        w, _ = tth.witness(g, d, eps, t, 1.0)
        out.append(w)
    return out


def check(Ad, Ed, l, d, a, sig, eps, t, p, theta):
    """Simulate attack + worst-case noise; return (ok, y_t)."""
    x = np.zeros(Ad.shape[0])
    ws = noise_witness(sig, eps, t, p) if eps > 0 else None
    Ew = [lfc.discrete(DT, ch, p)[1] for ch in ("load", "load2")]
    dw = [lfc.functional(sig, p, ch)[1] for ch in ("load", "load2")]
    for k in range(t):
        x = Ad @ x + Ed * a[k]
        if ws is not None:
            x = x + Ew[0] * ws[0][k] + Ew[1] * ws[1][k]
    y = l @ x + d * a[t]
    if ws is not None:
        y += dw[0] * ws[0][t] + dw[1] * ws[1][t]
    return bool(y >= theta - 1e-9), float(y)


def main():
    n = int(HORIZON / DT)
    p = dict(lfc.P, Ki=KI)
    rows, fails, mismatch = [], 0, 0
    for ch in CHANNELS:
        Ad, Ed, _, _ = lfc.discrete(DT, ch, p)
        for sig, theta in SPECS:
            l, d = lfc.functional(sig, p, ch)
            g = tth.impulse(Ad, Ed, l, n)
            for eps in EPSS:
                W = lfc.noise_support(sig, eps, DT, n, p)
                for rho in RHOS:
                    for ramp in RAMPS:
                        step = None if ramp is None else ramp * DT
                        t, a = ra.T_hit(g, d, rho, step, theta, n, W if eps > 0 else None)
                        T = None if t is None else t * DT
                        ok = None
                        if t is not None:
                            ok, _ = check(Ad, Ed, l, d, a, sig, eps, t, p, theta)
                            if ramp is not None:
                                da = np.diff(np.concatenate(([0.0], a)))
                                ok = ok and bool(np.all(np.abs(da) <= step + 1e-9))
                            ok = ok and bool(np.all(np.abs(a) <= rho + 1e-9))
                            fails += (not ok)
                        if ramp is None:
                            sup = (W, -W) if eps > 0 else None
                            T_cf, _, _ = tth.worst_case_T_hit(g, d, rho, theta, DT, sup)
                            mismatch += (T_cf != T)
                        # naive constant attack, unlimited ramp, no disturbance (step baseline)
                        T_step = (tth.step_T_hit(g, d, rho, theta, DT)
                                  if (ramp is None and eps == 0) else None)
                        rows.append(dict(channel=ch, signal=sig, theta=theta, rho=rho,
                                         ramp=ramp, eps=eps, T_hit=T, T_hit_step=T_step,
                                         witness_ok=ok))
    meta = dict(dt=DT, horizon=HORIZON, Ki=KI, params=dict(lfc.P, Ki=KI), eps=EPSS,
                ramps_pu_per_s=RAMPS,
                note="equilibrium start + background load noise |w_i|<=eps; ramp None = unlimited; "
                     "0.002 pu/s ~ 10 %/min")
    json.dump(dict(meta=meta, rows=rows), open(OUT, "w"), indent=1)
    print(f"{len(rows)} rows; witness failures {fails}; closed-form mismatches {mismatch}")


if __name__ == "__main__":
    main()
