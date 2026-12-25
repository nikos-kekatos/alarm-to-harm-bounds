#!/usr/bin/env python3
"""E2 (L1, LFC): worst-case time to harm and critical latency vs attacker capability.

Sweeps attack channel x unsafe signal x threshold x rho x Ki, computes the exact
worst-case T_hit (bang-bang witness, re-simulated) and the naive step-attack
T_hit for comparison.  Writes results/e2_lfc_l1.json.
"""
import json
import os
import numpy as np
import lfc
import time_to_harm as tth

DT = 0.02          # s; attack sampled at DT, T_hit resolution DT
HORIZON = 120.0    # s
RHOS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30]   # p.u. of 2000 MW
KIS = [0.1, 0.2, 0.3]
# unsafe specifications (60 Hz system); thresholds swept, none is a universal limit
SPECS = [
    ("f1", 0.2), ("f1", 0.5), ("f1", 1.0),
    ("rocof1", 0.5), ("rocof1", 1.0),
    ("Ptie", 0.05), ("Ptie", 0.10),
]
CHANNELS = ["agc", "load"]

# Initial uncertainty: pre-attack operating deviations, box centred at 0 with
# these half-widths (nominal), scaled by X0_SCALES.  Chosen small (normal
# operation), not taken from a standard.
X0_NOMINAL = dict(f1=0.02, Pm1=0.01, Pv1=0.01, f2=0.02, Pm2=0.01, Pv2=0.01,
                  Ptie=0.01, z1=0.02, z2=0.02)          # Hz, pu, pu*s
X0_SCALES = [0.0, 1.0, 2.0]

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "e2_lfc_l1.json")


def main():
    n = int(HORIZON / DT)
    rows = []
    for Ki in KIS:
        p = dict(lfc.P, Ki=Ki)
        for ch in CHANNELS:
            Ad, Ed, _, _ = lfc.discrete(DT, ch, p)
            for sig, theta in SPECS:
                l, d = lfc.functional(sig, p, ch)
                g = tth.impulse(Ad, Ed, l, n)
                L = tth.free_response(Ad, l, n)
                c = np.zeros(len(lfc.STATES))
                r_nom = np.array([X0_NOMINAL[s] for s in lfc.STATES])
                for scale in X0_SCALES:
                    r = scale * r_nom
                    sup = tth.x0_support(L, c, r) if scale > 0 else None
                    for rho in RHOS:
                        T_opt, t, side = tth.worst_case_T_hit(g, d, rho, theta, DT, sup)
                        T_step = tth.step_T_hit(g, d, rho, theta, DT) if scale == 0 else None
                        ok, yT = (None, None)
                        if t is not None:
                            a, x0 = tth.witness(g, d, rho, t, side,
                                                L if scale > 0 else None, c, r)
                            ok, yT = tth.check_witness(Ad, Ed, l, d, a, theta, x0)
                        rows.append(dict(Ki=Ki, channel=ch, signal=sig, theta=theta, rho=rho,
                                         x0_scale=scale, T_hit_opt=T_opt, T_hit_step=T_step,
                                         witness_ok=ok, witness_y=yT))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    meta = dict(dt=DT, horizon=HORIZON, params=lfc.P, x0_nominal=X0_NOMINAL, x0_scales=X0_SCALES, note="Ki overridden per row; rho in p.u. of 2000 MW; f in Hz (60 Hz system)")
    json.dump(dict(meta=meta, rows=rows), open(OUT, "w"), indent=1)

    bad = [r for r in rows if r["witness_ok"] is False]
    print(f"{len(rows)} rows, witness failures: {len(bad)}")
    fmt = lambda v: "     -" if v is None else f"{v:6.2f}"
    get = lambda **k: next(r for r in rows if all(r[a] == b for a, b in k.items()))
    print("Ki=0.2, X0 = 0: T_hit optimal / step (s); '-' = no harm within horizon")
    for ch in CHANNELS:
        for sig, theta in SPECS:
            line = [f"{ch:4s} |{sig}|>={theta:<4}"]
            for rho in RHOS:
                r = get(Ki=0.2, channel=ch, signal=sig, theta=theta, rho=rho, x0_scale=0.0)
                line.append(f"{fmt(r['T_hit_opt'])}/{fmt(r['T_hit_step'])}")
            print("  ".join(line))
    print("\nKi=0.2: optimal T_hit (s) for X0 scale 0 / 1 / 2")
    for ch in CHANNELS:
        for sig, theta in SPECS:
            line = [f"{ch:4s} |{sig}|>={theta:<4}"]
            for rho in RHOS:
                v = [get(Ki=0.2, channel=ch, signal=sig, theta=theta, rho=rho, x0_scale=s)["T_hit_opt"] for s in X0_SCALES]
                line.append("/".join(fmt(x).strip() for x in v))
            print("  ".join(line))
    print("rho:", RHOS)


if __name__ == "__main__":
    main()
