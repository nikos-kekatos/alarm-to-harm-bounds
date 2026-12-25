#!/usr/bin/env python3
"""Why the rate-limited plant is slower for load-altering ROCOF harm (rho = 0.1, 1 Hz/s, unlimited ramp).

Table tab:lfc-grc: linear 0.45 s (eps 0.005) / 0.5 s (eps 0) against T_lb 0.65 / 0.75 s with the
generation-rate constraint.  This script takes the linear worst-case witness of Proposition
prop:exact (eps = 0, harm sample t = T_lin / dt), simulates it on the linear plant and splits
rocof1 = (Kp/Tp) (Pm1 - PL1 - Ptie) - f1/Tp at the harm sample into its terms.  It also reports
the largest change of Pm1 that the GRC allows over the same time, g_GRC * T_lin.
Output: results/s1_grc_rocof_decomp.json.  Runtime: about a second.
"""
import json
import os

import numpy as np

import grc
import lfc
import time_to_harm as tth

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.05


def main():
    p = dict(lfc.P, Ki=0.2)
    ch, rho, th = "load", 0.1, 1.0
    Ad, Ed, _, _ = lfc.discrete(DT, ch, p)
    l, d = lfc.functional("rocof1", p, ch)
    g = tth.impulse(Ad, Ed, l, 400)
    T, _, _ = tth.worst_case_T_hit(g, d, rho, th, DT)
    t = int(round(T / DT))
    best = None
    for side in (1.0, -1.0):
        a = np.asarray(tth.witness(g, d, rho, t, side=side)[0], float)
        xs = lfc.simulate(Ad, Ed, a)
        x = xs[t]; ak = a[t]
        Kp, Tp = p["Kp"], p["Tp"]
        terms = dict(Pm1=Kp / Tp * x[lfc.IX["Pm1"]], PL1=-Kp / Tp * ak, Ptie=-Kp / Tp * x[lfc.IX["Ptie"]],
                     f1=-x[lfc.IX["f1"]] / Tp)
        y = float(x @ l + d * ak)
        if best is None or abs(y) > abs(best["rocof"]):
            sw = int(np.sum(np.diff(np.sign(a[:t + 1])) != 0))
            best = dict(side=side, T_lin_s=T, harm_sample=t, rocof=y,
                        terms_Hz_per_s={k: float(v) for k, v in terms.items()},
                        Pm1_dev_pu=float(x[lfc.IX["Pm1"]]), Ptie_pu=float(x[lfc.IX["Ptie"]]),
                        a_last=float(ak), sign_switches=sw)
    best["grc_max_Pm1_change_pu"] = grc.G_GRC * best["T_lin_s"]
    best["grc_max_Pm1_term_Hz_per_s"] = p["Kp"] / p["Tp"] * best["grc_max_Pm1_change_pu"]
    best["load_term_alone_Hz_per_s"] = p["Kp"] / p["Tp"] * rho
    json.dump(dict(meta=dict(script="code/s1_grc_rocof_decomp.py", date="2026-11-16", eps=0.0, note=__doc__),
                   result=best),
              open(os.path.join(HERE, "..", "results", "s1_grc_rocof_decomp.json"), "w"), indent=1)
    print(json.dumps(best, indent=1))


if __name__ == "__main__":
    main()
