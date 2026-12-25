#!/usr/bin/env python3
"""Noise-only reach of each harm signal.

sup_T max_{|w_i| <= eps} |y_T| for the background load noise alone (no attack),
eps = 0.005 pu on both areas, closed form lfc.noise_support over 20 000 samples
(1000 s) plus the Lyapunov-free check that the support has levelled off.
A class at eps = 0.005 cannot be committed through the noise alone if this
value is below its harm threshold theta.
Output: results/r2_noise_reach.json.  Runtime: seconds.
"""
import json, os
import lfc
from run_e3_slack import DT
HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 0.005
out = {}
for sig, ths in (("f1", [0.2, 0.5, 1.0]), ("Ptie", [0.05, 0.1]), ("rocof1", [0.5, 1.0])):
    W = lfc.noise_support(sig, EPS, DT, 20000, dict(lfc.P, Ki=0.2))
    out[sig] = dict(sup=float(W.max()), at_10000=float(W[10000]), at_20000=float(W[20000]),
                    thetas=ths, below_all=bool(W.max() < min(ths)))
    print(sig, out[sig])
json.dump(dict(meta=dict(script="code/r2_noise_reach.py", eps=EPS, dt=DT, n=20000), signals=out),
          open(os.path.join(HERE, "..", "results", "r2_noise_reach.json"), "w"), indent=1)
