#!/usr/bin/env python3
"""Free response of the GRC plant after a one-sample load pulse.
Seconds.  For amplitudes A (pu), a_0 = A, a_k = 0 for k >= 1, load channel, Euler 1 ms
(r2_grc_committed.sim_nl).  Reports first |f1| > 0.05 Hz, first |f1| >= 0.2 Hz and the peak of |f1| over 90 s.
Purpose: decide whether the post-disconnection harm of the load witnesses on the GRC plant
(results/r3_grc_disconnect.json) comes from the attack's silent prefix or from a slow oscillation
of the rate-limited model that any large enough short pulse starts.
Output: results/r3_grc_pulse.json"""
import json, os
import numpy as np
import grc, r2_grc_committed as r2
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for A in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
    a = np.zeros(1); a[0] = A
    tv, th, pk = r2.sim_nl("load", a, "f1", 0.05, "f1", 0.2, grc.G_GRC, n_after=1800)
    rows.append(dict(amplitude_pu=A, t_viol_005=tv, t_harm_02=th, peak_f1_hz=round(float(pk), 4)))
    print(rows[-1], flush=True)
json.dump(dict(meta=dict(script="code/r3_grc_pulse.py", date="2026-11-15", g_grc=grc.G_GRC, horizon_s=90.05,
                         dt_sim=r2.DT_SIM), rows=rows),
          open(os.path.join(HERE, "..", "results", "r3_grc_pulse.json"), "w"), indent=1)
