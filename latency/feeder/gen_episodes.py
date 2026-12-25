#!/usr/bin/env python3
"""Replay trace for the temperature monitor of the feeder (alarm: hottest line above 65 C, sampled every 2 s).

Attacks: the two-phase uniform offsets of code/feeder/run_e5_slack_thermal.py that reach 75 C after an alarm, for
rho = 0.35 and 0.4, simulated with the quadratic heating term. An episode is the PRE silent samples before the first
violating sample and that sample. The published signal is the temperature of the hottest line. The first violation is
computed from the published decimal strings. Writes feeder/episodes.json.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "code", "feeder"))
import plant                          # noqa: E402
import run_e5_slack_thermal as th     # noqa: E402
PRE, PER_RHO = 4, 30
eps = []
for rho in (0.35, 0.4):
    m = plant.Model("A1", 5.0, tau_th_min=th.TAU_TH); m.set_box_A1(rho); Ad, Bd = m.discrete(th.DT)
    n1, n2 = int(5 * m.tth / th.DT), int(4 * m.tth / th.DT); found = []
    for c in np.linspace(-1, 1, 41):
        for rate in (None, 0.02, 0.002, 0.0005):
            for sg in (1.0, -1.0):
                T = th.sim(m, Ad, Bd, th.profile(m, c, sg, rate, n1, n2))[0].max(axis=1)
                hit, al = np.flatnonzero(T >= plant.T_MAX), np.flatnonzero(T > th.A_ALARM)
                if not hit.size or al[0] < PRE or al[0] >= hit[0]: continue
                s = ["%.9f" % v for v in T[al[0] - PRE:al[0] + 1]]
                if [float(v) > 65.0 for v in s] != [False] * PRE + [True]: continue
                found.append(dict(rho=rho, c=float(c), rate=rate, sign=sg, t_alarm=float(al[0] * th.DT),
                                  gap_s=float((hit[0] - al[0]) * th.DT), samples=s))
    seen, uniq = set(), []
    for e in sorted(found, key=lambda e: e["gap_s"]):          # smallest time between alarm and harm first
        if tuple(e["samples"]) not in seen: seen.add(tuple(e["samples"])); uniq.append(e)
    print(rho, "attacks with alarm and harm", len(found), "distinct", len(uniq)); eps += uniq[:PER_RHO]
json.dump(dict(dt=th.DT, pre=PRE, threshold=65.0, episodes=eps), open(os.path.join(HERE, "episodes.json"), "w"), indent=1)
print(len(eps), "episodes, gap", min(e["gap_s"] for e in eps), "to", max(e["gap_s"] for e in eps), "s")
