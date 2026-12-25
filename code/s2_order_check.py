#!/usr/bin/env python3
"""Consistency check of Proposition prop:postorder(i) on the primary results. Seconds.

Classes of e7_postmit_eps0.json / e3_slack.json (eps = 0, unlimited ramp) that differ only in
rho (0.1 vs 0.3) or only in the frequency alarm threshold (0.05 vs 0.1 Hz) must have ordered
gamma^+: gamma^+(larger rho or larger theta_m) <= gamma^+(other).  With brackets [lb, ub], a
violation is lb(larger) > ub(other).  Blind classes count as gamma^+ = 0; harmless classes
(no harm within 120 s) are skipped.  Output: results/s2_order_check.json.
"""
import json
import os

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
P = json.load(open(os.path.join(RES, "e7_postmit_eps0.json")))["rows"]
E = json.load(open(os.path.join(RES, "e3_slack.json")))["rows"]
idx = {(r["channel"], r["monitor"], r["signal"], r["theta"], r["rho"]): (r["g_post_lb"], r["g_post_ub"]) for r in P}
for r in E:
    if r["ramp"] is None and r.get("T_hit_L1") is not None and r["blind"]:
        idx[(r["channel"], r["monitor"], r["signal"], r["theta"], r["rho"])] = (0, 0)
pairs, viol = [], []
for (ch, m, s, th, rho), v in idx.items():
    if rho == 0.1 and (ch, m, s, th, 0.3) in idx:
        pairs.append(("rho", ch, m, s, th)); big, small = idx[(ch, m, s, th, 0.3)], v
        if big[0] > small[1]:
            viol.append(pairs[-1])
    if m == "|Δf1| > 0.05 Hz" and (ch, "|Δf1| > 0.1 Hz", s, th, rho) in idx:
        pairs.append(("theta_m", ch, s, th, rho)); big, small = idx[(ch, "|Δf1| > 0.1 Hz", s, th, rho)], v
        if big[0] > small[1]:
            viol.append(pairs[-1])
out = dict(script="code/s2_order_check.py", date="2026-11-16", n_pairs=len(pairs),
           n_rho_pairs=sum(1 for p in pairs if p[0] == "rho"),
           n_theta_m_pairs=sum(1 for p in pairs if p[0] == "theta_m"), violations=viol)
json.dump(out, open(os.path.join(RES, "s2_order_check.json"), "w"), indent=1)
print({k: v for k, v in out.items()})
