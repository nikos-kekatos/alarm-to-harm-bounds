#!/usr/bin/env python3
"""Summary of results/r2_grc_committed.json for the paper. Seconds.
Output: results/r2_grc_summary.json"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "..", "results", "r2_grc_committed.json")))
rows = d["rows"]
out = dict(n=len(rows), meta=d["meta"])
out["rate_over_grc_range"] = [min(r["lin_rate_over_grc"] for r in rows), max(r["lin_rate_over_grc"] for r in rows)]
for ch in ("agc", "load"):
    R = [r for r in rows if r["channel"] == ch]
    o = dict(n=len(R),
             rate_over_grc_range=[min(r["lin_rate_over_grc"] for r in R), max(r["lin_rate_over_grc"] for r in R)],
             lin_witness_harm_on_grc=sum(r["lin_witness_on_grc"]["harm"] for r in R),
             grc_committed_B=sum(r["grc_committed"] for r in R),
             lp_failures_or_timeouts=sum(r["grc_lp"].get("lp_failures_or_timeouts", r["grc_lp"].get("lp_failures", 0)) for r in R),
             lp_total=sum(r["grc_lp"]["n_lp"] for r in R),
             rows_with_ge6_failures=sum(r["grc_lp"].get("lp_failures_or_timeouts", r["grc_lp"].get("lp_failures", 0)) >= 6 for r in R))
    for sig in ("f1", "Ptie"):
        S = [r for r in R if r["signal"] == sig]
        if S:
            o[f"{sig}_peak_on_grc_max"] = max(r["lin_witness_on_grc"]["peak"] for r in S)
            o[f"{sig}_theta_min"] = min(r["theta"] for r in S)
            o[f"{sig}_B_best_max"] = max(r["grc_lp"]["best_value"] for r in S)
            o[f"{sig}_harm_time_on_grc"] = sorted(r["lin_witness_on_grc"]["t_harm"] for r in S if r["lin_witness_on_grc"]["t_harm"] is not None)
    out[ch] = o
out["euler_linear_silence_lost"] = sum(1 for r in rows if r["sim_check_linear"]["t_viol"] is not None and r["sim_check_linear"]["t_viol"] < 30.0 - 1e-9)
json.dump(out, open(os.path.join(HERE, "..", "results", "r2_grc_summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
