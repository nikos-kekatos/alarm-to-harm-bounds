#!/usr/bin/env python3
"""Summary of results/r3_kofn.json for the paper.
Counts, per k, the classes whose persistence upper bound g_ub is
  - equal to the threshold monitor's upper bound (k = 1 sanity check),
  - at most g_thr_ub - (k - 1),
  - strictly below the threshold monitor's lower bound g_thr_lb (a proven reduction of the slack),
and the largest reduction in samples.  Output: results/r3_kofn_summary.json"""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "..", "results", "r3_kofn.json")
rows = json.load(open(src))["rows"] if src.endswith(".json") else [json.loads(l) for l in open(src)]
out = {"source": os.path.relpath(src, os.path.join(H, "..")), "n_rows": len(rows), "per_k": {}}
for k in sorted({r["k"] for r in rows}):
    R = [r for r in rows if r["k"] == k]
    W = [r for r in R if r["g_ub"] is not None]
    out["per_k"][str(k)] = dict(
        n=len(R), with_witness=len(W), committed=sum(r["committed"] for r in R), blind=sum(r["blind"] for r in R),
        eq_thr_ub=sum(r["g_ub"] == r["g_thr_ub"] for r in W),
        le_thr_ub_minus_k1=sum(r["g_ub"] <= r["g_thr_ub"] - (k - 1) for r in W),
        lt_thr_lb=sum(r["g_ub"] < r["g_thr_lb"] for r in W),
        reduction_samples=sorted({r["g_thr_ub"] - r["g_ub"] for r in W}),
        classes=[(r["channel"], r["signal"], r["theta"], r["rho"], r["g_thr_lb"], r["g_thr_ub"], r["g_ub"]) for r in R])
json.dump(out, open(os.path.join(H, "..", "results", "r3_kofn_summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
