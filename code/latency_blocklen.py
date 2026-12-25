#!/usr/bin/env python3
"""Sensitivity of the late-block bounds of the repeated runs to the block length. Output: results/e4_latency_blocklen.json"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from latency_block import cp  # noqa: E402
out = {}
for name in ("nats_rtlola_bg2k", "nats_monpoly_bg2k", "nats_tessla_bg2k"):
    X = []
    for f in sorted(glob.glob(os.path.join(HERE, "..", "latency", "runs", "rep*", name, "events.json"))):
        ev = json.load(open(f))["events"]; t = np.array([e["t_a"] for e in ev], float) / 1e9
        X.append((t - t.min(), np.array([e["D"] for e in ev], float) / 1e9))
    r = {}
    for d in (5, 10, 20, 30):
        n = sum(len(set(t // d)) for t, _ in X); r[str(d)] = dict(blocks=n)
        for x in (0.05, 0.1, 0.25, 0.5):
            k = sum(len(set(t[D > x] // d)) for t, D in X); r[str(d)][f"{x:g}"] = dict(late=k, ub95=cp(k, n, 0.95))
    c = np.concatenate([np.unique(t // 10, return_counts=True)[1] for t, _ in X])
    out[name] = dict(block_length_s=r, alarms_per_10s_block=dict(min=int(c.min()), median=float(np.median(c)), max=int(c.max())))
json.dump(out, open(os.path.join(HERE, "..", "results", "e4_latency_blocklen.json"), "w"), indent=1)
for n, r in out.items(): print(n, r["alarms_per_10s_block"], {d: {x: round(v["ub95"], 4) for x, v in b.items() if x != "blocks"} for d, b in r["block_length_s"].items()})
