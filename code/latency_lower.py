#!/usr/bin/env python3
"""One-sided 95 % lower bound on the late-alarm probability without explicit completion on an idle stream.

The mean over 10 s blocks of the per-block fraction of late alarms has values in [0, 1], so Hoeffding's inequality
gives a lower bound that assumes independent, identically distributed blocks and nothing inside a block.
Output: results/e4_latency_lower.json
"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from latency_block import BLOCK_S  # noqa: E402
out = {}
for name in ("nats_monpoly_nt_idle", "nats_tessla_nt_idle"):
    ev = json.load(open(os.path.join(HERE, "..", "latency", "runs", name, "events.json")))["events"]
    t = np.array([e["t_a"] for e in ev], float) / 1e9; b = np.floor((t - t.min()) / BLOCK_S).astype(int)
    late = np.array([e["D"] for e in ev], float) / 1e9 > 0.05; mon = np.array([e["mon"] for e in ev])
    out[name] = {}
    for m in sorted(set(mon)):
        f = [late[(b == k) & (mon == m)].mean() for k in sorted(set(b[mon == m]))]
        out[name][m] = dict(blocks=len(f), fraction=float(late[mon == m].mean()), block_mean=float(np.mean(f)),
                            lower95=float(np.mean(f) - math.sqrt(math.log(20) / (2 * len(f)))))
json.dump(out, open(os.path.join(HERE, "..", "results", "e4_latency_lower.json"), "w"), indent=1)
for n, r in out.items(): print(n, {k: {a: round(v, 3) for a, v in x.items()} for k, x in r.items()})
