#!/usr/bin/env python3
"""Temperature monitor of the feeder: late alarms, late blocks and Clopper-Pearson bounds of the 15 runs (latency/runs/rep*/feeder_*).
Output: results/e4_latency_feeder.json, results/tab_latency_feeder.tex."""
import glob, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from latency_block import cp  # noqa: E402
XS, LENS = (0.01, 0.05, 0.1, 0.25, 0.3, 0.5, 249.5, 250.0), (5, 10, 20, 30)
out = {}
for e in ("rtlola", "monpoly", "tessla"):
    X, miss, false = [], 0, 0
    for f in sorted(glob.glob(os.path.join(HERE, "..", "latency", "runs", "rep*", f"feeder_{e}_bg2k", "events.json"))):
        r = json.load(open(f)); miss += r["missing"]; false += r["false"]
        t = np.array([v["t_a"] for v in r["events"]], float) / 1e9
        X.append((t - t.min(), np.array([v["D"] for v in r["events"]], float) / 1e9))
    D = np.concatenate([d for _, d in X])
    out[e] = dict(runs=len(X), alarms=len(D), missing=miss, false=false, median_ms=float(np.median(D) * 1e3), p99_ms=float(np.quantile(D, .99) * 1e3),
                  max_ms=float(D.max() * 1e3), max_ms_per_run=[float(d.max() * 1e3) for _, d in X],
                  median_ms_per_run=[float(np.median(d) * 1e3) for _, d in X], p99_ms_per_run=[float(np.quantile(d, .99) * 1e3) for _, d in X], block_length_s={})
    for L in LENS:
        n = sum(len(set(t // L)) for t, _ in X); b = out[e]["block_length_s"][str(L)] = dict(blocks=n)
        b["min_alarms_per_block"] = min(int(np.bincount((t // L).astype(int)).min()) for t, _ in X)
        b["blocks_without_incomplete_last"] = nf = sum(int(t.max() // L) for t, _ in X)
        for x in XS:
            k = sum(len(set(t[d > x] // L)) for t, d in X)
            b[f"{x:g}"] = dict(late_alarms=int((D > x).sum()), late=k, ub95=cp(k, n, .95), ub_bonferroni=cp(k, n, 1 - .05 / 12), ub_3engines=cp(k, n, 1 - .05 / 3))
            kf = sum(len({b_ for b_ in t[d > x] // L if b_ < t.max() // L}) for t, d in X)
            b[f"{x:g}"].update(ub95_full=cp(kf, nf, .95), ub_3engines_full=cp(kf, nf, 1 - .05 / 3))
json.dump(out, open(os.path.join(HERE, "..", "results", "e4_latency_feeder.json"), "w"), indent=1)
for e, r in out.items():
    print(e, {k: v for k, v in r.items() if k != "block_length_s"})
    for L, b in r["block_length_s"].items(): print("  ", L, b["blocks"], {k: (v["late_alarms"], v["late"], round(v["ub95"], 4), round(v["ub_bonferroni"], 4)) for k, v in b.items() if isinstance(v, dict)})

up = lambda v: f"{math.ceil(v * 1000 - 1e-9) / 1000:.3f}"
rng = lambda v, f: f"{min(v):{f}}--{max(v):{f}}"
assert all(r["missing"] == r["false"] == 0 and r["block_length_s"]["10"]["blocks"] == 175 and r["alarms"] == 5 * 2320 for r in out.values())
L = [r"\begin{table}[t]", r"\centering\small",
     r"\caption{Repeated runs of the temperature monitor of the feeder, on the core NATS path at 2\,000 background messages per second (five runs per engine, "
     r"2\,320 alarms per run). Latencies are ranges over the runs. Late blocks: 10\,s blocks, out of 175, with an alarm later than the margin; in brackets the 95\,\% "
     r"upper bound. Bold: bound at most 0.05.}", r"\label{tab:latency-feeder}", r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{\textbf{Latency (ms)}} & \multicolumn{4}{c@{}}{\textbf{Late blocks at margin}} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-8}",
     r"\textbf{Engine} & \textbf{median} & \textbf{p99} & \textbf{max} & \textbf{0.05\,s} & \textbf{0.1\,s} & \textbf{0.25\,s} & \textbf{249.5\,s} \\", r"\midrule"]
for e, n in (("rtlola", "RTLola"), ("monpoly", "MonPoly"), ("tessla", "TeSSLa")):
    r, c = out[e], []
    for x in ("0.05", "0.1", "0.25", "249.5"):
        b = r["block_length_s"]["10"][x]; v = f"{b['late']} [{up(b['ub95'])}]"; c.append(rf"\textbf{{{v}}}" if float(up(b["ub95"])) <= .05 else v)
    L.append(f"{n} & {rng(r['median_ms_per_run'], '.1f')} & {rng(r['p99_ms_per_run'], '.1f')} & {rng(r['max_ms_per_run'], '.0f')} & " + " & ".join(c) + r" \\")
open(os.path.join(HERE, "..", "results", "tab_latency_feeder.tex"), "w").write("\n".join(L + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]))
