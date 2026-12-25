#!/usr/bin/env python3
"""Sensitivity of the repeated latency runs to the block length and to the run.

For each engine and block length: late blocks and Clopper-Pearson bounds as in latency_replicates.py, and the number of
scenarios with a sufficient budget (results/r1_summary.json, eps = 0) whose margin has a bound of at most 0.05.
For each run: late alarms and late 10 s blocks.
Output: results/e4_latency_blocklen.json, results/tab_latency_runs.tex.
"""
import glob, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from latency_block import cp  # noqa: E402
RES = os.path.join(HERE, "..", "results")
XS, LENS, TAUS, TOL = (0.05, 0.1, 0.25, 0.5), (5, 10, 20, 30), (0.0, 0.1, 0.5), 0.05
ENG = [("nats_rtlola_bg2k", "RTLola"), ("nats_monpoly_bg2k", "MonPoly"), ("nats_tessla_bg2k", "TeSSLa")]
lbs = [r["lb"] for r in json.load(open(os.path.join(RES, "r1_summary.json")))["0"]["rows"] if r["lb"] is not None]
out = {}
for name, _ in ENG:
    X = []
    for f in sorted(glob.glob(os.path.join(HERE, "..", "latency", "runs", "rep*", name, "events.json"))):
        ev = json.load(open(f))["events"]; t = np.array([e["t_a"] for e in ev], float) / 1e9
        X.append((t - t.min(), np.array([e["D"] for e in ev], float) / 1e9))

    def late(x, d): return [len(set(t[D > x] // d)) for t, D in X]
    r, scen = {}, {}
    for d in LENS:
        n = sum(len(set(t // d)) for t, _ in X); r[str(d)] = dict(blocks=n)
        for x in XS:
            k = sum(late(x, d)); r[str(d)][f"{x:g}"] = dict(late=k, ub95=cp(k, n, 0.95))
        for tau in TAUS:
            m = [round(v - tau, 6) for v in lbs if v > tau + 1e-9]
            ok = [x for x in m if cp(sum(late(x - 1e-9, d)), n, 0.95) <= TOL]
            s = scen.setdefault(f"{tau:g}", dict(sufficient=len(m), max_margin=max(m), supported={}, supported_margins={}))
            s["supported"][str(d)] = len(ok); s["supported_margins"][str(d)] = sorted(set(ok))
    for s in scen.values(): s["supported_all_lengths"] = min(s["supported"].values())  # sets are nested in the margin
    c = np.concatenate([np.unique(t // 10, return_counts=True)[1] for t, _ in X])
    full = {}  # every block has alarms; the same bounds without the incomplete last block of each run
    for d in LENS:
        n = sum(int(t.max() // d) for t, _ in X)
        k = {x: sum(len({b for b in t[D > x] // d if b < t.max() // d}) for t, D in X) for x in XS}
        full[str(d)] = dict(blocks=n, min_alarms_all_blocks=min(int(np.bincount((t // d).astype(int)).min()) for t, _ in X),
                            **{f"{x:g}": dict(late=k[x], ub95=cp(k[x], n, 0.95)) for x in XS})
    out[name] = dict(block_length_s=r, without_incomplete_last_block=full, scenarios=scen,
                     per_run=dict(alarms=[len(D) for _, D in X], late_alarms={f"{x:g}": [int((D > x).sum()) for _, D in X] for x in XS},
                                  late_blocks_10s={f"{x:g}": late(x, 10) for x in XS}),
                     alarms_per_10s_block=dict(min=int(c.min()), median=float(np.median(c)), max=int(c.max())))
json.dump(out, open(os.path.join(RES, "e4_latency_blocklen.json"), "w"), indent=1)

a, b = (out[n]["scenarios"] for n, _ in ENG[:2])
assert all(a[k]["supported"] == b[k]["supported"] for k in a)
up = lambda v: f"{math.ceil(v * 1000 - 1e-9) / 1000:.3f}"
L = [r"\begin{table}[t]", r"\centering\small",
     r"\caption{Repeated latency runs by run and by block length. Late alarms (out of 2\,039) and late 10\,s blocks (out of 34) are listed for "
     r"runs 1 to 5. The last columns give the 95\,\% upper bound on the probability of a late alarm. Bold: at most 0.05.}",
     r"\label{tab:latency-runs}", r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
     r" & & & & \multicolumn{4}{c@{}}{\textbf{Bound by block length}} \\", r"\cmidrule(l){5-8}",
     r"\textbf{Engine} & \textbf{Margin} & \textbf{Late alarms} & \textbf{Late blocks} & " + " & ".join(rf"\textbf{{{d}\,s}}" for d in LENS) + r" \\", r"\midrule"]
for i, (n, e) in enumerate(ENG):
    if i: L.append(r"\addlinespace")
    for j, x in enumerate(XS):
        p, k = out[n]["per_run"], f"{x:g}"; assert set(p["alarms"]) == {2039}
        u = [up(out[n]["block_length_s"][str(d)][k]["ub95"]) for d in LENS]
        L.append(f"{e if not j else ''} & {k}\\,s & " + ", ".join(map(str, p["late_alarms"][k])) + " & " + ", ".join(map(str, p["late_blocks_10s"][k]))
                 + " & " + " & ".join(rf"\textbf{{{v}}}" if float(v) <= TOL else v for v in u) + r" \\")
open(os.path.join(RES, "tab_latency_runs.tex"), "w").write("\n".join(L + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]))
for n, r in out.items(): print(n, {k: (s["sufficient"], s["max_margin"], s["supported"]) for k, s in r["scenarios"].items()}, r["per_run"])

T = [r"\begin{table}[t]", r"\centering\small",
     r"\caption{Load-frequency scenarios with a sufficient budget in which the latency evidence supports a tolerance of 0.05. All: supported for blocks of 5, 10, 20 and 30\,s.}",
     r"\label{tab:latency-scenarios}", r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
     r" & & \multicolumn{2}{c}{\textbf{RTLola, MonPoly}} & \multicolumn{2}{c@{}}{\textbf{TeSSLa}} \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
     r"\textbf{External delay} & \textbf{Sufficient budget} & \textbf{10\,s} & \textbf{all} & \textbf{10\,s} & \textbf{all} \\", r"\midrule"]
c = out[ENG[2][0]]["scenarios"]
for k in a: T.append(f"{k}\\,s & {a[k]['sufficient']} & {a[k]['supported']['10']} & {a[k]['supported_all_lengths']} & {c[k]['supported']['10']} & {c[k]['supported_all_lengths']}" + r" \\")
open(os.path.join(RES, "tab_latency_scenarios.tex"), "w").write("\n".join(T + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]))
