#!/usr/bin/env python3
"""Late-alarm bounds from the repeated latency runs (latency/run_replicates.sh, latency/run_replicates_named.sh).

A 10 s block counts as late for a margin x if any alarm of any of the four monitors in it exceeds x. For identically
distributed alarms this block probability is at least the probability that one alarm is late. The one-sided 95 %
Clopper-Pearson bound over the blocks of all runs assumes independent, identically distributed blocks. ub95_3 is the
same bound at confidence 1 - 0.05/3, for the three engines at once.
Scenarios: those with a certified budget under isolation above the external delay (results/r1_summary.json, eps = 0);
the evidence supports the tolerance 0.05 if the bound at their margin is at most 0.05.
Without explicit completion: Hoeffding lower bound over the blocks for each monitor (as in latency_lower.py).
Output: results/e4_latency_replicates.json, results/tab_latency_replicates.tex.
"""
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from latency_block import BLOCK_S, cp  # noqa: E402

ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
XS = [0.05, 0.1, 0.25, 0.5]
TAUS = [0.0, 0.1, 0.5]
TOL = 0.05
MAIN = [("nats_rtlola_bg2k", "RTLola"), ("nats_monpoly_bg2k", "MonPoly"), ("nats_tessla_bg2k", "TeSSLa")]
IDLE = [("nats_monpoly_nt_idle", "MonPoly"), ("nats_tessla_nt_idle", "TeSSLa")]


def load(name):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "latency", "runs", "rep*", name, "events.json"))):
        ev = json.load(open(f))["events"]
        t = np.array([e["t_a"] for e in ev], float) / 1e9
        out.append((np.floor((t - t.min()) / BLOCK_S).astype(int), np.array([e["D"] for e in ev], float) / 1e9,
                    np.array([e["mon"] for e in ev])))
    return out


def bound(runs, x, conf=0.95):
    k = [len(set(b[D > x])) for b, D, _ in runs]
    n = sum(len(set(b)) for b, _, _ in runs)
    return cp(sum(k), n, conf), k, n


def describe(runs):
    return dict(runs=len(runs), events=int(sum(len(D) for _, D, _ in runs)),
                median_ms=[float(np.median(D) * 1e3) for _, D, _ in runs],
                p99_ms=[float(np.quantile(D, 0.99) * 1e3) for _, D, _ in runs],
                max_ms=[float(D.max() * 1e3) for _, D, _ in runs])


def main():
    lbs = [r["lb"] for r in json.load(open(os.path.join(RES, "r1_summary.json")))["0"]["rows"] if r["lb"] is not None]
    out = dict(block_s=BLOCK_S, tolerance=TOL, completion={}, no_completion={})
    for name, eng in MAIN:
        runs = load(name); r = describe(runs); r["engine"] = eng; r["margin"] = {}; r["scenarios"] = {}
        for x in XS + [249.5]:
            ub, k, n = bound(runs, x)
            r["margin"][f"{x:g}"] = dict(blocks=n, late_blocks=k, late_alarms=int(sum((D > x).sum() for _, D, _ in runs)),
                                         ub95=ub, ub95_3=bound(runs, x, 1 - 0.05 / 3)[0])
        for tau in TAUS:
            m = [round(v - tau, 6) for v in lbs if v > tau + 1e-9]
            s = [x for x in m if bound(runs, x - 1e-9)[0] <= TOL]
            s3 = [x for x in m if bound(runs, x - 1e-9, 1 - 0.05 / 3)[0] <= TOL]
            r["scenarios"][f"{tau:g}"] = dict(sufficient=len(m), supported=len(s), supported_3=len(s3),
                                              unsupported_margins=sorted(set(m) - set(s)))
        out["completion"][name] = r
    for name, eng in IDLE:
        runs = load(name)
        if not runs:
            continue
        r = describe(runs); r["engine"] = eng; r["monitors"] = {}
        for mon in sorted(set(runs[0][2])):
            f, late = [], []
            for b, D, M in runs:
                f += [float((D[(b == k) & (M == mon)] > 0.05).mean()) for k in sorted(set(b[M == mon]))]
                late.append(float((D[M == mon] > 0.05).mean()))
            r["monitors"][str(mon)] = dict(blocks=len(f), late_fraction_per_run=late,
                                           lower95=float(np.mean(f) - math.sqrt(math.log(20) / (2 * len(f)))))
        out["no_completion"][name] = r
    json.dump(out, open(os.path.join(RES, "e4_latency_replicates.json"), "w"), indent=1)

    rng = lambda v, d=1: f"{min(v):.{d}f}--{max(v):.{d}f}"
    L = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Repeated latency runs with explicit time-point completion or RTLola, on the core NATS path at 2\,000 background "
         r"messages per second (five runs per engine, 2\,039 alarms per run). Latencies are ranges over the runs. Late "
         r"blocks: 10\,s blocks, out of 170, with an alarm later than the margin; in brackets the 95\,\% upper bound. "
         r"Bold: bound at most 0.05.}",
         r"\label{tab:latency-rep}", r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{\textbf{Latency (ms)}} & \multicolumn{4}{c@{}}{\textbf{Late blocks at margin}} \\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-8}",
         r"\textbf{Engine} & \textbf{median} & \textbf{p99} & \textbf{max} & " + " & ".join(rf"\textbf{{{x:g}\,s}}" for x in XS) + r" \\",
         r"\midrule"]
    for name, eng in MAIN:
        r = out["completion"][name]; c = []
        for x in XS:
            m = r["margin"][f"{x:g}"]; assert m["blocks"] == 170
            u = math.ceil(m["ub95"] * 1000 - 1e-9) / 1000
            s = f"{sum(m['late_blocks'])} [{u:.3f}]"
            c.append(rf"\textbf{{{s}}}" if u <= TOL else s)
        L.append(f"{eng} & {rng(r['median_ms'])} & {rng(r['p99_ms'])} & {rng(r['max_ms'], 0)} & " + " & ".join(c) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    open(os.path.join(RES, "tab_latency_replicates.tex"), "w").write("\n".join(L))
    for n, r in out["completion"].items():
        print(n, {x: (sum(m["late_blocks"]), round(m["ub95"], 4), round(m["ub95_3"], 4)) for x, m in r["margin"].items()}); print("   ", r["scenarios"])
    for n, r in out["no_completion"].items():
        print(n, r["runs"], r["events"], {k: ([round(v, 2) for v in m["late_fraction_per_run"]], m["blocks"], round(m["lower95"], 3)) for k, m in r["monitors"].items()})


if __name__ == "__main__":
    main()
