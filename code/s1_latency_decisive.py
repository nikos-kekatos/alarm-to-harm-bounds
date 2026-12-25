#!/usr/bin/env python3
"""Where the probability term Pr[D_sw > sigma^+] decides a credit verdict.

No new measurement.  Inputs: results/r1_summary.json (lower bound lb on the slack under
disconnection before subtracting the response time, per class, eps = 0 and 0.005) and the
existing latency runs latency/runs/<config>/events.json (all 19 configurations, including the
four in which MonPoly and TeSSLa do not close each time-point).

For each class that passes the slack test at tau' (lb > tau'), sigma = lb - tau' and, per
configuration, using the latency events of that class's monitor:
  k / n          events with D_sw > sigma,
  p_hat = k / n,
  ub             one-sided 95 % Clopper-Pearson upper bound (events independent),
  ub_blk         the same over the 10 s blocks of the run (blocks independent),
  lb95           one-sided 95 % Clopper-Pearson LOWER bound on Pr[D_sw > sigma] (events independent).
A class is "decided by the latency term" in a configuration if lb95 >= 0.5: the measured
latency then exceeds the remaining slack in at least half of the cases (at 95 % confidence under
independence), so Theorem thm:harmdisc gives no useful bound although the slack test passes.
Output: results/s1_latency_decisive.json, results/tab_s1_latency_decisive.tex.  Runtime: seconds.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "latency"))
from analyze import CONFIGS, MON_OF  # noqa: E402

TAUS = [0.0, 0.1, 0.5]
BLOCK_S = 10.0
NONCLOSING = [c for c in CONFIGS if c[3] == "none"]
CLOSING = [c for c in CONFIGS if c[3] in ("--", "tick")]


def cp_up(k, n, conf=0.95):
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def cp_lo(k, n, conf=0.95):
    return 0.0 if k == 0 else float(beta.ppf(1 - conf, k, n - k + 1))


def load():
    out = {}
    for name, *_ in CONFIGS:
        ev = json.load(open(os.path.join(ROOT, "latency", "runs", name, "events.json")))["events"]
        t = np.array([e["t_a"] for e in ev], float) / 1e9
        out[name] = dict(D=np.array([e["D"] for e in ev], float) / 1e9,
                         mon=np.array([e["mon"] for e in ev]),
                         blk=np.floor((t - t.min()) / BLOCK_S).astype(int))
    return out


def main():
    R = json.load(open(os.path.join(ROOT, "results", "r1_summary.json")))
    runs = load()
    res = {}
    for eps in ("0", "0.005"):
        rows = R[eps]["rows"]
        per_tau = {}
        for tau in TAUS:
            cred = [r for r in rows if r["lb"] is not None and r["lb"] > tau + 1e-9]
            per_cfg = {}
            for name, eng, path, close, bg in CONFIGS:
                X = runs[name]
                cl = []
                for r in cred:
                    sig = r["lb"] - tau
                    m = X["mon"] == MON_OF[r["key"][1]]
                    d = X["D"][m]; b = X["blk"][m]
                    exc = d > sig
                    k, n = int(exc.sum()), int(d.size)
                    bl = np.unique(b); kb = int(len(np.unique(b[exc])))
                    cl.append(dict(key=r["key"], lb=r["lb"], sigma=round(sig, 4), k=k, n=n,
                                   p_hat=k / n, ub=cp_up(k, n), lb95=cp_lo(k, n),
                                   ub_blk=cp_up(kb, len(bl)), k_blk=kb, n_blk=int(len(bl))))
                per_cfg[name] = dict(
                    engine=eng, path=path, close=close, background=bg,
                    n_credit=len(cred),
                    n_decided=sum(1 for c in cl if c["lb95"] >= 0.5),
                    n_ub_le_005=sum(1 for c in cl if c["ub"] <= 0.05),
                    max_p_hat=max((c["p_hat"] for c in cl), default=None),
                    max_ub=max((c["ub"] for c in cl), default=None),
                    min_lb95_decided=min((c["lb95"] for c in cl if c["lb95"] >= 0.5), default=None),
                    decided_lb=sorted({c["lb"] for c in cl if c["lb95"] >= 0.5}),
                    classes=cl)
            per_tau[f"{tau:g}"] = per_cfg
        res[eps] = per_tau

    def worst_closing(eps, tau, f):
        return max(res[eps][f"{tau:g}"][c[0]][f] or 0 for c in CLOSING)

    summ = {}
    for eps in res:
        summ[eps] = {}
        for tau in TAUS:
            pt = res[eps][f"{tau:g}"]
            summ[eps][f"{tau:g}"] = dict(
                n_credit=pt[CONFIGS[0][0]]["n_credit"],
                closing_max_decided=max(pt[c[0]]["n_decided"] for c in CLOSING),
                closing_max_ub=max(pt[c[0]]["max_ub"] or 0 for c in CLOSING),
                closing_min_n_ub_le_005=min(pt[c[0]]["n_ub_le_005"] for c in CLOSING),
                nonclosing={c[0]: dict(n_decided=pt[c[0]]["n_decided"], max_p_hat=pt[c[0]]["max_p_hat"],
                                       max_ub=pt[c[0]]["max_ub"], min_lb95_decided=pt[c[0]]["min_lb95_decided"],
                                       decided_lb=pt[c[0]]["decided_lb"], n_ub_le_005=pt[c[0]]["n_ub_le_005"])
                            for c in NONCLOSING})
    json.dump(dict(meta=dict(script="code/s1_latency_decisive.py", date="2026-11-16", taus=TAUS,
                             block_s=BLOCK_S, rule="decided if one-sided 95% CP lower bound >= 0.5",
                             note=__doc__),
                   summary=summ, detail=res),
              open(os.path.join(ROOT, "results", "s1_latency_decisive.json"), "w"), indent=1)

    # LaTeX table: eps = 0, rows = worst closing configuration and the four non-closing ones
    def f2(x):
        return "--" if x is None else f"{x:.3f}"
    lab = {"nats_monpoly_nt_idle": r"MonPoly, no completion, idle",
           "nats_monpoly_nt_bg2k": r"MonPoly, no completion, 2\,000\,msg/s",
           "nats_tessla_nt_idle": r"TeSSLa, no completion, idle",
           "nats_tessla_nt_bg2k": r"TeSSLa, no completion, 2\,000\,msg/s"}
    # The table reports, per configuration, how many of
    # the classes with a budget above tau' meet a STATED exceedance tolerance of 0.05 (one-sided 95 %
    # Clopper-Pearson upper bound on the deadline exceedance Pr[D_sw > sigma^+] <= 0.05, field
    # n_ub_le_005) and the largest observed exceedance fraction.  The earlier rule "lower bound >= 0.5"
    # is kept in the JSON (n_decided) but no longer used: exceedance is a missed timing guarantee, not
    # a lower bound on harm.
    L = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Sensitivity analysis of the late alarms under independent events (linear load-frequency "
         r"plant, $\varepsilon=0$, unlimited ramp). Cell: scenarios whose 95\,\% upper bound on "
         r"$\Pr[D_{\mathrm{sw}}>M_q]$ is at most 0.05 / largest observed fraction of late alarms. "
         r"The 15 configurations with completion cover the NATS and the RV-Fabric path, the others the NATS path.}",
         r"\label{tab:latency-decisive}",
         r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
         r"\textbf{Configuration} & $\boldsymbol{\tauext=0}$ & $\boldsymbol{\tauext=0.1}$\,\textbf{s} & "
         r"$\boldsymbol{\tauext=0.5}$\,\textbf{s} \\", r"\midrule"]
    L.append(r"Sufficient budget & " + " & ".join(
        str(summ["0"][f"{t:g}"]["n_credit"]) for t in TAUS) + r" \\")
    L.append(r"\midrule")
    cells = []
    for t in TAUS:
        pt = res["0"][f"{t:g}"]
        nt = min(pt[c[0]]["n_ub_le_005"] for c in CLOSING)
        mp = max(pt[c[0]]["max_p_hat"] or 0 for c in CLOSING)
        cells.append(f"{nt} / {f2(mp)}")
    L.append("With completion (worst of 15) & " + " & ".join(cells) + r" \\")
    for c in NONCLOSING:
        cells = []
        for t in TAUS:
            x = res["0"][f"{t:g}"][c[0]]
            cells.append(f"{x['n_ub_le_005']} / {f2(x['max_p_hat'])}")
        L.append(lab[c[0]] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(ROOT, "results", "tab_s1_latency_decisive.tex"), "w").write("\n".join(L) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
