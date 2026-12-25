#!/usr/bin/env python3
"""E4 analysis: latency statistics, P(D > sigma) per E3 row, figure and table.

Inputs:  latency/runs/<config>/events.json (extract.py), results/e3_slack.json.
Outputs: results/e4_latency_stats.json   per configuration (pooled and per monitor):
                                          n, mean, p50, p95, p99, max, ECDF, decomposition
         results/e4_latency_risk.json    per configuration x E3 row x tau:
                                          sigma = slack_lb - tau, k = #(D > sigma), n,
                                          p_hat, one-sided 95% Clopper-Pearson upper bound
         results/e4_latency_cdf.pdf      ECDFs with vertical lines at representative sigma
         results/e4_latency_table.tex    booktabs table, label tab:latency
D for an E3 row uses the latency events of that row's monitor only.
Run with the paper venv:  python3 analyze.py
"""
import hashlib
import json
import os

import numpy as np
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
RUNS = os.path.join(HERE, "runs")
TAUS = [0.0, 0.1, 0.5]
MON_OF = {"|Δf1| > 0.05 Hz": "m_f005", "|Δf1| > 0.1 Hz": "m_f010",
          "|ACE1| > 0.05 pu": "m_ace005", "|ΔPtie| > 0.02 pu": "m_ptie002"}
MONS = list(MON_OF.values())
# order and labels of the configurations (name, engine, path, close, background msg/s)
CONFIGS = [
    ("nats_rtlola_idle", "RTLola", "NATS", "--", 0),
    ("nats_rtlola_bg2k", "RTLola", "NATS", "--", 2000),
    ("nats_rtlola_bg10k", "RTLola", "NATS", "--", 10000),
    ("nats_monpoly_idle", "MonPoly", "NATS", "tick", 0),
    ("nats_monpoly_bg2k", "MonPoly", "NATS", "tick", 2000),
    ("nats_monpoly_bg10k", "MonPoly", "NATS", "tick", 10000),
    ("nats_tessla_idle", "TeSSLa", "NATS", "tick", 0),
    ("nats_tessla_bg2k", "TeSSLa", "NATS", "tick", 2000),
    ("nats_tessla_bg10k", "TeSSLa", "NATS", "tick", 10000),
    ("nats_monpoly_nt_idle", "MonPoly", "NATS", "none", 0),
    ("nats_monpoly_nt_bg2k", "MonPoly", "NATS", "none", 2000),
    ("nats_tessla_nt_idle", "TeSSLa", "NATS", "none", 0),
    ("nats_tessla_nt_bg2k", "TeSSLa", "NATS", "none", 2000),
    ("fabric_rtlola_idle", "RTLola", "Fabric", "--", 0),
    ("fabric_monpoly_idle", "MonPoly", "Fabric", "tick", 0),
    ("fabric_tessla_idle", "TeSSLa", "Fabric", "tick", 0),
    ("fabric_rtlola_bg200", "RTLola", "Fabric", "--", 200),
    ("fabric_monpoly_bg200", "MonPoly", "Fabric", "tick", 200),
    ("fabric_tessla_bg200", "TeSSLa", "Fabric", "tick", 200),
]


def cp_upper(k, n, conf=0.95):
    """One-sided Clopper-Pearson upper confidence bound for a binomial proportion."""
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def stats(x):
    x = np.sort(np.asarray(x, float))
    q = lambda p: float(np.quantile(x, p, method="inverted_cdf"))   # an observed value
    return dict(n=int(x.size), mean=float(x.mean()), p50=q(0.5), p95=q(0.95), p99=q(0.99),
                max=float(x[-1]), min=float(x[0]))


def run_info(name):
    """Measured background rate (bg.log) and host load average at the start (config.txt)."""
    d = os.path.join(RUNS, name)
    info = dict(background_measured_msg_per_s=0.0)
    bl = os.path.join(d, "bg.log")
    if os.path.exists(bl):
        for line in open(bl):
            if line.startswith("{"):
                info["background_measured_msg_per_s"] = json.loads(line)["rate"]
    for line in open(os.path.join(d, "config.txt")):
        if "load averages:" in line:
            info["host_load_avg_1_5_15min_at_start"] = [float(v) for v in
                                                        line.split("load averages:")[1].split()]
        elif line[:2] == "20":
            info["start_utc"] = line.strip()
    return info


def load():
    out = {}
    for name, *_ in CONFIGS:
        p = os.path.join(RUNS, name, "events.json")
        if os.path.exists(p):
            out[name] = json.load(open(p))
    return out


def main(e3_name="e3_slack.json", risk_name="e4_latency_risk.json", risk_only=False):
    runs = load()
    cfg = {c[0]: c for c in CONFIGS if c[0] in runs}
    S = {}
    for name, R in runs.items():
        ev = R["events"]
        D = [e["D"] / 1e9 for e in ev]
        ent = dict(engine=cfg[name][1], path=cfg[name][2], close=cfg[name][3],
                   background_msg_per_s=cfg[name][4], unit="s", **run_info(name),
                   pooled=stats(D),
                   per_monitor={m: stats([e["D"] / 1e9 for e in ev if e["mon"] == m]) for m in MONS},
                   decomposition_median_s=dict(
                       publish_to_monitor=float(np.median([e["recv"] for e in ev]) / 1e9),
                       monitor_to_engine_write=float(np.median([e["feed"] - e["recv"] for e in ev]) / 1e9),
                       engine_write_to_verdict=float(np.median([e["b"] - e["feed"] for e in ev]) / 1e9),
                       verdict_to_sink=float(np.median([e["D"] - e["b"] for e in ev]) / 1e9)),
                   checks=dict(n_published=R["n_published"], n_verdicts=R["n_verdicts"],
                               missing=R["missing"], early=R["early"], extra=R["extra"]),
                   ecdf_s=sorted(D))
        S[name] = ent
    if not risk_only:
        json.dump(dict(meta=dict(note="D = t_c - t_a: sample publish -> verdict at safe-mode sink, "
                                      "first violating sample of each episode; seconds"),
                       configs=S), open(os.path.join(RES, "e4_latency_stats.json"), "w"), indent=1)

    # ---- P(D > sigma) per E3 row ----
    e3p = os.path.join(RES, e3_name)
    e3_sha = hashlib.sha256(open(e3p, "rb").read()).hexdigest()
    E3 = json.load(open(e3p))["rows"]
    rows = []
    for r in E3:
        if r.get("T_hit_L1") is None:
            continue                                   # harmless: no attack reaches harm
        base = dict(channel=r["channel"], monitor=r["monitor"], signal=r["signal"], theta=r["theta"],
                    rho=r["rho"], ramp=r["ramp"], blind=bool(r["blind"]), slack=r.get("slack"),
                    slack_lb=r.get("slack_lb"))
        mon = MON_OF[r["monitor"]]
        res = {}
        for name in S:
            Dm = np.array([e["D"] / 1e9 for e in runs[name]["events"] if e["mon"] == mon])
            n = int(Dm.size)
            per_tau = {}
            for tau in TAUS:
                if r["blind"] or r.get("slack_lb") is None:
                    per_tau[f"{tau:g}"] = dict(sigma=None, k=n, n=n, p_hat=1.0, cp95_upper=1.0,
                                               note="blind: harm reachable with the monitor silent")
                    continue
                sigma = r["slack_lb"] - tau
                k = int((Dm > sigma).sum())
                per_tau[f"{tau:g}"] = dict(sigma=sigma, k=k, n=n, p_hat=k / n, cp95_upper=cp_upper(k, n))
            res[name] = per_tau
        rows.append(dict(base, by_config=res))
    meta = dict(**({} if e3_name == "e3_slack.json" else dict(e3_file=e3_name)),
                e3_slack_sha256=e3_sha, taus=TAUS,
                sigma="slack_lb - tau (certified lower bound on the evidence-to-harm slack)",
                bound="one-sided 95% Clopper-Pearson upper bound on P(D > sigma), events treated as "
                      "independent Bernoulli trials",
                note="P(D > sigma) = 1 whenever sigma <= 0 (D > 0 always) and for blind rows")
    json.dump(dict(meta=meta, rows=rows), open(os.path.join(RES, risk_name), "w"), indent=1)

    # headline: P(D > sigma) for the smallest positive sigma values per configuration
    sig_vals = sorted({round(r["slack_lb"] - t, 4) for r in E3 if r.get("slack_lb") is not None
                       and not r["blind"] for t in TAUS if r["slack_lb"] - t > 0})
    print("positive sigma values:", sig_vals[:12], "...")

    if risk_only:
        return
    figure(S)
    table(S, runs)
    for name, e in S.items():
        p = e["pooled"]
        print(f"{name:22} n={p['n']:5d} mean={p['mean']*1e3:7.2f} p50={p['p50']*1e3:7.2f} "
              f"p95={p['p95']*1e3:7.2f} p99={p['p99']*1e3:7.2f} max={p['max']*1e3:8.2f} ms  "
              f"checks miss={sum(e['checks']['missing'].values())} early={sum(e['checks']['early'].values())} "
              f"extra={sum(e['checks']['extra'].values())}")


def figure(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6,
                         "lines.linewidth": 1.0, "legend.fontsize": 6})
    panels = [
        ("(a) NATS, explicit completion of each sample", [
            ("nats_rtlola_idle", "RTLola, idle", "0.0", "-"),
            ("nats_rtlola_bg10k", "RTLola, 10k msg/s", "0.0", "--"),
            ("nats_monpoly_idle", "MonPoly, idle", "0.45", "-"),
            ("nats_monpoly_bg10k", "MonPoly, 10k msg/s", "0.45", "--"),
            ("nats_tessla_idle", "TeSSLa, idle", "0.7", "-"),
            ("nats_tessla_bg10k", "TeSSLa, 10k msg/s", "0.7", "--")]),
        ("(b) No explicit completion, and RV-Fabric path", [
            ("nats_monpoly_nt_idle", "MonPoly, no completion, idle", "0.0", ":"),
            ("nats_tessla_nt_idle", "TeSSLa, no completion, idle", "0.55", (0, (4, 1, 1, 1))),
            ("nats_tessla_nt_bg2k", "TeSSLa, no completion, 2k msg/s", "0.3", "-."),
            ("fabric_rtlola_idle", "Fabric RTLola, idle", "0.0", "-"),
            ("fabric_tessla_bg200", "Fabric TeSSLa, 200 msg/s", "0.6", "--")]),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 4.4), sharex=True)
    sigmas = [0.05, 0.1, 0.2]          # reference latencies
    for ax, (title, curves) in zip(axes, panels):
        for name, lab, col, ls in curves:
            if name not in S:
                continue
            x = np.array(S[name]["ecdf_s"]) * 1e3
            y = np.arange(1, x.size + 1) / x.size
            ax.step(x, y, where="post", color=col, ls=ls, label=lab)
        for s in sigmas:
            ax.axvline(s * 1e3, color="0.5", lw=0.6, ls=(0, (1, 1)))
            ax.text(s * 1e3, 1.015, f"{s * 1e3:g} ms" if s == sigmas[0] else f"{s * 1e3:g}", fontsize=5.5, color="0.3", va="bottom",
                    ha="center", transform=ax.get_xaxis_transform())
        ax.set_xscale("log")
        ax.set_xlim(0.5, 1000)
        ax.set_ylim(0, 1.01)
        ax.set_ylabel("empirical CDF")
        ax.set_title(title, fontsize=7, loc="left", pad=9)
        ax.grid(True, which="major", color="0.88", lw=0.4)
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="0.8", framealpha=1.0,
                  handlelength=2.6)
    axes[-1].set_xlabel(r"software-path latency $D_{\mathrm{sw}}$ (ms)")
    fig.tight_layout(h_pad=0.6)
    fig.savefig(os.path.join(RES, "e4_latency_cdf.pdf"))


def table(S, runs):
    f = lambda v: f"{v * 1e3:.1f}"
    thousands = lambda b: f"{int(b):,}".replace(",", r"\,")
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Software-path latency $D_{\mathrm{sw}}$ (ms) from the first violating sample to the "
             r"delivered alarm, pooled over the four monitors (2\,039 events per row). Compl.: explicit after each sample (yes), on the next input (no), "
             r"not needed (--). Bg: background msg/s. $\hat P_{50}$: fraction above 50\,ms [95\,\% upper bound]. Shaded cells: median above 50\,ms.}",
             r"\label{tab:latency}",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
             r"\textbf{Engine} & \textbf{Compl.} & \textbf{Bg} & \textbf{mean} & \textbf{p50} & \textbf{p95} & \textbf{p99} & \textbf{max} & $\boldsymbol{\hat P_{50}}$ \textbf{[UB]} \\",
             r"\midrule"]
    prev = None
    for name, eng, path, close, bg in CONFIGS:
        if name not in S:
            continue
        if path != prev:
            head = {"NATS": "Core NATS path"}.get(path, "Durable RV-Fabric path")
            lines += ([r"\addlinespace[2pt]"] if prev is not None else []) + [
                r"\rowcolor{tabhead}\multicolumn{9}{@{}l@{}}{\emph{%s}} \\" % head]
        prev = path
        p = S[name]["pooled"]
        D = np.array(S[name]["ecdf_s"])
        k = int((D > 0.05).sum()); n = D.size
        cl = {"--": "--", "tick": "yes", "none": "no"}[close]
        assert n == 2039, (name, n)
        sh = r"\cellcolor{tabbelow}" if p["p50"] > 0.05 else ""
        lines.append(f"{eng} & {cl} & {thousands(bg)} & {f(p['mean'])} & {sh}{f(p['p50'])} & {f(p['p95'])} & "
                     f"{f(p['p99'])} & {f(p['max'])} & {sh}{k / n:.3f} [{cp_upper(k, n):.3f}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(RES, "e4_latency_table.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--e3", default="e3_slack.json", help="slack file in results/")
    ap.add_argument("--risk-out", default="e4_latency_risk.json", help="risk file in results/")
    ap.add_argument("--risk-only", action="store_true",
                    help="write only the risk file (no stats, figure or table)")
    ap.add_argument("--table-only", action="store_true",
                    help="rewrite only the LaTeX table from results/e4_latency_stats.json")
    a = ap.parse_args()
    if a.table_only:
        table(json.load(open(os.path.join(RES, "e4_latency_stats.json")))["configs"], None)
    else:
        main(a.e3, a.risk_out, a.risk_only)
