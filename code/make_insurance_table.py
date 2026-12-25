"""Underwriting view of the feeder results (Sec. 8, insurance paragraph).

Inputs : results/e5_feeder_slack_v.json, results/e5_feeder_slack_T.json (certified slack G_lb),
         latency/runs/<config>/events.json (end-to-end latency D, E4).
Outputs: results/e6_insurance.json, results/tab_insurance.tex

For each (attack class, monitor) row and response time tau:
  sigma = G_lb - tau;  p = one-sided 95% Clopper-Pearson upper bound on P(D > sigma),
  taken as the WORST over the time-point-closing configurations of Table tab:latency
  (the "none"-closing MonPoly/TeSSLa runs are excluded, as in Sec. 7).
  Rows of the temperature monitor (MT65) use its own runs, five per engine (latency/runs/rep*/feeder_*), worst over the engines.
  Blind rows (G = -inf): p = 1.  Rows with no certified lower bound: no p (no credit).
Portfolio of k sites with the same plant, monitor and stack, attacked by one campaign of the class:
  E[N] <= k p (linearity, any dependence);  P(N >= 1) <= min(1, k p) (union bound);
  P(N = k) <= p for any dependence (sharp: all sites share one latency outcome),
  against p^k if latencies were independent.
No monetary value is assumed: loss per harm event L stays a parameter.
"""
import glob, json, math, os
import numpy as np
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
RUNS = os.path.join(ROOT, "latency", "runs")
CLOSING = ["nats_rtlola_idle", "nats_rtlola_bg2k", "nats_rtlola_bg10k",
           "nats_monpoly_idle", "nats_monpoly_bg2k", "nats_monpoly_bg10k",
           "nats_tessla_idle", "nats_tessla_bg2k", "nats_tessla_bg10k",
           "fabric_rtlola_idle", "fabric_monpoly_idle", "fabric_tessla_idle",
           "fabric_rtlola_bg200", "fabric_monpoly_bg200", "fabric_tessla_bg200"]
TAUS = [0.1, 0.5, 1.0, 2.0]   # tau' = response time plus delays outside the software path
BLOCK_S = 10.0
K = 10
MON = {"MV2": r"$|\Delta V|>0.02$", "MV3": r"$|\Delta V|>0.03$",
       "MT65": r"$T>65\,^\circ$C", "MP05": r"$|\Delta P_{12}|>0.5$"}


def cp_upper(k, n, conf=0.95):
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def load_D():
    """Per configuration: (latencies [s], 10 s block index of each event)."""
    out = {}
    for name in CLOSING:
        p = os.path.join(RUNS, name, "events.json")
        if os.path.exists(p):
            ev = json.load(open(p))["events"]
            t = np.array([e["t_a"] for e in ev], float) / 1e9
            d = np.array([e["D"] for e in ev], float) / 1e9
            blk = np.floor((t - t.min()) / BLOCK_S).astype(int)
            out[name] = (d, blk)
    return out


def load_feeder():
    """Temperature monitor on the stack: per engine, the five runs pooled (latencies [s], 10 s block index over all runs)."""
    out = {}
    for e in ("rtlola", "monpoly", "tessla"):
        ds, bs, off = [], [], 0
        for f in sorted(glob.glob(os.path.join(RUNS, "rep*", f"feeder_{e}_bg2k", "events.json"))):
            ev = json.load(open(f))["events"]
            t = np.array([v["t_a"] for v in ev], float) / 1e9
            b = np.floor((t - t.min()) / BLOCK_S).astype(int)
            ds.append(np.array([v["D"] for v in ev], float) / 1e9); bs.append(b + off); off += int(b.max()) + 1
        assert len(ds) == 5, (e, len(ds))
        out[f"feeder_{e}_bg2k"] = (np.concatenate(ds), np.concatenate(bs))
    return out


def label(cfg):
    a = cfg["attack"]
    if a == "A1":
        s = rf"A1 $\rho={cfg['rho']:g}$"
        if cfg.get("ramp"):
            s += rf", ramp {100 * cfg['ramp']:g}\,\%/s"
    else:
        s = rf"A5 $|C|={cfg['kc']}$"
    if cfg.get("layer") == "v" and cfg.get("T90", 5.0) != 5.0:
        s += rf", $T_{{90}}={cfg['T90']:g}$\,s"
    return s


def glb(r):
    g = r.get("G_lb")
    if isinstance(g, str) or g is None:
        return None
    return float(g)


def main():
    D, DT = load_D(), load_feeder()
    rows = []
    for f, layer in (("e5_feeder_slack_v.json", "voltage"), ("e5_feeder_slack_T.json", "thermal")):
        for r in json.load(open(os.path.join(RES, f)))["rows"]:
            cfg = r["cfg"]
            g = glb(r)
            ach = r.get("G_ub_achieved", r.get("G_ub"))
            ach = None if ach is None else float(ach)
            # blind = witness-backed G = -inf (voltage file: field G + blind_witness_ok; thermal file: G_ub)
            blind = (ach == -math.inf) or (str(r.get("G")) == "-inf" and bool(r.get("blind_witness_ok")))
            row = dict(layer=layer, attack=label(cfg), cfg=cfg, monitor=cfg["monitor"], G_lb=g,
                       G_achieved=ach, blind=bool(blind), per_tau={})
            for tau in TAUS:
                if blind:
                    row["per_tau"][f"{tau:g}"] = dict(sigma=None, p=1.0, p_block=1.0, cls="blind")
                    continue
                if g is None:
                    row["per_tau"][f"{tau:g}"] = dict(sigma=None, p=None, p_block=None, cls="no certificate")
                    continue
                sigma = g - tau
                worst = None; wblk = None
                for name, (d, blk) in (DT if cfg["monitor"] == "MT65" else D).items():
                    exc = d > sigma
                    k = int(exc.sum())
                    ub = cp_upper(k, d.size)
                    if worst is None or ub > worst["p"]:
                        worst = dict(sigma=sigma, p=ub, k=k, n=int(d.size), config=name)
                    nb = int(blk.max()) + 1
                    bexc = np.zeros(nb, bool); np.logical_or.at(bexc, blk, exc)
                    kb = int(bexc.sum()); ubb = cp_upper(kb, nb)
                    if wblk is None or ubb > wblk["p"]:
                        wblk = dict(p=ubb, k=kb, n=nb, config=name)
                if sigma <= 0:     # no slack left: harm cannot be excluded by detection
                    worst.update(p=1.0); wblk.update(p=1.0)
                worst["p_block"] = wblk["p"]; worst["block"] = wblk
                worst["cls"] = "credit" if sigma > 0 else "response too slow"
                row["per_tau"][f"{tau:g}"] = worst
            rows.append(row)
    # A credit verdict needs the slack under disconnection.
    # Thermal rows: G_lb is also a lower bound under disconnection (results/r3_thermal_post.json,
    # code/feeder/r3_thermal_post.py: return lag L = 0).  Voltage rows: slack under disconnection
    # not computed, so their effective-mitigation credit is reported as "not assessed".
    tp = json.load(open(os.path.join(RES, "r3_thermal_post.json")))["rows"]
    thermal_ok = all(r["L_s"] == 0.0 and r["tail_ok"] for r in tp)
    for row in rows:
        for t in row["per_tau"].values():
            c = t["cls"]
            if c == "credit" and (row["layer"] == "voltage" or not thermal_ok):
                c = "not assessed"
            t["cls_post"] = c
    # Verdict of the slack test against the direction of
    # each bound.  G_lb is a LOWER bound on the budget, G_achieved an UPPER bound (attained by a witness).
    #   blind       witness-backed G = -inf
    #   sufficient  G_lb > tau' and G_lb also bounds the slack under disconnection (thermal rows)
    #   n.a.        G_lb > tau' under the effective-mitigation assumption only (voltage rows)
    #   insufficient G_achieved <= tau' (the true budget, also under disconnection, is at most tau')
    #   unresolved  otherwise (no lower bound above tau' and no achieved value at or below tau')
    # The strict ">" is conservative at equality: Thm 2 bounds harm by Pr[D > sigma^+], and at
    # sigma^+ = 0 this is Pr[D > 0] = 1.
    for row in rows:
        for tkey, t in row["per_tau"].items():
            tau = float(tkey); g, a = row["G_lb"], row["G_achieved"]
            if row["blind"]:
                v = "blind"
            elif g is not None and g > tau:
                v = "sufficient" if t["cls_post"] == "credit" else "n.a."
            elif a is not None and a <= tau:
                v = "insufficient"
            else:
                v = "unresolved"
            t["verdict"] = v
    for row in rows:
        for t in row["per_tau"].values():
            p = t["p_block"]       # r2: portfolio numbers use the block bound (independence only between 10 s blocks)
            t["portfolio"] = None if p is None else dict(
                k=K, p_used="p_block", EN_le=K * p, P_all_le_anydep=p)
    json.dump(dict(meta=dict(taus=TAUS, k=K, configs=list(D), note=__doc__), rows=rows),
              open(os.path.join(RES, "e6_insurance.json"), "w"), indent=1)

    def fp(p):
        if p is None:
            return "--"
        if p >= 1.0:
            return "1"
        return f"{math.ceil(p * 1e4) / 1e4:.4f}"   # upper bounds are rounded UP

    def fsmall(x):
        if x is None:
            return "--"
        if x >= 1.0:
            return "1"
        if x == 0:
            return "0"
        e = int(math.floor(math.log10(x)))
        return rf"$<10^{{{e + 1}}}$" if x < 1e-3 else f"{x:.3f}"

    def g_str(row):
        if row["blind"]:
            return r"$-\infty$"
        if row["G_lb"] is None:
            a = row["G_achieved"]
            return rf"$\le${a / 60:.1f}\,min" if row["layer"] == "thermal" else rf"$\le${a:g}"
        g = row["G_lb"]
        return f"{g / 60:.1f}\\,min" if row["layer"] == "thermal" else f"{g:g}\\,s"

    def g_pair(row):
        if row["blind"]:
            return r"$-\infty$"
        g, a, th = row["G_lb"], row["G_achieved"], row["layer"] == "thermal"
        fm = (lambda x: f"{x / 60:.1f}") if th else (lambda x: f"{x:g}")
        if g is None:
            return r"$\le$" + fm(a)
        if a is not None and abs(a - g) < 1e-9:
            return fm(g)
        lo = f"{math.floor(g / 6 + 1e-9) / 10:.1f}" if th else fm(g)   # lower bounds are rounded down
        return f"[{lo}, {fm(a)}]" if a is not None else fm(g)
    # time-to-harm witness of the row replayed in the AC co-simulation (e5_feeder_cosim.json):
    # A1 voltage rows from part l1v (dagger if every matching witness fails), A5 rows all reach harm
    # (33 of 33, parts l1v and osc), thermal rows all reach the limit (18 of 18, part l1t).
    cos = json.load(open(os.path.join(RES, "e5_feeder_cosim.json")))["rows"]

    def ac_fail(row):
        if row["layer"] != "voltage" or not row["attack"].startswith("A1"):
            return False
        c = row["cfg"]
        m = [r for r in cos if r["part"] == "l1v" and r["cfg"]["attack"] == "A1"
             and r["cfg"]["x"] == c.get("rho") and r["cfg"]["ramp"] == c.get("ramp")]
        return bool(m) and all(r["T_ac"] is None and r["T_ac_any_v"] is None for r in m)

    def ac_mark(row):
        return r"$^\dagger$" if ac_fail(row) else r"\checkmark"
    # Rows are grouped by harm and monitor. A group whose rows agree in every column except G becomes one row.
    COL = {"blind": "tabblind", "sufficient": "tabbudget", "insufficient": "tabbelow", "unresolved": "tabopen", "n.a.": "tabopen"}
    HARM = {"voltage": r"\emph{Voltage harm}, $\Bid$ in s", "thermal": r"\emph{Thermal harm}, $\Bid$ in min"}
    WORD = {4: "four", 6: "six"}

    def vd(v):
        return rf"\cellcolor{{{COL[v]}}}{v}"
    L = [r"\setlength{\tabcolsep}{3.5pt}\renewcommand{\arraystretch}{1.12}", r"\begin{tabular}{@{}lcccccrr@{}}", r"\toprule",
         r"& & & & \multicolumn{2}{c}{\textbf{Verdict at $\tauext$}} & \multicolumn{2}{c@{}}{\textbf{Evidence $p$}} \\",
         r"\cmidrule(lr){5-6}\cmidrule(l){7-8}",
         r"\textbf{Attack class} & \textbf{AC} & \textbf{Iso.} & \textbf{$\Bid$} & "
         r"\textbf{0.5\,s} & \textbf{2\,s} & \textbf{blk} & \textbf{ind} \\", r"\midrule"]
    groups = {}
    for row in rows:
        g = groups.setdefault((row["layer"], row["monitor"]), {})
        g.setdefault(row["attack"], row)
    for n_g, ((layer, mon), g) in enumerate(groups.items()):
        if n_g:
            L.append(r"\addlinespace[2pt]")
        L.append(rf"\rowcolor{{tabhead}}\multicolumn{{8}}{{@{{}}l@{{}}}}{{{HARM[layer]}, monitor {MON[mon]}"
                 + {"MV2": r"\,pu", "MV3": r"\,pu", "MT65": "", "MP05": r"\,MW"}[mon] + r"} \\")
        cells = []
        for row in g.values():
            t5, t2 = row["per_tau"]["0.5"], row["per_tau"]["2"]
            disc = "--" if (row["blind"] or row["G_lb"] is None) else ("yes" if (layer == "thermal" and thermal_ok) else "n.a.")
            cells.append((row["attack"], ac_mark(row), disc, g_pair(row), vd(t5["verdict"]), vd(t2["verdict"]),
                          fp(t5["p_block"]), fp(t5["p"])))
        same = len({c[2:3] + c[4:] for c in cells}) == 1 and all(r["blind"] or r["G_lb"] is None for r in g.values())
        if same:
            c = cells[0]; gs = {x[3] for x in cells}
            if len(gs) == 1:
                gtxt = c[3]
            else:       # achieved values only: print their range
                v = sorted(r["G_achieved"] / (60 if layer == "thermal" else 1) for r in g.values())
                gtxt = rf"$\le${v[0]:.1f}--{v[-1]:.1f}"
            ac = c[1] if len({x[1] for x in cells}) == 1 else r"\checkmark/$^\dagger$"
            cells = [(f"All {WORD[len(cells)]} scenarios", ac, c[2], gtxt) + c[4:]]
        L += [" & ".join(c) + r" \\" for c in cells]
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(RES, "tab_insurance.tex"), "w").write("\n".join(L) + "\n")
    for row in rows:
        print(row["layer"], row["attack"], row["monitor"], row["G_lb"],
              {k: (v["cls"], v["p"]) for k, v in row["per_tau"].items()})


if __name__ == "__main__":
    main()
