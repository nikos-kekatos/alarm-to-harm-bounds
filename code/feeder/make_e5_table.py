#!/usr/bin/env python3
"""Generate results/e5_feeder_table.tex (tab:feeder) and
results/e5_feeder_slack_table.tex (tab:feeder-slack) from the E5 JSON files.
No number in either table is typed by hand."""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
L = lambda n: json.load(open(os.path.join(RES, f"e5_feeder_{n}.json")))


def num(v, nd=2):
    if v is None:
        return "--"
    s = f"{v:.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def lo1(sec):
    """Lower bound in minutes, rounded down to one decimal."""
    return f"{math.floor(sec / 6 + 1e-9) / 10:.1f}"


def ac_mark(cos, part, idx):
    """dagger if the AC replay of the witness reaches no unsafe state of the same
    layer within 1.5 T_hit + 20 samples."""
    for o in cos:
        if o["part"] == part and o["row"] == idx:
            hit = o["T_ac_any_T"] if part == "l1t" else o["T_ac_any_v"]
            return "" if hit is not None else r"$^\dagger$"
    return ""


def ramp_tex(r):
    return r"$\infty$" if r is None else (num(r * 100, 1) + r"\,\%/s")


def l1_table():
    V = L("l1v")["rows"]; T = L("l1t")["rows"]
    cos = L("cosim")["rows"] if os.path.exists(os.path.join(RES, "e5_feeder_cosim.json")) else []
    mv, mt = L("l1v")["meta"], L("l1t")["meta"]

    def vcell(att, T90, x, ramp):
        for i, r in enumerate(V):
            if r["attack"] == att and r["T90"] == T90 and r["x"] == x and r["ramp"] == ramp:
                if r["T_hit"] is None:
                    return "--"
                st = r.get("step_T")
                s = num(r["T_hit"]) + ac_mark(cos, "l1v", i)
                s += " (" + (num(st) if st is not None else "--") + ")"
                return s
        raise KeyError((att, T90, x, ramp))

    def tcell(tt, rho, ramp):
        for i, r in enumerate(T):
            if r["tau_th"] == tt and r["rho"] == rho and r["ramp"] == ramp:
                lb, ub = r["T_lb"], r["T_ub_quad"]
                if lb is None:
                    return "--"
                lo = lo1(lb)          # fixed one decimal (minutes)
                hi = r"$>$" + num(r["horizon_s"] / 60, 0) if ub is None else f"{ub / 60:.1f}"
                return f"[{lo}, {hi}]"
        raise KeyError((tt, rho, ramp))

    out = []
    out.append(r"\begin{table}[t]")
    out.append(r"\centering\small")
    # The witness-failure counts
    # (mv/mt witness_failures of n_finite) are stated in Sec. 7 with a src line.
    out.append(r"\caption{Feeder: worst-case time to harm. Voltage layer: $\Tharm$ (s) on the linear model, "
               r"best step or ramp-to-full attack in parentheses. Thermal layer: [lower bound, achieved] (min). "
               r"$^\dagger$: witness does not reach harm in the AC co-simulation.}")
    out.append(r"\label{tab:feeder}")
    out.append(r"\begin{tabular}{@{}llrrr@{}}")
    out.append(r"\toprule")
    out.append(r"\multicolumn{5}{@{}l}{\emph{Voltage layer}: $\Tharm$ [s] (step)} \\")
    out.append(r"Attack & Parameters & $T_{90}=1$\,s & $T_{90}=5$\,s & $T_{90}=10$\,s \\")
    out.append(r"\midrule")
    for rho, ramp in [(0.2, None), (0.3, None), (0.4, None), (0.2, 0.2), (0.3, 0.2), (0.4, 0.2), (0.4, 0.02), (0.4, 0.002)]:
        out.append(f"A1 & $\\rho={num(rho)}$, ramp {ramp_tex(ramp)} & "
                   + " & ".join(vcell("A1", t, rho, ramp) for t in (1.0, 5.0, 10.0)) + r" \\")
    for kc in (4, 8, 13):
        out.append(f"A5 & $|C|={kc}$ & " + " & ".join(vcell("A5", t, kc, None) for t in (1.0, 5.0, 10.0)) + r" \\")
    out.append(r"\midrule")
    out.append(r"\multicolumn{5}{@{}l}{\emph{Thermal layer}: [lower bound, achieved] [min]} \\")
    out.append(r"Attack & Parameters & $\tau_{\mathrm{th}}=5$\,min & $\tau_{\mathrm{th}}=10$\,min & $\tau_{\mathrm{th}}=20$\,min \\")
    out.append(r"\midrule")
    for rho, ramp in [(0.3, None), (0.35, None), (0.4, None), (0.35, 0.002), (0.4, 0.002)]:
        out.append(f"A1 & $\\rho={num(rho)}$, ramp {ramp_tex(ramp)} & "
                   + " & ".join(tcell(t, rho, ramp) for t in (5.0, 10.0, 20.0)) + r" \\")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    out.append(r"\end{table}")
    open(os.path.join(RES, "e5_feeder_table.tex"), "w").write("\n".join(out) + "\n")


def slack_table():
    V = L("slack_v")["rows"]
    T = L("slack_T")["rows"]
    def cls(c):
        if c["attack"] == "A1":
            s = f"A1 $\\rho={num(c['rho'])}$"
            if c.get("ramp") is not None:
                s += f", ramp {ramp_tex(c['ramp'])}"
        else:
            s = f"A5 $|C|={c['kc']}$"
        if c["T90"] != 5.0:
            s += f", $T_{{90}}={num(c['T90'])}$\\,s"
        return s

    def vrow(r):
        t0 = None
        for p in r.get("per_harm", []):
            v = p["gaps"].get("0.0")
            if v is not None and (t0 is None or v < t0):
                t0 = v
        if r.get("G") == "-inf":
            ok = r.get("blind_witness_ok")
            return num(t0), r"$-\infty$" + ("" if ok else "?")
        lb, ub = r.get("G_lb"), r.get("G_ub_linear")
        if isinstance(lb, str) or lb is None or ub is None:
            return num(t0), "--"
        return num(t0), (num(lb) if abs(lb - ub) < 1e-9 else f"[{num(lb)}, {num(ub)}]")

    def trow(r):
        ub, lb = r.get("G_ub"), r.get("G_lb")
        f = lambda v: num(v / 60, 1)
        if ub == "-inf":
            return r"$-\infty$"
        if ub is None:
            return "no harm found"
        if lb is None:
            return r"$\le$" + f(ub)
        return f"[{lo1(lb)}, {f(ub)}]"

    # One row per attack class, one column per monitor. Shading: blind / zero / positive lower bound / achieved value only.
    def shade(g):
        if "infty" in g:
            return r"\cellcolor{tabblind}" + g
        if g == "0":
            return r"\cellcolor{tabbelow}" + g
        if r"\le" in g:
            return r"\cellcolor{tabopen}" + g
        return r"\cellcolor{tabbudget}" + g

    def panel(rows, mons, value, t0):
        order, cell = [], {}
        for r in rows:
            k = cls(r["cfg"])
            if k not in order:
                order.append(k)
            assert (k, r["cfg"]["monitor"]) not in cell, k
            cell[k, r["cfg"]["monitor"]] = (t0(r), value(r))
        assert len(cell) == len(order) * len(mons), "incomplete grid"
        for k in order:
            assert len({cell[k, m][0] for m in mons}) == 1, "time to harm differs between monitors"
            out.append(f"{k} & {cell[k, mons[0]][0]} & " + " & ".join(shade(cell[k, m][1]) for m in mons)
                       + (" & " if len(mons) == 2 else "") + r" \\")

    TH = {(r["tau_th"], r["rho"], r["ramp"]): r for r in L("l1t")["rows"]}

    def t0_thermal(r):
        c = r["cfg"]
        l1 = TH[(c["tau_th"], c["rho"], c.get("ramp"))]
        return "--" if l1["T_ub_quad"] is None else f"[{lo1(l1['T_lb'])}, {l1['T_ub_quad'] / 60:.1f}]"

    out = [r"\begin{table}[t]", r"\centering\small",
           r"\caption{Feeder: time to harm from rest $\Tharm$ and safe response budget under ideal mitigation $\Bid$ "
           r"($T_{90}=5$\,s unless stated). The thermal budgets also hold under isolation. Voltage values: lower bound and achieved value coincide. Thermal values: "
           r"[lower bound, achieved]; $\le$: achieved value only. Red: blind ($-\infty$); orange: no time "
           r"left; green: positive lower bound; yellow: no lower bound.}",
           r"\label{tab:feeder-slack}",
           r"\setlength{\tabcolsep}{3.5pt}\renewcommand{\arraystretch}{1.15}",
           r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
           r"\textbf{Attack class} & \textbf{$\Tharm$} & \multicolumn{3}{c@{}}{\textbf{Budget $\Bid$ by monitor}} \\",
           r"\midrule",
           r"\rowcolor{tabhead}\emph{Voltage harm}, in s & & $|\Delta V|>0.02$\,pu & $|\Delta V|>0.03$\,pu & \\"]
    panel(V, ["MV2", "MV3"], lambda r: vrow(r)[1], lambda r: vrow(r)[0])
    out.append(r"\midrule")
    out.append(r"\rowcolor{tabhead}\emph{Thermal harm}, in min & & $T>65\,^\circ$C & $|\Delta V|>0.02$\,pu & "
               r"$|\Delta P_{12}|>0.5$\,MW \\")
    panel(T, ["MT65", "MV2", "MP05"], trow, t0_thermal)
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(RES, "e5_feeder_slack_table.tex"), "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    l1_table()
    slack_table()
    print("wrote e5_feeder_table.tex and e5_feeder_slack_table.tex")
