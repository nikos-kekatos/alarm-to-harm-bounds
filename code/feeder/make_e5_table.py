#!/usr/bin/env python3
"""Generate results/e5_feeder_table.tex (tab:feeder) and
results/e5_feeder_slack_table.tex (tab:feeder-slack) from the E5 JSON files.
No number in either table is typed by hand."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
L = lambda n: json.load(open(os.path.join(RES, f"e5_feeder_{n}.json")))


def num(v, nd=2):
    if v is None:
        return "--"
    s = f"{v:.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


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
                lo = f"{lb / 60:.1f}"          # fixed one decimal (minutes)
                hi = r"$>$" + num(r["horizon_s"] / 60, 0) if ub is None else f"{ub / 60:.1f}"
                return f"[{lo}, {hi}]"
        raise KeyError((tt, rho, ramp))

    out = []
    out.append(r"\begin{table}[t]")
    out.append(r"\centering\small")
    # 2026-11-18 (external review): short caption; the witness-failure counts
    # (mv/mt witness_failures of n_finite) are stated in Sec. 7 with a src line.
    out.append(r"\caption{Feeder: worst-case time to harm. Voltage layer: $T_{\mathrm{hit}}$ (s) on the linear model, "
               r"best step or ramp-to-full attack in parentheses. Thermal layer: [lower bound, achieved] (min). "
               r"$^\dagger$: witness does not reach harm in the AC co-simulation.}")
    out.append(r"\label{tab:feeder}")
    out.append(r"\begin{tabular}{@{}llrrr@{}}")
    out.append(r"\toprule")
    out.append(r"\multicolumn{5}{@{}l}{\emph{Voltage layer}: $T_{\mathrm{hit}}$ [s] (step)} \\")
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
    MON = {"MV2": r"$|\Delta V|>0.02$ (DER buses)", "MV3": r"$|\Delta V|>0.03$ (DER buses)",
           "MT65": r"$T>65\,^\circ$C (any line)", "MP05": r"$|\Delta P_{12}|>0.5$\,MW (head)"}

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
        return f"[{f(lb)}, {f(ub)}]"

    out = [r"\begin{table}[t]", r"\centering\small",
           r"\caption{Feeder: gap $G$ of the threshold monitors ($T_{90}=5$\,s unless stated). $T^0_{\mathrm{hit}}$: "
           r"time to harm from rest. Voltage rows in s, one value where lower bound and achieved value coincide; "
           r"thermal rows in min, [lower bound, achieved]. $\le$: achieved value only; $-\infty$: blind.}",
           r"\label{tab:feeder-slack}",
           r"\begin{tabular}{@{}lllr@{}}", r"\toprule",
           r"Attack class & Monitor & $T_{\mathrm{hit}}^{0}$ & $G$ \\", r"\midrule",
           r"\multicolumn{4}{@{}l}{\emph{Voltage harm} ($V\le0.975$ or $V\ge1.05$\,pu), seconds} \\"]
    for r in V:
        t0, gv = vrow(r)
        out.append(f"{cls(r['cfg'])} & {MON[r['cfg']['monitor']]} & {t0} & {gv} \\\\")
    out.append(r"\midrule")
    out.append(r"\multicolumn{4}{@{}l}{\emph{Thermal harm} ($T\ge75\,^\circ$C), minutes} \\")
    TH = {(r["tau_th"], r["rho"], r["ramp"]): r for r in L("l1t")["rows"]}
    for r in T:
        c = r["cfg"]
        l1 = TH[(c["tau_th"], c["rho"], c.get("ramp"))]
        t0 = "--" if l1["T_ub_quad"] is None else f"[{l1['T_lb'] / 60:.1f}, {l1['T_ub_quad'] / 60:.1f}]"
        out.append(f"{cls(c)} & {MON[c['monitor']]} & {t0} & {trow(r)} \\\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(RES, "e5_feeder_slack_table.tex"), "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    l1_table()
    slack_table()
    print("wrote e5_feeder_table.tex and e5_feeder_slack_table.tex")
