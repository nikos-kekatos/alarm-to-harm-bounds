#!/usr/bin/env python3
"""Generate the E2 time-to-harm tables from results/e2_lfc_ramp.json.

Writes
  results/tab_lfc_thit.tex   (LaTeX, \\input by the paper)
  results/tab_lfc_thit.md    (Markdown, both background-imbalance levels, for the notes)
No number in either table is typed by hand.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
D = json.load(open(os.path.join(RES, "e2_lfc_ramp.json")))
ROWS = D["rows"]

TEX_RHOS = [0.1, 0.3]
TEX_RAMPS = [None, 0.2, 0.05]
SLOW_RAMPS = [0.01, 0.002]
SPEC_ORDER = [("f1", 0.2), ("f1", 0.5), ("f1", 1.0), ("rocof1", 0.5), ("rocof1", 1.0),
              ("Ptie", 0.05), ("Ptie", 0.1)]
SIG_TEX = {"f1": r"$|\Delta f_1|\ge{}$%s\,Hz", "rocof1": r"$|\dot f_1|\ge{}$%s\,Hz/s",
           "Ptie": r"$|\Delta P_{\mathrm{tie}}|\ge{}$%s\,pu"}
SIG_MD = {"f1": "\\|Δf1\\| ≥ %s Hz", "rocof1": "\\|ROCOF1\\| ≥ %s Hz/s", "Ptie": "\\|ΔPtie\\| ≥ %s pu"}
CH_NAME = {"agc": "AGC setpoint", "load": "Load-altering"}


def get(ch, sig, th, rho, ramp, sc):
    return next(r["T_hit"] for r in ROWS if r["channel"] == ch and r["signal"] == sig
                and r["theta"] == th and r["rho"] == rho and r["ramp"] == ramp
                and r["eps"] == sc)


def no_slow_harm():
    return all(r["T_hit"] is None for r in ROWS if r["ramp"] in SLOW_RAMPS)


def fmt(v, dash):
    return dash if v is None else f"{v:.2f}"


def ramp_label(r, tex):
    if r is None:
        return r"$\infty$" if tex else "∞"
    return f"{r:g}"


def tex(sc=0.005):
    ncol = len(TEX_RHOS) * len(TEX_RAMPS)
    out = [r"\begin{table}[t]", r"\centering\small",
           r"\caption{Worst-case time to harm $T_{\mathrm{hit}}$ (s) on the linear load-frequency plant "
           r"with background imbalance $|w_i|\le0.005$\,pu, by capability $\rho$ (pu of 2000\,MW) and "
           r"attack ramp limit (pu/s). --: no harm within 120\,s.}",
           r"\label{tab:lfc-thit}",
           r"\begin{tabular}{@{}ll" + "r" * ncol + "@{}}", r"\toprule",
           " & & " + " & ".join(rf"\multicolumn{{{len(TEX_RAMPS)}}}{{c}}{{$\boldsymbol{{\rho={rho:g}}}$}}"
                                for rho in TEX_RHOS) + r" \\"]
    cm = []
    for i in range(len(TEX_RHOS)):
        a = 3 + i * len(TEX_RAMPS)
        cm.append(rf"\cmidrule(lr){{{a}-{a + len(TEX_RAMPS) - 1}}}")
    out.append("".join(cm))
    out.append(r"\textbf{Channel} & \textbf{Unsafe set} & " +
               " & ".join(r"\textbf{" + ramp_label(r, True) + "}" for _ in TEX_RHOS for r in TEX_RAMPS) + r" \\")
    out.append(r"\midrule")
    for ci, ch in enumerate(["agc", "load"]):
        if ci:
            out.append(r"\midrule")
        for k, (sig, th) in enumerate(SPEC_ORDER):
            first = rf"\multirow{{{len(SPEC_ORDER)}}}{{*}}{{{CH_NAME[ch]}}}" if k == 0 else ""
            cells = [fmt(get(ch, sig, th, rho, rp, sc), "--") for rho in TEX_RHOS for rp in TEX_RAMPS]
            out.append(f"{first} & {SIG_TEX[sig] % f'{th:g}'} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def md():
    rhos = sorted({r["rho"] for r in ROWS})
    ramps = D["meta"]["ramps_pu_per_s"]
    out = []
    for sc in sorted({r["eps"] for r in ROWS}):
        out.append(f"\n**background imbalance eps = {sc:g} pu** — T_hit (s) per ramp limit "
                   f"[{', '.join(ramp_label(r, False) for r in ramps)}] pu/s; '–' = no harm in 120 s\n")
        out.append("| Channel | Unsafe set | " + " | ".join(f"ρ={r:g}" for r in rhos) + " |")
        out.append("|---|---|" + "---|" * len(rhos))
        for ch in ["agc", "load"]:
            for sig, th in SPEC_ORDER:
                cells = [" / ".join(fmt(get(ch, sig, th, rho, rp, sc), "–") for rp in ramps)
                         for rho in rhos]
                out.append(f"| {CH_NAME[ch]} | {SIG_MD[sig] % f'{th:g}'} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def tex_slack_both(path0, path5, ramp=None, rhos=(0.1, 0.3), eps5=0.005):
    """One table for both disturbance levels (cut2, 2026-11-18): two rows per unsafe set.
    Cells are produced by the same rule as tex_slack."""
    R0 = json.load(open(path0))["rows"]
    R5 = json.load(open(path5))["rows"]
    mons = json.load(open(path0))["meta"]["monitors"]
    assert mons == json.load(open(path5))["meta"]["monitors"]
    MON_TEX = {"|Δf1| > 0.05 Hz": r"$|\Delta f_1|>0.05$\,Hz", "|Δf1| > 0.1 Hz": r"$|\Delta f_1|>0.1$\,Hz",
               "|ACE1| > 0.05 pu": r"$|\mathrm{ACE}_1|>0.05$\,pu",
               "|ΔPtie| > 0.02 pu": r"$|\Delta P_{\mathrm{tie}}|>0.02$\,pu"}

    def cell(r):
        if r is None or r["T_hit_L1"] is None:
            return "--"
        if r["blind"]:
            return r"blind"
        if r.get("not_blind_certified") is False:
            raise SystemExit("row not shown non-blind by the relaxation; the caption assumes none")
        lb, ub = r.get("slack_lb"), r["slack"]
        if lb is None or abs(lb - ub) < 1e-9:
            return f"{_f(r['T_hit_L1'])} / {_f(ub)}"
        return f"{_f(r['T_hit_L1'])} / [{_f(lb)}, {_f(ub)}]"
    cols = [(ch, rho) for ch in ("agc", "load") for rho in rhos]
    nr = 2 * len(SPEC_ORDER)
    body = [r"\begin{tabular}{@{}lllcccc@{}}", r"\toprule",
            r" & & & " + " & ".join(rf"\multicolumn{{{len(rhos)}}}{{c}}{{\textbf{{{CH_NAME[ch]}}}}}" for ch in ("agc", "load")) + r" \\",
            "".join(rf"\cmidrule(lr){{{4 + i * len(rhos)}-{3 + (i + 1) * len(rhos)}}}" for i in range(2)),
            r"\textbf{Monitor} & \textbf{Unsafe set} & $\boldsymbol{\varepsilon}$ & " + " & ".join(rf"$\boldsymbol{{\rho={rho:g}}}$" for _, rho in cols) + r" \\",
            r"\midrule"]
    for mi, m in enumerate(mons):
        if mi:
            body.append(r"\midrule")
        for k, (sig, th) in enumerate(SPEC_ORDER):
            for j, (R, e) in enumerate(((R0, 0.0), (R5, eps5))):
                first = rf"\multirow{{{nr}}}{{*}}{{{MON_TEX[m]}}}" if (k == 0 and j == 0) else ""
                spec = rf"\multirow{{2}}{{*}}{{{SIG_TEX[sig] % f'{th:g}'}}}" if j == 0 else ""
                cells = []
                for ch, rho in cols:
                    r = next((r for r in R if r["monitor"] == m and r["channel"] == ch and r["signal"] == sig
                              and r["theta"] == th and r["rho"] == rho and r["ramp"] == ramp), None)
                    cells.append(cell(r))
                body.append(f"{first} & {spec} & {e:g} & " + " & ".join(cells) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    head = [r"\begin{table}[p]", r"\centering\small",
            r"\caption{Margin under the effective-mitigation assumption, linear load-frequency plant, unlimited ramp, "
            rf"without imbalance ($\varepsilon=0$) and with adversarial imbalance $|w_i|\le{eps5:g}$\,pu. "
            r"Cell: $T_{\mathrm{hit}}$ / gap $G$ (s); [lower bound, achieved] where they differ. "
            r"blind: monitor blind; --: no harm within 120\,s.}",
            r"\label{tab:lfc-slack}"]
    return ("\\sbox{\\fitbox}{%\n" + "\n".join(body) + "}\n" + "\n".join(head)
            + "\n\\fitted\n\\end{table}\n")


if __name__ == "__main__":
    open(os.path.join(RES, "tab_lfc_thit.tex"), "w").write(tex())
    open(os.path.join(RES, "tab_lfc_thit.md"), "w").write(md())
    print("wrote tab_lfc_thit.tex, tab_lfc_thit.md; no harm at slow ramps:", no_slow_harm())


# --------------------------------------------------------------------------- #
# GRC bracket table (results/e2_lfc_grc.json)  and  slack table (e3_slack.json)
# --------------------------------------------------------------------------- #
def _f(v, dash="--"):
    return dash if v is None else f"{v:.2f}"


def tex_grc(path_json, eps=0.005, rho=0.1, ramps=(None, 0.05, 0.01, 0.002)):
    R = json.load(open(path_json))["rows"]
    pick = lambda ch, sig, th, rp: next(r for r in R if r["eps"] == eps and r["channel"] == ch
                                        and r["signal"] == sig and r["theta"] == th
                                        and r["rho"] == rho and r["ramp"] == rp)
    out = [r"\begin{table}[t]", r"\centering\small",
           rf"\caption{{Time to harm (s) with the generation-rate constraint, $\rho={rho:g}$, "
           rf"$|w_i|\le{eps:g}$\,pu. Cell: linear plant / $[T_{{\mathrm{{lb}}}},T_{{\mathrm{{ub}}}}]$ "
           r"(relaxation lower bound, earliest harm on the nonlinear plant). --: no harm within 120\,s.}",
           r"\label{tab:lfc-grc}",
           r"\begin{tabular}{@{}ll" + "c" * len(ramps) + "@{}}", r"\toprule",
           r" & & \multicolumn{" + str(len(ramps)) + r"}{c}{\textbf{Attack ramp limit (pu/s)}} \\",
           rf"\cmidrule(lr){{3-{2 + len(ramps)}}}",
           r"\textbf{Channel} & \textbf{Unsafe set} & " + " & ".join(r"\textbf{" + ramp_label(r, True) + "}" for r in ramps) + r" \\",
           r"\midrule"]
    for ci, ch in enumerate(["agc", "load"]):
        if ci:
            out.append(r"\midrule")
        for k, (sig, th) in enumerate(SPEC_ORDER):
            first = rf"\multirow{{{len(SPEC_ORDER)}}}{{*}}{{{CH_NAME[ch]}}}" if k == 0 else ""
            cells = []
            for rp in ramps:
                r = pick(ch, sig, th, rp)
                cells.append(f"{_f(r['T_lin'])} / [{_f(r['T_lb'])}, {_f(r['T_ub'])}]")
            out.append(f"{first} & {SIG_TEX[sig] % f'{th:g}'} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    # float header = everything up to and including the label; tabular after it
    k = next(n for n, line in enumerate(out) if line.startswith(r"\label{"))
    head, body = out[:k + 1], out[k + 1:]
    return ("\\sbox{\\fitbox}{%\n" + "\n".join(body) + "}\n" + "\n".join(head)
            + "\n\\fitted\n\\end{table}\n")


def tex_slack(path_json, ramp=None, rhos=(0.1, 0.3), eps=0.0):
    R = json.load(open(path_json))["rows"]
    mons = json.load(open(path_json))["meta"]["monitors"]
    MON_TEX = {"|Δf1| > 0.05 Hz": r"$|\Delta f_1|>0.05$\,Hz", "|Δf1| > 0.1 Hz": r"$|\Delta f_1|>0.1$\,Hz",
               "|ACE1| > 0.05 pu": r"$|\mathrm{ACE}_1|>0.05$\,pu",
               "|ΔPtie| > 0.02 pu": r"$|\Delta P_{\mathrm{tie}}|>0.02$\,pu"}

    def cell(r):
        if r is None or r["T_hit_L1"] is None:
            return "--"
        if r["blind"]:
            return r"blind"
        if r.get("not_blind_certified") is False:
            raise SystemExit("row not shown non-blind by the relaxation; the caption assumes none")
        lb, ub = r.get("slack_lb"), r["slack"]
        if lb is None or abs(lb - ub) < 1e-9:
            return f"{_f(r['T_hit_L1'])} / {_f(ub)}"
        return f"{_f(r['T_hit_L1'])} / [{_f(lb)}, {_f(ub)}]"
    cols = [(ch, rho) for ch in ("agc", "load") for rho in rhos]
    out = [r"\begin{table}[t]", r"\centering\small",
           (r"\caption{Margin under the effective-mitigation assumption, linear load-frequency plant, "
            r"$\varepsilon=0$, unlimited ramp. "
            if eps == 0 else
            r"\caption{Margin under the effective-mitigation assumption, linear load-frequency plant, "
            rf"adversarial imbalance $|w_i|\le{eps:g}$\,pu, unlimited ramp. ")
           +
           r"Cell: $T_{\mathrm{hit}}$ / gap $G$ (s); [lower bound, achieved] where they differ. "
           r"blind: monitor blind; --: no harm within 120\,s.}", (r"\label{tab:lfc-slack}" if eps == 0 else r"\label{tab:lfc-slack-eps}"),
           r"\begin{tabular}{@{}ll" + "c" * len(cols) + "@{}}", r"\toprule",
           r" & & " + " & ".join(rf"\multicolumn{{{len(rhos)}}}{{c}}{{\textbf{{{CH_NAME[ch]}}}}}" for ch in ("agc", "load")) + r" \\",
           "".join(rf"\cmidrule(lr){{{3 + i * len(rhos)}-{2 + (i + 1) * len(rhos)}}}" for i in range(2)),
           r"\textbf{Monitor} & \textbf{Unsafe set} & " + " & ".join(rf"$\boldsymbol{{\rho={rho:g}}}$" for _, rho in cols) + r" \\",
           r"\midrule"]
    for mi, m in enumerate(mons):
        if mi:
            out.append(r"\midrule")
        for k, (sig, th) in enumerate(SPEC_ORDER):
            first = rf"\multirow{{{len(SPEC_ORDER)}}}{{*}}{{{MON_TEX[m]}}}" if k == 0 else ""
            cells = []
            for ch, rho in cols:
                r = next((r for r in R if r["monitor"] == m and r["channel"] == ch and r["signal"] == sig
                          and r["theta"] == th and r["rho"] == rho and r["ramp"] == ramp), None)
                cells.append(cell(r))
            out.append(f"{first} & {SIG_TEX[sig] % f'{th:g}'} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    k = next(n for n, line in enumerate(out) if line.startswith(r"\label{"))
    head, body = out[:k + 1], out[k + 1:]
    return ("\\sbox{\\fitbox}{%\n" + "\n".join(body) + "}\n" + "\n".join(head)
            + "\n\\fitted\n\\end{table}\n")


def tex_slack_both(path0, path5, ramp=None, rhos=(0.1, 0.3), eps5=0.005):
    """One table for both disturbance levels (cut2, 2026-11-18): two rows per unsafe set.
    Cells are produced by the same rule as tex_slack."""
    R0 = json.load(open(path0))["rows"]
    R5 = json.load(open(path5))["rows"]
    mons = json.load(open(path0))["meta"]["monitors"]
    assert mons == json.load(open(path5))["meta"]["monitors"]
    MON_TEX = {"|Δf1| > 0.05 Hz": r"$|\Delta f_1|>0.05$\,Hz", "|Δf1| > 0.1 Hz": r"$|\Delta f_1|>0.1$\,Hz",
               "|ACE1| > 0.05 pu": r"$|\mathrm{ACE}_1|>0.05$\,pu",
               "|ΔPtie| > 0.02 pu": r"$|\Delta P_{\mathrm{tie}}|>0.02$\,pu"}

    def cell(r):
        if r is None or r["T_hit_L1"] is None:
            return "--"
        if r["blind"]:
            return r"blind"
        if r.get("not_blind_certified") is False:
            raise SystemExit("row not shown non-blind by the relaxation; the caption assumes none")
        lb, ub = r.get("slack_lb"), r["slack"]
        if lb is None or abs(lb - ub) < 1e-9:
            return f"{_f(r['T_hit_L1'])} / {_f(ub)}"
        return f"{_f(r['T_hit_L1'])} / [{_f(lb)}, {_f(ub)}]"
    cols = [(ch, rho) for ch in ("agc", "load") for rho in rhos]
    nr = 2 * len(SPEC_ORDER)
    body = [r"\renewcommand{\arraystretch}{0.85}%", r"\begin{tabular}{@{}lllcccc@{}}", r"\toprule",
            r" & & & " + " & ".join(rf"\multicolumn{{{len(rhos)}}}{{c}}{{\textbf{{{CH_NAME[ch]}}}}}" for ch in ("agc", "load")) + r" \\",
            "".join(rf"\cmidrule(lr){{{4 + i * len(rhos)}-{3 + (i + 1) * len(rhos)}}}" for i in range(2)),
            r"\textbf{Monitor} & \textbf{Unsafe set} & $\boldsymbol{\varepsilon}$ & " + " & ".join(rf"$\boldsymbol{{\rho={rho:g}}}$" for _, rho in cols) + r" \\",
            r"\midrule"]
    for mi, m in enumerate(mons):
        if mi:
            body.append(r"\midrule")
        for k, (sig, th) in enumerate(SPEC_ORDER):
            for j, (R, e) in enumerate(((R0, 0.0), (R5, eps5))):
                first = rf"\multirow{{{nr}}}{{*}}{{{MON_TEX[m]}}}" if (k == 0 and j == 0) else ""
                spec = rf"\multirow{{2}}{{*}}{{{SIG_TEX[sig] % f'{th:g}'}}}" if j == 0 else ""
                cells = []
                for ch, rho in cols:
                    r = next((r for r in R if r["monitor"] == m and r["channel"] == ch and r["signal"] == sig
                              and r["theta"] == th and r["rho"] == rho and r["ramp"] == ramp), None)
                    cells.append(cell(r))
                body.append(f"{first} & {spec} & {e:g} & " + " & ".join(cells) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    head = [r"\begin{table}[p]", r"\centering\small",
            r"\caption{Margin under the effective-mitigation assumption, linear load-frequency plant, unlimited ramp, "
            rf"without imbalance ($\varepsilon=0$) and with adversarial imbalance $|w_i|\le{eps5:g}$\,pu. "
            r"Cell: $T_{\mathrm{hit}}$ / gap $G$ (s); [lower bound, achieved] where they differ. "
            r"blind: monitor blind; --: no harm within 120\,s.}",
            r"\label{tab:lfc-slack}"]
    return ("\\sbox{\\fitbox}{%\n" + "\n".join(body) + "}\n" + "\n".join(head)
            + "\n\\fitted\n\\end{table}\n")


if __name__ == "__main__":
    pe = os.path.join(RES, "e3_slack_eps005.json")
    if os.path.exists(pe) and all("slack_lb" in r for r in json.load(open(pe))["rows"]
                                  if r.get("T_hit_L1") is not None):
        open(os.path.join(RES, "tab_lfc_slack_eps005.tex"), "w").write(tex_slack(pe, eps=0.005))
        print("wrote tab_lfc_slack_eps005.tex")
    for name, fn in (("e2_lfc_grc.json", tex_grc), ("e3_slack.json", tex_slack)):
        pth = os.path.join(RES, name)
        if os.path.exists(pth):
            tag = {"e2_lfc_grc.json": "tab_lfc_grc.tex", "e3_slack.json": "tab_lfc_slack.tex"}[name]
            open(os.path.join(RES, tag), "w").write(fn(pth))
            print("wrote", tag)
    p0 = os.path.join(RES, "e3_slack.json")
    if os.path.exists(pe) and os.path.exists(p0):
        open(os.path.join(RES, "tab_lfc_slack_both.tex"), "w").write(tex_slack_both(p0, pe))
        print("wrote tab_lfc_slack_both.tex")
