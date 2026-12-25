#!/usr/bin/env python3
"""Counts for the slack tables. Runtime: seconds.

Inputs : results/e3_slack.json, results/e3_slack_eps005.json (slack before mitigation, lower bound
         slack_lb), results/e7_postmit_eps0.json, results/e7_postmit_eps005.json (post-mitigation
         slack, code/postmit.py), results/e4_latency_block.json.
Output : results/r1_summary.json

TAU_EXT: response time tau plus any delay outside the measured software path (acquisition,
SCADA scan, actuation), D_extra = D_acq + D_act.  A class keeps detective credit at total delay
t if its slack lower bound exceeds t (and is not blind / committed).
"""
import json
import os
from statistics import median

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
TAU_EXT = [0.0, 0.1, 0.5, 1.0, 2.0, 4.0, 10.0]
EPS_FILES = {"0": ("e3_slack.json", "e7_postmit_eps0.json"),
             "0.005": ("e3_slack_eps005.json", "e7_postmit_eps005.json")}


def load(f):
    p = os.path.join(RES, f)
    return json.load(open(p))["rows"] if os.path.exists(p) else None


def tex_postmit():
    """Table tab:lfc-postmit: slack before (relaxation lower bound, effective-mitigation assumption)
    and under disconnection, eps = 0, unlimited ramp."""
    from make_tables import SIG_TEX, CH_NAME, SPEC_ORDER
    R = load("e3_slack.json"); P = load("e7_postmit_eps0.json")
    mons = json.load(open(os.path.join(RES, "e3_slack.json")))["meta"]["monitors"]
    MON_TEX = {"|Δf1| > 0.05 Hz": r"$|\Delta f_1|>0.05$\,Hz", "|Δf1| > 0.1 Hz": r"$|\Delta f_1|>0.1$\,Hz",
               "|ACE1| > 0.05 pu": r"$|\mathrm{ACE}_1|>0.05$\,pu",
               "|ΔPtie| > 0.02 pu": r"$|\Delta P_{\mathrm{tie}}|>0.02$\,pu"}
    f = lambda v: f"{v:.2f}"
    cols = [(ch, rho) for ch in ("agc", "load") for rho in (0.1, 0.3)]

    def cell(m, ch, rho, sig, th):
        r = next((r for r in R if r["monitor"] == m and r["channel"] == ch and r["signal"] == sig
                  and r["theta"] == th and r["rho"] == rho and r["ramp"] is None), None)
        if r is None or r["T_hit_L1"] is None:
            return "--"
        if r["blind"]:
            return "blind"
        o = next(o for o in P if o["monitor"] == m and o["channel"] == ch and o["signal"] == sig
                 and o["theta"] == th and o["rho"] == rho)
        gl, gu = o["g_post_lb"], o["g_post_ub"]
        if gu == 0:
            post = "irr."
        elif gl == 0:
            post = rf"[irr., {f((gu - 1) * 0.05)}]"
        elif gl == gu:
            post = f((gl - 1) * 0.05)
        else:
            post = rf"[{f((gl - 1) * 0.05)}, {f((gu - 1) * 0.05)}]"
        return f"{f(r['slack_lb'])} / {post}"
    out = [r"\begin{table}[t]", r"\centering\small",
           r"\caption{Safe response budgets on the linear load-frequency plant ($\varepsilon=0$, unlimited "
           r"ramp), in s. Cell: lower bound on $\Bid$ / $\Biso$; [lower bound, achieved] "
           r"where they differ. irr.: irrecoverable under isolation; blind: monitor blind; --: no harm within 120\,s.}",
           r"\label{tab:lfc-postmit}",
           r"\begin{tabular}{@{}ll" + "c" * len(cols) + "@{}}", r"\toprule",
           r" & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{CH_NAME[ch]}}}}}" for ch in ("agc", "load")) + r" \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
           r"\textbf{Monitor} & \textbf{Unsafe set} & " + " & ".join(rf"$\boldsymbol{{\rho={rho:g}}}$" for _, rho in cols) + r" \\",
           r"\midrule"]
    for mi, m in enumerate(mons):
        if mi:
            out.append(r"\midrule")
        for k, (sig, th) in enumerate(SPEC_ORDER):
            first = rf"\multirow{{{len(SPEC_ORDER)}}}{{*}}{{{MON_TEX[m]}}}" if k == 0 else ""
            out.append(f"{first} & {SIG_TEX[sig] % f'{th:g}'} & "
                       + " & ".join(cell(m, ch, rho, sig, th) for ch, rho in cols) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    k = next(n for n, line in enumerate(out) if line.startswith(r"\label{"))
    head, body = out[:k + 1], out[k + 1:]
    return ("\\sbox{\\fitbox}{%\n" + "\n".join(body) + "}\n" + "\n".join(head)
            + "\n\\fitted\n\\end{table}\n")


def main():
    out = {"tau_ext": TAU_EXT}
    for eps, (fs, fp) in EPS_FILES.items():
        rows = [r for r in load(fs) if r["ramp"] is None and r.get("T_hit_L1") is not None]
        nb = [r for r in rows if not r["blind"]]
        d = dict(harmful=len(rows), blind=len(rows) - len(nb), nonblind=len(nb))
        lb = [r["slack_lb"] for r in nb]
        d["pre_slack_lb_range"] = [min(lb), max(lb)]
        d["pre_credit_count"] = {f"{t:g}": sum(1 for x in lb if x > t + 1e-9) for t in TAU_EXT}
        post = load(fp)
        if post is not None:
            assert len(post) == len(nb), (len(post), len(nb))
            P = []
            for o in post:
                gl, gu = o["g_post_lb"], o["g_post_ub"]
                P.append(dict(key=(o["channel"], o["monitor"], o["signal"], o["theta"], o["rho"]),
                              lb=None if gl is None else (gl - 1) * 0.05,
                              ub=None if gu is None else (gu - 1) * 0.05,
                              committed_ub=gu == 0, committed_lb=gl == 0,
                              old=o["slack_old"], old_lb=o["slack_lb_old"],
                              tail_ok=o["tail_ok"], dual=o.get("lb_dual_check"),
                              lpf=o["lp_failures"]))
            d["post_n"] = len(P)
            d["post_committed_witness"] = sum(p["committed_ub"] for p in P)     # concrete attack
            d["post_committed_lb"] = sum(p["committed_lb"] for p in P)         # lower bound says possibly
            d["post_tight"] = sum(1 for p in P if p["lb"] == p["ub"])
            d["post_gap_samples_max"] = max(round((p["ub"] - p["lb"]) / 0.05) for p in P)
            pos = [p for p in P if p["lb"] is not None and p["lb"] > 1e-9]
            d["post_lb_positive"] = len(pos)
            d["post_lb_range_positive"] = [min(p["lb"] for p in pos), max(p["lb"] for p in pos)] if pos else None
            d["post_credit_count"] = {f"{t:g}": sum(1 for p in P if p["lb"] is not None and p["lb"] > t + 1e-9)
                                      for t in TAU_EXT}
            # r3: one-sample continuous-time allowance, lb reduced by one sample (0.05 s)
            d["post_one_sample"] = dict(
                no_positive_lb=sum(1 for p in P if p["lb"] is None or p["lb"] - 0.05 <= 1e-9),
                no_positive_lb_sampled=sum(1 for p in P if p["lb"] is None or p["lb"] <= 1e-9),
                committed_witness_gu_le_1=sum(1 for p in P if p["ub"] is not None and p["ub"] <= 1e-9),
                positive=sum(1 for p in P if p["lb"] is not None and p["lb"] - 0.05 > 1e-9),
                positive_range=[min(p["lb"] - 0.05 for p in P if p["lb"] is not None and p["lb"] - 0.05 > 1e-9),
                                max(p["lb"] - 0.05 for p in P if p["lb"] is not None and p["lb"] - 0.05 > 1e-9)],
                credit_count={f"{t:g}": sum(1 for p in P if p["lb"] is not None and p["lb"] - 0.05 > t + 1e-9)
                              for t in TAU_EXT})
            d["post_old_positive_but_committed"] = sum(1 for p in P if p["old_lb"] > 1e-9 and p["committed_ub"])
            d["old_lb_positive"] = sum(1 for p in P if p["old_lb"] > 1e-9)
            d["post_lower_than_old"] = sum(1 for p in P if p["lb"] is not None and p["lb"] < p["old_lb"] - 1e-9)
            d["post_le_old_ub_check"] = all(p["ub"] is None or p["ub"] <= p["old"] + 1e-9 for p in P)
            d["tail_ok_all"] = all(p["tail_ok"] for p in P)
            d["dual_checks"] = sum(1 for p in P if p["dual"] is not None)
            d["dual_ok_all"] = all(p["dual"]["ok"] for p in P if p["dual"] is not None)
            d["lp_failures"] = sum(p["lpf"] for p in P)
            bym = {}
            for p in P:
                m = p["key"][1]
                bym.setdefault(m, [0, 0])
                bym[m][0] += p["committed_ub"]; bym[m][1] += 1
            d["committed_by_monitor"] = bym
            bys = {}
            for p in P:
                s = p["key"][2]
                bys.setdefault(s, [0, 0]); bys[s][0] += p["committed_ub"]; bys[s][1] += 1
            d["committed_by_harm_signal"] = bys
            d["rows"] = [dict(p, key=list(p["key"])) for p in P]
        out[eps] = d
    blk = json.load(open(os.path.join(RES, "e4_latency_block.json")))["summary"]
    out["latency_block"] = blk
    json.dump(out, open(os.path.join(RES, "r1_summary.json"), "w"), indent=1)
    if load("e7_postmit_eps0.json") is not None:
        open(os.path.join(RES, "tab_lfc_postmit.tex"), "w").write(tex_postmit())
        print("wrote tab_lfc_postmit.tex")
    for eps in EPS_FILES:
        print(eps, {k: v for k, v in out[eps].items() if k != "rows"})


if __name__ == "__main__":
    main()
