#!/usr/bin/env python3
"""Sensitivity analyses: counts and Table tab:s2-sens. Seconds.

Inputs : results/r1_summary.json (primary, eps = 0, unlimited ramp), results/e3_slack.json,
         results/s2_rocof_window.json (code/s2_rocof_window.py),
         results/s2_ramp_hold_post.json (code/s2_ramp_hold_post.py).
Output : results/s2_summary.json, results/tab_s2_sensitivity.tex

Credit at tau' (as in summarize_r1.py): not blind, not committed and lower bound on the slack
under disconnection (before subtracting tau) > tau'.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
TAUS = [0.0, 0.1, 0.5, 1.0, 2.0]
DT = 0.05


def load(f):
    p = os.path.join(RES, f)
    return json.load(open(p)) if os.path.exists(p) else None


def credit(lbs):
    return {f"{t:g}": sum(1 for x in lbs if x is not None and x > t + 1e-9) for t in TAUS}


def main():
    r1 = load("r1_summary.json")["0"]
    E = load("e3_slack.json")["rows"]
    prim_rows = r1["rows"]                   # 66 non-blind, unlimited ramp, eps 0
    out = {}
    out["primary"] = dict(harmful=r1["harmful"], blind=r1["blind"], nonblind=r1["nonblind"],
                          committed_witness=r1["post_committed_witness"], committed_lb=r1["post_committed_lb"],
                          credit=r1["post_credit_count"])
    # ---------------- C1: windowed ROCOF ----------------
    W = load("s2_rocof_window.json")
    if W is not None:
        rows = W["rows"]
        nonroc = [p for p in prim_rows if p["key"][2] != "rocof1"]
        blind_nonroc = sum(1 for r in E if r["ramp"] is None and r.get("T_hit_L1") is not None
                           and r["blind"] and r["signal"] != "rocof1")
        blind_roc_inst = sum(1 for r in E if r["ramp"] is None and r.get("T_hit_L1") is not None
                             and r["blind"] and r["signal"] == "rocof1")
        harm_roc_inst = sum(1 for r in E if r["ramp"] is None and r.get("T_hit_L1") is not None
                            and r["signal"] == "rocof1")
        out["rocof_inst"] = dict(harmful=harm_roc_inst, blind=blind_roc_inst,
                                 nonblind=harm_roc_inst - blind_roc_inst,
                                 committed=sum(1 for p in prim_rows if p["key"][2] == "rocof1" and p["committed_ub"]),
                                 credit=credit([p["lb"] if not p["committed_ub"] else None
                                                for p in prim_rows if p["key"][2] == "rocof1"]))
        for w in W["meta"]["windows_s"]:
            R = [r for r in rows if r["window_s"] == w]
            harm = [r for r in R if r["verdict"] != "harmless"]
            bl = [r for r in harm if r["verdict"] == "blind"]
            nb = [r for r in harm if r["verdict"] != "blind"]
            com_w = [r for r in nb if r.get("committed_ub")]
            com_l = [r for r in nb if r.get("committed_lb")]
            lbs = [r.get("sigma_post_lb") if not r.get("committed_ub") else None for r in nb]
            thit = [t["T_hit"] for t in W["thit"] if t["window_s"] == w]
            d = dict(rocof_rows=len(R), harmful=len(harm), blind=len(bl), nonblind=len(nb),
                     committed_witness=len(com_w), committed_lb=len(com_l),
                     not_blind_certified=sum(1 for r in nb if r.get("not_blind_certified")),
                     credit=credit(lbs),
                     thit_range=[min(x for x in thit if x is not None), max(x for x in thit if x is not None)]
                     if any(x is not None for x in thit) else None,
                     thit_load_range=[min(t["T_hit"] for t in W["thit"] if t["window_s"] == w and t["channel"] == "load" and t["T_hit"] is not None),
                                      max(t["T_hit"] for t in W["thit"] if t["window_s"] == w and t["channel"] == "load" and t["T_hit"] is not None)]
                     if any(t["T_hit"] is not None for t in W["thit"] if t["window_s"] == w and t["channel"] == "load") else None,
                     n_thit_instantaneous=sum(1 for x in thit if x is not None and x <= 0.0),
                     tight=sum(1 for r in nb if r.get("g_post_lb") is not None and r.get("g_post_lb") == r.get("g_post_ub")),
                     dual_ok_all=all(r["lb_dual_check"]["ok"] for r in nb if r.get("lb_dual_check")),
                     tail_ok_all=all(r.get("tail_ok", True) for r in nb),
                     lp_failures=sum(r.get("lp_failures", 0) for r in R),
                     blind_by_monitor={}, wall_s=sum(r["wall_s"] for r in R))
            for r in bl:
                d["blind_by_monitor"][r["monitor"]] = d["blind_by_monitor"].get(r["monitor"], 0) + 1
            # whole primary set with the ROCOF rows replaced
            tot_blind = blind_nonroc + len(bl)
            tot_harm = (r1["harmful"] - harm_roc_inst) + len(harm)
            tot_com_w = sum(1 for p in nonroc if p["committed_ub"]) + len(com_w)
            tot_com_l = sum(1 for p in nonroc if p["committed_lb"]) + len(com_l)
            lbs_all = [p["lb"] if not p["committed_ub"] else None for p in nonroc] + lbs
            d["total"] = dict(harmful=tot_harm, blind=tot_blind, nonblind=tot_harm - tot_blind,
                              committed_witness=tot_com_w, committed_lb=tot_com_l, credit=credit(lbs_all))
            d["of_28_rocof_blind_still_blind"] = len(bl)
            d["rocof_inst_blind_now_nonblind"] = sum(
                1 for r in nb if any(e["ramp"] is None and e["signal"] == "rocof1" and e["blind"]
                                     and e["channel"] == r["channel"] and e["monitor"] == r["monitor"]
                                     and e["theta"] == r["theta"] and e["rho"] == r["rho"] for e in E))
            out[f"rocof_window_{w:g}"] = d
    # ---------------- C2: ramp limits and holds ----------------
    H = load("s2_ramp_hold_post.json")
    if H is not None:
        rows = H["rows"]
        for rp in H["meta"]["ramps"]:
            R = [r for r in rows if r["part"] == "R" and r["param"] == rp]
            harm_all = [e for e in E if e["ramp"] == rp and e.get("T_hit_L1") is not None]
            blind = sum(1 for e in harm_all if e["blind"])
            lbs = [r["sigma_post_lb"] if not r["committed_ub"] else None for r in R]
            eff = [e.get("slack_lb") for e in harm_all if not e["blind"]]
            out[f"ramp_{rp:g}"] = dict(
                harmful=len(harm_all), blind=blind, nonblind=len(R),
                committed_witness=sum(r["committed_ub"] for r in R), committed_lb=sum(r["committed_lb"] for r in R),
                credit=credit(lbs), credit_eff_mitigation=credit(eff),
                lb_floor_count=sum(r["sigma_post_lb_is_floor"] for r in R),
                tight=sum(1 for r in R if r["g_post_ub"] is not None and r["g_post_lb"] == r["g_post_ub"]),
                lb_range_positive=[min(x for x in lbs if x and x > 1e-9), max(x for x in lbs if x and x > 1e-9)]
                if any(x and x > 1e-9 for x in lbs) else None,
                dual_ok_all=all(r["lb_dual_ok_all"] for r in R), tail_ok_all=all(r["tail_ok"] for r in R),
                lp_failures=sum(r["lp_failures"] for r in R), wall_s=sum(r["wall_s"] for r in R),
                by_channel={ch: dict(n=sum(1 for r in R if r["channel"] == ch),
                                     committed=sum(1 for r in R if r["channel"] == ch and r["committed_ub"]),
                                     credit0=sum(1 for r in R if r["channel"] == ch and not r["committed_ub"]
                                                 and r["sigma_post_lb"] is not None and r["sigma_post_lb"] > 1e-9))
                            for ch in ("agc", "load")})
        # primary AGC-only reference
        agc_harm = [e for e in E if e["ramp"] is None and e["channel"] == "agc" and e.get("T_hit_L1") is not None]
        agc_p = [p for p in prim_rows if p["key"][0] == "agc"]
        out["primary_agc"] = dict(harmful=len(agc_harm), blind=sum(1 for e in agc_harm if e["blind"]),
                                  nonblind=len(agc_p), committed_witness=sum(p["committed_ub"] for p in agc_p),
                                  committed_lb=sum(p["committed_lb"] for p in agc_p),
                                  credit=credit([p["lb"] if not p["committed_ub"] else None for p in agc_p]))
        lbu = {tuple(p["key"]): p for p in agc_p}
        for hs in H["meta"]["holds_s"]:
            R = [r for r in rows if r["part"] == "H" and r["param"] == hs]
            bw = [r for r in R if r["blind_hold_witness"]]
            nb = [r for r in R if not r["blind_hold_witness"]]
            com = [r for r in nb if r.get("committed_ub")]
            # credit lower count: unlimited-ramp lower bound (sound, held attacks are a subset);
            # only for classes not blind under unlimited ramp (otherwise no certificate)
            lo = credit([lbu[(r["channel"], r["monitor"], r["signal"], r["theta"], r["rho"])]["lb"]
                         if not r["blind_unlimited"] and not r.get("committed_ub") else None for r in nb])
            # credit upper count: not blind by witness, not committed by witness, achieved upper bound > tau'
            up = {f"{t:g}": sum(1 for r in nb if not r.get("committed_ub")
                               and (r.get("sigma_post_ub") is None or r["sigma_post_ub"] > t + 1e-9)) for t in TAUS}
            out[f"hold_{hs:g}"] = dict(
                harmful_unlimited=len(R), blind_witness=len(bw),
                blind_unlimited_no_hold_witness=sum(1 for r in nb if r["blind_unlimited"]),
                not_blind_witness=len(nb), committed_witness=len(com),
                committed_witness_among_unlimited_committed=sum(
                    1 for r in com if not r["blind_unlimited"] and lbu[(r["channel"], r["monitor"], r["signal"], r["theta"], r["rho"])]["committed_ub"]),
                unlimited_committed_not_committed_held=sum(
                    1 for r in nb if not r["blind_unlimited"] and not r.get("committed_ub")
                    and lbu[(r["channel"], r["monitor"], r["signal"], r["theta"], r["rho"])]["committed_ub"]),
                credit_lower=lo, credit_upper=up,
                lp_failures=sum(r["lp_failures"] for r in R), wall_s=sum(r["wall_s"] for r in R))
    out["meta"] = dict(script="code/s2_summarize.py", date="2026-11-16", taus=TAUS)
    json.dump(out, open(os.path.join(RES, "s2_summary.json"), "w"), indent=1)
    open(os.path.join(RES, "tab_s2_sensitivity.tex"), "w").write(tex(out))
    for k, v in out.items():
        print(k, json.dumps(v)[:600])


def tex(o):
    def cr(c):
        return " & ".join(str(c[f"{t:g}"]) for t in TAUS)

    L = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.1}",
         r"\caption{Sensitivity of the verdicts under isolation to three modelling choices (linear "
         r"load-frequency plant, $\varepsilon=0$). Harm.: harmful scenarios; Irr.: irrecoverable (simulated "
         r"witness); sufficient: scenarios whose lower bound on $\Biso$ exceeds $\tauext$. "
         r"ROCOF windows are $W\Delta t$ long. Held rows give a range.}",
         r"\label{tab:s2-sens}",
         r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r" & & & & \multicolumn{5}{c@{}}{\textbf{Sufficient at $\boldsymbol{\tauext}$ (s)}} \\",
         r"\cmidrule(l){5-9}",
         r"\textbf{Analysis} & \textbf{Harm.} & \textbf{Blind} & \textbf{Irr.} & "
         + " & ".join(r"\multicolumn{1}{r%s}{\textbf{%s}}" % ("@{}" if t == "2" else "", t) for t in ("0", "0.1", "0.5", "1", "2")) + r" \\",
         r"\midrule", r"\rowcolor{tabhead}\multicolumn{9}{@{}l@{}}{\emph{Both channels}} \\"]
    p = o["primary"]
    L.append(rf"Unlimited ramp (primary) & {p['harmful']} & {p['blind']} & {p['committed_witness']} & {cr(p['credit'])} \\")
    for w in (0.5, 0.1):
        k = f"rocof_window_{w:g}"
        if k in o:
            t = o[k]["total"]
            L.append(rf"ROCOF window {w:g}\,s & {t['harmful']} & {t['blind']} & {t['committed_witness']} & {cr(t['credit'])} \\")
    for rp in (0.2, 0.05):
        k = f"ramp_{rp:g}"
        if k in o:
            t = o[k]
            L.append(rf"Ramp limit {rp:g}\,pu/s & {t['harmful']} & {t['blind']} & {t['committed_witness']} & {cr(t['credit'])} \\")
    if "primary_agc" in o:
        L += [r"\addlinespace[2pt]", r"\rowcolor{tabhead}\multicolumn{9}{@{}l@{}}{\emph{Setpoint channel only}} \\"]
        p = o["primary_agc"]
        L.append(rf"Unlimited ramp & {p['harmful']} & {p['blind']} & {p['committed_witness']} & {cr(p['credit'])} \\")
        for hs in (2.0, 4.0):
            k = f"hold_{hs:g}"
            if k in o:
                t = o[k]
                rng = " & ".join(
                    (str(t['credit_lower'][f'{x:g}']) if t['credit_lower'][f'{x:g}'] == t['credit_upper'][f'{x:g}']
                     else f"{t['credit_lower'][f'{x:g}']}--{t['credit_upper'][f'{x:g}']}") for x in TAUS)
                L.append(rf"Held for {hs:g}\,s & {t['harmful_unlimited']} & {t['blind_witness']} & {t['committed_witness']} & {rng} \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
