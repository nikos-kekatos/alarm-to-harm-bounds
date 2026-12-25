#!/usr/bin/env python3
"""Compare the evidence-to-harm slack at eps = 0 (results/e3_slack.json) with
eps = 0.005 (results/e3_slack_eps005.json) on the rows present in both
(unlimited attack ramp).  Writes results/e3_eps_compare.json.  Read-only on inputs.
"""
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def key(r):
    return (r["channel"], r["monitor"], r["signal"], r["theta"], r["rho"], r["ramp"])


def summary(rows):
    harm = [r for r in rows if r["T_hit_L1"] is not None]
    blind = [r for r in harm if r["blind"]]
    fin = [r for r in harm if not r["blind"]]
    cert = [r for r in fin if r.get("not_blind_certified")]
    tight = [r for r in cert if r.get("slack_lb") is not None and abs(r["slack_lb"] - r["slack"]) < 1e-9]
    ratios = [r["T_hit_L1"] / r["slack_lb"] for r in fin if r.get("slack_lb")]
    return dict(rows=len(rows), harmful=len(harm), blind=len(blind), non_blind=len(fin),
                certified_not_blind=len(cert), tight=len(tight),
                rows_with_slack_lb=sum(1 for r in fin if r.get("slack_lb") is not None),
                zero_slack_lb=sum(1 for r in fin if r.get("slack_lb") == 0),
                T_hit_range=[min(r["T_hit_L1"] for r in harm), max(r["T_hit_L1"] for r in harm)] if harm else None,
                slack_lb_range=[min(r["slack_lb"] for r in fin if r.get("slack_lb") is not None),
                                max(r["slack_lb"] for r in fin if r.get("slack_lb") is not None)]
                if any(r.get("slack_lb") is not None for r in fin) else None,
                median_Thit_over_slack_lb=st.median(ratios) if ratios else None,
                n_ratio=len(ratios),
                rocof_blind=f"{sum(1 for r in blind if r['signal'] == 'rocof1')} of "
                            f"{sum(1 for r in harm if r['signal'] == 'rocof1')}",
                lp_failures=sum(r.get("lp_failures", 0) + r.get("certify_lp_failures", 0) for r in rows))


def main():
    E0 = json.load(open(os.path.join(RES, "e3_slack.json")))["rows"]
    E1 = json.load(open(os.path.join(RES, "e3_slack_eps005.json")))
    rows1 = E1["rows"]
    keys = {key(r) for r in rows1}
    rows0 = [r for r in E0 if key(r) in keys]
    m0 = {key(r): r for r in rows0}
    changes = []
    for r in rows1:
        o = m0[key(r)]
        if (o["T_hit_L1"], o["blind"], o.get("slack_lb"), o.get("slack")) != \
                (r["T_hit_L1"], r["blind"], r.get("slack_lb"), r.get("slack")):
            changes.append(dict(channel=r["channel"], monitor=r["monitor"], signal=r["signal"],
                                theta=r["theta"], rho=r["rho"], ramp=r["ramp"],
                                eps0=dict(T_hit=o["T_hit_L1"], blind=o["blind"], slack=o.get("slack"),
                                          slack_lb=o.get("slack_lb")),
                                eps005=dict(T_hit=r["T_hit_L1"], blind=r["blind"], slack=r.get("slack"),
                                            slack_lb=r.get("slack_lb"))))
    # direction checks (adding the noise can only help the attacker)
    viol = []
    for r in rows1:
        o = m0[key(r)]
        if o["T_hit_L1"] is not None and (r["T_hit_L1"] is None or r["T_hit_L1"] > o["T_hit_L1"] + 1e-9):
            viol.append(("T_hit grew", key(r)))
        if o["blind"] and not r["blind"]:
            viol.append(("blind lost", key(r)))
        if (not r["blind"] and not o["blind"] and r.get("slack") is not None and o.get("slack") is not None
                and r["slack"] > o["slack"] + 1e-9):
            viol.append(("slack grew", key(r)))
    out = dict(meta=dict(eps0="results/e3_slack.json", eps005="results/e3_slack_eps005.json",
                         scope=E1["meta"].get("ramps"), script="code/compare_e3_eps.py"),
               eps0=summary(rows0), eps005=summary(rows1),
               newly_blind=[c for c in changes if c["eps005"]["blind"] and not c["eps0"]["blind"]],
               newly_harmful=[c for c in changes if c["eps0"]["T_hit"] is None],
               changed_rows=len(changes), changes=changes,
               monotonicity_violations=[list(map(str, v)) for v in viol])
    json.dump(out, open(os.path.join(RES, "e3_eps_compare.json"), "w"), indent=1)
    print(json.dumps(dict(eps0=out["eps0"], eps005=out["eps005"], changed=len(changes),
                          newly_blind=len(out["newly_blind"]), newly_harmful=len(out["newly_harmful"]),
                          violations=len(viol)), indent=1))


if __name__ == "__main__":
    main()
