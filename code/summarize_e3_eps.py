#!/usr/bin/env python3
"""Summary numbers for the eps = 0.005 slack result (Sec. 7.2-7.4).

Reads (read-only): results/e3_slack.json (eps = 0), results/e3_slack_eps005.json,
results/e4_latency_risk.json, results/e4_latency_risk_eps005.json.
Writes: results/e3_eps_summary.json.  Scope: unlimited attack ramp (the rows of the eps file).
"""
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
DT = 0.05
TAUS = (0.0, 0.1, 0.5)


def key(r):
    return (r["channel"], r["monitor"], r["signal"], r["theta"], r["rho"], r["ramp"])


def load(name):
    return json.load(open(os.path.join(RES, name)))


def counts(rows):
    harm = [r for r in rows if r["T_hit_L1"] is not None]
    fin = [r for r in harm if not r["blind"]]
    out = dict(harmful=len(harm), blind=sum(r["blind"] for r in harm), non_blind=len(fin))
    out["blind_by_signal"] = {}
    for sig in sorted({r["signal"] for r in harm}):
        h = [r for r in harm if r["signal"] == sig]
        out["blind_by_signal"][sig] = f"{sum(r['blind'] for r in h)} of {len(h)}"
    # sigma_c = slack_lb - tau <= 0  (bound = 1), and with a one-sample allowance
    out["sigma_le_0"] = {f"{t:g}": sum(1 for r in fin if r["slack_lb"] - t <= 1e-9) for t in TAUS}
    out["sigma_le_0_one_sample"] = {f"{t:g}": sum(1 for r in fin if r["slack_lb"] - DT - t <= 1e-9)
                                    for t in TAUS}
    return out


def max_cp(risk, pos_only=True):
    """Largest CP95 upper bound over time-point-closing configurations for sigma > 0."""
    m = 0.0
    for r in risk["rows"]:
        for cfg, per in r.get("by_config", {}).items():
            if "_nt_" in cfg:
                continue
            for t, v in per.items():
                if v["sigma"] is not None and v["sigma"] > 1e-9:
                    m = max(m, v["cp95_upper"])
    return m


def main():
    E1 = load("e3_slack_eps005.json")
    rows1 = E1["rows"]
    keys = {key(r) for r in rows1}
    rows0 = [r for r in load("e3_slack.json")["rows"] if key(r) in keys]
    m0 = {key(r): r for r in rows0}
    both = [(m0[key(r)], r) for r in rows1
            if m0[key(r)]["T_hit_L1"] is not None and r["T_hit_L1"] is not None
            and not m0[key(r)]["blind"] and not r["blind"]]
    d = [round(o["slack_lb"] - n["slack_lb"], 6) for o, n in both]
    dT = [round(o["T_hit_L1"] - n["T_hit_L1"], 6) for o, n in both]
    harm_both = [(m0[key(r)], r) for r in rows1
                 if m0[key(r)]["T_hit_L1"] is not None and r["T_hit_L1"] is not None]
    thit_dec = [round(o["T_hit_L1"] - n["T_hit_L1"], 6) for o, n in harm_both]
    lp = dict(run_max_vars=max(r["lp_stats_run"]["max_vars"] for r in rows1 if r.get("lp_stats_run")),
              run_max_rows=max(r["lp_stats_run"]["max_rows"] for r in rows1 if r.get("lp_stats_run")),
              certify_max_vars=max(r["lp_stats_certify"]["max_vars"] for r in rows1
                                   if r.get("lp_stats_certify")),
              certify_max_rows=max(r["lp_stats_certify"]["max_rows"] for r in rows1
                                   if r.get("lp_stats_certify")))
    out = dict(
        meta=dict(script="code/summarize_e3_eps.py", scope="unlimited attack ramp, 112 rows",
                  eps0="results/e3_slack.json", eps005="results/e3_slack_eps005.json"),
        eps0=counts(rows0), eps005=counts(rows1),
        non_blind_both=len(both),
        slack_lb_decrease=dict(n_lower=sum(x > 1e-9 for x in d), n_equal=sum(abs(x) <= 1e-9 for x in d),
                               n_higher=sum(x < -1e-9 for x in d), max=max(d),
                               median_of_lower=st.median([x for x in d if x > 1e-9]) if any(x > 1e-9 for x in d) else 0),
        T_hit_decrease_non_blind_both=dict(n_lower=sum(x > 1e-9 for x in dT), max=max(dT)),
        T_hit_decrease_harmful_both=dict(n=len(harm_both), n_lower=sum(x > 1e-9 for x in thit_dec),
                                         n_higher=sum(x < -1e-9 for x in thit_dec), max=max(thit_dec)),
        max_cp95_sigma_pos=dict(eps0=max_cp(load("e4_latency_risk.json")),
                                eps005=max_cp(load("e4_latency_risk_eps005.json"))),
        lp_size_eps005=lp,
    )
    json.dump(out, open(os.path.join(RES, "e3_eps_summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
