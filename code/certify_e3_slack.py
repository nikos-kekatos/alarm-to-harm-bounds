#!/usr/bin/env python3
"""Certify E3: lower bound on the slack and the 'not blind' verdicts.

For every row with a finite slack, compute G_lb with slack.CertifiedSlack: a
relaxed attacker with x0 free in a box B over R_inf (reach_box), a free first
sample and silence required only on a K-sample window; the smallest relaxed
gap is found by a linear scan from 0 (the relaxation is not monotone in the
gap).  G_lb <= G <= G_ub, where G_ub is the gap at the longest silent prefix
evaluated.  Rows reported 'not blind' are certified by the relaxed blind check.
Updates results/e3_slack.json (fields slack_lb, not_blind_certified).
Set RECERTIFY=1 to recompute rows that already have slack_lb.
"""
import json
import os
import time
import lfc
import time_to_harm as tth
import slack as slack_mod
from slack import CertifiedSlack, reach_box
from run_e3_slack import DT, MONITORS

K_S = 30.0
HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "..", "results", "e3_slack.json")


def main():
    D = json.load(open(PATH))
    p = dict(lfc.P, Ki=0.2)
    K = int(K_S / DT)
    boxes = {}
    redo = os.environ.get("RECERTIFY") == "1"
    rows = [r for r in D["rows"] if r.get("T_hit_L1") is not None and (redo or "slack_lb" not in r)]
    print(f"{len(rows)} rows", flush=True)
    t0 = time.time()
    for i, r in enumerate(rows):
        mon = next(m for m in MONITORS if m[2] == r["monitor"])
        gub = None if r["blind"] else int(round(r["slack"] / DT))
        gmax = gub if gub is not None else 0
        Ad, Ed, _, _ = lfc.discrete(DT, r["channel"], p)
        bk = (r["channel"], r["rho"])
        if bk not in boxes:
            boxes[bk] = reach_box(Ad, Ed, r["rho"])
        lm, dm = lfc.functional(mon[0], p, r["channel"])
        lh, dh = lfc.functional(r["signal"], p, r["channel"])
        S = CertifiedSlack(Ad, Ed, lh, dh, lm, dm, r["theta"], mon[1], r["rho"],
                           None if r["ramp"] is None else r["ramp"] * DT, K, max(gmax, 1),
                           boxes[bk])
        nf0 = len(slack_mod.FAILURES)
        if r["blind"]:
            r["not_blind_certified"] = False          # blind has an exact witness
            r["slack_lb"] = None
        else:
            r["not_blind_certified"] = bool(S.not_blind())
            if not r["not_blind_certified"]:
                r["slack_lb"] = None                 # possibly blind beyond 30 s
            else:
                g = S.gap_lb(gmax)
                # the relaxation contains the feasible true case, so g is not None
                r["slack_lb"] = None if g is None else g * DT
        r["certify_lp_failures"] = len(slack_mod.FAILURES) - nf0
        r["certify_window"] = dict(K_s=K_S, x0="box over R_inf", search="linear scan")
        print(f"[{time.time()-t0:5.0f}s] {i+1}/{len(rows)} {r['channel']} {r['monitor']} "
              f"{r['signal']}>={r['theta']} rho={r['rho']} ramp={r['ramp']}: blind={r['blind']} "
              f"not_blind_cert={r['not_blind_certified']} G in [{r['slack_lb']}, {r['slack']}]",
              flush=True)
        if (i + 1) % 10 == 0:
            json.dump(D, open(PATH, "w"), indent=1)
    json.dump(D, open(PATH, "w"), indent=1)
    fin = [r for r in D["rows"] if r.get("T_hit_L1") is not None and not r["blind"]]
    tight = sum(1 for r in fin if r.get("slack_lb") is not None and abs(r["slack_lb"] - r["slack"]) < 1e-9)
    print(f"done. non-blind rows {len(fin)}; certified not blind "
          f"{sum(1 for r in fin if r.get('not_blind_certified'))}; tight brackets {tight}; "
          f"LP failures {sum(r.get('certify_lp_failures', 0) for r in D['rows'])}")


if __name__ == "__main__":
    main()
