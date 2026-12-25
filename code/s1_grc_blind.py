#!/usr/bin/env python3
"""Blindness witnesses replayed on the rate-limited (GRC) plant.

For every class that is blind on the linear plant (results/e3_slack.json, eps = 0,
all three ramp settings), this script re-solves the blindness LP of slack.Slack
(attack silent on samples 0..T and harmful at sample T) and replays its witness on
the nonlinear plant with the generation-rate constraint, using sim_nl of
r2_grc_committed.py (explicit Euler, 1 ms, monitor and harm sampled every 0.05 s).

Witness horizons T: the linear time to harm T_hit (e2_lfc_ramp.json, eps 0) and
the 30 s horizon of the original blindness check.  Silence margins eta in
{0, 0.1}: the LP requires |m_k| <= (1 - eta) theta_m, so that the witness does
not sit exactly at the threshold.

A class counts as blind on the GRC plant if some replayed witness reaches harm
at a sample at which the monitor has not yet violated (t_harm < t_viol or no
violation).  This is an achieved side only: a class without such a witness is
NOT shown to be non-blind on the GRC plant.

Output: results/s1_grc_blind.json.  Runtime: minutes, one process.
Usage: python3 s1_grc_blind.py
"""
import json
import os
import time

import numpy as np

import grc
import lfc
import time_to_harm as tth
from r2_grc_committed import sim_nl
from run_e3_slack import DT, MONITORS, l1
from slack import Slack

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
T_LONG = 600          # 30 s, the horizon of the original blindness check
ETAS = [0.0, 0.1]
N_AFTER = 40          # samples simulated after the harm sample


def fnum(x):
    return None if x in (None, "None") else float(x)


def main():
    t0 = time.time()
    p = dict(lfc.P, Ki=0.2)
    src = json.load(open(os.path.join(RES, "e3_slack.json")))["rows"]
    blind_rows = [r for r in src if str(r.get("blind")) == "True"]
    out = []
    for r in blind_rows:
        ch, sig, th = r["channel"], r["signal"], float(r["theta"])
        rho, ramp = float(r["rho"]), fnum(r["ramp"])
        mon = next(m for m in MONITORS if m[2] == r["monitor"])
        msig, mth = mon[0], mon[1]
        T1 = l1(ch, sig, th, rho, ramp)
        Ad, Ed, _, _ = lfc.discrete(DT, ch, p)
        n_max = T_LONG + 1
        lm, dm = lfc.functional(msig, p, ch)
        lh, dh = lfc.functional(sig, p, ch)
        gm = tth.impulse(Ad, Ed, lm, n_max)
        gh = tth.impulse(Ad, Ed, lh, n_max)
        step = None if ramp is None else ramp * DT
        row = dict(channel=ch, monitor=r["monitor"], signal=sig, theta=th, rho=rho, ramp=ramp,
                   T_hit_lin=T1, witnesses=[])
        Ts = sorted({int(round(T1 / DT)), T_LONG})
        for eta in ETAS:
            S = Slack(gh, dh, gm, dm, th, (1.0 - eta) * mth, rho, step, DT, n_max)
            for T in Ts:
                ok, a = S.blind(T)
                w = dict(eta=eta, T=T, lin_blind=bool(ok))
                if ok and a is not None:
                    a = np.asarray(a)[:T + 1]
                    tv, th_, pk = sim_nl(ch, a, msig, mth, sig, th, grc.G_GRC, n_after=N_AFTER)
                    w["grc"] = dict(t_viol=tv, t_harm=th_, peak=round(pk, 4))
                    w["grc_blind"] = bool(th_ is not None and (tv is None or tv > th_ + 1e-9))
                    tv0, th0, pk0 = sim_nl(ch, a, msig, mth, sig, th, np.inf, n_after=N_AFTER)
                    w["lin_euler"] = dict(t_viol=tv0, t_harm=th0, peak=round(pk0, 4))
                    w["lin_euler_blind"] = bool(th0 is not None and (tv0 is None or tv0 > th0 + 1e-9))
                row["witnesses"].append(w)
        row["grc_blind"] = any(w.get("grc_blind") for w in row["witnesses"])
        row["lin_euler_blind"] = any(w.get("lin_euler_blind") for w in row["witnesses"])
        out.append(row)
        print(f"[{time.time() - t0:5.0f}s] {ch:4} {r['monitor']:18} {sig}>={th:<4} rho={rho} ramp={ramp}: "
              f"grc_blind={row['grc_blind']} lin_euler_blind={row['lin_euler_blind']}", flush=True)

    def cnt(rows, f):
        return sum(1 for x in rows if f(x))
    unl = [x for x in out if x["ramp"] is None]
    summ = dict(
        n_blind_lin=len(out), n_blind_lin_unlimited=len(unl),
        n_grc_blind=cnt(out, lambda x: x["grc_blind"]),
        n_grc_blind_unlimited=cnt(unl, lambda x: x["grc_blind"]),
        n_lin_euler_blind=cnt(out, lambda x: x["lin_euler_blind"]),
        by_signal={s: [cnt([x for x in out if x["signal"] == s], lambda x: x["grc_blind"]),
                       cnt(out, lambda x, s=s: x["signal"] == s)] for s in sorted({x["signal"] for x in out})},
        by_channel={c: [cnt([x for x in out if x["channel"] == c], lambda x: x["grc_blind"]),
                        cnt(out, lambda x, c=c: x["channel"] == c)] for c in ("agc", "load")},
        grc_blind_classes=[[x["channel"], x["monitor"], x["signal"], x["theta"], x["rho"], x["ramp"]]
                           for x in out if x["grc_blind"]],
    )
    meta = dict(script="code/s1_grc_blind.py", date="2026-11-16", g_grc=grc.G_GRC, dt=DT, dt_sim=0.001,
                T_long_samples=T_LONG, etas=ETAS, eps=0.0, wall_s=round(time.time() - t0, 1),
                note=__doc__)
    json.dump(dict(meta=meta, summary=summ, rows=out), open(os.path.join(RES, "s1_grc_blind.json"), "w"),
              indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
