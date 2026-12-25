#!/usr/bin/env python3
"""E3-eps: evidence-to-harm slack with background load noise |w_i| <= eps.

Same grid, monitors, prefix lengths and certification window as run_e3_slack.py,
extend_e3_slack.py and certify_e3_slack.py (imported from there), with the noise
model of e2_lfc_ramp.json / e2_lfc_grc.json added as adversarial LP variables
(slack.SlackEps, slack.CertifiedSlackEps).  The eps = 0 files are not touched.

Stages (run in this order; each one updates OUT in place):
  run      blind check + gaps at s in S_GRID_S          (cf. run_e3_slack.py)
  extend   rows still decreasing between 20 and 30 s     (cf. extend_e3_slack.py)
  certify  certified lower bound slack_lb + not-blind    (cf. certify_e3_slack.py)
Rows are processed in parallel (--workers); results are deterministic and
independent of the worker count (each row is a separate set of LPs).

Sanity check (run stage): at s = 0 there is no silence constraint, so the gap
must equal T_hit of e2_lfc_ramp.json at the same eps for every row (counted as
mismatch_s0).

Usage:
  python3 run_e3_slack_eps.py run     --eps 0.005 --out ../results/e3_slack_eps005.json
  python3 run_e3_slack_eps.py extend  --out ../results/e3_slack_eps005.json
  python3 run_e3_slack_eps.py certify --out ../results/e3_slack_eps005.json
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import lfc
import slack as sm
import time_to_harm as tth
from run_e2_lfc import SPECS
from run_e3_slack import DT, S_GRID_S, GAP_MAX_S, RHOS, RAMPS, CHANNELS, MONITORS
from extend_e3_slack import S_EXT_S
from certify_e3_slack import K_S

HERE = os.path.dirname(os.path.abspath(__file__))
P = dict(lfc.P, Ki=0.2)
LIN = json.load(open(os.path.join(HERE, "..", "results", "e2_lfc_ramp.json")))["rows"]


def l1(ch, sig, th, rho, ramp, eps):
    return next(r["T_hit"] for r in LIN if r["channel"] == ch and r["signal"] == sig and
                r["theta"] == th and r["rho"] == rho and r["ramp"] == ramp and r["eps"] == eps)


def build(ch, msig, sig, n_max):
    """Impulse responses of attack and the two noise channels on harm and monitor signals."""
    Ad, Ed, _, _ = lfc.discrete(DT, ch, P)
    lm, dm = lfc.functional(msig, P, ch)
    lh, dh = lfc.functional(sig, P, ch)
    gh, gm = tth.impulse(Ad, Ed, lh, n_max), tth.impulse(Ad, Ed, lm, n_max)
    noise = []
    for nch in sm.NOISE_CHANNELS:
        _, Ew, _, _ = lfc.discrete(DT, nch, P)
        lhw, dhw = lfc.functional(sig, P, nch)
        lmw, dmw = lfc.functional(msig, P, nch)
        noise.append((tth.impulse(Ad, Ew, lhw, n_max), dhw, tth.impulse(Ad, Ew, lmw, n_max), dmw))
    return gh, dh, gm, dm, noise


def _reset():
    sm.LPSTATS.update(max_vars=0, max_rows=0, n_lp=0)
    return len(sm.FAILURES)


# ----------------------------------------------------------------- run stage
def run_row(job):
    ch, msig, mth, mname, sig, th, rho, ramp, eps = job
    T1 = l1(ch, sig, th, rho, ramp, eps)
    row = dict(channel=ch, monitor=mname, mon_signal=msig, theta_m=mth, signal=sig, theta=th,
               rho=rho, ramp=ramp, eps=eps, T_hit_L1=T1)
    if T1 is None:
        row.update(blind=False, gaps=None, slack=None, note="harmless (L1)")
        return row
    t0 = time.time(); nf0 = _reset()
    s_steps = [int(round(x / DT)) for x in S_GRID_S]
    n_max = s_steps[-1] + int(GAP_MAX_S / DT)
    gh, dh, gm, dm, noise = build(ch, msig, sig, n_max)
    S = sm.SlackEps(gh, dh, gm, dm, noise, eps, th, mth, rho,
                    None if ramp is None else ramp * DT, DT, n_max)
    blind, _ = S.blind(s_steps[-1])
    gaps, gmax = {}, int(GAP_MAX_S / DT)
    if not blind:
        for s in s_steps:
            g, _ = S.min_gap(s, gmax)
            gaps[f"{s * DT:g}"] = None if g is None else g * DT
            if g is not None:
                gmax = g
        if gaps["0"] is not None and abs(gaps["0"] - T1) > 1e-9:
            row["mismatch_s0"] = True
    row.update(blind=bool(blind), gaps=gaps or None,
               slack=(None if blind else gaps[f"{s_steps[-1] * DT:g}"]),
               lp_failures=len(sm.FAILURES) - nf0,
               lp_stats_run=dict(sm.LPSTATS), wall_s_run=round(time.time() - t0, 2))
    return row


# -------------------------------------------------------------- extend stage
def extend_row(r):
    mon = next(m for m in MONITORS if m[2] == r["monitor"])
    t0 = time.time(); nf0 = _reset()
    gmax = int(round(r["gaps"]["30"] / DT))
    n_max = int(S_EXT_S[-1] / DT) + gmax + 1
    gh, dh, gm, dm, noise = build(r["channel"], mon[0], r["signal"], n_max)
    S = sm.SlackEps(gh, dh, gm, dm, noise, r["eps"], r["theta"], mon[1], r["rho"],
                    None if r["ramp"] is None else r["ramp"] * DT, DT, n_max)
    prev, plateau = r["gaps"]["30"], False
    for s_sec in S_EXT_S:
        g, _ = S.min_gap(int(round(s_sec / DT)), gmax)
        val = None if g is None else g * DT
        r["gaps"][f"{s_sec:g}"] = val
        if val is not None:
            gmax = g
        if val == prev:
            plateau = True
            break
        prev = val
    r["slack"] = prev if plateau else r["gaps"][f"{s_sec:g}"]
    r["plateau"] = plateau
    r["plateau_checked"] = True
    r["lp_failures"] = r.get("lp_failures", 0) + len(sm.FAILURES) - nf0
    r["lp_stats_extend"] = dict(sm.LPSTATS); r["wall_s_extend"] = round(time.time() - t0, 2)
    return r


# ------------------------------------------------------------- certify stage
_BOX = {}


def box_for(ch, rho, eps):
    k = (ch, rho, eps)
    if k not in _BOX:
        Ad, Ed, _, _ = lfc.discrete(DT, ch, P)
        Ew = [lfc.discrete(DT, nch, P)[1] for nch in sm.NOISE_CHANNELS]
        _BOX[k] = sm.reach_box_eps(Ad, Ed, rho, Ew, eps)
    return _BOX[k]


def certify_row(r):
    mon = next(m for m in MONITORS if m[2] == r["monitor"])
    t0 = time.time(); nf0 = _reset()
    K = int(K_S / DT)
    if not r["blind"] and r["slack"] is None:
        # cannot happen by the prefix argument (gap at s=0 is T_hit <= 60 s); keep it visible
        r.update(not_blind_certified=None, slack_lb=None, certify_note="no finite slack to certify")
        return r
    gub = None if r["blind"] else int(round(r["slack"] / DT))
    gmax = gub if gub is not None else 0
    Ad, Ed, _, _ = lfc.discrete(DT, r["channel"], P)
    Ew = [lfc.discrete(DT, nch, P)[1] for nch in sm.NOISE_CHANNELS]
    lm, dm = lfc.functional(mon[0], P, r["channel"])
    lh, dh = lfc.functional(r["signal"], P, r["channel"])
    dh_w = [lfc.functional(r["signal"], P, nch)[1] for nch in sm.NOISE_CHANNELS]
    dm_w = [lfc.functional(mon[0], P, nch)[1] for nch in sm.NOISE_CHANNELS]
    S = sm.CertifiedSlackEps(Ad, Ed, lh, dh, lm, dm, r["theta"], mon[1], r["rho"],
                             None if r["ramp"] is None else r["ramp"] * DT, K, max(gmax, 1),
                             box_for(r["channel"], r["rho"], r["eps"]), Ew, dh_w, dm_w, r["eps"])
    if r["blind"]:
        r["not_blind_certified"] = False
        r["slack_lb"] = None
    else:
        r["not_blind_certified"] = bool(S.not_blind())
        if not r["not_blind_certified"]:
            r["slack_lb"] = None
        else:
            g = S.gap_lb(gmax)
            r["slack_lb"] = None if g is None else g * DT
    r["certify_lp_failures"] = len(sm.FAILURES) - nf0
    r["certify_window"] = dict(K_s=K_S, x0="box over R_inf of attack + noise", search="linear scan")
    r["lp_stats_certify"] = dict(sm.LPSTATS); r["wall_s_certify"] = round(time.time() - t0, 2)
    return r


def jobs(eps):
    return [(ch, msig, mth, mname, sig, th, rho, ramp, eps)
            for ch in CHANNELS for msig, mth, mname in MONITORS for sig, th in SPECS
            for rho in RHOS for ramp in RAMPS]


def pmap(fn, items, workers, label, partial=None):
    """Map fn over items in parallel; completed rows are appended to `partial`
    (jsonl, with the item index) and reused on restart."""
    t0, out = time.time(), [None] * len(items)
    if partial and os.path.exists(partial):
        for line in open(partial):
            d = json.loads(line)
            out[d["i"]] = d["row"]
    todo = [(fn, i, x) for i, x in enumerate(items) if out[i] is None]
    print(f"{label}: {len(items) - len(todo)} rows reused from {partial}", flush=True)
    pf = open(partial, "a") if partial else None
    with Pool(workers) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(_indexed, todo)):
            out[i] = r
            if pf:
                pf.write(json.dumps(dict(i=i, row=r)) + "\n"); pf.flush()
            print(f"[{time.time()-t0:6.0f}s] {label} {n+1}/{len(items)} {r['channel']} {r['monitor']} "
                  f"{r['signal']}>={r['theta']} rho={r['rho']} ramp={r['ramp']}: blind={r['blind']} "
                  f"slack={r.get('slack')} lb={r.get('slack_lb')}", flush=True)
    return out, time.time() - t0


def _indexed(arg):
    fn, i, x = arg
    return i, fn(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "extend", "certify"])
    ap.add_argument("--eps", type=float, default=0.005)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default=None,
                    help="run stage: comma-separated row indices of the job list (checks)")
    ap.add_argument("--partial", default=None,
                    help="certify stage: partial-results file (default <out>.certify.partial.jsonl)")
    ap.add_argument("--ramps", default="all",
                    help="run stage: 'all' or comma list of ramp limits, 'inf' = unlimited")
    a = ap.parse_args()
    if a.stage == "run":
        J = jobs(a.eps)
        if a.only:
            J = [J[int(i)] for i in a.only.split(",")]
        if a.ramps != "all":
            keep = [None if x == "inf" else float(x) for x in a.ramps.split(",")]
            J = [j for j in J if j[7] in keep]
        rows, wall = pmap(run_row, J, a.workers, "run", a.out + ".run.partial.jsonl")
        meta = dict(dt=DT, s_grid_s=S_GRID_S, gap_max_s=GAP_MAX_S, Ki=0.2, eps=a.eps,
                    ramps=a.ramps,
                    noise="|w_i| <= eps on the load of both areas at every step, adversarial, "
                          "not ramp-limited; equilibrium start (as e2_lfc_ramp.json)",
                    monitors=[m[2] for m in MONITORS],
                    note="slack = alarm-to-harm gap at the largest s, before subtracting tau; "
                         "blind = harm possible with the monitor silent (slack -inf)",
                    script="code/run_e3_slack_eps.py", wall_s=dict(run=round(wall, 1)),
                    workers=a.workers)
        json.dump(dict(meta=meta, rows=rows), open(a.out, "w"), indent=1)
        mism = sum(1 for r in rows if r.get("mismatch_s0"))
        print(f"done run: {len(rows)} rows, wall {wall:.0f}s; s=0 mismatches vs L1: {mism}; "
              f"LP failures {sum(r.get('lp_failures', 0) for r in rows)}")
        return
    D = json.load(open(a.out))
    if a.stage == "extend":
        idx = [i for i, r in enumerate(D["rows"]) if r.get("gaps") and not r.get("plateau_checked")
               and r["gaps"]["20"] != r["gaps"]["30"]]
        print(f"{len(idx)} rows to extend", flush=True)
        res, wall = pmap(extend_row, [D["rows"][i] for i in idx], a.workers, "extend",
                         a.out + ".extend.partial.jsonl")
        for i, r in zip(idx, res):
            D["rows"][i] = r
        for r in D["rows"]:
            if r.get("gaps") and "plateau" not in r:
                r["plateau"] = r["gaps"]["20"] == r["gaps"]["30"]
        D["meta"]["wall_s"]["extend"] = round(wall, 1)
        D["meta"]["extended_rows"] = len(idx)
        json.dump(D, open(a.out, "w"), indent=1)
        print("not plateaued:", sum(1 for r in D["rows"] if r.get("gaps") and not r["plateau"]))
    else:
        idx = [i for i, r in enumerate(D["rows"]) if r.get("T_hit_L1") is not None]
        print(f"{len(idx)} rows to certify", flush=True)
        res, wall = pmap(certify_row, [D["rows"][i] for i in idx], a.workers, "certify",
                         a.partial or a.out + ".certify.partial.jsonl")
        # merge only the certification fields: the certified lower bound does not depend on
        # the extend stage (the scan returns the first relaxed-feasible gap, which is <= the
        # true slack <= any upper bound used as scan limit), so rows certified before the
        # extend stage finished are valid and must not overwrite the extended gaps.
        CERT = ("not_blind_certified", "slack_lb", "certify_lp_failures", "certify_window",
                "lp_stats_certify", "wall_s_certify", "certify_note")
        for i, r in zip(idx, res):
            assert r["blind"] == D["rows"][i]["blind"]
            for f in CERT:
                if f in r:
                    D["rows"][i][f] = r[f]
            if D["rows"][i].get("slack_lb") is not None and D["rows"][i]["slack"] is not None:
                assert D["rows"][i]["slack_lb"] <= D["rows"][i]["slack"] + 1e-9, i
        D["meta"]["wall_s"]["certify"] = round(wall, 1)
        json.dump(D, open(a.out, "w"), indent=1)
        fin = [r for r in D["rows"] if r.get("T_hit_L1") is not None and not r["blind"]]
        tight = sum(1 for r in fin if r.get("slack_lb") is not None
                    and abs(r["slack_lb"] - r["slack"]) < 1e-9)
        print(f"done certify, wall {wall:.0f}s. non-blind rows {len(fin)}; certified not blind "
              f"{sum(1 for r in fin if r.get('not_blind_certified'))}; tight brackets {tight}; "
              f"LP failures {sum(r.get('certify_lp_failures', 0) for r in D['rows'])}")


if __name__ == "__main__":
    main()
