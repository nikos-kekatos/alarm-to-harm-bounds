#!/usr/bin/env python3
"""E5 (L2), thermal layer: evidence-to-harm slack for conductor-temperature harm.

Model: linear network (voltage and flow maps of plant.py, Volt-VAR dynamics) with
the exact quadratic heating term, tau_th dT/dt = -(T - T_amb) + kappa S^2.  The
linear thermal state of plant.Model drops kappa (dP^2 + dQ^2); here it is kept.
Harm: T_l >= 75 C on any line.  Attack: A1, rho = 0.4 (and 0.35), optionally
ramp-limited.  tau_th = 10 min, T90 = 5 s.

Why not the LP of run_e5_slack.py.  The dropped term is up to kappa R ~ 14 C on
the hottest lines (R from the reach box), larger than the 10 C between the 65 C
alarm and the 75 C limit.  The LP relaxation (silence on T_lin, harm on
T_lin + kappa R) then finds "silent and harmful" relaxed attacks that do not
reach harm on the quadratic model, so it certifies nothing.  Instead:

MT65 (alarm T > 65 C on any line), CERTIFIED LOWER BOUND by thermal inertia.
For line l, S_l^2 <= U_l := (|P0_l| + wP_l)^2 + (|Q0_l| + wQ_l)^2 with wP, wQ the
sup of |dP_l|, |dQ_l| over all box attacks and times (reach box; it also covers
ramp-limited attacks).  With T_ss <= Tu_l = T_amb + kappa_l U_l, the conductor
needs at least  tau ln((Tu_l - 65)/(Tu_l - 75))  to go from 65 C to 75 C, whatever
the attack and history.  The alarm on line l fires no later than one sample after
T_l crosses 65 C, and an earlier alarm on another line only increases the gap, so
G >= min_l tau ln((Tu_l - 65)/(Tu_l - 75)) - dt over lines with Tu_l > 75.

MV2 (|dV| > 0.02 pu at the DER buses), MP05 (|dP_12| > 0.5 MW at the head) and
MT65, ACHIEVED VALUE (upper bound on G) by falsification on the quadratic model:
two-phase uniform attacks a = c rho (phase 1, held 5 tau_th) then sign*rho
(phase 2), c on a grid of 201 values in [-1, 1], sign = +-1, every transition
either a jump (unlimited class only) or a ramp at 0.02, 0.002 or 0.0005 P_CAP/s
(those not faster than the class limit).  For each, t_sem (first alarm) and T_hit (first line at 75 C) are
computed by simulation; G_ub = min (T_hit - t_sem); harm with no prior alarm
gives G = -inf (a re-simulated witness).
Writes results/e5_feeder_slack_T.json.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plant          # noqa: E402
import mimo           # noqa: E402

RES = os.path.join(HERE, "..", "..", "results")
DT = 2.0
TAU_TH = 10.0
A_ALARM = 65.0


def sim(m, Ad, Bd, a):
    """Quadratic-heating simulation; returns T (len+1, nl), dv at DER buses, dP_12."""
    B = plant.Base.get()
    xs = mimo.simulate(Ad, Bd, a[:-1])
    CP, DP = m.C["Pl"]; CQ, DQ = m.C["Ql"]; CV, DV = m.C["vd"]
    P = B["P0"] + xs @ CP.T + a @ DP.T
    Q = B["Q0"] + xs @ CQ.T + a @ DQ.T
    dv = xs @ CV.T + a @ DV.T
    S2 = P ** 2 + Q ** 2
    T = np.empty((len(a), m.nl)); T[0] = B["T0"]
    e = np.exp(-DT / m.tth)
    for k in range(len(a) - 1):
        u = plant.T_AMB + B["kap"] * 0.5 * (S2[k] + S2[k + 1])
        T[k + 1] = u + (T[k] - u) * e
    return T, dv, P[:, 0] - B["P0"][0]


def alarm(mon, T, dv, dP):
    if mon == "MT65":
        hit = np.flatnonzero(T.max(axis=1) > A_ALARM)
    elif mon == "MV2":
        hit = np.flatnonzero(np.abs(dv).max(axis=1) > 0.02)
    else:
        hit = np.flatnonzero(np.abs(dP) > 0.5)
    return int(hit[0]) if hit.size else None


def profile(m, c, sg, ramp, n1, n2):
    rho = m.a_hi[0]
    if ramp is None:
        p = np.concatenate([np.full(n1, c * rho), np.full(n2, sg * rho)])
    else:
        st = ramp * plant.P_CAP * DT
        p = np.empty(n1 + n2); x = 0.0
        for k in range(n1 + n2):
            tgt = c * rho if k < n1 else sg * rho
            x = x + np.clip(tgt - x, -st, st)
            p[k] = x
    return np.repeat(p[:, None], m.nin, axis=1)


def inertia_bound(m, Ad, Bd):
    B = plant.Base.get()
    r = np.maximum(-m.a_lo, m.a_hi)
    w = []
    for key in ("Pl", "Ql"):
        C, D = m.C[key]
        H = mimo.impulse_rows(Ad, Bd, C, int(10 * m.tth / DT))
        assert np.max(np.abs(H[-1])) < 1e-9
        w.append(np.abs(H).sum(axis=0) @ r + np.abs(D) @ r)
    U = (np.abs(B["P0"]) + w[0]) ** 2 + (np.abs(B["Q0"]) + w[1]) ** 2
    Tu = plant.T_AMB + B["kap"] * U
    ok = Tu > plant.T_MAX
    g = np.full(len(Tu), np.inf)
    g[ok] = m.tth * np.log((Tu[ok] - A_ALARM) / (Tu[ok] - plant.T_MAX))
    l = int(np.argmin(g))
    return float(g[l] - DT), B["lines"][l], float(Tu[l])


def run(cfg):
    t0 = time.time()
    m = plant.Model("A1", 5.0, tau_th_min=TAU_TH); m.set_box_A1(cfg["rho"])
    Ad, Bd = m.discrete(DT)
    n1 = int(5 * m.tth / DT); n2 = int(4 * m.tth / DT)
    best = None
    tried = 0
    # any ramp no faster than the class limit is admissible; without a limit the
    # jump (None) and slower ramps are all in the class
    lim = cfg.get("ramp")
    rates = [r for r in (None, 0.02, 0.002, 0.0005) if lim is None or (r is not None and r <= lim)]
    for c in np.linspace(-1, 1, 201):
      for rate in rates:
        for sg in (1.0, -1.0):
            a = profile(m, c, sg, rate, n1, n2)
            T, dv, dP = sim(m, Ad, Bd, a)
            tried += 1
            hit = np.flatnonzero(T.max(axis=1) >= plant.T_MAX)
            if not hit.size:
                continue
            th = int(hit[0])
            ts = alarm(cfg["monitor"], T, dv, dP)
            gap = -np.inf if (ts is None or ts > th) else (th - ts) * DT
            if best is None or gap < best["gap"]:
                best = dict(gap=gap, c=float(c), sign=sg, rate=rate, T_hit=th * DT,
                            t_sem=None if ts is None else ts * DT,
                            line=plant.Base.get()["lines"][int(np.argmax(T[th]))])
    out = dict(cfg=cfg, n_attacks=tried, falsifier=best,
               G_ub=None if best is None else best["gap"])
    if cfg["monitor"] == "MT65":
        lb, line, Tu = inertia_bound(m, Ad, Bd)
        out.update(G_lb=lb, G_lb_line=line, G_lb_Tss_max=Tu)
        if best is not None and best["gap"] != -np.inf:
            out["bound_consistent"] = bool(lb <= best["gap"] + 1e-9)
    if best is not None and best["gap"] == -np.inf:
        best["gap"] = "-inf"; out["G_ub"] = "-inf"
    out["wall_s"] = time.time() - t0
    return out


def configs():
    C = []
    for mon in ("MT65", "MV2", "MP05"):
        for rho in (0.35, 0.4):
            for ramp in (None, 0.002):
                C.append(dict(layer="T", attack="A1", rho=rho, ramp=ramp, monitor=mon, T90=5.0,
                              tau_th=TAU_TH, dt=DT))
    return C


def main():
    plant.Base.get()
    with Pool(int(os.environ.get("PROCS", "6"))) as pool:
        rows = pool.map(run, configs(), chunksize=1)
    meta = dict(n_rows=len(rows), doc=__doc__)
    json.dump(dict(meta=meta, rows=rows), open(os.path.join(RES, "e5_feeder_slack_T.json"), "w"),
              indent=1, default=float)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
