#!/usr/bin/env python3
"""E5 (L2): evidence-to-harm slack G = inf_a (T_hit(a) - t_sem(a)) on the feeder.

Monitors (conjunctive linear silence, sampled at dt):
  MV2, MV3   |v_b - v0_b| <= 0.02 / 0.03 pu at the 13 DER buses (inverter terminal
             voltage, deviation from the pre-attack value)
  MT65       T_l <= 65 C on every line (conductor temperature alarm)
  MP05       |P_12 - P0_12| <= 0.5 MW at the feeder head (substation SCADA)
The hunting monitor (>= 6 reversals in 10 samples) is a counting property; its
silence is not convex.  It is not computed here; run_e5_feeder.py checks the L1
witnesses against it (a silent harmful witness gives G = -inf).

Harm: every reachable half-space of the layer (voltage: V <= V_LO or V >= 1.05 at
any bus; thermal: T >= 75 C on any line).  G = min over half-spaces.

Per (config, monitor):
  1. blind check per half-space at T_B = S_MAX: an attack silent on 0..T_B and
     harmful at T_B (LP); the witness is re-simulated.  Any blind half-space
     gives G = -inf.
  2. else min_gap at s in S_GRID for each half-space (bisection on the gap, LP);
     G_ub = min over half-spaces at the largest s (achieved, witness re-simulated:
     its real t_sem and harm time are recomputed by simulation).
  3. certified: mimo.CertifiedSlack with K = S_MAX samples, box over R_inf:
     G_lb = min over half-spaces of the relaxed gap; not-blind certified if every
     half-space's relaxed silent-and-harmful LP is infeasible.

THERMAL LAYER.  The linear thermal model drops the term kappa (dP^2 + dQ^2) >= 0
of the heating.  The true (linear-flow, quadratic-heating) temperature is
T_lin + rem with 0 <= rem <= kappa_l R_l.  Hence
  * silence of MT65 on the true model implies T_lin <= 65: the linear silence
    constraint is a relaxation (attacker-favourable), and
  * harm on the linear model is relaxed to T_lin + kappa_l R_l >= 75.
Both relaxations make the computed gap a LOWER bound on G of the quadratic model
(certified side).  The upper side re-simulates the witness with the quadratic
heating and reports its achieved gap (t_sem and T_hit both from simulation).
Only the voltage layer is run here (configs()); the thermal layer is in
run_e5_slack_thermal.py, because the relaxation below is too loose there.
Writes results/e5_feeder_slack_v.json.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plant                         # noqa: E402
import mimo                          # noqa: E402
from run_e5_feeder import comp_order   # noqa: E402

RES = os.path.join(HERE, "..", "..", "results")


def build(cfg):
    if cfg["attack"] == "A1":
        m = plant.Model("A1", cfg["T90"], tau_th_min=cfg.get("tau_th", 10.0),
                        thermal=(cfg["layer"] == "T"))
        m.set_box_A1(cfg["rho"])
    else:
        m = plant.Model("A5", cfg["T90"], comp=comp_order()[:cfg["kc"]],
                        tau_th_min=cfg.get("tau_th", 10.0), thermal=(cfg["layer"] == "T"))
        m.set_box_A5()
    return m


def monitor_rows(m, name):
    """List of (c, d, bound): silent iff c x + d a <= bound for every row."""
    B = plant.Base.get()
    rows = []
    if name in ("MV2", "MV3"):
        th = 0.02 if name == "MV2" else 0.03
        C, D = m.C["vd"]
        for i in range(C.shape[0]):
            rows += [(C[i], D[i], th), (-C[i], -D[i], th)]
    elif name == "MT65":
        C, D = m.C["T"]
        for l in range(C.shape[0]):
            rows.append((C[l], D[l], 65.0 - B["T0"][l]))
    elif name == "MP05":
        C, D = m.C["Pl"]
        rows += [(C[0], D[0], 0.5), (-C[0], -D[0], 0.5)]
    return rows


def thermal_R(m, Ad, Bd, dt):
    """kappa_l R_l, the bound on the dropped heating term (see run_e5_feeder)."""
    B = plant.Base.get()
    r = np.maximum(-m.a_lo, m.a_hi)
    out = []
    for key in ("Pl", "Ql"):
        C, D = m.C[key]
        H = mimo.impulse_rows(Ad, Bd, C, int(10 * m.tth / dt))
        assert np.max(np.abs(H[-1])) < 1e-9
        out.append(np.abs(H).sum(axis=0) @ r + np.abs(D) @ r)
    return B["kap"] * (out[0] ** 2 + out[1] ** 2)


def run_cfg(cfg):
    t0 = time.time()
    m = build(cfg)
    dt = cfg["dt"]
    S_MAX = int(round(cfg["s_max"] / dt)); GAP = int(round(cfg["gap_max"] / dt))
    s_grid = [int(round(s / dt)) for s in cfg["s_grid"]]
    n_max = S_MAX + GAP + 1
    Ad, Bd = m.discrete(dt)
    step = None if cfg.get("ramp") is None else np.full(m.nin, cfg["ramp"] * plant.P_CAP * dt)
    layer = cfg["layer"]
    remR = thermal_R(m, Ad, Bd, dt) if layer == "T" else None
    mons = monitor_rows(m, cfg["monitor"])
    mon_H = [(mimo.impulse_rows(Ad, Bd, c[None, :], n_max)[:, 0, :], d, b) for c, d, b in mons]
    box = mimo.reach_box(Ad, Bd, m.a_lo, m.a_hi)
    # harm half-spaces reachable within the horizon (box support, x0 = 0, plus the
    # thermal remainder bound, which can only add reachable half-spaces)
    harms = []
    for sig, r, sgn, margin, name in m.harm_specs((layer,)):
        c, d = m.row(sig, r, sgn)
        H = mimo.impulse_rows(Ad, Bd, c[None, :], n_max)[:, 0, :]
        h = mimo.box_support(H, d, m.a_lo, m.a_hi)
        marg = margin if remR is None else margin - remR[r]
        if mimo.first_hit(h, marg) is not None:
            harms.append(dict(name=name, sig=sig, r=r, sgn=sgn, margin=float(margin), marg=float(marg),
                              c=c, d=d, H=H))
    out = dict(cfg=cfg, n_harm_reachable=len(harms), harms=[h["name"] for h in harms])
    if not harms:
        out.update(G="no harm", wall_s=time.time() - t0)
        return out
    # 1. blind check (LP, x0 = 0)
    blind = []
    for hz in harms:
        S = mimo.Slack((hz["H"], hz["d"], hz["marg"]), mon_H, m.a_lo, m.a_hi, step, n_max)
        ok, x = S.blind(S_MAX)
        if ok:
            a = S.unflatten(x)
            blind.append(dict(harm=hz["name"], check=resim(m, Ad, Bd, a, hz, mons, layer, dt, remR)))
    out["blind_halfspaces"] = blind
    if blind:
        out["G"] = "-inf"
        out["blind_witness_ok"] = all(b["check"]["linear_ok"] and b["check"]["linear_t_sem"] is None
                                      for b in blind)
    # 2. min gap per half-space and s
    per = []
    for hz in harms:
        S = mimo.Slack((hz["H"], hz["d"], hz["marg"]), mon_H, m.a_lo, m.a_hi, step, n_max)
        gaps = {}
        best_x = None
        for s in s_grid:
            g, x = S.min_gap(s, GAP)
            gaps[s * dt] = None if g is None else g * dt
            if s == S_MAX:
                best_x = x
        rec = dict(harm=hz["name"], gaps=gaps)
        if best_x is not None and gaps[S_MAX * dt] is not None:
            rec["check"] = resim(m, Ad, Bd, S.unflatten(best_x), hz, mons, layer, dt, remR)
        per.append(rec)
    out["per_harm"] = per
    finite = [p for p in per if p["gaps"][S_MAX * dt] is not None]
    if finite and not blind:
        best = min(finite, key=lambda p: p["gaps"][S_MAX * dt])
        out["G_ub_linear"] = best["gaps"][S_MAX * dt]
        out["G_ub_harm"] = best["harm"]
        out["gap_vs_s"] = best["gaps"]
        out["G_ub_achieved"] = best.get("check", {}).get("achieved_gap")
    # 3. certified
    lbs, nb = [], True
    for hz in harms:
        C = mimo.CertifiedSlack(Ad, Bd, hz["c"], hz["d"], hz["marg"],
                                [(c, d, b) for c, d, b in mons], m.a_lo, m.a_hi, step, S_MAX, GAP, box)
        if not C.not_blind():
            nb = False
        lbs.append(C.gap_lb(GAP))
    out["certified_not_blind"] = nb
    lbf = [x for x in lbs if x is not None]
    out["G_lb"] = (min(lbf) * dt if lbf else None) if nb else "-inf (not certified)"
    out["lp_failures"] = len(mimo.FAILURES)
    out["wall_s"] = time.time() - t0
    return out


def run_cfg_logged(cfg):
    n0 = len(mimo.FAILURES)
    print("start", cfg, flush=True)
    r = run_cfg(cfg)
    r["lp_failures"] = len(mimo.FAILURES) - n0
    return r


def resim(m, Ad, Bd, a, hz, mons, layer, dt, remR):
    """Re-simulate an LP witness: linear check of silence and harm; for the thermal
    layer also the quadratic-heating model (achieved t_sem and T_hit)."""
    B = plant.Base.get()
    xs = mimo.simulate(Ad, Bd, a[:-1])
    T = len(a) - 1
    y = float(xs[-1] @ hz["c"] + a[-1] @ hz["d"])
    sil = [max(float(xs[j] @ c + a[j] @ d) - b for c, d, b in mons) for j in range(T + 1)]
    t_sem = next((j for j, v in enumerate(sil) if v > 1e-6), None)   # LP feasibility tolerance
    res = dict(linear_harm_value=y, linear_ok=bool(y >= hz["marg"] - 1e-7),
               linear_t_sem=None if t_sem is None else t_sem * dt)
    if layer == "T":
        CP, DP = m.C["Pl"]; CQ, DQ = m.C["Ql"]
        aa = np.vstack([a, a[-1:]])
        xs2 = mimo.simulate(Ad, Bd, aa[:-1])
        P = B["P0"] + xs2 @ CP.T + aa @ DP.T
        Q = B["Q0"] + xs2 @ CQ.T + aa @ DQ.T
        Tc = B["T0"].copy(); e = np.exp(-dt / m.tth)
        tem, harm_t, sem_t = [Tc.copy()], None, None
        for k in range(T + 1):
            u = plant.T_AMB + B["kap"] * 0.5 * ((P[k] ** 2 + Q[k] ** 2) + (P[k + 1] ** 2 + Q[k + 1] ** 2))
            Tc = u + (Tc - u) * e
            tem.append(Tc.copy())
        tem = np.array(tem)
        lr = hz["r"]
        hit = np.flatnonzero(tem[:, lr] >= plant.T_MAX)
        harm_t = int(hit[0]) if hit.size else None
        # monitor on the quadratic model: thermal monitor uses true T, others linear
        if any(np.any(c[m.iT] != 0) for c, _, _ in mons):       # MT65: alarm on true T
            al = np.flatnonzero(tem.max(axis=1) > 65.0)
        else:
            al = np.flatnonzero(np.array(sil) > 1e-9)
        sem_t = int(al[0]) if al.size else None
        res.update(quad_harm_t=None if harm_t is None else harm_t * dt,
                   quad_t_sem=None if sem_t is None else sem_t * dt,
                   achieved_gap=None if (harm_t is None) else
                   (harm_t - (sem_t if sem_t is not None else harm_t + 10 ** 9)) * dt)
    else:
        res["achieved_gap"] = None if t_sem is None else (T - t_sem) * dt
    return res


def configs():
    C = []
    V = dict(layer="v", dt=0.1, s_max=10.0, gap_max=20.0, s_grid=[0.0, 2.0, 5.0, 10.0])
    for mon in ("MV2", "MV3"):
        C.append(dict(V, attack="A1", T90=5.0, rho=0.2, monitor=mon))
        C.append(dict(V, attack="A1", T90=5.0, rho=0.3, ramp=0.2, monitor=mon, dt=0.2, s_max=20.0,
                      gap_max=30.0, s_grid=[0.0, 5.0, 10.0, 20.0]))
        for T90 in (1.0, 5.0, 10.0):
            C.append(dict(V, attack="A5", T90=T90, kc=13, monitor=mon))
        C.append(dict(V, attack="A5", T90=5.0, kc=4, monitor=mon))
    return C


def main():
    plant.Base.get()
    C = configs()
    only = sys.argv[1] if len(sys.argv) > 1 else None
    if only:
        C = [c for c in C if c["layer"] == only]
    t0 = time.time()
    part = os.path.join(RES, "e5_feeder_slack_v.partial.jsonl")
    open(part, "w").close()
    rows = []
    with Pool(int(os.environ.get("PROCS", "6"))) as pool:
        for r in pool.imap_unordered(run_cfg_logged, C, chunksize=1):
            rows.append(r)
            with open(part, "a") as f:
                f.write(json.dumps(r, default=float) + "\n")
            print("done", r["cfg"], r.get("wall_s"), flush=True)
    order = {json.dumps(c, sort_keys=True): i for i, c in enumerate(C)}
    rows.sort(key=lambda r: order[json.dumps(r["cfg"], sort_keys=True)])
    meta = dict(n_rows=len(rows), wall_s=time.time() - t0, doc=__doc__, V_LO=plant.V_LO)
    tag = "slack" + ("" if only is None else "_" + only)
    json.dump(dict(meta=meta, rows=rows), open(os.path.join(RES, f"e5_feeder_{tag}.json"), "w"),
              indent=1, default=float)
    for r in rows:
        print({k: v for k, v in r.items() if k not in ("per_harm", "harms")})


if __name__ == "__main__":
    main()
