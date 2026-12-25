#!/usr/bin/env python3
"""E5: worst-case time to harm (L1) on the linearised IEEE 33-bus feeder.

Parts (each writes results/e5_feeder_<part>.json):
  l1v   voltage harm (any bus V <= V_LO or V >= 1.05 pu; V_LO = 0.975, ANSI C84.1
          Range A medium voltage; 0.95 as a modelling-choice sweep), dt = 0.05 s (0.2 s with ramp)
          A1 active-power setpoint injection: T90 x rho x ramp
          A5 reactive-power commands within the 1547 range: T90 x |C|
  l1t   thermal harm (any line T >= 75 C), dt = 1 s (2 s with ramp), T90 = 5 s
          A1: tau_th x rho x ramp; certified lower bound with the quadratic
          heating remainder; voltage T_hit of the same class for comparison
  osc   A5, steeper droop and voltage-measurement filter: does an oscillating
          attack beat the best constant one?  (eigenvalues, step vs optimal,
          sign switches of the optimal witness)

For every finite T_hit the attack attaining it is re-simulated on the discrete
linear model and the harm inequality is checked; the hunting monitor of
feeder_stream_props.py (>= 6 setpoint reversals in 10 samples) is evaluated on
the witness, and the box support of every inverter's reactive power over
[0, T_hit] is compared with the 1547 limit (the linear model is exact on the
window only if no droop can saturate).
"""
import argparse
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
REV_WIN, REV_MAX = 10, 6          # hunting monitor, feeder_stream_props.py

T90S = [1.0, 5.0, 10.0]
RHOS = [0.1, 0.2, 0.3, 0.4]
RAMPS = [None, 0.2, 0.02, 0.002]          # P_CAP per second
TAU_TH = [5.0, 10.0, 20.0]                # minutes
RHOS_T = [0.3, 0.35, 0.4]
RAMPS_T = [None, 0.02, 0.002]


def comp_order():
    B = plant.Base.get()
    rows = np.array(plant.DER_BUSES) - 2
    return list(np.argsort(-np.diag(B["SVQ"][rows])))


def hunting_alarm(a):
    """First sample at which any channel shows >= REV_MAX reversals in the last
    REV_WIN samples (feeder_stream_props.py semantics), or None."""
    a = np.atleast_2d(a)
    first = None
    for i in range(a.shape[1]):
        d = np.sign(np.diff(a[:, i]))
        rev = np.zeros(len(a), int)
        last = 0
        for k, s in enumerate(d):
            if s != 0:
                if last != 0 and s != last:
                    rev[k + 1] = 1
                last = s
        c = np.convolve(rev, np.ones(REV_WIN, int))[:len(a)]
        idx = np.flatnonzero(c >= REV_MAX)
        if idx.size and (first is None or idx[0] < first):
            first = int(idx[0])
    return first


def reversals(a):
    a = np.atleast_2d(a)
    tot = 0
    for i in range(a.shape[1]):
        d = np.sign(np.diff(a[:, i])); d = d[d != 0]
        tot = max(tot, int(np.sum(d[1:] != d[:-1])))
    return tot


def q_saturation_margin(m, Ad, Bd, t, ramp=None):
    """min_i (Q_MAX - |q0_i| - sup over the box attack of |dq_i| on [0, t]) for the
    Volt-VAR inverters; >= 0 means no droop can saturate on the window.  Uses the
    box support, which also bounds ramp-limited attacks."""
    B = plant.Base.get()
    Cq, Dq = m.C["q"]
    H = mimo.impulse_rows(Ad, Bd, Cq, max(t, 1))
    worst = np.inf
    for i in np.flatnonzero(m.droop):
        hp = mimo.box_support(H[:, i, :], Dq[i], m.a_lo, m.a_hi)[: t + 1].max()
        hn = mimo.box_support(-H[:, i, :], -Dq[i], m.a_lo, m.a_hi)[: t + 1].max()
        worst = min(worst, plant.Q_MAX - abs(B["q0"][i]) - max(hp, hn))
    return float(worst)


# --------------------------------------------------------------------------- #
# L1 core: min over harm half-spaces
# --------------------------------------------------------------------------- #
def l1_box(m, dt, N, which):
    """Exact worst-case T_hit (box attack) over all harm half-spaces in `which`,
    plus the best uniform step attack (all channels at hi, or all at lo)."""
    Ad, Bd = m.discrete(dt)
    best = None
    step_best = None
    for sig, r, sgn, margin, name in m.harm_specs(which):
        c, d = m.row(sig, r, sgn)
        H = mimo.impulse_rows(Ad, Bd, c[None, :], N)[:, 0, :]
        h = mimo.box_support(H, d, m.a_lo, m.a_hi)
        t = mimo.first_hit(h, margin)
        if t is not None and (best is None or t < best[0]):
            best = (t, sig, r, sgn, margin, name, H, d)
        for a_c in (m.a_hi, m.a_lo):
            ts = mimo.first_hit(mimo.step_response(H, d, a_c), margin)
            if ts is not None and (step_best is None or ts < step_best):
                step_best = ts
    out = dict(T_hit=None, step_T=None if step_best is None else step_best * dt)
    if best is None:
        return out, None
    t, sig, r, sgn, margin, name, H, d = best
    a = mimo.box_witness(H, d, m.a_lo, m.a_hi, t)
    xs = mimo.simulate(Ad, Bd, a[:-1])
    c, dd = m.row(sig, r, sgn)
    y = float(xs[-1] @ c + a[-1] @ dd)
    ok = bool(y >= margin - 1e-9) and bool(np.all(a >= m.a_lo - 1e-12) and np.all(a <= m.a_hi + 1e-12))
    hunt = hunting_alarm(a)
    out.update(T_hit=t * dt, steps=t, harm=name, witness_ok=ok, witness_y=y, margin=margin,
               witness_reversals=reversals(a), hunting_alarm_before_harm=(hunt is not None and hunt <= t),
               q_sat_margin=q_saturation_margin(m, Ad, Bd, t))
    return out, a


def l1_ramp(m, dt, N, which, r):
    """Worst-case T_hit with per-channel ramp |a_k - a_{k-1}| <= r P_CAP dt (A1).
    max over half-spaces of (support - margin) is non-decreasing in t: bisection."""
    Ad, Bd = m.discrete(dt)
    rho = m.a_hi.copy()
    step = np.full(m.nin, r * plant.P_CAP * dt)
    specs = []
    for sig, rr, sgn, margin, name in m.harm_specs(which):
        c, d = m.row(sig, rr, sgn)
        H = mimo.impulse_rows(Ad, Bd, c[None, :], N)[:, 0, :]
        if mimo.first_hit(mimo.box_support(H, d, m.a_lo, m.a_hi), margin) is None:
            continue                       # unreachable even without the ramp limit
        specs.append((sig, rr, sgn, margin, name, H, d))
    if not specs:
        return dict(T_hit=None), None

    def best_at(t):
        bv, arg = -np.inf, None
        for sp in specs:
            v, a = mimo.ramp_support(sp[5], sp[6], rho, step, t)
            if v - sp[3] > bv:
                bv, arg = v - sp[3], (sp, a)
        return bv, arg

    v, arg = best_at(N)
    if v < 0:
        return dict(T_hit=None), None
    lo, hi, best = -1, N, arg
    while hi - lo > 1:
        mid = (lo + hi) // 2
        v, arg = best_at(mid)
        if v >= 0:
            hi, best = mid, arg
        else:
            lo = mid
    t = hi
    sp, a = best
    sig, rr, sgn, margin, name = sp[:5]
    xs = mimo.simulate(Ad, Bd, a[:-1])
    c, d = m.row(sig, rr, sgn)
    y = float(xs[-1] @ c + a[-1] @ d)
    da = np.diff(np.vstack([np.zeros(m.nin), a]), axis=0)
    ok = bool(y >= margin - 1e-7) and bool(np.all(np.abs(a) <= rho + 1e-9)) \
        and bool(np.all(np.abs(da) <= step + 1e-9))
    hunt = hunting_alarm(a)
    return dict(T_hit=t * dt, steps=t, harm=name, witness_ok=ok, witness_y=y, margin=margin,
                witness_reversals=reversals(a), hunting_alarm_before_harm=(hunt is not None and hunt <= t),
                q_sat_margin=q_saturation_margin(m, Ad, Bd, t)), a


# --------------------------------------------------------------------------- #
# parts
# --------------------------------------------------------------------------- #
def job_l1v(args):
    kind, T90, x, ramp = args
    t0 = time.time()
    if kind == "A1":
        m = plant.Model("A1", T90, thermal=False); m.set_box_A1(x)
        if ramp is None:
            dt, N = 0.05, 2400
            r, a = l1_box(m, dt, N, ("v",))
        else:
            dt = 0.2
            N = int(min(600.0, 60.0 + 3 * x / ramp) / dt)
            r, a = l1_ramp(m, dt, N, ("v",), ramp)
            # step attack under the ramp: all channels ramp to +-rho at the limit
            r["step_T"] = ramped_step_T(m, dt, N, ("v",), ramp)
    else:
        comp = comp_order()[:x]
        m = plant.Model("A5", T90, comp=comp, thermal=False); m.set_box_A5()
        dt, N = 0.05, 2400
        r, a = l1_box(m, dt, N, ("v",))
    r.update(attack=kind, T90=T90, x=x, ramp=ramp, dt=dt, horizon_s=N * dt,
             comp_buses=None if kind == "A1" else [plant.DER_BUSES[i] for i in comp_order()[:x]],
             wall_s=time.time() - t0)
    return r, (None if a is None else a.tolist())


def ramped_step_T(m, dt, N, which, ramp):
    """T_hit of the naive ramp-to-full attack: every channel ramps at the limit to
    +rho (or to -rho) and holds."""
    Ad, Bd = m.discrete(dt)
    best = None
    k = np.arange(N + 1)
    for sgn_a in (1.0, -1.0):
        prof = sgn_a * np.minimum(ramp * plant.P_CAP * dt * (k + 1), m.a_hi[0])
        a = np.repeat(prof[:, None], m.nin, axis=1)
        xs = mimo.simulate(Ad, Bd, a[:-1])
        for sig, r, sgn, margin, name in m.harm_specs(which):
            c, d = m.row(sig, r, sgn)
            y = xs @ c + a @ d
            t = mimo.first_hit(y, margin)
            if t is not None and (best is None or t < best):
                best = t
    return None if best is None else best * dt


def job_l1t(args):
    tau_th, rho, ramp = args
    t0 = time.time()
    m = plant.Model("A1", 5.0, tau_th_min=tau_th); m.set_box_A1(rho)
    if ramp is None:
        dt = 1.0
        N = int(4.0 * tau_th * 60 / dt)
        r, a = l1_box(m, dt, N, ("T",))
    else:
        dt = 2.0
        N = int((4.0 * tau_th * 60 + rho / ramp) / dt)
        r, a = l1_ramp(m, dt, N, ("T",), ramp)
        r["step_T"] = ramped_step_T(m, dt, N, ("T",), ramp)
    r.update(thermal_bracket(m, dt, N, r, a, ramp))
    # voltage harm for the same attack class (box, or ramp)
    if ramp is None:
        mv = plant.Model("A1", 5.0, thermal=False); mv.set_box_A1(rho)
        rv, _ = l1_box(mv, 0.05, 2400, ("v",))
    else:
        mv = plant.Model("A1", 5.0, thermal=False); mv.set_box_A1(rho)
        rv, _ = l1_ramp(mv, 0.2, int(min(600.0, 60.0 + 3 * rho / ramp) / 0.2), ("v",), ramp)
    r["voltage_T_hit_same_class"] = rv["T_hit"]
    r.update(attack="A1", tau_th=tau_th, rho=rho, ramp=ramp, dt=dt, horizon_s=N * dt,
             wall_s=time.time() - t0)
    return r, (None if a is None else a.tolist())


def thermal_bracket(m, dt, N, r, a, ramp=None):
    """Certified lower bound T_lb for thermal harm on the linear-flow model with
    the exact quadratic heating term, and the witness re-simulated with that term
    (an achieved time T_quad <= T_hit, because the dropped term is >= 0).

    T_l(t) - T0 = dT_lin(t) + kappa_l * int_0^t e^{-(t-s)/tau}/tau (dP^2 + dQ^2) ds
               <= dT_lin(t) + kappa_l R_l (1 - e^{-t/tau}),
    R_l = (sup |dP_l|)^2 + (sup |dQ_l|)^2 over all box attacks and times (box
    support, which also covers the ramp-limited class)."""
    B = plant.Base.get()
    Ad, Bd = m.discrete(dt)
    nl = m.nl
    CP, DP = m.C["Pl"]; CQ, DQ = m.C["Ql"]
    Nr = int(10 * m.tth / dt)                    # flows settle within seconds; 10 tau_th is ample
    HP = mimo.impulse_rows(Ad, Bd, CP, Nr); HQ = mimo.impulse_rows(Ad, Bd, CQ, Nr)
    R = np.zeros(nl)
    absP = np.abs(HP).sum(axis=0) @ np.maximum(-m.a_lo, m.a_hi) + np.abs(DP) @ np.maximum(-m.a_lo, m.a_hi)
    absQ = np.abs(HQ).sum(axis=0) @ np.maximum(-m.a_lo, m.a_hi) + np.abs(DQ) @ np.maximum(-m.a_lo, m.a_hi)
    tail_ok = bool(np.max(np.abs(HP[-1])) < 1e-9 and np.max(np.abs(HQ[-1])) < 1e-9)
    R = absP ** 2 + absQ ** 2
    kap = B["kap"]
    tgrid = np.arange(N + 1) * dt
    T_lb = None; lb_line = None
    for sig, l, sgn, margin, name in m.harm_specs(("T",)):
        c, d = m.row(sig, l, sgn)
        H = mimo.impulse_rows(Ad, Bd, c[None, :], N)[:, 0, :]
        h = mimo.box_support(H, d, m.a_lo, m.a_hi)          # box >= ramp support
        extra = kap[l] * R[l] * (1.0 - np.exp(-tgrid / m.tth))
        t = mimo.first_hit(h + extra, margin)
        if t is not None and (T_lb is None or t < T_lb):
            T_lb, lb_line = t, name
    out = dict(T_lb=None if T_lb is None else T_lb * dt, T_lb_line=lb_line,
               flow_tail_converged=tail_ok, R_max_pu=float(np.max(R / B["Sr"] ** 2)))
    # falsifier on the quadratic-heating model: the linear witness, the constant
    # attacks +-rho, and (ramp rows) the ramp-to-full attacks; earliest harm wins
    cands = []
    if a is not None:
        cands.append(("linear_witness", np.asarray(a)))
    for sg in (1.0, -1.0):
        if ramp is None:                    # a constant jump is admissible only without the ramp
            cands.append((f"const{'+' if sg > 0 else '-'}", np.full((1, m.nin), sg) * m.a_hi))
        else:
            k = np.arange(N + 1)
            prof = sg * np.minimum(ramp * plant.P_CAP * dt * (k + 1), m.a_hi[0])
            cands.append((f"ramp{'+' if sg > 0 else '-'}", np.repeat(prof[:, None], m.nin, axis=1)))
    best = (None, None)
    out["T_quad_witness"] = None
    for nm, aa in cands:
        tq = quad_harm_time(m, Ad, Bd, aa, dt, N)
        if nm == "linear_witness":
            out["T_quad_witness"] = None if tq is None else tq * dt
        if tq is not None and (best[0] is None or tq < best[0]):
            best = (tq, nm)
    out["T_ub_quad"] = None if best[0] is None else best[0] * dt
    out["T_ub_quad_attack"] = best[1]
    return out


def quad_harm_time(m, Ad, Bd, a, dt, N):
    """First sample <= N at which any line reaches T_MAX on the linear-flow model
    with the exact quadratic heating term; the attack is held after its last row.
    Exact step of the first-order heat balance with the heating input taken as the
    trapezoid of the end-point values (q dynamics settle in seconds; dt <= 2 s)."""
    B = plant.Base.get()
    CP, DP = m.C["Pl"]; CQ, DQ = m.C["Ql"]
    aa = np.vstack([a, np.repeat(a[-1:], N + 2 - len(a), axis=0)]) if len(a) < N + 2 else a[:N + 2]
    xs = mimo.simulate(Ad, Bd, aa[:-1])
    P = B["P0"] + xs @ CP.T + aa @ DP.T
    Q = B["Q0"] + xs @ CQ.T + aa @ DQ.T
    S2 = P ** 2 + Q ** 2
    T = B["T0"].copy(); e = np.exp(-dt / m.tth)
    for k in range(N + 1):
        if T.max() >= plant.T_MAX:
            return k
        u = plant.T_AMB + B["kap"] * 0.5 * (S2[k] + S2[k + 1])
        T = u + (T - u) * e
    return None


def job_osc(args):
    k_scale, tau_m, T90, kc = args
    comp = comp_order()[:kc]
    m = plant.Model("A5", T90, comp=comp, thermal=False, k_scale=k_scale, tau_m=tau_m)
    m.set_box_A5()
    ev = m.eig()
    cplx = ev[np.abs(ev.imag) > 1e-9]
    zeta = float(np.min(-cplx.real / np.abs(cplx))) if cplx.size else 1.0
    r, a = l1_box(m, 0.05, 2400, ("v",))
    r.update(k_scale=k_scale, tau_m=tau_m, T90=T90, kc=kc, min_damping=zeta,
             max_freq_hz=float(np.max(np.abs(ev.imag)) / (2 * np.pi)))
    return r, (None if a is None else a.tolist())


def jobs(part):
    if part == "l1v":
        J = [("A1", T90, rho, rp) for T90 in T90S for rho in RHOS for rp in RAMPS]
        J += [("A5", T90, kc, None) for T90 in T90S for kc in (4, 8, 13)]
        return job_l1v, J
    if part == "l1t":
        return job_l1t, [(tt, rho, rp) for tt in TAU_TH for rho in RHOS_T for rp in RAMPS_T]
    if part == "osc":
        return job_osc, [(ks, tm, T90, kc) for ks in (1.0, 3.0) for tm in (0.0, 1.0, 2.0)
                         for T90 in (1.0, 5.0) for kc in (4, 13)]
    raise KeyError(part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["l1v", "l1t", "osc"])
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    fn, J = jobs(a.part)
    plant.Base.get()
    t0 = time.time()
    with Pool(a.procs) as pool:
        out = pool.map(fn, J, chunksize=1)
    rows = [r for r, _ in out]
    wit = [w for _, w in out]
    fails = sum(1 for r in rows if r.get("T_hit") is not None and not r.get("witness_ok"))
    meta = dict(part=a.part, n_rows=len(rows), witness_failures=fails,
                n_finite=sum(r.get("T_hit") is not None for r in rows),
                lp_failures=len(mimo.FAILURES), wall_s=time.time() - t0, doc=__doc__,
                plant=plant_meta())
    tag = a.part + ("" if plant.V_LO == 0.975 else f"_vlo{plant.V_LO:g}")
    meta["V_LO"], meta["V_HI"] = plant.V_LO, plant.V_HI
    json.dump(dict(meta=meta, rows=rows), open(os.path.join(RES, f"e5_feeder_{tag}.json"), "w"), indent=1)
    json.dump(wit, open(os.path.join(RES, f"e5_feeder_{tag}_witnesses.json"), "w"))
    print(json.dumps(meta, indent=1, default=str)[:600])
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
               if k not in ("doc",)})


def plant_meta():
    B = plant.Base.get()
    return dict(load_factor=plant.LOAD_FACTOR, p_frac=plant.P_FRAC, P_cap_MW=plant.P_CAP,
                S_rated_MVA=plant.S_RATED, Q_max_MVAr=plant.Q_MAX, k_droop_MVAr_per_pu=plant.K_DROOP,
                der_buses=plant.DER_BUSES, v0_min=float(B["v0"].min()), v0_max=float(B["v0"].max()),
                v0_max_bus=int(np.argmax(B["v0"]) + 1), q0=B["q0"].tolist(),
                T0_max=float(B["T0"].max()), T_amb=plant.T_AMB, T_max=plant.T_MAX,
                head_flow_MW=float(B["P0"][0]))


if __name__ == "__main__":
    main()
