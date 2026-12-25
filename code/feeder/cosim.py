#!/usr/bin/env python3
"""AC co-simulation of an attack sequence (the nonlinear check of a witness).

At every sub-step the network is solved by AC power flow (pandapower), so bus
voltages and line flows carry the full nonlinearity.  Inverter reactive power
follows the first-order lag towards its target, held over the sub-step:
    q <- q* + (q - q*) exp(-h / tau_q),
with q* = sat_{+-Q_MAX}( -k (v_meas - 1) ) for Volt-VAR inverters (optionally with
the 1547 default dead band 0.98..1.02, which the linear model omits) and
q* = q0 + a for inverters under A5 command.  The measured voltage passes through
the optional low-pass tau_m.  Conductor temperature uses the exact step of
tau_th dT/dt = -(T - T_amb) + (T_max - T_amb) S^2 / (S_rated^2 v_from^2)
with the AC S and v held over the sub-step.

The attack a_k is held over [k dt, (k+1) dt).  Harm is checked at the sample
instants k dt, matching the linear model.
"""
import numpy as np
import plant


def run(model, a, dt, n_steps, sub=4, deadband=0.0, harm=None):
    """Simulate n_steps samples with attack rows a (held after the last row).

    harm: list of (sig, row, sign, margin, name) half-spaces of the linear model;
    returns dict with the first sample each named half-space is violated in AC
    and the first sample of ANY voltage / thermal violation.
    """
    B = plant.Base.get()
    net = B["net"]
    n = plant.N_DER
    p0, q0, v0 = B["p0"], B["q0"], B["v0"]
    kap0 = (plant.T_MAX - plant.T_AMB) / B["Sr"] ** 2
    k = plant.K_DROOP * model_kscale(model)
    tq, tth, tm = model.tq, model.tth, model.tau_m
    comp = model.comp
    droop = model.droop
    q = q0.copy()
    vm = v0[np.array(plant.DER_BUSES) - 1].copy()
    T = B["T0"].copy()
    h = dt / sub
    eq, eT = np.exp(-h / tq), np.exp(-h / tth)
    em = np.exp(-h / tm) if tm > 0 else 0.0
    first = {} if harm is None else {H[4]: None for H in harm}
    first_v = first_T = None
    lo_bus = hi_bus = None
    bus = np.array(plant.DER_BUSES) - 1
    a = np.asarray(a)

    def solve(pk, qk):
        plant.set_der(net, pk, qk)
        plant.runpf(net)
        return net.res_bus.vm_pu.values.copy(), net.res_line.p_from_mw.values, net.res_line.q_from_mvar.values

    def check(kidx, v):
        nonlocal first_v, first_T
        vv = v[1:]
        if first_v is None and (vv.max() >= plant.V_HI or vv.min() <= plant.V_LO):
            first_v = kidx
        if first_T is None and T.max() >= plant.T_MAX:
            first_T = kidx
        if harm:
            for sig, r, sgn, margin, name in harm:
                if first[name] is not None:
                    continue
                if sig == "v":
                    val = sgn * (vv[r] - v0[1:][r])
                    if val >= margin - 1e-12:
                        first[name] = kidx
                elif sig == "T":
                    if T[r] >= plant.T_MAX:
                        first[name] = kidx

    def apply(ak):
        pk = p0.copy(); qcmd = None
        if model.attack == "A1":
            pk = p0 + ak
        else:
            qcmd = q0[comp] + ak
        return pk, qcmd

    pk, qcmd = apply(a[0])
    v, P, Q = solve(pk, q)
    check(0, v)
    qmax_seen = np.max(np.abs(q))
    sat_hits = 0
    for kk in range(n_steps):
        ak = a[min(kk, len(a) - 1)]
        pk, qcmd = apply(ak)
        for _ in range(sub):
            v, P, Q = solve(pk, q)
            vd = v[bus]
            vm = vd if tm == 0 else (vd + (vm - vd) * em)
            tgt = q.copy()
            dv = vm - 1.0
            if deadband > 0:
                dv = np.sign(dv) * np.maximum(np.abs(dv) - deadband, 0.0)
            qd = -k * dv
            sat_hits += int(np.any(np.abs(qd[droop]) > plant.Q_MAX))
            tgt[droop] = np.clip(qd[droop], -plant.Q_MAX, plant.Q_MAX)
            if model.attack == "A5":
                tgt[comp] = qcmd
            S2 = P ** 2 + Q ** 2
            vf = v[net.line.from_bus.values.astype(int)]
            Tss = plant.T_AMB + (plant.T_MAX - plant.T_AMB) * S2 / (B["Sr"] ** 2 * vf ** 2)
            T = Tss + (T - Tss) * eT
            q = tgt + (q - tgt) * eq
            qmax_seen = max(qmax_seen, float(np.max(np.abs(q))))
        nxt = a[min(kk + 1, len(a) - 1)]
        pk, qcmd = apply(nxt)
        v, P, Q = solve(pk, q)
        check(kk + 1, v)
    plant.set_der(net, p0, q0); plant.runpf(net)
    return dict(first=first, first_any_v=first_v, first_any_T=first_T,
                droop_saturated_substeps=sat_hits, max_abs_q=qmax_seen)


def model_kscale(model):
    return getattr(model, "k_scale", 1.0)
