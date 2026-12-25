#!/usr/bin/env python3
"""Linearisation check: linear voltage / flow / heating maps against AC power flow.

Dispatches: dp_i uniform in [-rho_v P_CAP, +rho_v P_CAP] (rho_v in {0.1, 0.2, 0.4}),
dq_i uniform in the 1547 reactive range [-Q_MAX - q0_i, Q_MAX - q0_i] scaled by the
same fraction rho_v / 0.4, plus the 2 x 2 uniform corners (all dp = +-, all dq = +-)
at each rho_v.  For each dispatch: AC power flow (pandapower, Newton-Raphson) and
the linear maps of plant.py.  Reported: max |v_AC - v_lin| over buses 2..33,
overall and restricted to dispatches whose AC voltages stay in [V_LO, 1.05] (the
region the time-to-harm analysis lives in), max line-flow error, and max error of
the first-order heating term against the AC S^2.

The maximum over samples is an EMPIRICAL error, not a bound: nothing here proves
that an unsampled dispatch has a smaller error.  The thermal certified lower bound
in run_e5_feeder.py does not use it; it bounds the dropped quadratic term
analytically and keeps the linear flow map.
Writes results/e5_feeder_linval.json.
"""
import json
import os
import numpy as np
import plant

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "e5_feeder_linval.json")


def main(n_per=150, seed=7):
    B = plant.Base.get()
    net = B["net"]
    p0, q0, v0 = B["p0"], B["q0"], B["v0"][1:]
    rng = np.random.default_rng(seed)
    qlo, qhi = -plant.Q_MAX - q0, plant.Q_MAX - q0
    rows = []
    for rv in (0.1, 0.2, 0.4):
        f = rv / 0.4
        samples = [(rng.uniform(-rv, rv, plant.N_DER) * plant.P_CAP,
                    rng.uniform(f * qlo, f * qhi)) for _ in range(n_per)]
        for sp in (+1, -1):
            for sq in (+1, -1):
                samples.append((np.full(plant.N_DER, sp * rv * plant.P_CAP),
                                f * (qhi if sq > 0 else qlo)))
        for dp, dq in samples:
            plant.set_der(net, p0 + dp, q0 + dq)
            plant.runpf(net)
            v = net.res_bus.vm_pu.values[1:]
            P, Q = plant.flows(net)
            vl = v0 + B["SVP"] @ dp + B["SVQ"] @ dq
            Pl = B["P0"] + B["FPp"] @ dp + B["FPq"] @ dq
            Ql = B["Q0"] + B["FQp"] @ dp + B["FQq"] @ dq
            S2 = P ** 2 + Q ** 2
            S2_lin1 = B["P0"] ** 2 + B["Q0"] ** 2 + 2 * (B["P0"] * (Pl - B["P0"]) + B["Q0"] * (Ql - B["Q0"]))
            S2_quad = Pl ** 2 + Ql ** 2
            Sr2 = B["Sr"] ** 2
            rows.append(dict(rho_v=rv, inband=bool(v.min() >= plant.V_LO and v.max() <= plant.V_HI),
                             ev=float(np.max(np.abs(v - vl))),
                             ev_signed_max=float(np.max(v - vl)), ev_signed_min=float(np.min(v - vl)),
                             eP=float(np.max(np.abs(P - Pl))), eQ=float(np.max(np.abs(Q - Ql))),
                             eS2_lin1=float(np.max((S2 - S2_lin1) / Sr2)),
                             eS2_quad=float(np.max(np.abs(S2 - S2_quad) / Sr2))))
    plant.set_der(net, p0, q0); plant.runpf(net)
    summ = {}
    for rv in (0.1, 0.2, 0.4):
        R = [r for r in rows if r["rho_v"] == rv]
        Rb = [r for r in R if r["inband"]]
        summ[str(rv)] = dict(
            n=len(R), n_inband=len(Rb),
            max_ev=max(r["ev"] for r in R),
            max_ev_inband=max((r["ev"] for r in Rb), default=None),
            max_ev_over=max(r["ev_signed_max"] for r in R),
            max_ev_under=-min(r["ev_signed_min"] for r in R),
            max_eP_MW=max(r["eP"] for r in R), max_eQ_MVAr=max(r["eQ"] for r in R),
            max_heat_term_underestimate_pu=max(r["eS2_lin1"] for r in R),
            max_quadflow_err_pu=max(r["eS2_quad"] for r in R))
    out = dict(description=__doc__, summary=summ,
               jacobian_vs_fd=jac_check(B), rows=rows)
    json.dump(out, open(OUT, "w"), indent=1)
    for k, v in summ.items():
        print(k, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in v.items()})
    print("jacobian vs finite difference:", out["jacobian_vs_fd"])


def jac_check(B, h=1e-3):
    """Jacobian voltage sensitivities against central finite differences."""
    net = B["net"]
    p0, q0 = B["p0"], B["q0"]
    err = 0.0
    for j in range(plant.N_DER):
        for which in ("p", "q"):
            vs = []
            for s in (1, -1):
                p, q = p0.copy(), q0.copy()
                (p if which == "p" else q)[j] += s * h
                plant.set_der(net, p, q); plant.runpf(net)
                vs.append(net.res_bus.vm_pu.values[1:].copy())
            fd = (vs[0] - vs[1]) / (2 * h)
            S = B["SVP"] if which == "p" else B["SVQ"]
            err = max(err, float(np.max(np.abs(fd - S[:, j]))))
    plant.set_der(net, p0, q0); plant.runpf(net)
    return dict(max_abs_diff_pu_per_MW=err, max_abs_sensitivity=float(max(np.abs(B["SVP"]).max(), np.abs(B["SVQ"]).max())))


if __name__ == "__main__":
    main()
