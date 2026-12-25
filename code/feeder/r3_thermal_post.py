#!/usr/bin/env python3
"""Thermal rows under disconnection.  Runtime: seconds.

Claim.  For the thermal rows of Table tab:insurance (A1, rho in {0.35, 0.4}, tau_th = 10 min,
T90 = 5 s, monitor T > 65 C), the slack under disconnection satisfies
    sigma^+ >= G_lb - L - tau',
where G_lb is the inertia lower bound of run_e5_slack_thermal.py and L is the return lag
computed here.

Argument.  (1) Every input sequence in the attack box, including an attack set to zero at
any instant, keeps the line flows inside the reach box used for U_l (run_e5_slack_thermal.py
inertia_bound), so the heating bound tau ln((Tu-65)/(Tu-75)) applies before and after the
disconnection.  (2) After disconnection dp = 0 and the Volt-VAR state decays,
dq(t) = exp(A_qq t) dq(t_d), with dq(t_d) in the reach box of dq.  The instantaneous
steady-state temperature of line l is u_l(t) = T_amb + kappa_l S_l(t)^2.  Let L be such that
u_l(t) < 75 C for all l, all t >= t_d + L and all dq(t_d) in the box.  A first-order lag
stays between its initial value and the sup of its input, so T_l(t) <= max(T_l(t_d+L),
sup_{t>=t_d+L} u_l(t)) for t >= t_d + L.  (3) If D + tau' + L <= G_lb, T_l(t_d + L) < 75 C by
(1), and by (2) T_l stays below 75 C afterwards.  Harm therefore needs D + tau' > G_lb - L.

L is computed from the support function of the box: |dP_l(t)| <= sum_j |(F_Pq e^{A t})_{lj}| r_j,
likewise dQ, on a grid of 0.05 s up to T_END; beyond T_END the tail is covered by a 2-norm
contraction check of A_qq (A_qq + A_qq^T negative definite gives ||dq(t)||_2 non-increasing).
The quadratic heating term is kept exactly, as in run_e5_slack_thermal.py.
Output: results/r3_thermal_post.json
"""
import json
import os
import sys

import numpy as np
from scipy.linalg import expm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plant          # noqa: E402
import mimo           # noqa: E402

RES = os.path.join(HERE, "..", "..", "results")
DT = 2.0
DT_GRID = 0.05
T_END = 120.0
LIMIT = plant.T_MAX


def main():
    B = plant.Base.get()
    src = {(r["cfg"]["rho"], r["cfg"]["ramp"]): r for r in
           json.load(open(os.path.join(RES, "e5_feeder_slack_T.json")))["rows"] if r["cfg"]["monitor"] == "MT65"}
    out = []
    for rho in (0.35, 0.4):
        m = plant.Model("A1", 5.0, tau_th_min=10.0); m.set_box_A1(rho)
        Ad, Bd = m.discrete(DT)
        r = np.maximum(-m.a_lo, m.a_hi)
        Cq, _ = m.C["q"]
        H = mimo.impulse_rows(Ad, Bd, Cq, int(10 * m.tth / DT))
        rq = np.abs(H).sum(axis=0) @ r                       # reach box radius of dq (all attacks, all times)
        iq = m.iq
        Aqq = m.A[np.ix_(iq, iq)]
        contr = float(np.max(np.linalg.eigvalsh(Aqq + Aqq.T)))
        FPq, FQq = B["FPq"], B["FQq"]
        P0, Q0, kap = np.abs(B["P0"]), np.abs(B["Q0"]), B["kap"]
        ts = np.arange(0.0, T_END + 1e-9, DT_GRID)
        E1 = expm(Aqq * DT_GRID)
        M = np.eye(len(iq))
        umax = []
        for t in ts:
            wP = np.abs(FPq @ M) @ rq; wQ = np.abs(FQq @ M) @ rq
            u = plant.T_AMB + kap * ((P0 + wP) ** 2 + (Q0 + wQ) ** 2)
            umax.append(float(u.max()))
            M = E1 @ M
        umax = np.array(umax)
        bad = np.flatnonzero(umax >= LIMIT)
        L = 0.0 if bad.size == 0 else float(ts[bad[-1]] + DT_GRID)
        # tail beyond T_END: with contraction, ||dq(t)||_2 <= ||dq(T_END)||_2 for t >= T_END
        Mend = expm(Aqq * T_END)
        nq_end = float(np.linalg.norm(Mend, 2) * np.linalg.norm(rq))
        wP_t = np.linalg.norm(FPq, axis=1) * nq_end; wQ_t = np.linalg.norm(FQq, axis=1) * nq_end
        u_tail = float((plant.T_AMB + kap * ((P0 + wP_t) ** 2 + (Q0 + wQ_t) ** 2)).max())
        for ramp in (None, 0.002):
            s = src[(rho, ramp)]
            out.append(dict(rho=rho, ramp=ramp, G_lb_s=s["G_lb"], L_s=L,
                            sigma_plus_lb_before_tau_s=s["G_lb"] - L,
                            u_max_at_0=umax[0], u_max_after_L=float(umax[ts >= L].max()) if L < T_END else None,
                            A_qq_contraction_max_eig=contr, tail_ok=bool(contr < 0 and u_tail < LIMIT), u_tail_bound=u_tail,
                            T0_max=float(B["T0"].max())))
    json.dump(dict(meta=dict(script="code/feeder/r3_thermal_post.py", date="2026-11-15", dt_grid=DT_GRID, t_end=T_END,
                             T90=5.0, tau_th_min=10.0, doc=__doc__), rows=out),
              open(os.path.join(RES, "r3_thermal_post.json"), "w"), indent=1)
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
