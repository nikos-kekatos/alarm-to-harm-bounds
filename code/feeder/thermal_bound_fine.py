#!/usr/bin/env python3
"""Heating-time bound of the temperature alarm with the flow bounds taken between samples as well.

run_e5_slack_thermal.inertia_bound sums |C Ad^j Bd| at the 2 s samples. Here the same sum is
evaluated on finer grids, which approximates the integral of the absolute impulse response.
Budget under isolation: (ceil(G/DT) - 1) DT. Output: results/e5_thermal_bound_fine.json
"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plant, mimo  # noqa: E402
RES = os.path.join(HERE, "..", "..", "results")
DT, ALARM, T_END = 2.0, 65.0, 60.0


def bound(rho, h):
    m = plant.Model("A1", 5.0, tau_th_min=10.0); m.set_box_A1(rho)
    Ad, Bd = m.discrete(h); B = plant.Base.get()
    r = np.maximum(-m.a_lo, m.a_hi); w = []
    for key in ("Pl", "Ql"):
        C, D = m.C[key]
        H = mimo.impulse_rows(Ad, Bd, C, int(T_END / h))
        assert np.max(np.abs(H[-1])) < 1e-9
        w.append(np.abs(H).sum(axis=0) @ r + np.abs(D) @ r)
    U = (np.abs(B["P0"]) + w[0]) ** 2 + (np.abs(B["Q0"]) + w[1]) ** 2
    Tu = plant.T_AMB + B["kap"] * U; ok = Tu > plant.T_MAX
    g = np.full(len(Tu), np.inf); g[ok] = m.tth * np.log((Tu[ok] - ALARM) / (Tu[ok] - plant.T_MAX))
    l = int(np.argmin(g)); G = float(g[l] - DT)
    return dict(rho=rho, grid_s=h, line=str(B["lines"][l]), P0=float(B["P0"][l]), Q0=float(B["Q0"][l]),
                wP=float(w[0][l]), wQ=float(w[1][l]), U=float(U[l]), kappa=float(B["kap"][l]), Tu=float(Tu[l]),
                heating_s=float(g[l]), G_s=G, budget_iso_s=(math.ceil(G / DT) - 1) * DT, T0_max=float(plant.T_AMB + max(B["kap"] * (B["P0"]**2 + B["Q0"]**2))))


rows = [bound(rho, h) for rho in (0.35, 0.4) for h in (2.0, 0.1, 0.02, 0.01)]
json.dump(dict(rows=rows), open(os.path.join(RES, "e5_thermal_bound_fine.json"), "w"), indent=1)
for r in rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
