#!/usr/bin/env python3
"""Replay every L1 witness (l1v, l1t, osc) in the AC co-simulation (cosim.py).

For each row with a finite linear T_hit, the witness attack is held after its
last sample and the AC co-simulation runs to 1.5 x T_hit + 20 samples.  Reported:
  T_ac        first sample the same harm half-space is violated in AC
              (thermal: any line of that name reaching 75 C)
  T_ac_any    first sample of any voltage (resp. thermal) violation in AC
  T_ac_db     the same with the IEEE 1547 Cat B default dead band (0.98-1.02),
              which the linear model omits (voltage rows only)
and the droop saturation count.  This is an empirical check of the linear model
on the worst-case trajectories; it is not a bound.
Writes results/e5_feeder_cosim.json.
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
import cosim          # noqa: E402
from run_e5_feeder import comp_order   # noqa: E402

RES = os.path.join(HERE, "..", "..", "results")


def model_of(part, r):
    if part == "l1v":
        if r["attack"] == "A1":
            m = plant.Model("A1", r["T90"], thermal=True); m.set_box_A1(r["x"])
        else:
            m = plant.Model("A5", r["T90"], comp=comp_order()[:r["x"]], thermal=True); m.set_box_A5()
    elif part == "osc":
        m = plant.Model("A5", r["T90"], comp=comp_order()[:r["kc"]], thermal=True,
                        k_scale=r["k_scale"], tau_m=r["tau_m"]); m.set_box_A5()
    else:
        m = plant.Model("A1", 5.0, tau_th_min=r["tau_th"]); m.set_box_A1(r["rho"])
    return m


def job(args):
    part, i, r, a = args
    t0 = time.time()
    m = model_of(part, r)
    dt = r.get("dt", 0.05)          # osc rows run at 0.05 s
    steps = r["steps"]
    if part == "l1t" and r.get("T_quad_witness") is not None:
        steps_ref = int(round(r["T_quad_witness"] / dt))
    else:
        steps_ref = steps
    n = int(1.5 * steps_ref) + 20
    harm = [h for h in m.harm_specs(("v", "T")) if h[4] == r["harm"]]
    if part == "l1t":
        sub = max(1, int(np.ceil(dt / 0.5)))
    else:
        sub = max(2, int(np.ceil(dt / 0.025)))
    out = dict(part=part, row=i, harm=r["harm"], T_lin=r["T_hit"], dt=dt, cfg={k: r.get(k) for k in ("attack", "T90", "x", "ramp", "rho", "tau_th", "k_scale", "tau_m", "kc")})
    res = cosim.run(m, a, dt, n, sub=sub, harm=harm)
    f = res["first"][r["harm"]]
    out.update(T_ac=None if f is None else f * dt,
               T_ac_any_v=None if res["first_any_v"] is None else res["first_any_v"] * dt,
               T_ac_any_T=None if res["first_any_T"] is None else res["first_any_T"] * dt,
               sat_substeps=res["droop_saturated_substeps"], max_abs_q=res["max_abs_q"],
               horizon_steps=n)
    if part != "l1t":
        rd = cosim.run(m, a, dt, n, sub=sub, harm=harm, deadband=0.02)
        f = rd["first"][r["harm"]]
        out["T_ac_db"] = None if f is None else f * dt
    if part == "l1t":
        out["T_quad"] = r.get("T_quad_witness"); out["T_lb"] = r.get("T_lb")
    out["wall_s"] = time.time() - t0
    return out


def main():
    plant.Base.get()
    J = []
    for part in ("l1v", "osc", "l1t"):
        p = os.path.join(RES, f"e5_feeder_{part}.json")
        if not os.path.exists(p):
            continue
        rows = json.load(open(p))["rows"]
        wit = json.load(open(os.path.join(RES, f"e5_feeder_{part}_witnesses.json")))
        for i, (r, a) in enumerate(zip(rows, wit)):
            if r.get("T_hit") is not None and a is not None:
                J.append((part, i, r, np.array(a)))
    t0 = time.time()
    with Pool(int(os.environ.get("PROCS", "6"))) as pool:
        rows = pool.map(job, J, chunksize=1)
    def agree(o):
        return o["T_ac"] is not None
    meta = dict(n=len(rows), n_reached_in_ac=sum(agree(o) for o in rows), wall_s=time.time() - t0,
                doc=__doc__, V_LO=plant.V_LO)
    json.dump(dict(meta=meta, rows=rows), open(os.path.join(RES, "e5_feeder_cosim.json"), "w"), indent=1)
    print(meta)
    for o in rows:
        print(o)


if __name__ == "__main__":
    main()
