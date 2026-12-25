#!/usr/bin/env python3
"""Voltage sensitivities of a pandapower network from the power-flow Jacobian.

In polar form [dP; dQ] = J [dtheta; d|V|], so inverting J gives the sensitivity of
every bus voltage magnitude to every bus injection at the operating point.
"""
import numpy as np
import pandapower as pp
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu


def sensitivities(net):
    """S_VP and S_VQ at the current operating point, plus the base voltages.

    The Jacobian is ordered [pv, pq] for angle and [pq] for magnitude. We invert
    it once and take the block giving d|V| against dP and dQ at PQ buses, which
    is where load and DER injections act."""
    pp.runpp(net, numba=False)
    it = net["_ppc"]["internal"]
    J = csc_matrix(it["J"])
    pv, pq = np.asarray(it["pv"], int), np.asarray(it["pq"], int)
    npv, npq = len(pv), len(pq)
    lu = splu(J)
    # columns of J^-1 corresponding to dP at pq buses, and to dQ at pq buses
    n = J.shape[0]
    S_vp = np.zeros((npq, npq))
    S_vq = np.zeros((npq, npq))
    for k in range(npq):
        e = np.zeros(n); e[npv + k] = 1.0          # unit dP at pq bus k
        S_vp[:, k] = lu.solve(e)[npv + npq:]
        e = np.zeros(n); e[npv + npq + k] = 1.0    # unit dQ at pq bus k
        S_vq[:, k] = lu.solve(e)[npv + npq:]
    vbase = np.abs(it["V"])[pq]
    return S_vp, S_vq, vbase, pq
