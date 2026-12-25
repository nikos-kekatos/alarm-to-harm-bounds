#!/usr/bin/env python3
"""Two-area non-reheat load-frequency control (LFC) plant with AGC.

MODEL.  Aggregated per-area model (power-system gain Kp, time constant Tp),
non-reheat turbine (Tt), governor (Tg), droop R, tie-line synchronising
coefficient T = 2*pi*T12, frequency bias B, integral AGC on the area control
error (ACE).  Equal areas, a12 = -1.

    df1/dt   = (Kp/Tp)(Pm1 - PL1 - Ptie) - f1/Tp
    dPm1/dt  = (Pv1 - Pm1)/Tt
    dPv1/dt  = (u1 - f1/R - Pv1)/Tg
    (area 2 symmetric, with +Ptie)
    dPtie/dt = T (f1 - f2)
    dz_i/dt  = ACE_i,   ACE1 = B f1 + Ptie,  ACE2 = B f2 - Ptie
    u_i      = -Ki z_i

Units: frequency deviation in Hz, power in p.u. of the 2000 MW area rating.

PARAMETERS.  Kp = 120 Hz/pu, Tp = 20 s, Tt = 0.3 s, Tg = 0.08 s, R = 2.4 Hz/pu,
B = 0.425 pu/Hz, 2*pi*T12 = 0.545 pu/Hz, 2000 MW areas, 60 Hz.  The set traces
to Elgerd, Electric Energy Systems Theory (page TBD from a physical copy) and
the two-area benchmark of Elgerd & Fosha / Fosha & Elgerd (1970).  It is
internally consistent and is derived in the paper so it can be checked without
the book: Kp = 1/D with D = 8.33e-3 pu/Hz; Tp = 2H/(f0 D) = 20 s with H = 5 s,
f0 = 60 Hz; B = D + 1/R = 0.425; 2*pi*T12 ~ 0.545 from a 200 MW tie at 30 deg.
(notes/verification_2026-10-07.md, item 1.)  GRC: 10 %/min for non-reheat
units (Esmail 2023), 3 %/min for reheat (Kothari, Satsangi & Nanda 1981).
Ki is a design choice, not a benchmark value.
Unsafe thresholds for this 60 Hz plant: 0.5 Hz = NPCC first UFLS stage
(59.5 Hz), inside SERC's first-stage range 59.3-59.6 Hz (PRC-006-SERC-03 R2.3);
59.3 Hz in NERC PRC-006-5 is the end of a performance curve, not a stage
setting.  0.2 and 1.0 Hz are sweep points only.

ATTACK CHANNELS (area 1):
    'agc'   additive injection on the governor reference u1 (compromised AGC
            setpoint or aggregator command), |a| <= rho
    'load'  additive load change PL1 (IoT load-altering attack), |a| <= rho

BACKGROUND IMBALANCE.  Pre-existing load-generation mismatch (forecast error,
noise) is modelled as bounded load noise |w_i| <= eps on both areas, at any
time, starting from equilibrium.  This replaces an independent box on the
states, whose corners are not in power balance.  Use noise_support().
"""
import numpy as np
from scipy.linalg import expm

P = dict(Kp=120.0, Tp=20.0, Tt=0.3, Tg=0.08, R=2.4, B=0.425, T=0.545, Ki=0.2)

STATES = ["f1", "Pm1", "Pv1", "f2", "Pm2", "Pv2", "Ptie", "z1", "z2"]
IX = {s: i for i, s in enumerate(STATES)}


def continuous(p=P):
    """Return (A, E_agc, E_load) of the closed-loop continuous-time system."""
    Kp, Tp, Tt, Tg, R, B, T, Ki = (p[k] for k in ("Kp", "Tp", "Tt", "Tg", "R", "B", "T", "Ki"))
    n = len(STATES)
    A = np.zeros((n, n))
    f1, Pm1, Pv1, f2, Pm2, Pv2, Pt, z1, z2 = range(n)
    # area 1
    A[f1, f1] = -1 / Tp; A[f1, Pm1] = Kp / Tp; A[f1, Pt] = -Kp / Tp
    A[Pm1, Pm1] = -1 / Tt; A[Pm1, Pv1] = 1 / Tt
    A[Pv1, Pv1] = -1 / Tg; A[Pv1, f1] = -1 / (R * Tg); A[Pv1, z1] = -Ki / Tg
    # area 2
    A[f2, f2] = -1 / Tp; A[f2, Pm2] = Kp / Tp; A[f2, Pt] = Kp / Tp
    A[Pm2, Pm2] = -1 / Tt; A[Pm2, Pv2] = 1 / Tt
    A[Pv2, Pv2] = -1 / Tg; A[Pv2, f2] = -1 / (R * Tg); A[Pv2, z2] = -Ki / Tg
    # tie line and AGC integrators
    A[Pt, f1] = T; A[Pt, f2] = -T
    A[z1, f1] = B; A[z1, Pt] = 1.0
    A[z2, f2] = B; A[z2, Pt] = -1.0
    E_agc = np.zeros(n); E_agc[Pv1] = 1 / Tg
    E_load = np.zeros(n); E_load[f1] = -Kp / Tp
    return A, E_agc, E_load


def load2_input(p=P):
    """Input vector of a load change in area 2 (background noise channel)."""
    n = len(STATES)
    E = np.zeros(n); E[IX["f2"]] = -p["Kp"] / p["Tp"]
    return E


def discrete(dt, channel, p=P):
    """Zero-order-hold discretisation: x+ = Ad x + Ed a."""
    A, Ea, El = continuous(p)
    E = {"agc": Ea, "load": El, "load2": load2_input(p)}[channel]
    n = A.shape[0]
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = A; M[:n, n] = E
    Md = expm(M * dt)
    return Md[:n, :n], Md[:n, n], A, E


def functional(name, p=P, channel="agc"):
    """Linear output y = l x + d a for the unsafe-set / monitor signals.

    'f1','f2','Ptie'  state components
    'rocof1'          df1/dt (includes direct feedthrough of a load attack)
    'ace1'            area control error of area 1
    """
    A, Ea, El = continuous(p)
    n = A.shape[0]
    l = np.zeros(n); d = 0.0
    if name in IX:
        l[IX[name]] = 1.0
    elif name == "rocof1":
        l = A[IX["f1"]].copy()
        d = {"load": El, "agc": Ea, "load2": load2_input(p)}[channel][IX["f1"]]
    elif name == "ace1":
        l[IX["f1"]] = p["B"]; l[IX["Ptie"]] = 1.0
    else:
        raise KeyError(name)
    return l, d


def noise_support(sig, eps, dt, n, p=P):
    """W_t = max over |w_1|,|w_2| <= eps of the noise contribution to the output
    at step t, t = 0..n (closed form, non-decreasing in t)."""
    W = np.zeros(n + 1)
    if eps == 0:
        return W
    for ch in ("load", "load2"):
        Ad, Ed, _, _ = discrete(dt, ch, p)
        l, d = functional(sig, p, ch)
        g = np.empty(n); v = Ed.copy()
        for j in range(n):
            g[j] = l @ v; v = Ad @ v
        W += eps * (abs(d) + np.concatenate(([0.0], np.cumsum(np.abs(g)))))
    return W


def simulate(Ad, Ed, a, x0=None):
    n = Ad.shape[0]
    x = np.zeros(n) if x0 is None else np.array(x0, float)
    xs = [x]
    for ak in a:
        x = Ad @ x + Ed * ak
        xs.append(x)
    return np.array(xs)


if __name__ == "__main__":
    A, _, _ = continuous()
    ev = np.linalg.eigvals(A)
    print("closed-loop eigenvalues:", np.round(np.sort_complex(ev), 4))
    print("stable:", bool(np.all(ev.real < 0)))
