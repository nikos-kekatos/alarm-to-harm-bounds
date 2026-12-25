#!/usr/bin/env python3
"""Linearised IEEE 33-bus feeder with Volt-VAR inverter dynamics and conductor
thermal dynamics (plant P2 of notes/plant_attack_models.md).

NETWORK.  pandapower `case33bw` (Baran & Wu impedances and load profile, 12.66 kV,
baseMVA 10).  DER inverters sit at feeder_topology.DER_BUSES (13 buses, 1-indexed;
pandapower index = bus - 1).  Each inverter is rated P_CAP = 0.5 MW, S_RATED =
0.55 MVA (illustrative: 13 x 0.5 = 6.5 MW, 175 % of the 3.715 MW peak load).

OPERATING POINT (illustrative midday case).  Load scaled to LOAD_FACTOR = 0.6 of
the published profile, every DER at P_FRAC = 0.6 of P_CAP, substation 1.00 pu, and
reactive power at the Volt-VAR equilibrium q0_i = -k_i (v0_i - 1) found by AC
fixed-point iteration.  The feeder exports to the substation at this point.

VOLT-VAR LAYER (IEEE 1547-2018, Category B).  Default curve: Q1 = 0.44 S_rated
injection at V1 = 0.92, V2 = 0.98, V3 = 1.02, Q4 = 0.44 S_rated absorption at
V4 = 1.08, so the slope is 0.44 / 0.06 pu Q per pu V.  The linear model keeps that
slope and sets the dead band V2..V3 to zero (V2 = V3 = VRef is inside the
standard's adjustable ranges); the default dead band makes the droop piecewise
linear and is examined only through the AC co-simulation (see cosim.py).
Response: tau_q dq_i/dt = q*_i(v) - q_i, q*_i = -k_i (v_i - 1), with
tau_q = T90 / ln(10) (first-order lag reaching 90 % at the open-loop response
time T90; 1547 default 5 s, adjustable 1-90 s).  Optional voltage-measurement
low-pass filter tau_m (illustrative; 0 by default).

NETWORK MAP.  v = v0 + S_VP dp + S_VQ dq (Jacobian sensitivities at the operating
point, computed with voltage_sensitivity.sensitivities), line
flows P_l = P0_l + F_P dp + F_Q dq (finite differences of AC power flow).

THERMAL LAYER (illustrative lumped heat balance, first-order).  For line l,
tau_th dT_l/dt = -(T_l - T_amb) + (T_max - T_amb) (S_l / S_rated,l)^2 / v^2,
i.e. the rated apparent power holds the conductor at T_MAX = 75 C in ambient
T_AMB = 40 C (both illustrative).  Rating S_rated,l = HEADROOM x base-case flow (feeder_topology:
1.6 x the full-load Baran-Wu flow), raised where needed to 1.6 x the
operating-point apparent flow, because the load-only rating is below the DER
reverse flow at the lateral ends (32-33 would sit at 2.9 x rating).  The linear model keeps the first-order term
2 kappa (P0 dP + Q0 dQ) of S^2 at v = 1; the dropped terms are bounded in
thermal_remainder_bound() for the certified lower bound.  tau_th in {5, 10, 20}
min (CIGRE TB 969: short thermal time constants of bare conductors 5-20 min).
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np                                    # noqa: E402
from scipy.linalg import expm                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "harness_vendored")   # see its README
sys.path.insert(0, HARNESS)
import pandapower as pp                               # noqa: E402
import pandapower.networks as nw                      # noqa: E402
import feeder_topology as FT                          # noqa: E402
import voltage_sensitivity as VS                      # noqa: E402

DER_BUSES = list(FT.DER_BUSES)            # 1-indexed
N_DER = len(DER_BUSES)
P_CAP = 0.5                               # MW per inverter (illustrative)
S_RATED = 0.55                            # MVA per inverter (illustrative)
Q_MAX = 0.44 * S_RATED                    # 1547 Cat B reactive capability
K_DROOP = 0.44 * S_RATED / 0.06           # MVAr per pu V (1547 Cat B default slope)
LOAD_FACTOR = 0.6
P_FRAC = 0.6
V_SUB = 1.0
T_AMB = 40.0                              # C (illustrative)
T_MAX = 75.0                              # C (illustrative conductor limit)
# ANSI C84.1 Range A for medium-voltage service (2.4-34.5 kV): 0.975-1.05 pu.
# The symmetric +-0.05 band (0.95 lower limit) is a modelling-choice sweep point,
# selected with the environment variable FEEDER_V_LO=0.95.
V_HI = 1.05
V_LO = float(os.environ.get("FEEDER_V_LO", "0.975"))


def T90_to_tau(T90):
    return T90 / np.log(10.0)


# --------------------------------------------------------------------------- #
# network and operating point
# --------------------------------------------------------------------------- #
def make_net(load_factor=LOAD_FACTOR):
    net = nw.case33bw()
    net.load["p_mw"] *= load_factor
    net.load["q_mvar"] *= load_factor
    net.ext_grid["vm_pu"] = V_SUB
    for b in DER_BUSES:
        pp.create_sgen(net, b - 1, p_mw=P_FRAC * P_CAP, q_mvar=0.0, sn_mva=S_RATED,
                       name=f"der_{b}")
    return net


def runpf(net):
    pp.runpp(net, numba=False, init="results" if net.get("converged", False) else "auto")


def set_der(net, p, q):
    net.sgen["p_mw"] = np.asarray(p, float)
    net.sgen["q_mvar"] = np.asarray(q, float)


def der_v(net):
    return net.res_bus.vm_pu.values[np.array(DER_BUSES) - 1]


def operating_point(load_factor=LOAD_FACTOR, tol=1e-10):
    """AC fixed point of the linear (zero-dead-band) Volt-VAR droop."""
    net = make_net(load_factor)
    p = np.full(N_DER, P_FRAC * P_CAP)
    q = np.zeros(N_DER)
    for _ in range(500):
        set_der(net, p, q)
        runpf(net)
        qn = -K_DROOP * (der_v(net) - 1.0)
        if np.max(np.abs(qn - q)) < tol:
            q = qn
            break
        q = 0.5 * q + 0.5 * qn
    set_der(net, p, q)
    runpf(net)
    assert np.all(np.abs(q) <= Q_MAX), "operating point saturates the droop"
    return net, p, q


# --------------------------------------------------------------------------- #
# monitored lines and ratings
# --------------------------------------------------------------------------- #
def line_key(net, i):
    a, b = int(net.line.from_bus[i]) + 1, int(net.line.to_bus[i]) + 1
    return f"{min(a, b)}-{max(a, b)}"


def line_ratings(net):
    """S_rated,l in MVA = HEADROOM x base-case flow (feeder_topology)."""
    r = np.zeros(len(net.line))
    for i in net.line.index:
        base = FT.BASE_FLOW_KW.get(line_key(net, i), 0.0)
        if base <= 0:
            base = 300.0 / FT.HEADROOM
        r[i] = FT.HEADROOM * base / 1000.0
    return r




# --------------------------------------------------------------------------- #
# sensitivities
# --------------------------------------------------------------------------- #
def flows(net):
    return net.res_line.p_from_mw.values.copy(), net.res_line.q_from_mvar.values.copy()


def sensitivities(net):
    """Voltage sensitivities (buses 2..33, Jacobian, voltage_sensitivity.py) and
    line-flow sensitivities (central finite differences of AC power flow) to DER
    active and reactive injections.  Units: pu V per MW (MVAr); MW (MVAr) per MW
    (MVAr)."""
    S_vp, S_vq, _vb, pq = VS.sensitivities(net)            # runs the PF; pu of baseMVA
    base = float(net["_ppc"]["baseMVA"])
    lk = net["_pd2ppc_lookups"]["bus"]
    pos = {int(x): i for i, x in enumerate(pq)}
    rows = [pos[int(lk[b])] for b in range(1, len(net.bus))]
    cols = [pos[int(lk[b - 1])] for b in DER_BUSES]
    out = dict(SVP=S_vp[np.ix_(rows, cols)] / base, SVQ=S_vq[np.ix_(rows, cols)] / base)
    p0, q0 = net.sgen.p_mw.values.copy(), net.sgen.q_mvar.values.copy()
    h = 1e-3
    nl = len(net.line)
    for which in ("p", "q"):
        dP = np.zeros((nl, N_DER)); dQ = np.zeros((nl, N_DER))
        for j in range(N_DER):
            res = []
            for sgn in (1.0, -1.0):
                p, q = p0.copy(), q0.copy()
                (p if which == "p" else q)[j] += sgn * h
                set_der(net, p, q); runpf(net)
                res.append(flows(net))
            dP[:, j] = (res[0][0] - res[1][0]) / (2 * h)
            dQ[:, j] = (res[0][1] - res[1][1]) / (2 * h)
        out["FP" + which] = dP          # dP_line / d(which)
        out["FQ" + which] = dQ          # dQ_line / d(which)
    set_der(net, p0, q0); runpf(net)
    return out


class Base:
    """Operating point + sensitivities, computed once."""
    _cache = None

    @classmethod
    def get(cls):
        if cls._cache is None:
            net, p0, q0 = operating_point()
            sens = sensitivities(net)
            runpf(net)
            P0, Q0 = flows(net)
            v0 = net.res_bus.vm_pu.values.copy()
            vfrom = v0[net.line.from_bus.values.astype(int)]
            # rating: HEADROOM x max(full-load base flow, design-point flow); the
            # load-only rating of feeder_topology is below the reverse flow the
            # DERs push through the lateral ends at this operating point.
            Sr = np.maximum(line_ratings(net), FT.HEADROOM * np.hypot(P0, Q0))
            kap = (T_MAX - T_AMB) / Sr ** 2 / vfrom ** 2          # C per MVA^2
            T0 = T_AMB + kap * (P0 ** 2 + Q0 ** 2)
            cls._cache = dict(net=net, p0=p0, q0=q0, v0=v0, P0=P0, Q0=Q0, Sr=Sr,
                              kap=kap, T0=T0, vfrom=vfrom,
                              lines=[line_key(net, i) for i in net.line.index], **sens)
        return cls._cache


# --------------------------------------------------------------------------- #
# LTI model
# --------------------------------------------------------------------------- #
class Model:
    """Continuous and ZOH-discrete LTI model of one attack class.

    attack = "A1": a = dp (all N_DER inverters), every inverter keeps Volt-VAR.
    attack = "A5": a = dq_cmd on the compromised set `comp` (indices into
                   DER_BUSES); compromised inverters follow the command through
                   their lag, the others keep Volt-VAR.
    States: dq (N_DER) [+ filtered voltage dvm (N_DER) if tau_m > 0] + dT (lines).
    Outputs: dv at buses 2..33 (y_v), dT per line (y_T), dP/dQ per line (flows),
    dv at the DER buses (monitor), dq (commands).
    """

    def __init__(self, attack="A1", T90=5.0, tau_th_min=10.0, k_scale=1.0, tau_m=0.0,
                 comp=None, thermal=True):
        B = Base.get()
        self.B, self.attack, self.T90, self.tau_m = B, attack, T90, tau_m
        self.k_scale, self.tau_th_min = k_scale, tau_th_min
        tq = T90_to_tau(T90)
        tth = tau_th_min * 60.0
        n = N_DER
        nl = len(B["P0"]) if thermal else 0
        der_rows = np.array(DER_BUSES) - 2                   # rows of SVP/SVQ (bus 2 -> 0)
        SVPd, SVQd = B["SVP"][der_rows], B["SVQ"][der_rows]
        k = K_DROOP * k_scale * np.ones(n)
        comp = [] if comp is None else list(comp)
        droop = np.array([i not in comp for i in range(n)])
        if attack == "A1":
            assert not comp
            nin = n
            Pin = np.eye(n)                  # dp = Pin a
            Qcmd = np.zeros((n, nin))        # direct q command part
        elif attack == "A5":
            nin = len(comp)
            Pin = np.zeros((n, nin))
            Qcmd = np.zeros((n, nin))
            for c, i in enumerate(comp):
                Qcmd[i, c] = 1.0
        else:
            raise KeyError(attack)
        self.comp, self.droop, self.nin = comp, droop, nin
        filt = tau_m > 0
        nx = n + (n if filt else 0) + nl
        A = np.zeros((nx, nx)); E = np.zeros((nx, nin))
        iq = np.arange(n); im = n + np.arange(n) if filt else None
        iT = (2 * n if filt else n) + np.arange(nl)
        D = np.diag(droop.astype(float) * k)
        # dq: tau_q dq/dt = -dq + droop: -k dv_meas ; compromised: + a
        A[np.ix_(iq, iq)] = -np.eye(n) / tq
        E[iq] += Qcmd / tq
        if filt:
            A[np.ix_(iq, im)] += -D / tq
            # tau_m dvm/dt = -dvm + dv_d
            A[np.ix_(im, im)] = -np.eye(n) / tau_m
            A[np.ix_(im, iq)] = SVQd / tau_m
            E[im] += SVPd @ Pin / tau_m
        else:
            A[np.ix_(iq, iq)] += -D @ SVQd / tq
            E[iq] += -D @ SVPd @ Pin / tq
        if nl:
            kap, P0, Q0 = B["kap"], B["P0"], B["Q0"]
            # u = 2 kap (P0 dP + Q0 dQ); dP = FPp dp + FPq dq ; dQ = FQp dp + FQq dq
            Uq = 2 * kap[:, None] * (P0[:, None] * B["FPq"] + Q0[:, None] * B["FQq"])
            Up = 2 * kap[:, None] * (P0[:, None] * B["FPp"] + Q0[:, None] * B["FQp"])
            A[np.ix_(iT, iT)] = -np.eye(nl) / tth
            A[np.ix_(iT, iq)] = Uq / tth
            E[iT] += Up @ Pin / tth
        self.A, self.E, self.iq, self.im, self.iT = A, E, iq, im, iT
        self.nx, self.n, self.nl, self.Pin = nx, n, nl, Pin
        self.tq, self.tth = tq, tth
        # output maps y = C x + Dd a
        Cq = np.zeros((n, nx)); Cq[:, iq] = np.eye(n)
        self.C = {}
        self.C["v"] = (B["SVQ"] @ Cq, B["SVP"] @ Pin)
        self.C["vd"] = (SVQd @ Cq, SVPd @ Pin)
        if nl:
            CT = np.zeros((nl, nx)); CT[:, iT] = np.eye(nl)
            self.C["T"] = (CT, np.zeros((nl, nin)))
            self.C["Pl"] = (B["FPq"] @ Cq, B["FPp"] @ Pin)
            self.C["Ql"] = (B["FQq"] @ Cq, B["FQp"] @ Pin)
        self.C["q"] = (Cq, np.zeros((n, nin)))
        # attack box (lo, hi) per input
        self.a_lo = np.zeros(nin); self.a_hi = np.zeros(nin)

    def set_box_A1(self, rho):
        self.a_lo[:] = -rho * P_CAP; self.a_hi[:] = rho * P_CAP

    def set_box_A5(self):
        q0 = self.B["q0"][self.comp]
        self.a_lo[:] = -Q_MAX - q0; self.a_hi[:] = Q_MAX - q0

    def eig(self):
        return np.linalg.eigvals(self.A)

    def discrete(self, dt):
        nx, nin = self.nx, self.nin
        M = np.zeros((nx + nin, nx + nin))
        M[:nx, :nx] = self.A; M[:nx, nx:] = self.E
        Md = expm(M * dt)
        return Md[:nx, :nx], Md[:nx, nx:]

    # harm half-spaces:  sign * y_row >= margin
    def harm_specs(self, which=("v", "T")):
        B = self.B
        H = []
        if "v" in which:
            v0 = B["v0"][1:]
            for r in range(len(v0)):
                H.append(("v", r, +1.0, V_HI - v0[r], f"V{r + 2}>={V_HI}"))
                H.append(("v", r, -1.0, v0[r] - V_LO, f"V{r + 2}<={V_LO}"))
        if "T" in which and self.nl:
            for l in range(self.nl):
                H.append(("T", l, +1.0, T_MAX - B["T0"][l], f"T[{B['lines'][l]}]>={T_MAX}"))
        return H

    def row(self, sig, r, sign=1.0):
        Cm, Dm = self.C[sig]
        return sign * Cm[r], sign * Dm[r]
