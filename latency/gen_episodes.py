#!/usr/bin/env python3
"""Build the replay trace for the end-to-end latency experiment (E4).

Each episode is a window cut from a worst-case E3 witness: the attacker's
input that keeps monitor m silent for s = 10 s and then reaches harm in the
minimal gap (code/slack.py, Slack.min_gap).  The plant (code/lfc.py, Ki = 0.2,
dt = 0.05 s) is simulated with that input and the monitored signals f1, ACE1,
Ptie of area 1 are sampled at 20 Hz.  An episode is the PRE silent samples
before the target monitor's first violation plus POST samples from it on.

The violation instant is fixed by the trace itself: for every episode and
every monitor the first violating sample is computed here from the exact
decimal strings that are published (repr of float64), with the same strict
'>' comparison the engines use.  The harness checks that every engine's
first verdict names exactly that sample.

Writes latency/trace/episodes.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import lfc                      # noqa: E402
import time_to_harm as tth      # noqa: E402
from slack import Slack         # noqa: E402
from run_e3_slack import DT, MONITORS   # noqa: E402

S_SILENT = 200      # samples (10 s) of enforced silence in the witness
PRE, POST = 6, 5    # samples before / from the target's first violation
MON_KEYS = {"|Δf1| > 0.05 Hz": "m_f005", "|Δf1| > 0.1 Hz": "m_f010",
            "|ACE1| > 0.05 pu": "m_ace005", "|ΔPtie| > 0.02 pu": "m_ptie002"}
MON_DEF = {"m_f005": ("f1", 0.05), "m_f010": ("f1", 0.10),
           "m_ace005": ("ace1", 0.05), "m_ptie002": ("ptie", 0.02)}
OUT = os.path.join(HERE, "trace", "episodes.json")


def fmt(v):
    return "%.12f" % float(v)


def first_violation(samples, mon):
    sig, th = MON_DEF[mon]
    for i, s in enumerate(samples):
        if abs(float(s[sig])) > th:
            return i
    return None


def main():
    E3 = json.load(open(os.path.join(HERE, "..", "results", "e3_slack.json")))["rows"]
    p = dict(lfc.P, Ki=0.2)
    episodes, used = [], []
    for msig, mth, mname in MONITORS:
        mk = MON_KEYS[mname]
        rows = [r for r in E3 if r.get("slack") is not None and not r.get("blind")
                and r["monitor"] == mname]
        for r in rows:
            Ad, Ed, _, _ = lfc.discrete(DT, r["channel"], p)
            gap = int(round(r["slack"] / DT))
            n_max = S_SILENT + gap + 2
            lm, dm = lfc.functional(msig, p, r["channel"])
            lh, dh = lfc.functional(r["signal"], p, r["channel"])
            S = Slack(tth.impulse(Ad, Ed, lh, n_max), dh, tth.impulse(Ad, Ed, lm, n_max), dm,
                      r["theta"], mth, r["rho"], None if r["ramp"] is None else r["ramp"] * DT,
                      DT, n_max)
            g, a = S.min_gap(S_SILENT, gap + 1)
            if a is None:
                continue
            a = np.concatenate([a, np.zeros(POST + 2)])
            xs = lfc.simulate(Ad, Ed, a)
            f1 = xs[:, lfc.IX["f1"]]
            ptie = xs[:, lfc.IX["Ptie"]]
            ace1 = p["B"] * f1 + ptie
            samples = [dict(f1=fmt(f1[j]), ace1=fmt(ace1[j]), ptie=fmt(ptie[j]))
                       for j in range(len(f1))]
            t_sem = first_violation(samples, mk)
            if t_sem is None or t_sem < PRE:
                continue
            win = samples[t_sem - PRE: t_sem + POST]
            if first_violation(win, mk) != PRE:
                continue
            fv = {m: first_violation(win, m) for m in MON_DEF}
            episodes.append(dict(target=mk, row=dict(channel=r["channel"], signal=r["signal"],
                                 theta=r["theta"], rho=r["rho"], ramp=r["ramp"],
                                 slack=r["slack"]),
                                 t_sem_witness=t_sem * DT, samples=win, first_violation=fv))
            used.append((mk, r["channel"], r["signal"], r["theta"], r["rho"], r["ramp"], g))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    meta = dict(dt=DT, s_silent=S_SILENT, pre=PRE, post=POST, Ki=0.2,
                note="witness windows; first_violation = index of first sample with |sig| > theta")
    json.dump(dict(meta=meta, episodes=episodes), open(OUT, "w"), indent=1)
    from collections import Counter
    print("episodes per target:", Counter(e["target"] for e in episodes))
    print("first-violation present per monitor:",
          {m: sum(e["first_violation"][m] is not None for e in episodes) for m in MON_DEF})


if __name__ == "__main__":
    main()
