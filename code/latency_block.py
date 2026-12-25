#!/usr/bin/env python3
"""Dependence-aware latency exceedance bounds.

The Clopper-Pearson bounds of latency/analyze.py treat the latency events of a
configuration as independent.  They are not: the 2,039 events of a run come
from 59 witnesses replayed several times within one 5-6 min run, and tail
events cluster in time.  This script reports, per configuration and for an
exceedance threshold x (default one sample, 0.05 s):

  * k / n per monitor and pooled (the raw counts);
  * cp_indep_*: one-sided 95 % Clopper-Pearson bound under independence
    (as in the paper so far), per monitor (max) and pooled;
  * cp_block: one-sided 95 % Clopper-Pearson bound on the fraction of
    contiguous time blocks (BLOCK_S seconds) that contain an exceedance.  For
    an event drawn from a block, Pr[D > x] <= Pr[block has an exceedance],
    whatever the dependence inside the block, so this bounds the per-event
    probability if the blocks are independent;
  * cp_witness: the same with clusters = witnesses (all replays of one witness);
  * boot95: 95th percentile of the pooled exceedance fraction under a
    moving-block bootstrap over time (block BLOCK_S seconds, B resamples);
  * the same bounds at confidence 1 - 0.05/m (Bonferroni over the m
    time-point-closing configurations), for a claim over all of them at once.
Output: results/e4_latency_block.json.  Runtime: seconds.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "latency"))
from analyze import CONFIGS  # noqa: E402

BLOCK_S = 10.0
B = 2000
X = 0.05


def cp(k, n, conf):
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def main():
    closing = [c for c in CONFIGS if c[3] in ("--", "tick")]
    m = len(closing)
    conf_b = 1 - 0.05 / m
    rng = np.random.default_rng(20261115)
    out = {}
    for name, eng, path, close, bg in CONFIGS:
        ev = json.load(open(os.path.join(ROOT, "latency", "runs", name, "events.json")))["events"]
        t = np.array([e["t_a"] for e in ev], float) / 1e9
        D = np.array([e["D"] for e in ev], float) / 1e9
        mon = np.array([e["mon"] for e in ev]); wit = np.array([e["ep"] for e in ev])
        o = np.argsort(t); t, D, mon, wit = t[o], D[o], mon[o], wit[o]
        exc = D > X
        per = {mm: [int(exc[mon == mm].sum()), int((mon == mm).sum())] for mm in sorted(set(mon))}
        blk = np.floor((t - t[0]) / BLOCK_S).astype(int)
        nb = blk.max() + 1
        bexc = np.zeros(nb, bool); np.logical_or.at(bexc, blk, exc)
        ws = sorted(set(wit)); wexc = np.array([exc[wit == w].any() for w in ws])
        # moving-block bootstrap of the pooled fraction (blocks of consecutive events)
        L = max(1, int(round(len(D) * BLOCK_S / (t[-1] - t[0]))))
        starts = np.arange(len(D) - L + 1)
        nblk = int(np.ceil(len(D) / L))
        boot = np.empty(B)
        for b in range(B):
            s = rng.choice(starts, nblk)
            idx = (s[:, None] + np.arange(L)[None, :]).ravel()[:len(D)]
            boot[b] = exc[idx].mean()
        k, n = int(exc.sum()), len(D)
        r = dict(engine=eng, path=path, close=close, background=bg, x=X,
                 k_pooled=k, n_pooled=n, per_monitor=per,
                 k_max_monitor=max(v[0] for v in per.values()),
                 cp_indep_pooled=cp(k, n, 0.95),
                 cp_indep_monitor_max=max(cp(a, b, 0.95) for a, b in per.values()),
                 blocks=dict(n=int(nb), k=int(bexc.sum()), cp=cp(int(bexc.sum()), int(nb), 0.95),
                             cp_bonf=cp(int(bexc.sum()), int(nb), conf_b)),
                 witnesses=dict(n=len(ws), k=int(wexc.sum()), cp=cp(int(wexc.sum()), len(ws), 0.95),
                                cp_bonf=cp(int(wexc.sum()), len(ws), conf_b)),
                 boot95_pooled=float(np.quantile(boot, 0.95)),
                 cp_indep_pooled_bonf=cp(k, n, conf_b))
        out[name] = r
    cl = [out[c[0]] for c in closing]
    summ = dict(
        n_closing_configs=m, bonferroni_conf=conf_b,
        max_k_monitor=max(r["k_max_monitor"] for r in cl),
        max_k_pooled=max(r["k_pooled"] for r in cl),
        max_cp_indep_monitor=max(r["cp_indep_monitor_max"] for r in cl),
        max_cp_indep_pooled=max(r["cp_indep_pooled"] for r in cl),
        max_cp_block=max(r["blocks"]["cp"] for r in cl),
        max_cp_block_bonf=max(r["blocks"]["cp_bonf"] for r in cl),
        max_cp_witness=max(r["witnesses"]["cp"] for r in cl),
        max_boot95=max(r["boot95_pooled"] for r in cl),
        max_cp_indep_pooled_bonf=max(r["cp_indep_pooled_bonf"] for r in cl),
        block_counts=sorted({(r["blocks"]["k"], r["blocks"]["n"]) for r in cl}),
    )
    json.dump(dict(meta=dict(script="code/latency_block.py", date="2026-11-15", x=X,
                             block_s=BLOCK_S, bootstrap=B, seed=20261115),
                   summary=summ, configs=out), open(os.path.join(ROOT, "results", "e4_latency_block.json"), "w"),
              indent=1, default=int)
    print(json.dumps(summ, indent=1, default=int))


if __name__ == "__main__":
    main()
