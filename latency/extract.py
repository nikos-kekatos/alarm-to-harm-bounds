#!/usr/bin/env python3
"""Join publisher log, sink log and the trace's ground truth for one run.

For every episode instance k and monitor m whose ground-truth first violating
sample is idx_m (trace/episodes.json, computed from the published strings):
  key   = seq of that sample (stream 0)
  D     = t_c - t_a  of the first verdict of m for that key
Checks (counted, not silently dropped):
  missing    no verdict of m for that sample
  early      a verdict of m for an earlier sample of the same instance or of the
             reset/warm-up zeros (would mean a false alarm or a wrong first sample)
  extra      verdicts of m for samples that do not violate (any sample, any time)
Writes runs/<name>/events.json.
usage: extract.py RUN_DIR
"""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
TH = {"m_f005": ("f1", 0.05), "m_f010": ("f1", 0.10), "m_ace005": ("ace1", 0.05),
      "m_ptie002": ("ptie", 0.02)}


def main(run):
    eps = json.load(open(os.path.join(HERE, "trace", "episodes.json")))["episodes"]
    pub = [json.loads(l) for l in open(os.path.join(run, "pub.jsonl"))]
    sink = [json.loads(l) for l in open(os.path.join(run, "sink.jsonl"))]
    by_seq = {p["seq"]: p for p in pub}
    first = {}                      # (mon, key) -> earliest-arriving verdict
    for v in sink:
        k = (v["mon"], v["key"])
        if k not in first or v["t_c"] < first[k]["t_c"]:
            first[k] = v
    # sample values per published seq, to classify every verdict
    inst = defaultdict(list)
    for p in pub:
        if p["ep"] != -1:
            inst[tuple(p["ep"])].append(p)
    val = {}
    for (k, eid), ps in inst.items():
        for p in ps:
            val[p["seq"]] = eps[eid]["samples"][p["idx"]]
    extra = defaultdict(int)
    for (mon, key) in first:
        sig, th = TH[mon]
        s = val.get(key)
        if s is None or not abs(float(s[sig])) > th:
            extra[mon] += 1
    events, missing, early = [], defaultdict(int), defaultdict(int)
    for (k, eid), ps in sorted(inst.items()):
        ps.sort(key=lambda p: p["idx"])
        for mon, idx in eps[eid]["first_violation"].items():
            if idx is None:
                continue
            p = ps[idx]
            # earlier samples of this instance plus the RESET zeros before it
            prev = [q["seq"] for q in ps[:idx]] + [ps[0]["seq"] - 1, ps[0]["seq"] - 2]
            if any((mon, s) in first for s in prev):
                early[mon] += 1
            v = first.get((mon, p["seq"]))
            if v is None:
                missing[mon] += 1
                continue
            assert v["t_a"] == p["t_a"], "t_a mismatch between publisher log and verdict"
            events.append(dict(mon=mon, inst=k, ep=eid, seq=p["seq"], t_a=p["t_a"],
                               recv=v["t_recv"] - p["t_a"], feed=v["t_feed"] - p["t_a"],
                               b=v["t_b"] - p["t_a"], D=v["t_c"] - p["t_a"]))
    res = dict(run=os.path.basename(run), n_published=len(pub), n_verdicts=len(sink),
               missing=dict(missing), early=dict(early), extra=dict(extra), events=events)
    json.dump(res, open(os.path.join(run, "events.json"), "w"))
    from collections import Counter
    c = Counter(e["mon"] for e in events)
    print(os.path.basename(run), dict(c), "missing", dict(missing), "early", dict(early),
          "extra", dict(extra))
    for mon in TH:
        D = sorted(e["D"] / 1e6 for e in events if e["mon"] == mon)
        if D:
            print(f"  {mon:10} n={len(D)} p50={D[len(D)//2]:.2f} ms max={D[-1]:.2f} ms")


if __name__ == "__main__":
    main(sys.argv[1])
