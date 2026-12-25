#!/usr/bin/env python3
"""Store the trace facts quoted in Sec. 7.4.

Reads latency/trace/episodes.json (gen_episodes.py) and counts
  * the distinct worst-case witnesses the episodes are cut from,
  * the witnesses whose sample just before the target's first violation
    has |value| exactly equal to the monitor threshold (as published, i.e.
    the 12-decimal string parsed back to float),
  * episodes per target monitor.
Writes results/e4_trace_checks.json.  Read-only on its input.
"""
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "latency", "trace", "episodes.json")
OUT = os.path.join(HERE, "..", "results", "e4_trace_checks.json")
MON_DEF = {"m_f005": ("f1", 0.05), "m_f010": ("f1", 0.10),
           "m_ace005": ("ace1", 0.05), "m_ptie002": ("ptie", 0.02)}


def main():
    E = json.load(open(SRC))
    pre = E["meta"]["pre"]
    eps = E["episodes"]
    at_thr, not_at = 0, []
    for i, e in enumerate(eps):
        sig, th = MON_DEF[e["target"]]
        fv = e["first_violation"][e["target"]]
        assert fv == pre, (i, fv)
        prev = abs(float(e["samples"][fv - 1][sig]))
        if prev == th:
            at_thr += 1
        else:
            not_at.append(dict(index=i, target=e["target"], row=e["row"],
                               prev_sample=e["samples"][fv - 1][sig], threshold=th))
    out = dict(meta=dict(source="latency/trace/episodes.json", script="code/trace_checks.py",
                         note="one episode list entry per witness (gen_episodes.py); the 519 "
                              "episodes per configuration are replays of these witnesses"),
               n_witnesses=len(eps),
               witnesses_per_target=dict(Counter(e["target"] for e in eps)),
               prev_sample_exactly_at_threshold=at_thr,
               prev_sample_not_at_threshold=not_at,
               s_silent_samples=E["meta"]["s_silent"], dt=E["meta"]["dt"])
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"{len(eps)} witnesses; previous sample exactly at threshold: {at_thr}")


if __name__ == "__main__":
    main()
