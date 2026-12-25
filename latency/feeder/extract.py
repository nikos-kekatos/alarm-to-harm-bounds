#!/usr/bin/env python3
"""Join publisher and sink logs of one run with the schedule: latency D of the first violating sample of every episode,
and missing or false alarms. usage: extract.py RUN_DIR N   Writes RUN_DIR/events.json; exit code 1 on any wrong alarm."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plan  # noqa: E402
run, n = sys.argv[1], int(sys.argv[2])
eps = json.load(open(os.path.join(HERE, "episodes.json")))["episodes"]
want = {sid * 1000000 + k: e for sid in range(plan.STREAMS) for k, (_, e, first) in enumerate(plan.stream(sid, eps, n)) if first}
pub = {r["sid"] * 1000000 + r["seq"]: r["t_a"] for r in map(json.loads, open(os.path.join(run, "pub.jsonl")))}
got = {}
for v in map(json.loads, open(os.path.join(run, "sink.jsonl"))):
    if v["key"] not in got or v["t_c"] < got[v["key"]]["t_c"]: got[v["key"]] = v
missing, false = sorted(set(want) - set(got)), sorted(set(got) - set(want)); ev = []
for k in sorted(set(want) & set(got), key=pub.get):
    v, t = got[k], pub[k]; assert v["t_a"] == t
    ev.append(dict(mon="m_t65", key=k, ep=want[k], t_a=t, recv=v["t_recv"] - t, feed=v["t_feed"] - t, b=v["t_b"] - t, D=v["t_c"] - t))
json.dump(dict(run=os.path.basename(run), n_published=len(pub), missing=len(missing), false=len(false), events=ev), open(os.path.join(run, "events.json"), "w"))
D = sorted(e["D"] / 1e6 for e in ev)
print(run, "alarms", len(ev), "missing", len(missing), "false", len(false), "span s", round((ev[-1]["t_a"] - ev[0]["t_a"]) / 1e9, 1) if ev else None,
      "median ms", D[len(D) // 2] if D else None, "p99", D[int(.99 * len(D))] if D else None, "max", D[-1] if D else None)
sys.exit(bool(missing or false or not ev))
