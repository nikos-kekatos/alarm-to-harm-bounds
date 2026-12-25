#!/usr/bin/env bash
# Fast check (default): recompute the time-to-harm sweep and regenerate the tables, then compare.
# --full: recompute the linear programs of both case studies (several hours).
set -euo pipefail
cd "$(dirname "$0")"
T=$(mktemp -d); cp -R code latency results "$T/"; cd "$T/code"
run() { echo "== $*"; "$@" > "$T/log.txt" 2>&1 || { tail -20 "$T/log.txt"; echo "FAILED: $*"; exit 1; }; }
if [ "${1:-}" = "--full" ]; then
  rm -f ../results/e7_postmit_*.json ../results/r3_*.json
  run python3 run_e2_lfc_grc.py
  run python3 run_e3_slack.py; run python3 extend_e3_slack.py; run python3 certify_e3_slack.py
  run bash run_e3_eps005.sh; run bash run_postmit.sh
  run python3 r2_grc_committed.py --workers 4; run python3 summarize_r2_grc.py; run bash run_checks_grc.sh
  run python3 r3_grc_pulse.py; run python3 s1_grc_blind.py; run python3 s2_grc_margin.py
  run bash run_sensitivity.sh
  for p in l1v l1t osc; do run python3 feeder/run_e5_feeder.py $p --procs 4; done
  run python3 feeder/run_e5_slack.py; run python3 feeder/run_e5_slack_thermal.py
  run python3 feeder/r3_thermal_post.py
fi
run python3 run_e2_lfc_ramp.py
run python3 s2_order_check.py
run python3 summarize_r1.py
run python3 make_tables.py
run python3 s2_summarize.py
run python3 s1_latency_decisive.py
run python3 latency_replicates.py
run python3 latency_blocklen.py
run python3 latency_feeder.py
run python3 feeder/make_e5_table.py
run python3 make_insurance_table.py
(cd ../latency && run python3 analyze.py --table-only)
cd - > /dev/null
rc=0
for f in results/*.tex; do
  if cmp -s "$f" "$T/$f"; then echo "same  $f"; else echo "DIFF  $f"; rc=1; fi
done
python3 - "$T" <<'PY' || rc=1
import json, sys
def close(a, b):
    if isinstance(a, dict): return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a if "wall" not in k)
    if isinstance(a, list): return len(a) == len(b) and all(map(close, a, b))
    if isinstance(a, float) and isinstance(b, (int, float)): return a == b or abs(a - b) <= 1e-6 * max(1, abs(a))
    return a == b
f = "results/e2_lfc_ramp.json"
ok = close(json.load(open(f)), json.load(open(sys.argv[1] + "/" + f)))
print(("same  " if ok else "DIFF  ") + f); sys.exit(not ok)
PY
rm -rf "$T"; exit $rc
