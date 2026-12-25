#!/usr/bin/env bash
# Repeats configurations in which every sample is complete when it is evaluated.
# Each replicate starts fresh containers for every configuration and uses its own random order.
# Results: runs/rep01/<config>/ ... A finished run is skipped, so the script can be restarted.
#   usage: REPS=5 N=500 ./run_replicates.sh        (about 6 min per run, 1.5 h per replicate)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; N=${N:-500}; REPS=${REPS:-5}
docker info >/dev/null 2>&1 || { echo "Docker is not running"; exit 1; }
docker image inspect rv-latency:latest >/dev/null 2>&1 || { echo "image rv-latency:latest is missing"; exit 1; }
# ONLY: names to repeat. Default: the three engines on the core path at 2000 background msg/s. ONLY=all: all 15.
ONLY=${ONLY:-"nats_rtlola_bg2k nats_monpoly_bg2k nats_tessla_bg2k"}
CFG=$(sed -n "/<<'CFG'/,/^CFG/p" "$HERE/run_all.sh" | awk -v only="$ONLY" 'BEGIN{n=split(only,o," "); for(i=1;i<=n;i++) S[o[i]]=1}
  NF==5 && $4=="tick" && (only=="all" || ($1 in S))')
[ -n "$CFG" ] || { echo "no configuration matches"; exit 1; }
fail=0
for r in $(seq 1 "$REPS"); do
  rep=$(printf 'rep%02d' "$r"); mkdir -p "$HERE/runs/$rep"
  while read -r name eng tr cl bg; do
    d="$HERE/runs/$rep/$name"
    [ -s "$d/events.json" ] && continue
    if "$HERE/run_config.sh" "$rep/$name" "$eng" "$tr" "$cl" "$bg" "$N" > "$d.out" 2>&1 < /dev/null; then
      python3 "$HERE/extract.py" "$d" | head -1
    else
      echo "FAILED $rep/$name"; fail=1
    fi
  done < <(echo "$CFG" | python3 -c 'import random,sys; L=sys.stdin.read().splitlines(); random.Random(20261225+int(sys.argv[1])).shuffle(L); print("\n".join(L))' "$r")
done
exit $fail
