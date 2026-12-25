#!/usr/bin/env bash
# Temperature monitor of the feeder on the core NATS path at 2000 background messages per second.
# A short test of each engine first, then REPS runs per engine in random order with fresh containers.
# Finished runs are skipped, so the script can be restarted.   usage: REPS=5 N=29 ./run_feeder.sh   (about 6.5 min per run)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; LAT="$(dirname "$HERE")"; REPS=${REPS:-5}; N=${N:-29}
IMG=rv-latency:latest; NET=rvlat; V=(-v "$LAT:/lat")
cleanup() { docker rm -f lat-nats lat-mon lat-sink lat-bg lat-pub >/dev/null 2>&1; }
ready() { for _ in $(seq 120); do docker logs "$1" 2>&1 | grep -q READY && return 0; sleep 0.5; done; echo "$1 not ready"; docker logs "$1" 2>&1 | tail -5; return 1; }
one() {  # one RUN_DIR(relative to latency/runs) ENGINE N
  local out="$LAT/runs/$1"; [ -s "$out/ok" ] && return 0
  mkdir -p "$out"; cleanup
  { echo "$1 monitor=m_t65 engine=$2 transport=nats bg=2000 n=$3"; date -u +%Y-%m-%dT%H:%M:%SZ; echo "host: $(uptime)"; } > "$out/config.txt"
  docker run -d --name lat-nats --network $NET nats:2.14.5 -js >/dev/null; sleep 2
  docker run -d --name lat-mon --network $NET "${V[@]}" $IMG python3 -u /lat/feeder/monitor.py --engine "$2" >/dev/null; ready lat-mon || return 1
  docker run -d --name lat-sink --network $NET "${V[@]}" $IMG python3 -u /lat/sink.py --transport nats --out "/lat/runs/$1/sink.jsonl" >/dev/null; ready lat-sink || return 1
  docker run -d --name lat-bg --network $NET "${V[@]}" $IMG python3 -u /lat/feeder/publisher.py --mode bg >/dev/null; sleep 5
  docker run --rm --name lat-pub --network $NET "${V[@]}" $IMG python3 -u /lat/feeder/publisher.py --n "$3" --log "/lat/runs/$1/pub.jsonl" > "$out/publisher.log" 2>&1
  sleep 5; docker stats --no-stream --format '{{.Name}} cpu={{.CPUPerc}} mem={{.MemUsage}}' > "$out/docker_stats.txt" 2>&1
  docker stop -t 30 lat-bg >/dev/null; docker logs lat-bg > "$out/bg.log" 2>&1; docker stop -t 10 lat-sink >/dev/null
  docker logs lat-mon > "$out/lat-mon.log" 2>&1; cleanup
  python3 "$HERE/extract.py" "$out" "$3" && date > "$out/ok"
}
docker image inspect $IMG >/dev/null 2>&1 || { echo "image $IMG is missing"; exit 1; }
docker network inspect $NET >/dev/null 2>&1 || docker network create $NET >/dev/null
trap cleanup EXIT
for e in rtlola monpoly tessla; do one "feeder_test/$e" $e 2 || { echo "TEST FAILED $e"; exit 1; }; done
echo "TEST PASSED $(date +%T)"; fail=0
for r in $(seq "$REPS"); do
  for e in $(python3 -c 'import random,sys; L=["rtlola","monpoly","tessla"]; random.Random(20261226+int(sys.argv[1])).shuffle(L); print(*L)' "$r"); do
    one "$(printf 'rep%02d' "$r")/feeder_${e}_bg2k" "$e" "$N" || { echo "FAILED rep$r $e"; fail=1; }
  done
done
echo "ALL DONE fail=$fail $(date +%T)"; exit $fail
