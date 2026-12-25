#!/usr/bin/env bash
# One latency configuration: brokers + monitor node + sink (+ gateway) (+ background load)
# + target publisher, all as containers on one Docker network (one kernel clock).
#   usage: run_config.sh NAME ENGINE TRANSPORT CLOSE BG_STREAMS [N]
#   ENGINE rtlola|monpoly|tessla  TRANSPORT nats|fabric  CLOSE tick|none  BG_STREAMS 0|<streams at 20 Hz>
set -euo pipefail
NAME=$1; ENGINE=$2; TRANSPORT=$3; CLOSE=$4; BG=$5; N=${6:-210}
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/runs/$NAME"; rm -rf "$OUT"; mkdir -p "$OUT"
IMG=rv-latency:latest; NET=rvlat
V=(-v "$HERE:/lat")
cleanup() { docker rm -f lat-nats lat-mqtt lat-mon lat-gw lat-sink lat-bg >/dev/null 2>&1 || true; }
cleanup
docker network inspect $NET >/dev/null 2>&1 || docker network create $NET >/dev/null
echo "$NAME engine=$ENGINE transport=$TRANSPORT close=$CLOSE bg=$BG n=$N" | tee "$OUT/config.txt"
date -u +%Y-%m-%dT%H:%M:%SZ >> "$OUT/config.txt"; echo "host: $(uptime)" >> "$OUT/config.txt"

docker run -d --name lat-nats --network $NET nats:2.14.5 -js >/dev/null
if [ "$TRANSPORT" = fabric ]; then
  docker run -d --name lat-mqtt --network $NET -v "$HERE/docker/mosquitto.conf:/mosquitto/config/mosquitto.conf:ro" eclipse-mosquitto:2 >/dev/null
fi
sleep 2
docker run -d --name lat-mon --network $NET "${V[@]}" $IMG python3 -u /lat/monitor.py \
  --engine $ENGINE --transport $TRANSPORT --close $CLOSE >/dev/null
for i in $(seq 1 120); do docker logs lat-mon 2>&1 | grep -q READY && break; sleep 0.5; done
if [ "$TRANSPORT" = fabric ]; then
  docker run -d --name lat-gw --network $NET "${V[@]}" $IMG python3 -u /lat/fabric_gateway.py >/dev/null
  for i in $(seq 1 60); do docker logs lat-gw 2>&1 | grep -q READY && break; sleep 0.5; done
fi
docker run -d --name lat-sink --network $NET "${V[@]}" $IMG python3 -u /lat/sink.py \
  --transport $TRANSPORT --out /lat/runs/$NAME/sink.jsonl >/dev/null
for i in $(seq 1 120); do docker logs lat-sink 2>&1 | grep -q READY && break; sleep 0.5; done
if [ "$BG" != 0 ]; then
  docker run -d --name lat-bg --network $NET "${V[@]}" $IMG python3 -u /lat/publisher.py \
    --mode bg --transport $TRANSPORT --streams $BG --duration 3600 >/dev/null
  sleep 5   # background load reaches steady state before the target stream starts
fi
docker run --rm --name lat-pub --network $NET "${V[@]}" $IMG python3 -u /lat/publisher.py \
  --mode target --transport $TRANSPORT --n $N --log /lat/runs/$NAME/pub.jsonl | tee "$OUT/publisher.log"
sleep 5
docker stats --no-stream --format '{{.Name}} cpu={{.CPUPerc}} mem={{.MemUsage}}' > "$OUT/docker_stats.txt" 2>&1 || true
[ "$BG" != 0 ] && docker stop -t 30 lat-bg >/dev/null && docker logs lat-bg > "$OUT/bg.log" 2>&1
docker stop -t 10 lat-sink >/dev/null
for c in lat-mon lat-gw lat-sink; do docker logs $c > "$OUT/$c.log" 2>&1 || true; done
cleanup
echo "done $NAME: $(wc -l < "$OUT/sink.jsonl") verdicts"
