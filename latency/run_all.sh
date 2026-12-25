#!/usr/bin/env bash
# Full E4 latency campaign (about 2 h).  Each line: NAME ENGINE TRANSPORT CLOSE BG_STREAMS.
# Background msg/s = max(1, round(BG_STREAMS*5ms/50ms)) per 5 ms batch: 100 -> 2000/s, 500 -> 10000/s,
# 5 -> 200/s (one message per batch; the 5 stream ids then cycle at 40 Hz each, measured 200.0/s).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
N=${N:-500}
while read -r name eng tr cl bg; do
  [ -z "$name" ] && continue
  "$HERE/run_config.sh" "$name" "$eng" "$tr" "$cl" "$bg" "$N" > "$HERE/runs/$name.out" 2>&1
  python3 "$HERE/extract.py" "$HERE/runs/$name" | head -1
done <<'CFG'
nats_rtlola_idle      rtlola  nats   tick 0
nats_rtlola_bg2k      rtlola  nats   tick 100
nats_rtlola_bg10k     rtlola  nats   tick 500
nats_monpoly_idle     monpoly nats   tick 0
nats_monpoly_bg2k     monpoly nats   tick 100
nats_monpoly_bg10k    monpoly nats   tick 500
nats_tessla_idle      tessla  nats   tick 0
nats_tessla_bg2k      tessla  nats   tick 100
nats_tessla_bg10k     tessla  nats   tick 500
nats_monpoly_nt_idle  monpoly nats   none 0
nats_monpoly_nt_bg2k  monpoly nats   none 100
nats_tessla_nt_idle   tessla  nats   none 0
nats_tessla_nt_bg2k   tessla  nats   none 100
fabric_rtlola_idle    rtlola  fabric tick 0
fabric_monpoly_idle   monpoly fabric tick 0
fabric_tessla_idle    tessla  fabric tick 0
fabric_rtlola_bg200   rtlola  fabric tick 5
fabric_monpoly_bg200  monpoly fabric tick 5
fabric_tessla_bg200   tessla  fabric tick 5
CFG
