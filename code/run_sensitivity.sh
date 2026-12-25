#!/bin/bash
# Sensitivity analyses: windowed ROCOF, ramp limits and held setpoints.
cd "$(dirname "$0")"
PY=python3
echo "start $(date '+%F %T')"
/usr/bin/time -p $PY s2_rocof_window.py --workers 4 > ../results/s2_rocof_window.log 2>&1; echo "rocof rc=$? $(date '+%T')"
/usr/bin/time -p $PY s2_ramp_hold_post.py --workers 4 > ../results/s2_ramp_hold_post.log 2>&1; echo "ramphold rc=$? $(date '+%T')"
