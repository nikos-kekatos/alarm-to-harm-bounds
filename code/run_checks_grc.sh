#!/bin/bash
# Resumable per step (a finished step is skipped).
cd "$(dirname "$0")"
PY=python3
R=../results
[ -f $R/r3_grc_disconnect.json ] || $PY r3_grc_disconnect.py || exit 1
echo STEP1_DONE
[ -f $R/r3_margin.json ] || $PY r3_margin.py --workers 4 || exit 1
echo STEP2_DONE
[ -f $R/r3_kofn.json ] || $PY r3_kofn.py --workers 4 || exit 1
echo STEP3_DONE
echo R3_ALL_DONE
