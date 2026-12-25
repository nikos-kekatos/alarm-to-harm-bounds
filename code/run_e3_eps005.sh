#!/bin/bash
# Slack with background imbalance eps = 0.005: run, extend and certify stages. Resumable.
set -ex
cd "$(dirname "$0")"
date
python3 run_e3_slack_eps.py run --out ../results/e3_slack_eps005.json --ramps inf --workers 4
/usr/bin/time -p python3 run_e3_slack_eps.py extend --out ../results/e3_slack_eps005.json --workers 2
/usr/bin/time -p python3 run_e3_slack_eps.py certify --out ../results/e3_slack_eps005.json --workers 2
date
