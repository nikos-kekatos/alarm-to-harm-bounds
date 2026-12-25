#!/bin/bash
# post-mitigation slack for both disturbance levels. Resumable per file.
cd "$(dirname "$0")"
[ -f ../results/e7_postmit_eps0.json ] || python3 postmit.py --eps 0 --out ../results/e7_postmit_eps0.json --workers 3
[ -f ../results/e7_postmit_eps005.json ] || python3 postmit.py --eps 0.005 --out ../results/e7_postmit_eps005.json --workers 3
