#!/bin/bash
# src/gz_tuning/utils/run_vs.sh -- verified-stop runs (no Phase 0, 2x width). Resumable: finished seeds are skipped.
# usage: run_vs.sh <n_particles> <seed_lo> <seed_hi>     runs thr 0.90/0.95 on one core and 0.99 on the other, 9 minutes max
source /home/claude/venv312/bin/activate; cd /home/claude/qdot
out=/home/claude/results/vs_x2_N$1
( timeout 540 bash -c "python verified_stop.py 0.95 $2 $3 $1 2.0 $out; python verified_stop.py 0.90 $2 $3 $1 2.0 $out" 2>&1 | grep "^\[seed\|Error\|Traceback" > /dev/null ) &
( timeout 540 python verified_stop.py 0.99 $2 $3 $1 2.0 $out 2>&1 | grep "^\[seed\|Error\|Traceback" > /dev/null ) &
wait
for t in 0.9 0.95 0.99; do echo "thr $t: $(ls $out/verified_thr${t}_seed*.json 2>/dev/null | wc -l) seeds"; done
