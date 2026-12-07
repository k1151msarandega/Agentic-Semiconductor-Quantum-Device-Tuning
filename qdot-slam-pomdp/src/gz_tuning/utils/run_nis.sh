#!/bin/bash
# src/gz_tuning/utils/run_nis.sh  -- NIS decomposition runs: same config as the full-vs-diagonal comparison (N=40, 1x prior, default box, 80-pt sweep + 40 steps)
source /home/claude/venv312/bin/activate; cd /home/claude/qdot
opt=$1; out=/home/claude/results/nis_N40
todo=""; for s in 6 8 10 18 11 12 15 19; do [ -f $out/claim1_${opt}_seed$s.json ] || todo="$todo,$s"; done; todo=${todo#,}
[ -z "$todo" ] && { echo "$opt done"; exit 0; }
python claim1_rmse.py --options $opt --seeds $todo --arms active --out $out --resample tempered --truth prior --init matched --channel sampled --n_particles 40 --record_nis --batched 2>&1 | grep "^\["
