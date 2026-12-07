#!/bin/bash
# src/gz_tuning/utils/run_trunc.sh -- instrumented active-only UT-B rerun of seeds 100-159 (N=40) for the truncation / coverage diagnostics: <prior_scale>
source /home/claude/venv312/bin/activate; cd /home/claude/qdot
sc=$1; out=/home/claude/results/trunc_x${sc}
todo=""; for s in $(seq 100 159); do [ -f $out/claim1_samp_utB_seed$s.json ] || todo="$todo,$s"; done; todo=${todo#,}
[ -z "$todo" ] && { echo done; exit 0; }
python claim1_rmse.py --options samp_utB --seeds $todo --arms active --out $out --resample tempered --truth prior --init matched --channel sampled \
  --n_particles 40 --prior_scale $sc --vg_max_mult 1.5 --sweep_points 10 --n_steps 40 --batched 2>&1 | grep "^\[\|Error\|Traceback"
