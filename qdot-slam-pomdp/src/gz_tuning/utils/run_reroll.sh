#!/bin/bash
# src/gz_tuning/utils/run_reroll.sh -- control: same truths, N=40, filter random stream rerolled (offset 7777): <prior_scale> <comma-separated seeds>
source /home/claude/venv312/bin/activate; cd /home/claude/qdot
sc=$1; out=/home/claude/results/reroll_x${sc}_N40
todo=""; for s in ${2//,/ }; do [ -f $out/claim1_samp_utB_seed$s.json ] || todo="$todo,$s"; done; todo=${todo#,}
[ -z "$todo" ] && { echo done; exit 0; }
python claim1_rmse.py --options samp_utB --seeds $todo --arms active --out $out --resample tempered --truth prior --init matched --channel sampled \
  --n_particles 40 --prior_scale $sc --vg_max_mult 1.5 --sweep_points 10 --n_steps 40 --batched --filter_seed_offset 7777 2>&1 | grep "^\[\|Error\|Traceback"
