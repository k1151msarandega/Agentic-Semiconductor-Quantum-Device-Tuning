#!/bin/bash
# src/gz_tuning/utils/run_s5.sh -- step 5 (sweep-length grid at a fixed 120-measurement total). Skips finished seeds.
# EXTRA="<more claim1_rmse flags>" e.g. EXTRA="--filter_ecm_mult 1.3" for the mismatch runs.
# PFX=<prefix> (default s5) names the results folder; s6 = runs with the sigma-point geometry residual check.
# usage: run_s5.sh <prior_scale> <sweep_pts_per_line: 0|3|5|10> <n_particles> <arms comma list> <seed_lo> <seed_hi>
# sweep measurements = 8 * pts (0, 24, 40, 80); active/control steps = 120 - 8*pts.   Output: results/s5_x<w>_sw<pts>_N<N>_<armtag>
source /home/claude/venv312/bin/activate; cd /home/claude/qdot
sc=$1; pts=$2; N=$3; arms=$4; tag=$(echo $arms | tr ',' '_' | cut -c1-24); out=/home/claude/results/${PFX:-s5}_x${sc}_sw${pts}_N${N}_${tag}
steps=$((120 - 8*pts))
todo=""; for s in $(seq $5 $6); do [ -f $out/claim1_samp_utB_seed$s.json ] || todo="$todo,$s"; done; todo=${todo#,}
[ -z "$todo" ] && { echo "$out done"; exit 0; }
python claim1_rmse.py --options samp_utB --seeds $todo --arms $arms --out $out --resample tempered --truth prior --init matched --channel sampled \
  --n_particles $N --prior_scale $sc --vg_max_mult 1.5 --sweep_points $pts --n_steps $steps --batched $EXTRA 2>&1 | grep "^\[\|Error\|Traceback"
