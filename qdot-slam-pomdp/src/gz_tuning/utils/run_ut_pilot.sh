#!/bin/bash
# src/gz_tuning/utils/run_ut_pilot.sh -- variant pilot: <option> <prior_scale> <seed_lo> <seed_hi>   (benchmark v2: 1.5/alpha0 box, 80-pt sweep + 40 steps, N=40, batched; skips finished seeds)
source /home/claude/venv312/bin/activate; cd /home/claude/qdot
opt=$1; sc=$2; out=/home/claude/results/ut_pilot_x${sc}
todo=""; for s in $(seq $3 $4); do [ -f $out/claim1_${opt}_seed$s.json ] || todo="$todo,$s"; done; todo=${todo#,}
[ -z "$todo" ] && { echo "$opt x$sc done"; exit 0; }
python claim1_rmse.py --options $opt --seeds $todo --arms active,active_random,sobol4d,raster_strided --out $out --resample tempered --truth prior --init matched \
  --channel sampled --n_particles 40 --prior_scale $sc --vg_max_mult 1.5 --sweep_points 10 --n_steps 40 --batched 2>&1 | grep "^\[\|Error\|Traceback"
