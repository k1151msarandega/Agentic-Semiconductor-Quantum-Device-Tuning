#!/bin/bash
# src/gz_tuning/utils/run_rejuv.sh
# In-loop resample-move rejuvenation, active arm, N=40, 2x prior, no Phase 0, shrink geometry (default).  env ARMS (default active), NP (default 40), EXTRA (extra claim1_rmse flags, e.g. --filter_ecm_mult 1.3), KOFF (set to --kalman_off for the SMC-only ablation; 3rd arg empty string = no moves).  usage: run_rejuv.sh <seeds comma list> <out_dir> [rejuv checkpoints]
cd "$(dirname "$0")/../experiment" 2>/dev/null || cd /home/claude/qdot
python claim1_rmse.py --options samp_utB --seeds "$1" --arms "${ARMS:-active}" --out "$2" --resample tempered --truth prior --init matched --channel sampled \
  --n_particles "${NP:-40}" --prior_scale 2.0 --vg_max_mult 1.5 --sweep_points 0 --n_steps 120 --batched --rejuv "${3-10,20,40,60,80,100,120}" $KOFF $EXTRA
