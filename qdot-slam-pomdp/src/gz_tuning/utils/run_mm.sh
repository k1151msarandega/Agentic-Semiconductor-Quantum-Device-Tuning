#!/bin/bash
# src/gz_tuning/utils/run_mm.sh -- model-mismatch grid (filter assumes a wrong E_cm,intra or temperature), N=40, 2x, no Phase 0, active arm, seeds 100-129.
# Each call works (two cores, <= 9.5 min) on the first unfinished condition; finished seeds are skipped.  usage: run_mm.sh
export UT_FEASIBILITY=shrink; cd /home/claude
conds=("mm_e110|--filter_ecm_mult 1.1" "mm_e130|--filter_ecm_mult 1.3" "mm_e150|--filter_ecm_mult 1.5" "mm_T120|--filter_T_mult 1.2" "mm_T080|--filter_T_mult 0.8")
for c in "${conds[@]}"; do
  tag=${c%%|*}; flags=${c#*|}
  if [ "$(ls results/${tag}_x2_sw0_N40_active 2>/dev/null | wc -l)" -lt 30 ]; then
    ( PFX=$tag EXTRA="$flags" timeout 560 ./run_s5.sh 2 0 40 active 100 114 >/dev/null 2>&1 ) &
    ( PFX=$tag EXTRA="$flags" timeout 560 ./run_s5.sh 2 0 40 active 115 129 >/dev/null 2>&1 ) &
    wait; break
  fi
done
for c in "${conds[@]}"; do tag=${c%%|*}; echo "$tag: $(ls results/${tag}_x2_sw0_N40_active 2>/dev/null | wc -l)/30"; done
