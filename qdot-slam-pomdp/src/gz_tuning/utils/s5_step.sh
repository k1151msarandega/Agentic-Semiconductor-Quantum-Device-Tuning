#!/bin/bash
# src/gz_tuning/utils/s5_step.sh
# one ~10-minute work slice for the zero-sweep, 2x configs: core A finishes the N=80 active-only run, then helps with N=40 all-arms; core B does N=40 all-arms from the top seeds.
cd /home/claude
ARMS=active,active_random,sobol4d,raster_strided
n80=$(ls results/s5_x2_sw0_N80_active 2>/dev/null | grep -c json)
if [ "$n80" -lt 60 ]; then (timeout 570 ./run_s5.sh 2 0 80 active 100 159 >/dev/null 2>&1 &); else (timeout 570 ./run_s5.sh 2 0 40 $ARMS 100 129 >/dev/null 2>&1 &); fi
(timeout 570 ./run_s5.sh 2 0 40 $ARMS 130 159 >/dev/null 2>&1 &)
sleep 575
echo "N80 active: $(ls results/s5_x2_sw0_N80_active | grep -c json)  N40 all-arms: $(ls results/s5_x2_sw0_N40_active_active_random_sob | grep -c json)"
