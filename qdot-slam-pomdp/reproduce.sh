#!/bin/bash
# qdot-slam-pomdp/reproduce.sh
# One-command reproduction of the reported experiments.   usage: bash reproduce.sh <check|smoke|full|tables> [results_root=./repro_out] [workers=2]
#   check   verify the pre-registration hashes (frozen primary methods, mismatch spec, frontier spec); no computation
#   smoke   3-5 seeds of: primary active arm, E_cm x1.3 mismatch row, Claim 2 joint+decoupled at C_cross 0.05, then smoke_check.py (a pipeline sanity check, NOT a statistical reproduction)
#   full    every stage in the order used for the paper (about 40 hours on 2 CPU cores in the sandbox; stages are resumable: per-seed files are skipped if present)
#   tables  rerun the analysis scripts on <results_root> and write tables/*.txt
# Seeds: 1000-1039 spent and 100-159 dev (not reproduced here); 2000-2199 fresh primary; 2000-2059 ablation, Part B, mismatch, frontier; 3000-3059 Claim 2.
# Environment: Python 3.12.3, pip install -r requirements.txt (CPU only).  Override REPO / EXP / UTILS if the layout differs.
set -u
MODE=${1:-check}; ROOT=$(realpath -m "${2:-./repro_out}"); W=${3:-2}
REPO=${REPO:-$(cd "$(dirname "$0")" && pwd)}; EXP=${EXP:-$REPO/src/gz_tuning/experiment}; UTILS=${UTILS:-$REPO/src/gz_tuning/utils}
G=$REPO/src/gz_tuning; export PYTHONPATH="$EXP:$G:$G/acquisition:$G/baselines:$G/belief:$G/control:$G/init:$G/simulator${PYTHONPATH:+:$PYTHONPATH}"   # the code imports its modules flat; utils/ is NOT added (utils/logging.py would shadow the standard library)
export QDOT_RESULTS="$ROOT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1
mkdir -p "$ROOT"
# (a) path shim: the frozen code hard-codes /home/claude/results for its prior-statistics cache; redirect that prefix to $ROOT without editing any hashed file
mkdir -p "$ROOT/_shim"; cat > "$ROOT/_shim/sitecustomize.py" <<'PYEOF'
import os, builtins
_SRC, _DST = "/home/claude/results", os.environ.get("QDOT_RESULTS", "")
def _r(p):
    return (_DST + p[len(_SRC):]) if (_DST and isinstance(p, str) and (p == _SRC or p.startswith(_SRC + "/"))) else p
if _DST:
    _ex, _mk, _op = os.path.exists, os.makedirs, builtins.open
    os.path.exists = lambda p: _ex(_r(p)); os.makedirs = lambda p, *a, **k: _mk(_r(p), *a, **k)
    builtins.open = lambda f, *a, **k: _op(_r(f), *a, **k)
    try:
        import numpy as _np
        _ld, _sv = _np.load, _np.savez; _np.load = lambda f, *a, **k: _ld(_r(f), *a, **k); _np.savez = lambda f, *a, **k: _sv(_r(f), *a, **k)
    except Exception: pass
PYEOF
export PYTHONPATH="$ROOT/_shim:$PYTHONPATH"
# (b) flat staging for the hash checks: the pre-registration scripts hash and read files next to themselves, but the repo keeps them in sub-packages
flat() { rm -rf "$ROOT/_flat"; mkdir -p "$ROOT/_flat"; find "$G" -type f \( -name '*.py' -o -name '*.json' -o -name '*.sh' \) -not -path '*/__pycache__/*' -not -name '__init__.py' -exec ln -sf {} "$ROOT/_flat/" \; ; }
cd "$EXP" || exit 2
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
# run a command over a seed range split into $W interleaved chains; each script skips existing per-seed outputs
chains() {  # chains <lo> <hi> <command template with {S} for the seed list>
  local lo=$1 hi=$2 tpl=$3 par S; for par in $(seq 0 $((W-1))); do
    S=$(seq $((lo+par)) $W $hi | paste -sd,); [ -n "$S" ] && ( eval "${tpl//\{S\}/$S}" ) &
  done; wait
}
# the exploratory wrappers (claim1_offsets.py, claim1_ecm.py) take the same arguments as claim1_rmse.py; run_rejuv.sh is reused with the script name swapped
rjw() { local w=$1; shift; local tmp="$ROOT/_run_$w.sh"; sed "s#python claim1_rmse.py#python $w#" "$UTILS/run_rejuv.sh" > "$tmp"; ARMS=active NP=40 bash "$tmp" "$1" "$2"; }
rj() { ARMS=${ARMS:-active} NP=40 EXTRA="${EXTRA:-}" bash "$UTILS/run_rejuv.sh" "$1" "$2"; }   # primary configuration (N=40, 7 rejuvenation checkpoints, sampled channel)
check() {
  log "freeze.py --verify (the readout-sigma amendment of 2026-11-05 legitimately changes exactly claim1_rmse.py and rejuvenation.py; anything else is a failure)"
  flat; out=$(cd "$ROOT/_flat" && python freeze.py --verify 2>&1); echo "$out" | tail -3
  bad=$(echo "$out" | grep -o "MISMATCH: \[.*\]" | tr -d "[]'" | sed 's/MISMATCH: //' | tr ',' '\n' | sed 's/ //g' | grep -v -x -E "claim1_rmse.py|rejuvenation.py" | grep -v '^$')
  [ -n "$bad" ] && { echo "UNEXPECTED hash changes: $bad"; return 1; }
  ( cd "$ROOT/_flat" && python mismatch_spec.py --verify && python frontier_spec.py --verify && python ecm_remedy_spec.py --verify && python offsets_aug_spec.py --verify && python offsets_aug_fresh_spec.py --verify && python claim3_timing_spec.py --verify ) && log "hash checks ok"
}
case $MODE in
check) check ;;
smoke)
  check || exit 1
  log "primary active arm, seeds 2000-2004";   chains 2000 2004 'ARMS=active rj {S} "$ROOT/primary"'
  log "mismatch E_cm x1.3, seeds 2000-2002";   chains 2000 2002 'EXTRA="--filter_ecm_mult 1.3" rj {S} "$ROOT/mm_ecm1.3"'
  log "Claim 2 joint and decoupled, C_cross 0.05, seeds 3000-3002"
  python claim2_decoupled.py joint 0.05 3000-3002 "$ROOT/c2"; python claim2_decoupled.py dec 0.05 3000-3002 "$ROOT/c2"
  python smoke_check.py "$ROOT" ;;
full)
  check || exit 1
  log "1 primary, 3 arms, seeds 2000-2199";  chains 2000 2199 'ARMS=active,active_random,sobol4d rj {S} "$ROOT/primary"'
  log "2 MAP baselines (Sobol and active readings)"; python baselines_map.py "$ROOT/primary" 2000-2199 "$ROOT/map_sobol" sobol4d 5,20,120; python baselines_map.py "$ROOT/primary" 2000-2199 "$ROOT/map_active" active 5,20,120
  log "3 black-box tuners (no prior / prior-informed)"; python endtoend_baselines.py 2000 2199 "$ROOT/e2e"; python endtoend_prior.py 2000 2199 "$ROOT/e2e_prior"
  log "4 Part B reference posterior";  python partB_prefix.py "$ROOT/primary" 2000-2059 "$ROOT/pb" 500
  log "5 ablation + frontier replays (k=3,5,7,12,24; seeds 2000-2059)"; python ablation_replay.py "$ROOT/primary" 2000-2059 "$ROOT/abl" full7,full24,smcfloor7,smcfloor24,smcens7,smcens24,full3,smcfloor3,smcens3,full5,smcfloor5,smcens5,full12,smcfloor12,smcens12
  log "6 Claim 2 (parallel arm, then fixed-background sensitivity), seeds 3000-3059"
  for L in 0 0.05 0.12; do for arm in joint dec dec_bg; do python claim2_decoupled.py $arm $L 3000-3059 "$ROOT/c2"; done; done
  log "7 mismatch curve, seeds 2000-2059"
  for row in "ecm0.5 --filter_ecm_mult 0.5" "ecm0.7 --filter_ecm_mult 0.7" "ecm0.9 --filter_ecm_mult 0.9" "ecm1.1 --filter_ecm_mult 1.1" "ecm1.3 --filter_ecm_mult 1.3" "ecm1.5 --filter_ecm_mult 1.5" "T0.5 --filter_T_mult 0.5" "T2 --filter_T_mult 2" "sig0.5 --filter_sigma_mult 0.5" "sig2 --filter_sigma_mult 2"; do
    set -- $row; lbl=$1; shift; chains 2000 2059 'EXTRA="'"$*"'" rj {S} "$ROOT/mm/'"$lbl"'"'; done
  log "8 exploratory offsets arm (20 seeds, magnitudes 0.5, 1, 2)"
  for m in 0.5 1 2; do chains 2000 2019 'OFFSET_MAG='$m' rjw claim1_offsets.py {S} "$ROOT/off/off'$m'"'; done
  log "9 E_cm remedy test (seeds 2000-2059): nominal at truth 0.21 / 0.39, grid filter at truth 0.21 / 0.30 / 0.39"
  GRID=0.15,0.2,0.25,0.3,0.35,0.4,0.45
  chains 2000 2059 'ECM_GRID=0.3 TRUTH_ECM=0.21 rjw claim1_ecm.py {S} "$ROOT/ecm/nom21"'; chains 2000 2059 'ECM_GRID=0.3 TRUTH_ECM=0.39 rjw claim1_ecm.py {S} "$ROOT/ecm/nom39"'
  for t in 0.21 0.30 0.39; do chains 2000 2059 'ECM_GRID='$GRID' TRUTH_ECM='$t' rjw claim1_ecm.py {S} "$ROOT/ecm/rem'${t#0.}'"'; done
  log "10 offsets, augmented-state filter: dev stopping-rule seeds 100-109 (magnitude 1) and the pre-registered fresh seeds 2100-2139 (magnitudes 0, 1, 2; augmented prior sd 2 vs nominal prior sd 0)"
  chains 100 109 'OFFSET_MAG=1 OFFSET_PRIOR_SD=2 rjw claim1_offsets_aug.py {S} "$ROOT/offaug/dev_aug"'; chains 100 109 'OFFSET_MAG=1 OFFSET_PRIOR_SD=0 rjw claim1_offsets_aug.py {S} "$ROOT/offaug/dev_nom"'
  for m in 1 2 0; do chains 2100 2139 'OFFSET_MAG='$m' OFFSET_PRIOR_SD=2 rjw claim1_offsets_aug.py {S} "$ROOT/offaug/aug'$m'"'; chains 2100 2139 'OFFSET_MAG='$m' OFFSET_PRIOR_SD=0 rjw claim1_offsets_aug.py {S} "$ROOT/offaug/nom'$m'"'; done
  log "11 Claim 3 timing (RUN LAST; needs an otherwise idle machine, one process at a time): N=40 and N=80, warm-up seed 2010 then timed seeds 2011-2020"
  for N in 40 80; do mkdir -p "$ROOT/c3_timing/N$N"; NP=$N ARMS=active bash -c 'sed "s#python claim1_rmse.py#python claim1_timing.py#" "'$UTILS'/run_rejuv.sh" > "'$ROOT'/_run_timing.sh"; bash "'$ROOT'/_run_timing.sh" 2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020 "'$ROOT'/c3_timing/N'$N'"'; done
  log "done; run: bash reproduce.sh tables $ROOT" ;;
tables)
  mkdir -p "$ROOT/tables"; T="$ROOT/tables"
  python fresh_summary.py "$ROOT/primary" > "$T/fresh_summary.txt"; python rank_table.py "$ROOT/primary" > "$T/rank_table.txt"
  python e2e_table.py "$ROOT/primary" "$ROOT/e2e" > "$T/e2e_table.txt"; python e2e_table.py "$ROOT/primary" "$ROOT/e2e_prior" > "$T/e2e_prior_table.txt"
  python patch_fresh_records.py "$ROOT/map_active" "$ROOT/map_active_patched" "$ROOT/pb" "$ROOT/pb_patched"; python patch_fresh_records.py "$ROOT/map_sobol" "$ROOT/map_sobol_patched" "$ROOT/pb" "$ROOT/pb_patched"
  python inference_frozen.py "$ROOT/primary" "$ROOT/map_sobol_patched" "$ROOT/primary" "$ROOT/map_active_patched" "$ROOT/pb_patched" > "$T/inference.txt"
  python abl_table.py "$ROOT/abl" > "$T/ablation.txt"; python frontier_paired.py "$ROOT/abl" > "$T/frontier_paired.txt"; python frontier_fig.py "$ROOT/abl" - "$T/frontier" > "$T/frontier_table.txt"
  for d in dec dec_bg; do python claim2_table.py "$ROOT/c2" $d 0,0.05,0.12 > "$T/claim2_$d.txt"; done
  MM=$(for r in ecm0.5 ecm0.7 ecm0.9 ecm1.1 ecm1.3 ecm1.5 T0.5 T2 sig0.5 sig2; do printf "%s=%s " $r "$ROOT/mm/$r"; done)
  python mismatch_curve_table.py "$ROOT/primary" $MM > "$T/mismatch_curve.txt"; python mismatch_extra.py "$ROOT/primary" "$ROOT/mm" > "$T/mismatch_extra.txt"; python identifiability_table.py "$ROOT/primary" "$ROOT/mm" > "$T/identifiability.txt"
  python offsets_table.py "$ROOT/primary" "$ROOT/off" > "$T/offsets.txt"
  python offsets_aug_table.py "$ROOT/offaug/dev_aug" "$ROOT/offaug/dev_nom" 100 109 > "$T/offsets_aug_dev.txt"
  for m in 1 2 0; do python offsets_aug_table.py "$ROOT/offaug/aug$m" "$ROOT/offaug/nom$m" 2100 2139 > "$T/offsets_aug_m$m.txt"; done
  python claim3_timing_table.py "$ROOT/c3_timing/N40" "$ROOT/c3_timing/N80" 2010 2011 2020 > "$T/claim3_timing.txt"
  python ecm_remedy_table.py "$ROOT/primary" "$ROOT/ecm/nom21" "$ROOT/ecm/nom39" "$ROOT/ecm/rem21" "$ROOT/ecm/rem30" "$ROOT/ecm/rem39" > "$T/ecm_remedy.txt"
  log "tables written to $T (compare with the paper's tables; agreement is statistical, see smoke_reference.json note)" ;;
*) echo "usage: bash reproduce.sh <check|smoke|full|tables> [results_root] [workers]"; exit 2 ;;
esac
