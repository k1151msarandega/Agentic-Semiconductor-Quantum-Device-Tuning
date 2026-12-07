# src/gz_tuning/experiment/verified_stop.py
"""Stopping rule WITH a confirming reading (Schuff-style verification), evaluated by re-running the loop.
Active arm, no Phase 0.  After each measurement (every step up to CHECK_ALL, afterwards on TASK_STEPS only) the plug-in decision
(v*, P(target|belief)) is computed.  If P >= thr, ONE confirming reading is taken at v* (counted in the budget, and used as data:
the filter is updated with it).  The run stops iff the reading's nearest integer occupation equals the target; otherwise it continues.
usage: python verified_stop.py <thr> <seed_lo> <seed_hi> <n_particles> <prior_scale> <out_dir>     (run from the experiment directory)
Per seed it records: reachable, stopped, n_total at stop (including confirmations), n_confirm_fail, success and margin of the stop decision,
and the same quantities for the UNVERIFIED rule (first crossing, no confirmation) from the same run for a paired comparison."""
import json, os, sys, time
import numpy as np
import claim1_rmse as C
from qarray_env import QArrayEnv
from candidate_search import select_next_measurement

thr, lo, hi, N, scale, out = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
BUDGET, CHECK_ALL = 120, 20
C.RESAMPLE_RULE, C.TRUTH_MODE, C.INIT, C.CHANNEL, C.N_PARTICLES = "tempered", "prior", "matched", "sampled", N
C.PRIOR_SCALE, C.SWEEP_POINTS, C.N_STEPS, C.BATCHED, C.RECORD_NIS = scale, 0, BUDGET, True, False
C.VG_RANGE = (0.0, 1.5 / 0.06)
TARGET = np.array([1.0, 1.0, 1.0, 1.0])
os.makedirs(out, exist_ok=True)

def decide(pf, n):
    t = C.task_snapshot(pf, n)
    return t if "error" not in t else None

for seed in range(lo, hi + 1):
    fn = os.path.join(out, f"verified_thr{thr:g}_seed{seed}.json")
    if os.path.exists(fn): continue
    t0 = time.time()
    C.set_truth(seed); rng = np.random.default_rng(seed)
    pf = C.build_pf(rng, C.OPTION_SETS["samp_utB"])
    gt = QArrayEnv(C.GROUND_TRUTH); noise = C.GaussianReadoutNoise(0.05); R = noise.R_matrix(); T = C.T
    res = {"seed": seed, "thr": thr, "N": N, "scale": scale, "reachable": None, "first_cross": None, "verified": None, "n_confirm_fail": 0}
    used, step = 0, 0
    while used < BUDGET:
        s = select_next_measurement(pf, R, w_discrete=1.0, w_continuous=1.0, vg_range=C.VG_RANGE, n_candidates=C.N_CANDIDATES, T=T,
                                    seed_points=None, seed_fraction=0.5, seed_jitter_sigma=0.3, rng=rng, acquisition="argmax", batched=True)
        y = C.observe(gt, s.best_vg, rng, noise); pf.update(y, s.best_vg, R, T=T, envs=s.envs, target_ess_frac=0.5); used += 1
        if C.should_resample(pf): pf.resample(rng, mu_jitter_scale=0.1)
        if not (used <= CHECK_ALL or used in C.TASK_STEPS or used == BUDGET): continue
        t = decide(pf, used)
        if t is None: continue
        if res["reachable"] is None: res["reachable"] = bool(t["reachable"])
        if t["p_belief"] < thr: continue
        rec = {"n": used, "success": t["success"], "margin": t["margin"], "p_belief": t["p_belief"]}
        if res["first_cross"] is None: res["first_cross"] = rec                          # the unverified rule would stop here
        if used + 1 > BUDGET: break
        v = np.asarray(t["v_star"]); yc = C.observe(gt, v, rng, noise); pf.update(yc, v, R, T=T, envs=None, target_ess_frac=0.5); used += 1
        if C.should_resample(pf): pf.resample(rng, mu_jitter_scale=0.1)
        if np.all(np.rint(np.asarray(yc)) == TARGET):
            res["verified"] = {**rec, "n_total": used, "success": t["success"], "margin": t["margin"]}; break
        res["n_confirm_fail"] += 1
    if res["reachable"] is None: res["reachable"] = False
    json.dump(res, open(fn, "w"))
    print(f"[seed {seed} thr {thr:g}] reach={res['reachable']} first_cross={res['first_cross'] and res['first_cross']['n']} "
          f"verified={res['verified'] and (res['verified']['n_total'], res['verified']['success'])} fails={res['n_confirm_fail']} ({time.time()-t0:.0f}s)", flush=True)
