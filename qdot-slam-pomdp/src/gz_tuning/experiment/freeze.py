# src/gz_tuning/experiment/freeze.py
"""Writes (or verifies, with --verify) the FROZEN METHOD CONFIGURATION: file hashes of every module that defines the filter / benchmark, plus the pre-registered settings.
Anything that changes a hash after the freeze invalidates the fresh-seed run.   usage: python freeze.py [--verify] [path=frozen_config.json]"""
import hashlib, json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
FILES = ["particle_filter.py", "kalman.py", "sigma_points.py", "ref_sampler.py", "rejuvenation.py", "claim1_rmse.py", "candidate_search.py", "task_success.py", "qarray_env.py", "noise_model.py",
         "particle_init.py", "model_options.py", "local_candidates.py", "bald.py", "fim.py", "batched_fim.py", "coarse_sweep.py", "run_rejuv.sh"]
CFG = {
  "version": "freeze-1.1", "frozen_on": "2026-11-01", "amended_on": "2026-11-02",
  "amendments": ["2026-11-02, before any fresh seed: Part B (reference posterior at n=5, 20, 120) is pre-registered on the first 60 fresh seeds only; MAP baselines, end-to-end tuners (with and without prior information) and the inference Part A are run on all 200.", "2026-11-02, before any fresh seed was run: rejuvenation.rejuvenate / claim1_rmse now pass the filter's ASSUMED T and E_cm to the exact likelihood used by the moves (defaults 100 and 0.3, so default behaviour is unchanged; checked bit-identical on seed 128). Needed so the mismatch study tests a filter whose moves share its wrong assumptions."],
  "method": {"filter_variant": "samp_utB (ModelOptions likelihood_cov=R, thermal=kB, jacobian=jax, kalman_update=ekf, tempering=single, likelihood=mixture, kalman_noise=ut_slr, resample_kernel=legacy)",
             "n_particles": 40, "resample": "tempered (ESS-triggered), mu_jitter_scale 0.1", "init": "matched, init_lambda 0.5",
             "geometry_fix": "UT_FEASIBILITY=shrink (default): halve unscented offsets up to 8x until the geometry residual < 1e-6; centre never moved",
             "rejuvenation": {"checkpoints": [10, 20, 40, 60, 80, 100, 120], "sweeps": 24, "proposal": "alternating cloud-scale RW (2.38^2/5 * adaptive scale * cov) and inflated global RW (0.15 * prior SD)", "post_move_sigma": "0.25 * sample covariance", "weights": "1/M",
                              "target": "exact generative-model posterior over ALL readings so far (ref_sampler.loglik + prior_logpdf)", "infeasible_particles": "revert to pre-move mean"},
             "noise_model": "Gaussian readout sigma 0.05, 'sampled' channel (Boltzmann-sampled occupation), T=100 (kB convention), E_cm_intra fixed 0.3",
             "acquisition": "two-dial argmax over 20 candidates, batched Jacobians; Phase 0 OFF (sweep_points 0)", "n_steps": 120},
  "benchmark": {"name": "v2", "gate_box": "[0, 1.5/0.06] per gate", "prior_scale_primary": 2.0, "prior_scale_secondary": 1.0, "truths": "drawn from the feasibility-truncated prior (QArrayEnv-buildable, C_cross>0)",
                "success": "ground state at the recommended voltage == (1,1,1,1), reachable truths only", "margin": "d_centre / Chebyshev radius of the target polytope", "reading_counts": [5, 20, 40, 80, 120]},
  "seeds": {"spent": "1000-1039", "dev": "100-159", "fresh_primary": "2000-2199", "fresh_ablation_subset": "2000-2059", "fresh_partB_subset": "2000-2059 (reference-posterior prefixes cost ~9 min per seed)"},
  "primary_run": {"arms": ["active", "active_random", "sobol4d"], "seeds": "2000-2199", "N": 40, "checkpoints": "7"},
  "ablation_preregistered": {"rows": ["full7", "full24", "smcfloor7", "smcfloor24", "smcens7", "smcens24"], "mode": "replay of the full-7 filter's logged active readings (inference only; acquisition identical)", "seeds": "2000-2059",
                             "equivalence_margins": {"paired_nRMSE_difference_CI95_within": 0.01, "paired_log2_trimmed_m2_difference_CI95_within": 0.5, "n": [40, 80, 120]},
                             "diagnostics": ["weight ESS and distinct particles before every move", "wall-clock and move cost on one idle machine"],
                             "wording_rule": "equivalence is claimed only if both CIs fall inside the margins; otherwise report 'equal accuracy, weak evidence of ...' as the data say"},
  "statistics": ["95% cluster bootstrap over seeds", "paired exact McNemar on success", "paired Wilcoxon on log2 margin ratio / log m2", "tails defined m2 > 45", "false alarms counted over all truths", "effects across n are directional unless corrected for multiplicity"],
  "roadmap_not_in_freeze": ["adaptive move trigger (ESS drop or NIS alarm)", "telegraph / latching / offset mismatch arms", "larger-N SMC"],
}
BASELINE_FILES = ["endtoend_baselines.py", "endtoend_prior.py", "baselines_map.py", "partB_prefix.py", "ablation_replay.py", "abl_table.py", "rank_table.py", "loop_table.py", "e2e_table.py", "inference_frozen.py", "mismatch_table.py", "ref_compare.py", "freeze.py"]
def digest(files=None):
    files = files or FILES
    return _digest(files)
def _digest(FILES):
    return {f: hashlib.sha1(open(os.path.join(here, f) if os.path.exists(os.path.join(here, f)) else os.path.join(here, "..", "utils", f), "rb").read()).hexdigest() for f in FILES if os.path.exists(os.path.join(here, f)) or os.path.exists(os.path.join(here, "..", "utils", f))}
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--baselines" in sys.argv:
        path = args[0] if args else os.path.join(here, "frozen_baselines.json"); h = digest(BASELINE_FILES)
        if "--verify" in sys.argv:
            old = json.load(open(path)); bad = [f for f in h if old.get(f) != h[f]]; print("BASELINE SCRIPTS MATCH" if not bad else f"MISMATCH: {bad}"); sys.exit(0 if not bad else 1)
        json.dump(h, open(path, "w"), indent=1); print("baseline scripts hashed:", len(h)); sys.exit(0)
    path = args[0] if args else os.path.join(here, "frozen_config.json"); h = digest()
    combined = hashlib.sha1(json.dumps(h, sort_keys=True).encode() + json.dumps(CFG, sort_keys=True).encode()).hexdigest()
    if "--verify" in sys.argv:
        old = json.load(open(path)); bad = [f for f in h if old["file_sha1"].get(f) != h[f]]
        print("FROZEN CONFIG MATCHES" if not bad and old["config_sha1"] == combined else f"MISMATCH: {bad or 'config text'}"); sys.exit(0 if not bad else 1)
    json.dump({**CFG, "file_sha1": h, "config_sha1": combined}, open(path, "w"), indent=1); print("config_sha1", combined)
