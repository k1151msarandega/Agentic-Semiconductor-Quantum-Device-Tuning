# src/gz_tuning/experiment/frontier_spec.py
"""Writes frontier_spec.json: pre-registration of (1) the multi-point frontier and (2) the E_cm scale-degeneracy regression, with file hashes, BEFORE the new runs.  usage: python frontier_spec.py [--verify]"""
import hashlib, json, os, sys
here = os.path.dirname(os.path.abspath(__file__)); F = ["ablation_replay.py", "frontier_paired.py", "frontier_fig.py", "identifiability_table.py", "claim1_rmse.py", "rejuvenation.py"]
SPEC = {"version": "frontier-ident-1", "written_on": "2026-11-06", "seeds": "2000-2059, all truths, n=120",
 "frontier": {"schedules": {"3": "moves at n=40,80,120", "5": "n=24,48,72,96,120", "7": "frozen schedule n=10,20,40,60,80,100,120 (non-uniform)", "12": "every 10 readings", "24": "every 5 readings"}, "variants": "full / smcfloor / smcens at each k; 24 sweeps per move; replay of the logged readings of the stored fresh_primary active arm, so acquisition is identical",
  "new_runs": "k=3,5,12 for all three families on 60 seeds; k=7 and 24 are the stored fresh ablation; wall-clock for every variant from 6 seeds (2000-2005) on an otherwise idle machine, inference replay only",
  "analysis": "paired (same seed) differences SMC-only minus full of log2 m2, log2 nRMSE, calibration distance |log2(m2/4.35)| (two-sided) and mean 90% coverage; 95% bootstrap CIs over seeds; reported per kernel",
  "not_claimed": "no 'exact budget threshold'; the report states whether the curves cross, and says so if they do not. Each claim names its kernel (the ensemble-kernel curve is non-monotone in sweeps)."},
 "identifiability": {"data": "stored mismatch runs: matched + E_cm x0.5,0.7,0.9,1.1,1.3,1.5, seeds 2000-2059, n=120", "framing": "an empirical test of a derived prediction; the argument is homogeneity (F linear in E, so the T=0 diagram is invariant under a common rescaling), the regression checks that the filter follows it under mismatch",
  "regressions": {"E_c": "log(E_c_hat/E_c_true) on log(1/m), m=1+delta: slope 1, intercept 0", "C_cross": "(C_hat-C_true) on delta*C_true: slope 1, intercept 0", "alpha": "log(alpha_hat/alpha_true) on log(1/m): slope 0"},
  "tolerances": {"E_c": "slope in [0.7,1.3], |intercept|<0.1", "C_cross": "slope in [0.7,1.3], |intercept|<0.01", "alpha": "slope in [-0.15,0.15]", "negative_controls": "T and sigma rows: median E_c_hat/E_c_true in [0.9,1.1]"},
  "uncertainty": "cluster bootstrap over seeds (all rows and dots of a seed resampled together); shrinkage toward the prior mean at large |delta| (slope somewhat under 1) does not refute the degeneracy",
  "disclosure": "the per-row median ratios (E_c 1.96, 1.42, 1.11, 0.91, 0.77, 0.67 against 1/m = 2.00, 1.43, 1.11, 0.91, 0.77, 0.67) and a pooled log-log slope of 0.94 were seen on 2026-11-05 BEFORE this spec was written; the prediction itself was derived beforehand from homogeneity. The tolerances are therefore not blind for E_c; the C_cross and alpha regressions and the negative controls have not been looked at.",
  "follow_up_not_run": "remedy test: E_cm as a seventh parameter or per-particle E_cm from a prior; predictions E_c coverage recovers, E_c posterior widens, success unchanged (new variant, to be pre-registered separately)"}}
h = {f: hashlib.sha1(open(os.path.join(here, f), "rb").read()).hexdigest() for f in F}
if "--verify" in sys.argv:
    old = json.load(open(os.path.join(here, "frontier_spec.json"))); bad = [f for f in F if old["file_sha1"][f] != h[f]]; print("FRONTIER SPEC MATCHES" if not bad else f"CHANGED: {bad}"); sys.exit(bool(bad))
json.dump({**SPEC, "file_sha1": h}, open(os.path.join(here, "frontier_spec.json"), "w"), indent=1); print("written")
