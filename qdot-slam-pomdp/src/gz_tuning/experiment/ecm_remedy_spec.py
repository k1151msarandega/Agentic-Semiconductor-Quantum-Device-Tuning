# src/gz_tuning/experiment/ecm_remedy_spec.py
"""Writes ecm_remedy_spec.json: pre-registration of the E_cm-marginalising remedy test, with file hashes, BEFORE the runs.  usage: python ecm_remedy_spec.py [--verify]"""
import hashlib, json, os, sys
here = os.path.dirname(os.path.abspath(__file__)); F = ["ecm_marginal.py", "claim1_ecm.py", "ecm_remedy_table.py", "claim1_rmse.py", "rejuvenation.py", "particle_filter.py", "sigma_points.py", "kalman.py", "ref_sampler.py", "task_success.py"]
SPEC = {"version": "ecm-remedy-1", "written_on": "2026-11-06", "status": "EXPLORATORY NEW VARIANT (not the frozen primary method); the frozen method files are unchanged and wrapped, never edited",
 "variant": "each particle carries a discrete E_cm drawn from the grid 0.15, 0.20, ..., 0.45 (uniform prior, particles spread over the grid by cycling); unscented moments evaluated per E_cm group; rejuvenation = fixed-E_cm exact-likelihood sweeps plus a reversible ridge move (E_cm*r, E_c/r, C_cross*r, alpha fixed, Jacobian 1/r) between neighbouring grid values; rebuilt covariance = pooled within-group covariance. N=40, same 7 checkpoints.",
 "checks_done": "a one-value grid (0.3) with truth 0.3 reproduces the stored primary run for seed 2002 bit for bit (m2 and the reading log)",
 "pilot_disclosure": "before this spec, dev seeds 100-102 were attempted as a pilot of runtime and sanity; only seed 100 finished (remedy m2 5.7, nRMSE 0.048; nominal filter on the same truth m2 334, nRMSE 0.534). Nothing else was looked at. Seeds 2000-2059 are untouched for this variant.",
 "design": "seeds 2000-2059; truth E_cm in {0.21, 0.30, 0.39} (x0.7, x1, x1.3 of the nominal 0.3; 0.21 and 0.39 are not on the grid); NOMINAL filter assumes E_cm=0.3 (T0.30 is the stored matched row); REMEDY filter uses the grid; paired by seed",
 "predictions_that_can_fail": {"R1": "at truth 0.21 and 0.39 the remedy row passes B1 (trimmed m2 <= 10) and B2 (every parameter's 90% coverage >= 0.75); the nominal rows are the control and must break (otherwise R1 is vacuous)",
  "R2": "the E_c posterior SD is wider with the remedy: median paired log2(remedy/nominal) > 0 with the 95% bootstrap CI excluding 0, at each truth",
  "R3": "plug-in success at n=120 (reachable truths) is not lower than the nominal row by more than 0.05 at any truth", "R4": "at truth 0.30 the remedy passes B1 and B2 (cost of not knowing E_cm does not break calibration)"},
 "descriptive_not_predicted": "margins (remedy/nominal), the remedy's posterior E_cm mean/SD, runtime",
 "reporting": "all rows reported; no tuning of the grid, the move or N after the first run; a failed prediction is reported as failed"}
h = {f: hashlib.sha1(open(os.path.join(here, f), "rb").read()).hexdigest() for f in F}
if "--verify" in sys.argv:
    old = json.load(open(os.path.join(here, "ecm_remedy_spec.json"))); bad = [f for f in F if old["file_sha1"][f] != h[f]]; print("ECM REMEDY SPEC MATCHES" if not bad else f"CHANGED: {bad}"); sys.exit(bool(bad))
json.dump({**SPEC, "file_sha1": h}, open(os.path.join(here, "ecm_remedy_spec.json"), "w"), indent=1); print("written")
