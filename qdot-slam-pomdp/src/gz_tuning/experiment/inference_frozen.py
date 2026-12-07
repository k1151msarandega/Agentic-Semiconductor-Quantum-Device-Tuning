# src/gz_tuning/experiment/inference_frozen.py
"""INFERENCE comparison (not an end-to-end tuner comparison): given the SAME readings, does the filter's structure matter?
Every estimator is scored under the same decision rule ("plug-in at a point estimate": v* = centre of the target region of theta_hat) and, for the filter,
also under its own Bayes decision (v* maximising belief-averaged P(target)), because margin rewards the plug-in rule and hedging costs margin.
Part A (Sobol readings, n = 5/20/120):  filter-Bayes | filter plug-in at its posterior mean | DE-MAP | L-BFGS | Nelder-Mead  + theta-error (nRMSE in prior-SD units).
Part B (the filter's own 120 active readings, optionally the reference posterior mean):  filter mean | DE-MAP | reference posterior mean: plug-in task metrics + nRMSE.
Paired tests per n against the filter (exact McNemar on success, Wilcoxon on log2 margin).  Reachable truths only.
FROZEN-CONFIG version: Part B at n=5, 20, 120 with the exact reference posterior (partB_prefix.py output) scored under BOTH decision rules (plug-in at the posterior mean; Bayes decision under the belief),
reported twice: against the filter's plug-in and against the filter's Bayes decision.  Wording rule: no significant difference = 'indistinguishable on task success', never 'not a better estimator'.
usage: python inference_frozen.py <sobol_filter_dir> <map_sobol_dir> <active_filter_dir> <map_active_dir> <partB_dir>      (run from the experiment directory)"""
import glob, json, sys
from types import SimpleNamespace as NS
import numpy as np
from scipy.stats import binomtest, wilcoxon
import claim1_rmse as C
import task_success as TS
from kalman import vector_to_params

C.TRUTH_MODE, C.PRIOR_SCALE = "prior", 2.0; C.VG_RANGE = (0.0, 1.5 / 0.06)
rng = np.random.default_rng(0); SD = np.array([0.5895, 0.5816, 0.0283, 0.028, 0.059])        # empirical prior SDs at 2x (the nRMSE units used throughout)
ld = lambda d, pat, key="seed": {json.load(open(f))[key]: json.load(open(f)) for f in glob.glob(f"{d}/{pat}")}

def plugin(seed, theta, n):
    C.set_truth(seed)
    pf = NS(particles=[NS(weight=1.0, kalman=NS(params=vector_to_params(np.asarray(theta, float), E_cm_intra1=0.3, E_cm_intra2=0.3)))])
    try: return TS.evaluate_task(pf, C.GROUND_TRUTH, T=C.T, vg_max=C.VG_RANGE[1], rng=np.random.default_rng(777_000 + n))
    except Exception: return {"success": False, "margin": float("nan")}

def nrmse(theta, truth): return float(np.sqrt(np.mean(((np.asarray(theta) - np.asarray(truth)) / SD) ** 2)))
def snap(r, arm, n): return next(x for x in r["arms"][arm] if x["n"] == n)
def ci(v, f):
    v = np.asarray(v, float); b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(3000)]; return f"{f(v):.2f} [{np.nanpercentile(b, 2.5):.2f},{np.nanpercentile(b, 97.5):.2f}]"

def report(title, methods, seeds, ns, base):
    print(f"\n=== {title}: {len(seeds)} reachable truths ===\n   success [CI] | median margin [CI] | mean nRMSE   (paired vs '{base}': success discordant pairs base-other, McNemar p | median margin ratio other/base, Wilcoxon p)")
    for n in ns:
        print(f" n={n}")
        for k, g in methods.items():
            t = [g(s, n) for s in seeds]; ok = [float(x["success"]) for x in t]; mg = [x["margin"] for x in t]; line = f"   {k:34s} {ci(ok, np.mean)} | {ci(mg, np.nanmedian)} | {np.mean([x['nrmse'] for x in t]):.3f}"
            if k != base:
                tb = [methods[base](s, n) for s in seeds]; a = np.array([float(x["success"]) for x in tb]); b = np.array(ok); fw, bw = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
                pm = binomtest(fw, fw + bw, 0.5).pvalue if fw + bw else 1.0
                lr = np.log2(np.maximum(mg, 1e-3) / np.maximum([x["margin"] for x in tb], 1e-3)); lr = lr[np.isfinite(lr)]; pw = wilcoxon(lr).pvalue if np.any(lr != 0) else 1.0
                line += f"   || {fw}-{bw} p={pm:.3f} | x{2 ** np.median(lr):.2f} p={pw:.3f}"
            print(line)

# ---------------- Part A
FS, MS = ld(sys.argv[1], "claim1_samp_utB_seed*.json"), ld(sys.argv[2], "map_*_seed*.json")
seeds = sorted(s for s in MS if MS[s]["reachable"] and s in FS)
cache = {}
def filt_mean(s, n):
    r = FS[s]; x = snap(r, "sobol4d", n); return np.array(r["truth"]) + np.array(x["err"])
def A_bayes(s, n): t = snap(FS[s], "sobol4d", n)["task"]; return {**t, "nrmse": snap(FS[s], "sobol4d", n)["nrmse"]}
def A_mean(s, n):
    if ("m", s, n) not in cache: cache[("m", s, n)] = {**plugin(s, filt_mean(s, n), n), "nrmse": nrmse(filt_mean(s, n), FS[s]["truth"])}
    return cache[("m", s, n)]
def A_map(name): return lambda s, n: {**MS[s]["est"][f"{name}@{n}"]["task"], "nrmse": nrmse(MS[s]["est"][f"{name}@{n}"]["theta"], MS[s]["truth"])}
report("Part A: Sobol readings", {"filter, Bayes decision": A_bayes, "filter, plug-in at posterior mean": A_mean, "DE-MAP, plug-in": A_map("de_map"),
       "L-BFGS, plug-in": A_map("lbfgs"), "Nelder-Mead, plug-in": A_map("nm")}, seeds, (5, 20, 120), "filter, plug-in at posterior mean")

# ---------------- Part B (n = 5, 20, 120; the filter's own active readings)
FA, MA = ld(sys.argv[3], "claim1_samp_utB_seed*.json"), ld(sys.argv[4], "map_*_seed*.json"); PB = ld(sys.argv[5], "pb_seed*.json")
seeds = sorted(s for s in MA if MA[s]["reachable"] and s in FA and s in PB)
def B_mean(s, n):
    mu = np.array(FA[s]["truth"]) + np.array(snap(FA[s], "active", n)["err"]); return {**plugin(s, mu, n), "nrmse": nrmse(mu, FA[s]["truth"])}
def B_bayes(s, n): x = snap(FA[s], "active", n); return {**x["task"], "nrmse": x["nrmse"]}
def B_map(s, n): e = MA[s]["est"][f"de_map@{n}"]; return {**e["task"], "nrmse": nrmse(e["theta"], MA[s]["truth"])}
def B_refp(s, n): x = PB[s]["n"][str(n)]; return {**x["ref_plugin"], "nrmse": x["ref_nrmse"]}
def B_refb(s, n): x = PB[s]["n"][str(n)]; return {**x["ref_bayes"], "nrmse": x["ref_nrmse"]}
M = {"filter, plug-in at posterior mean": B_mean, "filter, Bayes decision": B_bayes, "DE-MAP, plug-in": B_map, "reference posterior, plug-in at mean": B_refp, "reference posterior, Bayes decision": B_refb}
report("Part B vs filter plug-in", M, seeds, (5, 20, 120), "filter, plug-in at posterior mean")
report("Part B vs filter Bayes decision", M, seeds, (5, 20, 120), "filter, Bayes decision")
