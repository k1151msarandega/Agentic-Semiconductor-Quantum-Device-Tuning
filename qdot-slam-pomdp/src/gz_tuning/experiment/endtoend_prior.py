# src/gz_tuning/experiment/endtoend_prior.py
"""PRIOR-INFORMED variant of endtoend_baselines.py.  Same three tuners, same physics-free score, same recommendation rule and budget, but they get the SAME PRIOR INFORMATION the filter has:
(1) the first reading is at the prior-mean device's plug-in target voltage v0 (that voltage alone succeeds on ~0.37 of truths with no data), and (2) the search box is the prior's 5-95% range of the
target voltage per gate (estimated once from 300 prior draws, seeds 90000-90299, none of them a benchmark truth), clipped to the gate box.  Nelder-Mead starts at v0.  The no-prior numbers are the
other file.  Still no physics model.
Original description: End-to-end black-box tuners (no physics model): each chooses its own gate voltages within the measurement budget and is scored on a physics-free
objective, the squared distance between the reading and the target occupation,  score(v) = || y(v) - (1,1,1,1) ||^2,  y = the simulator's sampled readout.
Recommendation after n readings = the measured voltage with the lowest score so far (the same rule for every tuner).  Success / margin are then
evaluated on the true device exactly as for the filter (ground state at that voltage == target; margin = d_centre / Chebyshev radius).
Tuners: random search | Nelder-Mead (box centre start, restarts from random points when it converges early) | GP-BO (Matern-5/2 ARD GP, expected improvement over 3000 random + local candidates, 8 random initial points).
usage: python endtoend_prior.py <seed_lo> <seed_hi> <out_dir> [budget=120]   (run from the experiment directory; same truths as the grid: prior_scale 2, gate box 1.5/0.06)"""
import json, os, sys, time, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
import claim1_rmse as C
import task_success as TS
from qarray_env import QArrayEnv

warnings.filterwarnings("ignore")
lo, hi, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; BUDGET = int(sys.argv[4]) if len(sys.argv) > 4 else 120
C.TRUTH_MODE, C.PRIOR_SCALE, C.CHANNEL = "prior", 2.0, "sampled"; C.VG_RANGE = (0.0, 1.5 / 0.06); VMAX = C.VG_RANGE[1]
from types import SimpleNamespace as _NSP
from kalman import vector_to_params as _v2p
def prior_box():
    cache = "/home/claude/results/e2e_prior_box.npz"
    if os.path.exists(cache): z = np.load(cache); return z["lo"], z["hi"], z["v0"]
    cs = []
    for k in range(300):
        C.set_truth(90000 + k)
        try: v = TS.DeviceGeometry(C.GROUND_TRUTH, VMAX).region_centre_vg()
        except Exception: v = None
        if v is not None: cs.append(v)
    cs = np.array(cs); lo, hi = np.clip(np.percentile(cs, 5, axis=0), 0, VMAX), np.clip(np.percentile(cs, 95, axis=0), 0, VMAX)
    pm = _NSP(particles=[_NSP(weight=1.0, kalman=_NSP(params=_v2p(C.prior_stats()[1], E_cm_intra1=0.3, E_cm_intra2=0.3)))])
    v0 = np.clip(TS.PlugInDecision(pm, T=C.T, vg_max=VMAX).choose(np.random.default_rng(4242))[0], lo, hi)
    np.savez(cache, lo=lo, hi=hi, v0=v0); print("prior box lo", lo.round(2), "hi", hi.round(2), "v0", v0.round(2), "(from", len(cs), "reachable prior draws)"); return lo, hi, v0
LO, HI, V0 = prior_box()
TARGET = np.ones(4); NS = [1, 2, 3, 5, 8, 10, 20, 40, 80, 120]; os.makedirs(out, exist_ok=True)

class Budget(Exception): pass

class Problem:
    def __init__(self, gt, noise, rng):
        self.gt, self.noise, self.rng, self.v, self.s = gt, noise, rng, [], []
    def __call__(self, v):
        if len(self.s) >= BUDGET: raise Budget()
        v = np.clip(np.asarray(v, float), LO, HI); y = C.observe(self.gt, v, self.rng, self.noise)
        self.v.append(v); self.s.append(float(np.sum((y - TARGET) ** 2))); return self.s[-1]

def run_random(p, rng):
    try:
        p(V0)
        while True: p(rng.uniform(LO, HI))
    except Budget: pass

def run_nm(p, rng):
    x0 = V0.copy()
    try:
        while True:
            minimize(p, x0, method="Nelder-Mead", options={"initial_simplex": x0 + np.vstack([np.zeros(4), np.diag(0.2 * (HI - LO))]), "xatol": 1e-3, "fatol": 1e-3, "maxfev": BUDGET})
            x0 = rng.uniform(LO, HI)                                          # converged early: restart elsewhere inside the prior box
    except Budget: pass

def run_gpbo(p, rng):
    try:
        p(V0)
        for _ in range(7): p(rng.uniform(LO, HI))
        while True:
            X = (np.array(p.v) - LO) / (HI - LO); y = np.array(p.s); mu_y, sd_y = y.mean(), y.std() + 1e-9
            k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.full(4, 0.3), length_scale_bounds=(0.03, 3.0), nu=2.5) + WhiteKernel(0.05, (1e-4, 1.0))
            gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=0, random_state=int(rng.integers(1 << 30))).fit(X, (y - mu_y) / sd_y)
            best = X[int(np.argmin(y))]
            cand = np.vstack([rng.uniform(0, 1, (2000, 4)), np.clip(best + 0.05 * rng.standard_normal((1000, 4)), 0, 1)])
            m, s = gp.predict(cand, return_std=True); f0 = (y.min() - mu_y) / sd_y; z = (f0 - m) / np.maximum(s, 1e-9)
            ei = (f0 - m) * norm.cdf(z) + s * norm.pdf(z); p(LO + cand[int(np.argmax(ei))] * (HI - LO))
    except Budget: pass

def evaluate(tg, poly, v):
    A, b, centre, rad = poly; occ = tg.env.query(v); u = tg.cgd @ v
    return {"success": bool(np.all(occ == TARGET)), "margin": (float(np.linalg.norm(u - centre)) / rad) if centre is not None and rad > 0 else float("nan")}

for seed in range(lo, hi + 1):
    fn = os.path.join(out, f"e2ep_seed{seed}.json")
    if os.path.exists(fn): continue
    C.set_truth(seed); gt = QArrayEnv(C.GROUND_TRUTH); tg = TS.DeviceGeometry(C.GROUND_TRUTH, VMAX); poly = tg.target_polytope(); noise = C.GaussianReadoutNoise(0.05); t0 = time.time()
    res = {"seed": seed, "reachable": poly[2] is not None, "methods": {}}
    for name, fn_ in (("random", run_random), ("nelder_mead", run_nm), ("gp_bo", run_gpbo)):
        rng = np.random.default_rng(10_000_000 + seed * 10 + len(res["methods"])); p = Problem(gt, noise, rng); fn_(p, rng); res["methods"][name] = {}
        for n in NS:
            j = int(np.argmin(p.s[:n])); res["methods"][name][str(n)] = {**evaluate(tg, poly, p.v[j]), "best_score": p.s[j]}
    json.dump(res, open(fn, "w"))
    print(f"[seed {seed}] reach={res['reachable']} " + " ".join(f"{m}@120:{'ok' if r['120']['success'] else 'x'}/{r['120']['margin']:.2f}" for m, r in res["methods"].items()) + f" ({time.time()-t0:.0f}s)", flush=True)
