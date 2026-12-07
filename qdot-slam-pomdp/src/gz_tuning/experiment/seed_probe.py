# src/gz_tuning/experiment/seed_probe.py
"""Failure analysis of one seed: replay the (deterministic) active arm and dump the belief, then test whether the data
themselves prefer the truth or a different parameter set.
usage: python seed_probe.py <seed> <n_particles> <prior_scale> <sweep_points> [steps]      (run from the experiment directory)
Dumps at selected steps: per-parameter z, eigen-decomposition of the mixture covariance and the share of m2 carried by each
eigen-direction, top-weighted particles.  At the end: log-likelihood of ALL data seen (the stored (vg, y) log of this replay)
under (a) the true theta, (b) the weighted-mean belief, (c) every particle's mean -> max.  If (c) >= (a) - 3 the data cannot
tell the truth from the belief (ridge / second basin); if (a) >> (c) the filter lost a mode the data support (collapse)."""
import copy, sys
import numpy as np
from scipy.special import logsumexp
import claim1_rmse as C
from qarray_env import QArrayEnv
from kalman import vector_to_params
from candidate_search import select_next_measurement

seed, N, scale, sweep = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 120 - 8 * sweep
C.RESAMPLE_RULE, C.TRUTH_MODE, C.INIT, C.CHANNEL, C.N_PARTICLES = "tempered", "prior", "matched", "sampled", N
C.PRIOR_SCALE, C.SWEEP_POINTS, C.N_STEPS, C.BATCHED, C.RECORD_NIS = scale, sweep, steps, True, False
C.VG_RANGE = (0.0, 1.5 / 0.06)
assert sweep == 0, "this probe replays the no-Phase-0 configuration"
C.set_truth(seed)
rng = np.random.default_rng(seed)
pf = C.build_pf(rng, C.OPTION_SETS["samp_utB"])
pf.record_nis = False
gt = QArrayEnv(C.GROUND_TRUTH); noise = C.GaussianReadoutNoise(0.05); R = noise.R_matrix()
T = C.T; sd = C._prior_sd(); TV = C.TRUE_VEC
names = ["E_c1", "E_c2", "a1", "a2", "C_x"]; data = []

def dump(tag):
    mu = pf.weighted_mean_mu(); cov = pf.mixture_covariance(); err = mu - TV
    ev, U = np.linalg.eigh(cov); ev = np.maximum(ev, 1e-14); proj = (U.T @ err) ** 2 / ev
    w = np.array([p.weight for p in pf.particles]); w /= w.sum(); o = np.argsort(-w)[:3]
    print(f"\n[{tag}] m2={proj.sum():.1f}  z(err/sigma)={np.round(err/np.sqrt(np.diag(cov)),1)}  cond(cov in prior-SD units)={ev.max()/ev.min():.2e}")
    print("   mixture-cov eigenvalues (prior-SD^2 units):", np.array2string(ev / sd.mean() ** 2, precision=2), " m2 share per eigendirection:", np.round(proj, 1))
    j = int(np.argmin(ev)); print(f"   smallest-eigenvalue direction (loading on {names}): {np.round(U[:, j], 2)}")
    print("   truth:", np.round(TV, 4), "  belief mean:", np.round(mu, 4))
    for i in o: print(f"   particle w={w[i]:.2f} mu={np.round(pf.particles[i].kalman.mu, 4)} sd={np.round(np.sqrt(np.diag(pf.particles[i].kalman.Sigma)), 4)}")

def loglik(theta, data):
    env = QArrayEnv(vector_to_params(np.asarray(theta, float), E_cm_intra1=0.3, E_cm_intra2=0.3)); s2 = 0.05 ** 2; ll = 0.0
    for vg, y in data:
        pred = env.soft_prediction(np.asarray(vg), T=T)
        cand = C.local_candidate_states(pred[None, :], epsilon=0.02)
        z = -env.free_energy_at_candidates(cand, np.asarray(vg)) / (8.617333262145e-5 * T)
        lp = z - logsumexp(z)
        ll += logsumexp(lp - 0.5 * np.sum((np.asarray(y)[None, :] - cand) ** 2, axis=1) / s2)
    return float(ll)

dump("prior")
for step in range(steps):
    s = select_next_measurement(pf, R, w_discrete=1.0, w_continuous=1.0, vg_range=C.VG_RANGE, n_candidates=C.N_CANDIDATES, T=T,
                                seed_points=None, seed_fraction=0.5, seed_jitter_sigma=0.3, rng=rng, acquisition="argmax", batched=True)
    y = C.observe(gt, s.best_vg, rng, noise); data.append((np.asarray(s.best_vg).tolist(), np.asarray(y).tolist()))
    pf.update(y, s.best_vg, R, T=T, envs=s.envs, target_ess_frac=0.5)
    if C.should_resample(pf):
        pf.resample(rng, mu_jitter_scale=0.1)
    if step + 1 in (10, 40, steps): dump(f"after {step+1} measurements")
snap = C.snapshot(pf, steps); print(f"\nreplay final m2 = {snap['m2']:.1f}  (compare with the stored run)")
ll_t = loglik(TV, data); mu = pf.weighted_mean_mu(); ll_m = loglik(mu, data)
lls = np.array([loglik(p.kalman.mu, data) for p in pf.particles]); jb = int(np.argmax(lls))
print(f"log-likelihood of all {len(data)} readings:  truth {ll_t:.1f} | weighted-mean belief {ll_m:.1f} | best particle mean {lls.max():.1f} (particle {jb}, mu={np.round(pf.particles[jb].kalman.mu, 4)}) | median particle {np.median(lls):.1f}")
print("data prefer truth over best particle by", round(ll_t - lls.max(), 1), "nats")
