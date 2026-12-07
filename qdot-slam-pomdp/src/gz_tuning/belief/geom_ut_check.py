# src/gz_tuning/belief/geom_ut_check.py
"""Are the UT-B sigma-point geometries correct?  For particles drawn from the prior (x0 hint = the particle's own simulator solution, as in
the filter) and Sigma = lam * prior variance, solve the geometry at every sigma point exactly as unscented_moments does (Newton, LM fallback)
and test the E_c constraint residual max|diag(cdd_inv) - [E1,E1,E2,E2]| of what comes out.
usage: python geom_ut_check.py [n_particles] [prior_scale] [lam]"""
import sys
import numpy as np, jax.numpy as jnp
import sigma_points as SP
import ref_sampler as RS
from qarray_env import QArrayEnv, InfeasibleDeviceParamsError
from kalman import vector_to_params

n = int(sys.argv[1]) if len(sys.argv) > 1 else 150; scale = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0; lam = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
rng = np.random.default_rng(0); mean, sd, strata = RS.prior_spec(scale); res_newton = []; res_final = []; sim_feasible = []; n_newton_bad = 0; n_pts = 0; bad_particles = 0
psd = np.array([*sd, 0.04 * scale]); Sig = np.diag(lam * psd ** 2)
while n_pts < n * 11:
    mu = np.empty(5); mu[:4] = mean + sd * rng.standard_normal(4); k = rng.integers(3); mu[4] = abs(strata[k][0] + strata[k][1] * rng.standard_normal())
    try: env = QArrayEnv(vector_to_params(mu, E_cm_intra1=0.3, E_cm_intra2=0.3))
    except InfeasibleDeviceParamsError: continue
    pts, _ = SP.sigma_points(mu, Sig, 1.0)
    for j in range(1, 11):                                                 # same feasibility shrink as unscented_moments
        d = pts[j] - mu; s = 1.0
        for q in range(4):
            lb = 0.25 * mu[q]
            if mu[q] + d[q] < lb and d[q] < 0: s = min(s, (mu[q] - lb) / (-d[q]))
        pts[j] = mu + s * d
    lx = np.repeat(np.log(np.diag(env._Cdd))[None], 11, axis=0)
    with np.errstate(all="ignore"):
        ci, cg = SP._geom_batch(0.3, 0.3)(jnp.asarray(pts), jnp.asarray(lx)); ci = np.array(ci); cg = np.array(cg)
    tgt = np.stack([pts[:, 0], pts[:, 0], pts[:, 1], pts[:, 1]], axis=1)
    nb = ~np.all(np.isfinite(ci), axis=(1, 2)); n_newton_bad += int(nb.sum())
    if nb.any():
        with np.errstate(all="ignore"):
            ci2, cg2 = SP._geom_batch_lm(0.3, 0.3)(jnp.asarray(pts), jnp.asarray(lx)); ci2 = np.array(ci2)
        ci = np.where(nb[:, None, None], ci2, ci)
    r = np.abs(np.stack([np.diag(c) for c in ci]) - tgt).max(axis=1); res_final += list(r); n_pts += 11
    for j in np.where(r > 1e-6)[0]:                                          # is the failing point a device the simulator can build?
        try: QArrayEnv(vector_to_params(pts[j], E_cm_intra1=0.3, E_cm_intra2=0.3)); sim_feasible.append(True)
        except InfeasibleDeviceParamsError: sim_feasible.append(False)
    bad_particles += int((r > 1e-6).any())
r = np.array(res_final)
print(f"{n} particles x 11 sigma points (scale {scale}, lam {lam}): Newton not converged at {n_newton_bad} points ({n_newton_bad / len(r):.1%}); "
      f"after LM fallback: residual > 1e-6 at {int((r > 1e-6).sum())} points ({(r > 1e-6).mean():.1%}), in {bad_particles} particles ({bad_particles / n:.1%}); max residual {np.nanmax(r):.2e}")
print(f"   of the {len(sim_feasible)} wrong-geometry points, the simulator CAN build {int(sum(sim_feasible))} (so a better solver would fix them) and cannot build {len(sim_feasible) - int(sum(sim_feasible))} (infeasible devices)")
