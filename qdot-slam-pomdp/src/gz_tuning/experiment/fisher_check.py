"""
R6 check: categorical Fisher information of the occupation channel, J(vg) = sum_k grad P_k grad P_k^T / P_k,
with P_k = softmax(-F_k / (kB T)) over the local candidate states, evaluated at the TRUE theta.

  * theta is extended to 7 dims (E_c1, E_c2, a1, a2, C_cross, E_cm_intra1, E_cm_intra2); the 5-D information
    for fixed E_cm is the 5x5 sub-block.
  * parameters are log-scaled (u = log theta) so eigenvectors read as relative changes.
  * J is summed (a) over a dense scrambled-Sobol sample of vg (what is identifiable) and (b) over the logged
    measurement points of each arm (what the acquisition actually excited).
  * check 6: at two-candidate (single-dot) boundary points, H^T R^-1 H should equal J * P(1-P)/sigma^2.

Usage: python fisher_check.py [results_dir] [n_sobol_log2]
"""
from __future__ import annotations

import glob
import json
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np

warnings.filterwarnings("ignore")
from scipy.stats import qmc

from kalman import DEFAULT_SCALE
from local_candidates import local_candidate_states
from qarray_env import DeviceParams, QArrayEnv
from qarray_jax import _maxwell_form, jax_observation_jacobian, solve_c_self_jax

KB = 8.617333262145e-5
T = 100.0
SIGMA = 0.05
VG_RANGE = (0.0, 1.0 / 0.06)
NAMES = ["E_c1", "E_c2", "a1", "a2", "C_x", "Ecm1", "Ecm2"]
TRUE = DeviceParams(E_c1=2.1, E_c2=2.1, alpha1=0.06, alpha2=0.06, E_cm_intra1=0.3, E_cm_intra2=0.3,
                    cross_capacitance=0.05)
THETA0 = np.array([2.1, 2.1, 0.06, 0.06, 0.05, 0.3, 0.3])
ENV = QArrayEnv(TRUE)
LOG_X0 = jnp.array(np.log(np.diag(ENV._Cdd)))


def probs(u, vg, cand):
    th = jnp.exp(u)
    E1, E2, a1, a2, cx, m1, m2 = th
    c_self = solve_c_self_jax(jnp.array([E1, E1, E2, E2]), cx, a1, a2, m1, m2, LOG_X0)
    cinv, cgd = _maxwell_form(c_self, cx, a1, a2, m1, m2)
    diff = cand - cgd @ vg
    F = jnp.einsum("ki,ij,kj->k", diff, cinv, diff)
    z = -F / (KB * T)
    return jax.nn.softmax(z)


_dprobs = jax.jit(jax.jacobian(probs, argnums=0))
_probs = jax.jit(probs)
U0 = jnp.array(np.log(THETA0))


def info_at(vg):
    """Return (J 7x7 in log-params, n_candidates, P, dP) at one vg; J=0 if a single candidate."""
    pred = ENV.soft_prediction(vg, T=T)
    cand = local_candidate_states(pred[None, :], epsilon=0.02)
    if cand.shape[0] == 1:
        return np.zeros((7, 7)), 1, None, None, pred, cand
    P = np.asarray(_probs(U0, jnp.array(vg), jnp.array(cand)))
    dP = np.asarray(_dprobs(U0, jnp.array(vg), jnp.array(cand)))          # (K, 7)
    w = np.where(P > 1e-300, 1.0 / np.maximum(P, 1e-300), 0.0)
    J = (dP * w[:, None]).T @ dP
    return J, cand.shape[0], P, dP, pred, cand


def eig_report(J, label, idx=None):
    idx = list(range(J.shape[0])) if idx is None else idx
    Jsub = J[np.ix_(idx, idx)]
    ev, U = np.linalg.eigh(Jsub)
    names = [NAMES[i] for i in idx]
    print(f"\n[{label}]  eigenvalues (ascending): " + " ".join(f"{e:9.3e}" for e in ev))
    print(f"   condition number {ev[-1] / max(ev[0], 1e-300):.3e}")
    for j in range(min(3, len(ev))):
        v = U[:, j] * np.sign(U[np.argmax(np.abs(U[:, j])), j])
        print(f"   eigvec {j} (eig={ev[j]:.3e}): " + "  ".join(f"{n}:{c:+.2f}" for n, c in zip(names, v)))


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/results/h_tempered"
    m = int(sys.argv[2]) if len(sys.argv) > 2 else 13
    sob = qmc.Sobol(4, scramble=True, seed=0).random_base2(m)
    pts = VG_RANGE[0] + sob * (VG_RANGE[1] - VG_RANGE[0])
    Jgrid = np.zeros((7, 7)); n_b = 0; ratios = []; occ_err = []
    for vg in pts:
        out = info_at(vg)
        if out[1] == 1:
            continue
        J, K, P, dP, pred, cand = out
        n_b += 1
        Jgrid += J
        # sanity: my softmax reproduces QArray's soft prediction
        occ_err.append(np.max(np.abs(P @ cand - pred)))
        # check 6: two-candidate single-dot boundary
        if K == 2 and np.sum(cand[0] != cand[1]) == 1:
            dot = int(np.argmax(cand[0] != cand[1]))
            H = jax_observation_jacobian(TRUE, vg, T=T, log_x0=np.log(np.diag(ENV._Cdd)))      # (4,5) wrt theta (not log)
            Hu = H * THETA0[None, :5]                                                           # to log-params
            HtH = Hu.T @ Hu / SIGMA ** 2
            p = P[1]
            J5 = J[:5, :5]
            ratios.append((np.trace(HtH) / max(np.trace(J5), 1e-300), p * (1 - p) / SIGMA ** 2))
    print(f"Sobol points {len(pts)}; boundary-layer points (>1 candidate): {n_b} ({100 * n_b / len(pts):.1f}%)")
    print(f"max |P.cand - env.soft_prediction| over boundary points: {np.max(occ_err):.2e}  (softmax reproduces QArray)")
    eig_report(Jgrid, "dense grid, 5-D (E_cm fixed), log-params", idx=[0, 1, 2, 3, 4])
    eig_report(Jgrid, "dense grid, 7-D (E_cm free), log-params")
    # prior-SD scaling for the 5-D block
    sd = np.sqrt(np.array([0.09, 0.09, 0.000225, 0.000225, 0.0009]))
    S = np.diag(sd / THETA0[:5])                       # dtheta = theta * du  -> in prior-SD units: du * theta / sd
    Sinv = np.diag(THETA0[:5] / sd)
    J5sd = Sinv @ Jgrid[:5, :5] @ Sinv
    ev, U = np.linalg.eigh(J5sd)
    print("\n[dense grid, 5-D, prior-SD-scaled] eigenvalues:", " ".join(f"{e:9.3e}" for e in ev))
    v = U[:, 0] * np.sign(U[np.argmax(np.abs(U[:, 0])), 0])
    print("   weakest eigvec:", "  ".join(f"{n}:{c:+.2f}" for n, c in zip(NAMES[:5], v)))

    if ratios:
        r = np.array(ratios)
        print(f"\ncheck 6 ({len(r)} single-dot two-state points): tr(H^T R^-1 H)/tr(J)  vs  p(1-p)/sigma^2")
        print(f"   median ratio of the two = {np.median(r[:, 0] / r[:, 1]):.3f}  (1.0 means H^T R^-1 H = J p(1-p)/sigma^2 exactly)")
        print(f"   p(1-p)/sigma^2 ranges {r[:, 1].min():.1f} .. {r[:, 1].max():.1f}; max possible 0.25/sigma^2 = {0.25 / SIGMA ** 2:.1f}")

    # what each arm actually excited (logged measurement points)
    files = sorted(glob.glob(f"{d}/claim1_kB_seed*.json"))
    arms = ["active", "active_random", "raster_strided", "sobol4d", "raster_prefix_noresamp"]
    print(f"\nLogged measurements from {len(files)} runs in {d} (active-phase points only; Phase 0 is shared):")
    for arm in arms:
        Ja = np.zeros((7, 7)); nb = 0; ntot = 0
        for f in files:
            r = json.load(open(f))
            for vg, y in r["arm_logs"].get(arm, []):
                out = info_at(np.array(vg)); ntot += 1
                if out[1] > 1:
                    Ja += out[0]; nb += 1
        print(f"  {arm:24s} {ntot} points, {nb} in boundary layer ({100 * nb / max(ntot, 1):.1f}%)")
        if nb:
            ev5 = np.linalg.eigvalsh(Ja[:5, :5])
            print(f"      5-D eigenvalues: " + " ".join(f"{e:9.3e}" for e in ev5))
    r = json.load(open(files[0])) if files else None
    if r:
        Jc = np.zeros((7, 7)); nb = 0
        for vg, y in r["coarse_log"]:
            out = info_at(np.array(vg))
            if out[1] > 1:
                Jc += out[0]; nb += 1
        print(f"  Phase-0 sweep (seed 0): {len(r['coarse_log'])} points, {nb} boundary-layer; 5-D eigenvalues "
              + " ".join(f"{e:9.3e}" for e in np.linalg.eigvalsh(Jc[:5, :5])))


if __name__ == "__main__":
    main()
