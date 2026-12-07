"""
Filter-independent acquisition metric: accumulated categorical Fisher information of the measurements an arm
actually took, evaluated at the TRUE theta (no posterior involved).

    J(vg) = sum_k grad_u P_k grad_u P_k^T / P_k,   P_k = softmax(-F_k / (kB T)) over local candidate states,
    u = log(theta)  (so eigenvectors/eigenvalues are in relative-change units).

Only the 5 tracked parameters are differentiated (E_cm_intra fixed at the truth), i.e. the 5x5 block used by the filter.
"""
from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np

warnings.filterwarnings("ignore")

from local_candidates import local_candidate_states
from qarray_env import DeviceParams, QArrayEnv
from qarray_jax import _maxwell_form, jax_observation_jacobian, solve_c_self_jax

KB = 8.617333262145e-5


def _probs(u5, vg, cand, log_x0, m1, m2, T):
    th = jnp.exp(u5)
    E1, E2, a1, a2, cx = th
    c_self = solve_c_self_jax(jnp.array([E1, E1, E2, E2]), cx, a1, a2, m1, m2, log_x0)
    cinv, cgd = _maxwell_form(c_self, cx, a1, a2, m1, m2)
    diff = cand - cgd @ vg
    F = jnp.einsum("ki,ij,kj->k", diff, cinv, diff)
    return jax.nn.softmax(-F / (KB * T))


_probs_j = jax.jit(_probs)
_dprobs_j = jax.jit(jax.jacobian(_probs, argnums=0))


class TruthInformation:
    def __init__(self, theta5, *, E_cm_intra1=0.3, E_cm_intra2=0.3, T=100.0, sd=None, sigma=0.05):
        """sd: per-parameter prior SDs. If given, information is returned in prior-SD units (same units as nRMSE);
        otherwise in log-parameter units."""
        self.T = T
        self.sigma = float(sigma)
        self.theta5 = np.asarray(theta5, dtype=np.float64)
        self.sd = None if sd is None else np.asarray(sd, dtype=np.float64)
        self.m1, self.m2 = float(E_cm_intra1), float(E_cm_intra2)
        self.params = DeviceParams(E_c1=theta5[0], E_c2=theta5[1], alpha1=theta5[2], alpha2=theta5[3],
                                   E_cm_intra1=self.m1, E_cm_intra2=self.m2, cross_capacitance=theta5[4])
        self.env = QArrayEnv(self.params)
        self.u0 = jnp.array(np.log(np.asarray(theta5, dtype=np.float64)))
        self.log_x0 = jnp.array(np.log(np.diag(self.env._Cdd)))

    def J(self, vg) -> np.ndarray:
        vg = np.asarray(vg, dtype=np.float64)
        pred = self.env.soft_prediction(vg, T=self.T)
        cand = local_candidate_states(pred[None, :], epsilon=0.02)
        if cand.shape[0] == 1:
            return np.zeros((5, 5))
        args = (jnp.array(vg), jnp.array(cand), self.log_x0, self.m1, self.m2, self.T)
        P = np.asarray(_probs_j(self.u0, *args))
        dP = np.asarray(_dprobs_j(self.u0, *args))
        if self.sd is not None:
            dP = dP * (self.sd / self.theta5)[None, :]          # d/du -> d/(theta/sd)
        w = np.where(P > 1e-300, 1.0 / np.maximum(P, 1e-300), 0.0)
        return (dP * w[:, None]).T @ dP

    def JG(self, vg) -> np.ndarray:
        """Information of the simulator's ACTUAL channel y = soft_prediction(theta) + N(0, sigma^2 I):
        H^T H / sigma^2 with H the exact autodiff Jacobian (4x5) of the soft prediction at the true theta."""
        vg = np.asarray(vg, dtype=np.float64)
        H = jax_observation_jacobian(self.params, vg, T=self.T, log_x0=np.log(np.diag(self.env._Cdd)))
        H = H * (self.sd if self.sd is not None else self.theta5)[None, :]
        return H.T @ H / self.sigma ** 2

    def accumulate(self, vgs, channel="categorical") -> np.ndarray:
        f = self.J if channel == "categorical" else self.JG
        return sum((f(v) for v in vgs), np.zeros((5, 5)))


def summarize(J: np.ndarray, floor=1e-6):
    if not np.all(np.isfinite(J)):      # non-finite autodiff at some logged point: report NaN, count it in the analysis
        return {"logdet": float("nan"), "min_eig": float("nan"), "max_eig": float("nan")}
    ev = np.maximum(np.linalg.eigvalsh(J), floor)
    return {"logdet": float(np.sum(np.log(ev))), "min_eig": float(np.linalg.eigvalsh(J)[0]), "max_eig": float(ev[-1])}
