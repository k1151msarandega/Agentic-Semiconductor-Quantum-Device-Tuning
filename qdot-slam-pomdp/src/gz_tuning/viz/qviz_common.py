# src/gz_tuning/viz/qviz_common.py
"""Shared helpers for the trace recorder, the fidelity checks and the figure scripts.

Nothing here imports the filter, QArray or JAX: it only reads a recorded trace and recomputes the
reported quantities from the stored particle clouds (numpy only), so a figure can be audited
without re-running anything.
"""
from __future__ import annotations

import json

import numpy as np

SCHEMA_VERSION = 1
PARAM_NAMES = ("E_c1", "E_c2", "alpha1", "alpha2", "C_cross")
PARAM_TEX = (r"$E_{c1}$", r"$E_{c2}$", r"$\alpha_1$", r"$\alpha_2$", r"$C_{\mathrm{cross}}$")

# What each stored cloud means (printed in figure captions / the viewer footer).
SNAPSHOT_SEMANTICS = {
    "snap": "post-step: after the Kalman/weight update, then the ESS-triggered resample (if any), then rejuvenation (if a checkpoint)",
    "upd": "post-update: right after pf.update(), BEFORE any resample or rejuvenation of that step",
    "rs": "resample event: cloud immediately before and after pf.resample(); `idx` are the ancestor indices",
    "rj": "rejuvenation checkpoint: cloud immediately before and after the exact-likelihood MH moves",
}


def load_trace(prefix: str):
    """prefix = <dir>/trace_seed<S>  (no extension). Returns (arrays, meta)."""
    z = np.load(prefix + ".npz", allow_pickle=False)
    arrays = {k: z[k] for k in z.files}
    with open(prefix + ".meta.json") as f:
        meta = json.load(f)
    return arrays, meta


def belief_stats(w, mu, sigma, truth, prior_sd):
    """Recompute what claim1_rmse.snapshot() reports from a stored cloud.

    w (N,), mu (N,5), sigma (N,5,5). Same definitions as RBParticleFilter.mixture_covariance
    (law of total covariance), snapshot()'s m2 (Mahalanobis^2 of the truth under the full
    mixture covariance, eigenvalue floor 1e-14) and nRMSE in prior-SD units.
    """
    w = np.asarray(w, float)
    w = w / w.sum()
    mean = w @ mu
    dev = mu - mean
    between = (dev * w[:, None]).T @ dev
    within = np.einsum("i,ijk->jk", w, sigma)
    cov = within + between
    err = mean - truth
    ev, U = np.linalg.eigh(cov)
    ev = np.maximum(ev, 1e-14)
    m2 = float(np.sum((U.T @ err) ** 2 / ev))
    z = err / prior_sd
    return {
        "m2": m2,
        "nrmse": float(np.sqrt(np.mean(z ** 2))),
        "ess": float(1.0 / np.sum(w ** 2)),
        "mean": mean,
        "cov": cov,
        "champ": int(np.argmax(w)),
    }
