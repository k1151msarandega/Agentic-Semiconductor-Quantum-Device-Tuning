#!/usr/bin/env python
# src/gz_tuning/viz/qviz_record.py
"""Record one seed of the PRIMARY benchmark (run_rejuv.sh configuration) together with the full particle state.

Why this is a wrapper and not an edit: the primary loop is claim1_rmse.run_seed, whose sources are SHA-1 pinned
(utils/frozen_config.json).  This script edits no file.  It imports claim1_rmse, sets the same module-level
settings that `claim1_rmse.py --options samp_utB --arms active --resample tempered --truth prior --init matched
--channel sampled --n_particles 40 --prior_scale 2.0 --vg_max_mult 1.5 --sweep_points 0 --n_steps 120 --batched
--rejuv 10,20,40,60,80,100,120` sets (see utils/run_rejuv.sh), and wraps seven functions with pass-throughs that
READ state and never draw from any random stream:

  claim1_rmse.snapshot             -> particle cloud after every step (post-update, post-resample, post-rejuvenation)
  PF.RBParticleFilter.update       -> cloud, ESS and tempering beta right after the update
  PF.RBParticleFilter.resample     -> cloud before/after and the ancestor indices (re-derived from a COPY of the rng)
  rejuvenation.rejuvenate          -> cloud before/after the MH moves, acceptance rate, number reverted
  claim1_rmse.select_next_measurement -> the candidate batch with IG_BALD / IG_FIM / IG_total
  claim1_rmse.observe              -> the measured reading actually fed to the filter

Run `qviz_check.py determinism` to prove the wrapped run is bit-identical to the unwrapped one.

usage:  python qviz_record.py --seed 2000 --out <dir> [--stats-dir <dir with prior_stats_x2.npz>] [--no-hooks]
Environment: same as reproduce.sh (pinned requirements; single-threaded XLA, set below if not already set).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata as md
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G = os.path.dirname(HERE)                      # .../src/gz_tuning
REPO = os.path.dirname(os.path.dirname(G))
EXP = os.path.join(G, "experiment")
# flat import layout, exactly as reproduce.sh exports it (utils/ is deliberately NOT on the path)
for d in reversed([EXP, G] + [os.path.join(G, s) for s in ("acquisition", "baselines", "belief", "control", "init", "simulator")]):
    if d not in sys.path:
        sys.path.insert(0, d)
if HERE not in sys.path:
    sys.path.append(HERE)

from qviz_common import SCHEMA_VERSION, SNAPSHOT_SEMANTICS, PARAM_NAMES  # noqa: E402

OPTION = "samp_utB"
ARM = "active"
CSD_CHAMPION_STEPS = (0, 5, 20, 40, 80, 120)


# --------------------------------------------------------------------------------------------- configuration
def configure_primary(C, stats_dir):
    """Mirror the argparse block of claim1_rmse.py for the primary configuration (run_rejuv.sh)."""
    C.RESAMPLE_RULE = "tempered"
    C.TRUTH_MODE = "prior"
    C.INIT, C.CHANNEL, C.N_PARTICLES = "matched", "sampled", 40
    C.PRIOR_SCALE, C.SWEEP_POINTS, C.N_STEPS, C.BATCHED, C.RECORD_NIS = 2.0, 0, 120, True, False
    C.FILTER_SEED_OFFSET = 0
    C.FILTER_ECM_MULT = C.FILTER_T_MULT = C.FILTER_SIGMA_MULT = 1.0
    C.VG_RANGE = (0.0, 1.5 / 0.06)
    C.REJUV = [10, 20, 40, 60, 80, 100, 120]
    C.KALMAN_OFF = False
    # The frozen code hard-codes /home/claude/results/prior_stats*; reproduce.sh redirects it with a shim.  Here the cache
    # location is a plain argument.  Point it at the SAME prior_stats_x2.npz your reference runs used.
    C._STATS_BASE = os.path.join(stats_dir, "prior_stats")


def check_against_freeze(C):
    """The settings above must agree with utils/frozen_config.json (not a hash check; a settings check)."""
    with open(os.path.join(G, "utils", "frozen_config.json")) as f:
        fz = json.load(f)
    m = fz["method"]
    assert m["n_particles"] == C.N_PARTICLES, "N_PARTICLES differs from frozen_config.json"
    assert m["rejuvenation"]["checkpoints"] == list(C.REJUV), "rejuvenation checkpoints differ from frozen_config.json"
    assert m["n_steps"] == C.N_STEPS, "N_STEPS differs from frozen_config.json"
    assert fz["benchmark"]["prior_scale_primary"] == C.PRIOR_SCALE, "prior scale differs from frozen_config.json"
    return fz


# --------------------------------------------------------------------------------------------- recorder
class Recorder:
    def __init__(self):
        self.n_obs = 0
        self.snaps, self.upds, self.cands, self.obs, self.rs, self.rj = [], [], [], [], [], []

    @staticmethod
    def cloud(pf):
        w = np.array([p.weight for p in pf.particles], float)
        mu = np.stack([p.kalman.mu for p in pf.particles]).astype(float)
        sg = np.stack([p.kalman.Sigma for p in pf.particles]).astype(float)
        return w, mu, sg


def install(rec, C):
    """Install the read-only wrappers. Returns a function that restores every original."""
    import particle_filter as PF
    import rejuvenation as RJ

    orig = {
        "snapshot": C.snapshot, "observe": C.observe, "select": C.select_next_measurement,
        "update": PF.RBParticleFilter.update, "resample": PF.RBParticleFilter.resample, "rejuvenate": RJ.rejuvenate,
    }

    def snapshot(pf, n_meas):
        out = orig["snapshot"](pf, n_meas)
        rec.snaps.append((int(n_meas), rec.n_obs) + rec.cloud(pf))
        return out

    def observe(gt, vg, rng, noise):
        y = orig["observe"](gt, vg, rng, noise)
        rec.n_obs += 1
        rec.obs.append((np.array(vg, float), np.array(y, float)))
        return y

    def select(*a, **k):
        s = orig["select"](*a, **k)
        rec.cands.append((rec.n_obs + 1, np.array(s.all_vg, float), np.array(s.all_ig, float),
                          np.array(s.all_ig_bald, float), np.array(s.all_ig_fim, float), np.array(s.best_vg, float)))
        return s

    def update(self, *a, **k):
        r = orig["update"](self, *a, **k)
        w, mu, sg = rec.cloud(self)
        rec.upds.append((rec.n_obs, w, mu, sg, float(self.effective_sample_size()), float(self.last_beta),
                         int(self.n_gated), int(self.n_rejected)))
        return r

    def resample(self, rng, *a, **k):
        w, mu, sg = rec.cloud(self)
        rc = copy.deepcopy(rng)                       # a COPY: the real stream is untouched
        u = rc.uniform()                              # resample()'s first draw is the systematic offset
        n = len(w)
        cs = np.cumsum(w)
        cs[-1] = 1.0
        idx = np.searchsorted(cs, (np.arange(n) + u) / n)
        r = orig["resample"](self, rng, *a, **k)
        w2, mu2, sg2 = rec.cloud(self)
        rec.rs.append((rec.n_obs, idx.astype(np.int64), w, mu, sg, mu2, sg2))
        return r

    def rejuvenate(pf, vgs, ys, rng, *a, **k):
        pre = rec.cloud(pf)
        r = orig["rejuvenate"](pf, vgs, ys, rng, *a, **k)
        post = rec.cloud(pf)
        rec.rj.append((rec.n_obs, pre, post, float(r[0]), int(r[1])))
        return r

    C.snapshot, C.observe, C.select_next_measurement = snapshot, observe, select
    PF.RBParticleFilter.update, PF.RBParticleFilter.resample, RJ.rejuvenate = update, resample, rejuvenate

    def restore():
        C.snapshot, C.observe, C.select_next_measurement = orig["snapshot"], orig["observe"], orig["select"]
        PF.RBParticleFilter.update, PF.RBParticleFilter.resample, RJ.rejuvenate = orig["update"], orig["resample"], orig["rejuvenate"]

    return restore


# --------------------------------------------------------------------------------------------- QArray slices (bake time)
def bake_csd(C, truth_params, champ_params, n_grid):
    """Soft-occupation maps from the REAL QArrayEnv.soft_prediction at the run's T (the quantity the loop measures,
    not the T=0 integer solve).  Two 2D slices of the 4D gate space; the other two gates held at the box midpoint."""
    from qarray_env import QArrayEnv

    vmax = float(C.VG_RANGE[1])
    mid = 0.5 * vmax
    ax = np.linspace(0.0, vmax, n_grid)
    pairs = ((0, 1), (2, 3))

    def maps(params):
        out = np.full((2, n_grid, n_grid, 4), np.nan, np.float32)
        try:
            env = QArrayEnv(params)
        except Exception:
            return out
        for s, (gx, gy) in enumerate(pairs):
            for iy, y in enumerate(ax):
                for ix, x in enumerate(ax):
                    vg = np.full(4, mid)
                    vg[gx], vg[gy] = x, y
                    out[s, iy, ix] = env.soft_prediction(vg, T=C.T)
        return out

    res = {"csd_truth": maps(truth_params)}
    for n, p in champ_params.items():
        res[f"csd_champ_{n}"] = maps(p)
    return res, {"axis": ax.tolist(), "background": mid, "pairs": [list(p) for p in pairs], "T": float(C.T)}


# --------------------------------------------------------------------------------------------- provenance
def provenance(fz):
    prov = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "scipy", "jax", "jaxlib", "qarray", "qarray_rust_core", "jaxopt"):
        try:
            prov[pkg] = md.version(pkg)
        except Exception:
            prov[pkg] = None
    try:
        prov["git_commit"] = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or None
        prov["git_dirty"] = bool(subprocess.run(["git", "-C", REPO, "status", "--porcelain"], capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception:
        prov["git_commit"], prov["git_dirty"] = None, None
    files = {}
    for name, frozen in fz.get("file_sha1", {}).items():
        path = None
        for root, _, fs in os.walk(G):
            if name in fs:
                path = os.path.join(root, name)
                break
        if path is None:
            files[name] = {"found": False}
            continue
        sha = hashlib.sha1(open(path, "rb").read()).hexdigest()
        files[name] = {"found": True, "sha1": sha, "frozen": frozen, "match": sha == frozen}
    prov["frozen_files"] = files
    prov["frozen_config_sha1"] = hashlib.sha1(open(os.path.join(G, "utils", "frozen_config.json"), "rb").read()).hexdigest()
    prov["note"] = ("claim1_rmse.py and rejuvenation.py legitimately differ from the 2026-11-01 hashes (readout-sigma amendment); "
                    "CRLF checkouts on Windows also change SHA-1s. Treat 'match' as information, not a verdict.")
    return prov


# --------------------------------------------------------------------------------------------- main routine
def record(seed, out_dir, *, hooks=True, csd_n=90, stats_dir=None):
    import claim1_rmse as C

    os.makedirs(out_dir, exist_ok=True)
    configure_primary(C, stats_dir or out_dir)
    fz = check_against_freeze(C)
    rec = Recorder()
    restore = install(rec, C) if hooks else (lambda: None)
    t0 = time.time()
    try:
        res = C.run_seed(seed, OPTION, [ARM], out_dir)      # writes claim1_samp_utB_seed<seed>.json itself
    finally:
        restore()
    wall = time.time() - t0
    if not hooks:
        return res

    n_steps = C.N_STEPS
    assert rec.n_obs == n_steps and len(rec.obs) == n_steps, f"expected {n_steps} readings, saw {rec.n_obs}"
    snaps = {}
    for s in rec.snaps:
        snaps.setdefault(s[0], s)                           # n=0 is snapshotted three times (identical state): keep the first
    ns = sorted(snaps)
    assert ns == list(range(n_steps + 1)), f"snapshot indices are {ns[:5]}...{ns[-3:]}, expected 0..{n_steps}"
    A = {}
    A["snap_n"] = np.array(ns)
    A["snap_w"] = np.stack([snaps[n][2] for n in ns])
    A["snap_mu"] = np.stack([snaps[n][3] for n in ns])
    A["snap_sigma"] = np.stack([snaps[n][4] for n in ns])
    A["upd_n"] = np.array([u[0] for u in rec.upds])
    A["upd_w"] = np.stack([u[1] for u in rec.upds]); A["upd_mu"] = np.stack([u[2] for u in rec.upds]); A["upd_sigma"] = np.stack([u[3] for u in rec.upds])
    A["upd_ess"] = np.array([u[4] for u in rec.upds]); A["upd_beta"] = np.array([u[5] for u in rec.upds])
    A["upd_n_gated"] = np.array([u[6] for u in rec.upds]); A["upd_n_rejected"] = np.array([u[7] for u in rec.upds])
    A["obs_vg"] = np.stack([o[0] for o in rec.obs]); A["obs_y"] = np.stack([o[1] for o in rec.obs])
    A["cand_n"] = np.array([c[0] for c in rec.cands]); A["cand_vg"] = np.stack([c[1] for c in rec.cands])
    A["cand_ig"] = np.stack([c[2] for c in rec.cands]); A["cand_bald"] = np.stack([c[3] for c in rec.cands])
    A["cand_fim"] = np.stack([c[4] for c in rec.cands]); A["cand_best_vg"] = np.stack([c[5] for c in rec.cands])
    N = A["snap_w"].shape[1]
    if rec.rs:
        A["rs_n"] = np.array([r[0] for r in rec.rs]); A["rs_idx"] = np.stack([r[1] for r in rec.rs])
        A["rs_w_pre"] = np.stack([r[2] for r in rec.rs]); A["rs_mu_pre"] = np.stack([r[3] for r in rec.rs]); A["rs_sigma_pre"] = np.stack([r[4] for r in rec.rs])
        A["rs_mu_post"] = np.stack([r[5] for r in rec.rs]); A["rs_sigma_post"] = np.stack([r[6] for r in rec.rs])
    else:
        A["rs_n"] = np.zeros(0, int); A["rs_idx"] = np.zeros((0, N), np.int64)
        for k in ("rs_w_pre",):
            A[k] = np.zeros((0, N))
        for k in ("rs_mu_pre", "rs_mu_post"):
            A[k] = np.zeros((0, N, 5))
        for k in ("rs_sigma_pre", "rs_sigma_post"):
            A[k] = np.zeros((0, N, 5, 5))
    if rec.rj:
        A["rj_n"] = np.array([r[0] for r in rec.rj])
        A["rj_w_pre"] = np.stack([r[1][0] for r in rec.rj]); A["rj_mu_pre"] = np.stack([r[1][1] for r in rec.rj]); A["rj_sigma_pre"] = np.stack([r[1][2] for r in rec.rj])
        A["rj_w_post"] = np.stack([r[2][0] for r in rec.rj]); A["rj_mu_post"] = np.stack([r[2][1] for r in rec.rj]); A["rj_sigma_post"] = np.stack([r[2][2] for r in rec.rj])
        A["rj_acc"] = np.array([r[3] for r in rec.rj]); A["rj_nrev"] = np.array([r[4] for r in rec.rj])

    tr = res["arms"][ARM]                                   # the loop's own per-step snapshot dicts
    for key in ("n", "m2", "nrmse", "champ_nrmse", "ess", "beta", "within_cov", "between_cov", "n_resamples", "n_gated", "n_rejected"):
        A["trace_" + key] = np.array([t.get(key, np.nan) for t in tr], float)
    truth = np.asarray(C.TRUE_VEC, float)
    prior_sd, prior_mean = C.prior_stats()
    A["truth"], A["prior_sd"], A["prior_mean"] = truth, np.asarray(prior_sd, float), np.asarray(prior_mean, float)

    # QArray-computed maps: truth and the champion (highest-weight particle) at selected steps
    from kalman import vector_to_params
    champ_params = {}
    for n in CSD_CHAMPION_STEPS:
        if n in snaps:
            j = int(np.argmax(snaps[n][2]))
            champ_params[n] = vector_to_params(snaps[n][3][j], E_cm_intra1=0.3 * C.FILTER_ECM_MULT, E_cm_intra2=0.3 * C.FILTER_ECM_MULT)
    csd, csd_meta = bake_csd(C, C.GROUND_TRUTH, champ_params, csd_n)
    A.update(csd)

    meta = {
        "schema_version": SCHEMA_VERSION, "synthetic_fixture": False,
        "seed": seed, "option": OPTION, "arm": ARM, "param_names": list(PARAM_NAMES),
        "config": res["meta"],                              # claim1_rmse.run_metadata(): options, T, N, rejuv, init, channel, ...
        "n_particles": int(N), "n_steps": int(n_steps), "rejuv_checkpoints": list(C.REJUV),
        "resample_rule": C.RESAMPLE_RULE, "T": float(C.T), "vg_range": list(C.VG_RANGE),
        "csd": csd_meta, "csd_champion_steps": [n for n in CSD_CHAMPION_STEPS if n in snaps],
        "result_json": f"claim1_{OPTION}_seed{seed}.json", "semantics": SNAPSHOT_SEMANTICS,
        "wall_seconds": wall, "provenance": provenance(fz),
        "truth_mode": res.get("truth_mode"),
    }
    prefix = os.path.join(out_dir, f"trace_seed{seed}")
    np.savez_compressed(prefix + ".npz", **A)
    with open(prefix + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[qviz] wrote {prefix}.npz and .meta.json  ({wall:.0f}s run)", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats-dir", default=None, help="directory holding prior_stats_x2.npz (default: --out)")
    ap.add_argument("--csd-n", type=int, default=90, help="grid points per axis for the QArray occupation maps")
    ap.add_argument("--no-hooks", action="store_true", help="run the loop unwrapped (used by the determinism check)")
    a = ap.parse_args()
    record(a.seed, a.out, hooks=not a.no_hooks, csd_n=a.csd_n, stats_dir=a.stats_dir)
