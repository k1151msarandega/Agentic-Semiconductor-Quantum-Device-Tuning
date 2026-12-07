#!/usr/bin/env python
# src/gz_tuning/viz/qviz_check.py
"""Audit a recorded trace.  Everything here is an independent recomputation from the stored particle clouds, so a
passing check means: the cloud in the trace IS the cloud the loop graded, and the events in the trace ARE the events
the loop executed.

  python qviz_check.py trace  <dir>/trace_seed2000 [--smoke-reference results/smoke_reference.json]
  python qviz_check.py determinism --seed 2000 --workdir <scratch dir> [--stats-dir <dir>]
      runs the seed twice in fresh processes (wrappers off, wrappers on) and requires IDENTICAL result JSON.

trace checks
  C1  schema: snapshots at n = 0..N_STEPS, readings (N_STEPS, 4)
  C2  m2, nRMSE and ESS recomputed from the stored cloud == the values claim1_rmse.snapshot() logged (rtol 1e-8)
  C3  resample lineage: each new particle's Sigma is bit-identical to its ancestor's Sigma (resample copies Sigma
      and only jitters mu), which validates the ancestor indices re-derived from the rng copy
  C4  resample events == {n : beta < 1 or ESS < N/2} (RESAMPLE_RULE "tempered") -- the loop's own trigger
  C5  rejuvenation happened exactly at the frozen checkpoints and leaves equal weights 1/N
  C6  (optional) final m2 / nRMSE against results/smoke_reference.json (PASS <=5% relative, CLOSE within x2)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qviz_common import belief_stats, load_trace  # noqa: E402


def _ok(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    return bool(cond)


def check_trace(prefix, smoke_reference=None, rtol=1e-8):
    A, meta = load_trace(prefix)
    if meta.get("synthetic_fixture"):
        print("  NOTE: this trace is a SYNTHETIC PLUMBING FIXTURE, not a run of the tuning algorithm.")
    N, T_STEPS = meta["n_particles"], meta["n_steps"]
    res_path = os.path.join(os.path.dirname(prefix) or ".", meta["result_json"])
    with open(res_path) as f:
        res = json.load(f)
    trace = res["arms"][meta["arm"]]
    ok = True

    # C1
    ok &= _ok("C1 snapshots cover n=0..N_STEPS", list(A["snap_n"]) == list(range(T_STEPS + 1)))
    ok &= _ok("C1 readings shape", A["obs_vg"].shape == (T_STEPS, 4) and A["obs_y"].shape == (T_STEPS, 4))
    ok &= _ok("C1 candidate batches (one per step)", len(A["cand_n"]) == T_STEPS and list(A["cand_n"]) == list(range(1, T_STEPS + 1)))

    # C2
    by_n = {t["n"]: t for t in trace}
    worst = {"m2": 0.0, "nrmse": 0.0, "ess": 0.0}
    for i, n in enumerate(A["snap_n"]):
        s = belief_stats(A["snap_w"][i], A["snap_mu"][i], A["snap_sigma"][i], A["truth"], A["prior_sd"])
        t = by_n[int(n)]
        for k in worst:
            worst[k] = max(worst[k], abs(s[k] - t[k]) / max(abs(t[k]), 1e-300))
    ok &= _ok("C2 m2/nRMSE/ESS recomputed from stored clouds match the logged snapshots",
              all(v <= rtol for v in worst.values()), "worst relative diffs " + ", ".join(f"{k}={v:.1e}" for k, v in worst.items()))

    # C3
    n_rs = len(A["rs_n"])
    exact = all(np.array_equal(A["rs_sigma_post"][r], A["rs_sigma_pre"][r][A["rs_idx"][r]]) for r in range(n_rs))
    ok &= _ok(f"C3 resample lineage reproduces Sigma exactly ({n_rs} events)", exact)

    # C4
    trig = {int(n) for n, b, e in zip(A["upd_n"], A["upd_beta"], A["upd_ess"]) if (b < 1.0 or e < 0.5 * N)}
    ok &= _ok("C4 resample events == {beta<1 or ESS<N/2}", trig == {int(x) for x in A["rs_n"]},
              f"expected {len(trig)} events, recorded {n_rs}")

    # C5
    rj_n = [int(x) for x in A.get("rj_n", [])]
    ok &= _ok("C5 rejuvenation at the frozen checkpoints", rj_n == list(meta["rejuv_checkpoints"]), f"saw {rj_n}")
    if rj_n:
        ok &= _ok("C5 post-move weights are 1/N", bool(np.allclose(A["rj_w_post"], 1.0 / N, atol=1e-12)))

    # C6
    if smoke_reference and not meta.get("synthetic_fixture"):
        ref = json.load(open(smoke_reference)).get("primary_active_n120", {}).get(str(meta["seed"]))
        if ref is None:
            print(f"  [skip] C6 no smoke reference for seed {meta['seed']}")
        else:
            last = trace[-1]
            for k in ("m2", "nrmse"):
                r = last[k] / ref[k]
                verdict = "PASS" if abs(r - 1) <= 0.05 else ("CLOSE" if 0.5 <= r <= 2 else "FAIL")
                ok &= _ok(f"C6 final {k} vs smoke_reference", verdict != "FAIL", f"{verdict}: run {last[k]:.4g} vs reference {ref[k]:.4g}")
    print("RESULT:", "all checks passed" if ok else "AT LEAST ONE CHECK FAILED")
    return ok


def _equal(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def determinism(seed, workdir, stats_dir=None):
    rec = os.path.join(HERE, "qviz_record.py")
    outs = {}
    for label, extra in (("plain", ["--no-hooks"]), ("hooked", [])):
        out = os.path.join(workdir, label)
        cmd = [sys.executable, rec, "--seed", str(seed), "--out", out, "--csd-n", "8"] + (["--stats-dir", stats_dir] if stats_dir else []) + extra
        print("running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        outs[label] = json.load(open(os.path.join(out, f"claim1_samp_utB_seed{seed}.json")))
    same = _equal(outs["plain"], outs["hooked"])
    print("RESULT:", "wrapped run is bit-identical to the unwrapped run (all fields of the result JSON)" if same else "DIFFERENCE FOUND between wrapped and unwrapped runs")
    return same


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace"); t.add_argument("prefix"); t.add_argument("--smoke-reference", default=None)
    d = sub.add_parser("determinism"); d.add_argument("--seed", type=int, required=True); d.add_argument("--workdir", required=True); d.add_argument("--stats-dir", default=None)
    a = ap.parse_args()
    good = check_trace(a.prefix, a.smoke_reference) if a.cmd == "trace" else determinism(a.seed, a.workdir, a.stats_dir)
    sys.exit(0 if good else 1)
