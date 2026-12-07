# src/gz_tuning/experiment/repro_check.py
"""Reproducibility: rerun one stored seed with the CURRENT code and compare with the stored result (chosen voltages, final nRMSE, m2).
usage: python repro_check.py <stored_dir> <option> <seed> <prior_scale> [n_particles=40]"""
import json, subprocess, sys, tempfile
import numpy as np
d, opt, seed, sc = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]; N = sys.argv[5] if len(sys.argv) > 5 else "40"
out = tempfile.mkdtemp(prefix="repro_", dir="/home/claude/results")
subprocess.run(["/home/claude/venv312/bin/python", "/home/claude/qdot/claim1_rmse.py", "--options", opt, "--seeds", seed, "--arms", "active", "--out", out, "--resample", "tempered",
                "--truth", "prior", "--init", "matched", "--channel", "sampled", "--n_particles", N, "--prior_scale", sc, "--vg_max_mult", "1.5", "--sweep_points", "10", "--n_steps", "40", "--batched"], capture_output=True)
a = json.load(open(f"{d}/claim1_{opt}_seed{seed}.json")); b = json.load(open(f"{out}/claim1_{opt}_seed{seed}.json"))
va = np.array([v for v, _ in a["arm_logs"]["active"]]); vb = np.array([v for v, _ in b["arm_logs"]["active"]])
sa, sb = a["arms"]["active"][-1], b["arms"]["active"][-1]
print(f"seed {seed} ({opt}, width {sc}): chosen voltages max |diff| {np.abs(va - vb).max():.2e}; coarse log identical: {np.allclose(np.array([v for v,_ in a['coarse_log']]), np.array([v for v,_ in b['coarse_log']]))}")
print(f"  final nRMSE stored {sa['nrmse']!r} rerun {sb['nrmse']!r} | m2 stored {sa['m2']!r} rerun {sb['m2']!r} | bitwise equal: {sa['nrmse'] == sb['nrmse'] and sa['m2'] == sb['m2']}")
