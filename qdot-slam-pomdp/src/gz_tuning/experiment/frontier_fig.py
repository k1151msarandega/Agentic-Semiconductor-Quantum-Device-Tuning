# src/gz_tuning/experiment/frontier_fig.py
"""Accuracy/calibration frontier of the pre-registered ablation: n=120 median m2, median nRMSE and 90% coverage against (top) move sweeps per run and (bottom) wall-clock per run, for the full filter and the two SMC-only variants at 7 and 24 checkpoints.
Accuracy/calibration come from the fresh ablation replays (seeds 2000-2059, all truths); wall-clock comes from <timing_dir>, a SEPARATE run of the same replays on an otherwise idle machine (one process).
usage: python frontier_fig.py <abl_dir> [<timing_dir>] [out_prefix=frontier]"""
import glob, json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rng = np.random.default_rng(0); d = sys.argv[1]; td = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None; out = sys.argv[3] if len(sys.argv) > 3 else "frontier"
FAM = {"full": ("Kalman + unscented layer", "#2a78d6", "o"), "smcfloor": ("SMC only, floor kernel", "#eb6834", "s"), "smcens": ("SMC only, ensemble kernel", "#1baf7a", "^")}
KS = [3, 5, 7, 12, 24]; SWEEPS = {k: k * 24 for k in KS}; TARGET_MEDIAN_M2 = 4.35          # median of chi-square(5)
def load(dd, v): return {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{dd}/abl_{v}_seed*.json")}
def cov(s): z = np.abs(np.array(s["err"]) / np.array(s["sigma"])); return float((z < 1.645).mean())
def ci(v, f, B=2000): v = np.asarray(v, float); b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]; return f(v), np.nanpercentile(b, [2.5, 97.5])
rows = {}
for fam in FAM:
    for k in KS:
        v = f"{fam}{k}"; R = load(d, v); S = [R[s]["snaps"]["120"] for s in sorted(R)]
        T = load(td, v) if td else {}; sec = [T[s]["sec_total"] for s in T] if T else []
        rows[v] = dict(fam=fam, k=k, n=len(S), m2=ci([s["m2"] for s in S], np.median), nr=ci([s["nrmse"] for s in S], np.median), nrm=float(np.mean([s["nrmse"] for s in S])), cov=ci([cov(s) for s in S], np.mean), sec=float(np.mean(sec)) if sec else None, nsec=len(sec))
panels = [("m2", "Median m2 at n=120  (target 4.35)", True), ("nr", "Median nRMSE at n=120", True), ("cov", "Mean 90% coverage over 5 parameters", False)]
bottom = td is not None
fig, ax = plt.subplots(2 if bottom else 1, 3, figsize=(11.5, 7 if bottom else 3.6), squeeze=False, constrained_layout=True)
for r in range(ax.shape[0]):
    for c, (key, lab, lg) in enumerate(panels):
        a = ax[r, c]
        for fam, (name, col, mk) in FAM.items():
            xs = [SWEEPS[k] if r == 0 else rows[f"{fam}{k}"]["sec"] for k in KS]; ys = [rows[f"{fam}{k}"][key] for k in KS]
            a.errorbar(xs, [y[0] for y in ys], yerr=[[y[0] - y[1][0] for y in ys], [y[1][1] - y[0] for y in ys]], color=col, marker=mk, ms=7, lw=2, capsize=3, label=name, mec="white", mew=1)
        if lg: a.set_yscale("log")
        if key == "m2": a.axhline(TARGET_MEDIAN_M2, color="#898881", lw=1, ls=(0, (4, 3)))
        if key == "cov": a.axhline(0.90, color="#898881", lw=1, ls=(0, (4, 3)))
        a.set_xlabel("MH sweeps per run (k checkpoints x 24 sweeps)" if r == 0 else "wall-clock per run, idle machine (s)"); a.set_title(lab, fontsize=10, loc="left")
        a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.2)
ax[0, 0].legend(frameon=False, fontsize=8)
for ext in ("png", "svg"): fig.savefig(f"{out}.{ext}", dpi=200)
print(f"{'variant':12s} {'n':>3s} {'sweeps':>6s} {'med m2 [CI]':>22s} {'med nRMSE [CI]':>24s} {'mean nRMSE':>10s} {'cov90 [CI]':>20s} {'idle s/run':>10s}")
for v, x in rows.items():
    print(f"{v:12s} {x['n']:3d} {SWEEPS[x['k']]:6d} {x['m2'][0]:8.2f} [{x['m2'][1][0]:.2f},{x['m2'][1][1]:.2f}] {x['nr'][0]:8.3f} [{x['nr'][1][0]:.3f},{x['nr'][1][1]:.3f}] {x['nrm']:10.3f} {x['cov'][0]:8.2f} [{x['cov'][1][0]:.2f},{x['cov'][1][1]:.2f}] " + (f"{x['sec']:8.1f} (n={x['nsec']})" if x["sec"] else "      n/a"))
