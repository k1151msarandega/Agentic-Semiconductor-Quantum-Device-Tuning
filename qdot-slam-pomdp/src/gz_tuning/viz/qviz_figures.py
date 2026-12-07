#!/usr/bin/env python
# src/gz_tuning/viz/qviz_figures.py
"""Paper figures (vector PDF + SVG, matplotlib only) drawn from a recorded trace.  Deterministic: same trace -> same file.

  python qviz_figures.py <dir>/trace_seed2000 --out <figdir> [--width single|double] [--allow-synthetic]

  fig_diagnostics    calibration and sampler health against the number of readings
                       (a) m2 (log), (b) nRMSE (log), (c) weight ESS/N and tempering beta (post-update, BEFORE resampling),
                       (d) resample events, rejuvenation checkpoints and the MH acceptance rate, (e) IG of the chosen candidate
  fig_parameter      the 5-D belief as three 2-D marginals at chosen n: particle means (opacity ~ weight), 2-sigma
                       ellipses from each particle's own Sigma submatrix, the truth
  fig_voltage        two 2-D slices of the 4-D gate space: soft occupation from the real QArrayEnv.soft_prediction at the
                       run's T for the TRUE device (colour) and the highest-weight particle's device (contours), with the
                       measurements projected onto the slice

A trace flagged synthetic_fixture is refused unless --allow-synthetic, and then every figure carries a SYNTHETIC watermark.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from qviz_common import PARAM_TEX, load_trace  # noqa: E402

plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none", "figure.dpi": 150,
})
INK, GREY, ACCENT, TRUTH = "#222222", "#8a8a8a", "#1f77b4", "#d62728"
WIDTH = {"single": 3.4, "double": 7.0}


def _stamp(fig, meta):
    if meta.get("synthetic_fixture"):
        fig.text(0.5, 0.5, "SYNTHETIC FIXTURE - NOT A RESULT", ha="center", va="center", fontsize=22, color="red", alpha=0.25, rotation=25)
    p = meta.get("provenance", {})
    foot = f"seed {meta['seed']} | {meta['option']} | N={meta['n_particles']} | commit {str(p.get('git_commit'))[:8]}"
    fig.text(0.005, 0.003, foot, fontsize=4.5, color=GREY, ha="left", va="bottom")


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", metadata={"Creator": "qviz_figures.py"} if ext == "pdf" else None)
    plt.close(fig)


def fig_diagnostics(A, meta, out, width="double"):
    N, n = meta["n_particles"], A["trace_n"]
    fig, ax = plt.subplots(5, 1, figsize=(WIDTH[width], 7.4 if width == "double" else 6.6), sharex=True,
                           gridspec_kw={"height_ratios": [1.2, 1.0, 1.0, 0.7, 0.9]})
    a = ax[0]
    a.semilogy(n, np.maximum(A["trace_m2"], 1e-3), color=INK, lw=1)
    a.axhline(5, color=ACCENT, ls="--", lw=0.7); a.annotate("E[m2] = 5 if calibrated", xy=(1, 5), xycoords=("axes fraction", "data"), xytext=(-3, 2), textcoords="offset points", ha="right", va="bottom", fontsize=5.5, color=ACCENT)
    a.axhline(45, color=GREY, ls=":", lw=0.7); a.annotate("tail threshold (m2 > 45)", xy=(1, 45), xycoords=("axes fraction", "data"), xytext=(-3, 2), textcoords="offset points", ha="right", va="bottom", fontsize=5.5, color=GREY)
    a.set_ylabel(r"$m^2$ (post-step)")
    ax[1].semilogy(n, np.maximum(A["trace_nrmse"], 1e-4), color=INK, lw=1)
    ax[1].set_ylabel("nRMSE\n(prior-SD units)")
    c = ax[2]
    c.plot(A["upd_n"], A["upd_ess"] / N, color=INK, lw=1, label="ESS/N")
    c.plot(A["upd_n"], A["upd_beta"], color=ACCENT, lw=1, label=r"tempering $\beta$")
    c.axhline(0.5, color=GREY, ls=":", lw=0.6)
    c.set_ylim(-0.03, 1.05); c.set_ylabel("post-update,\nbefore resample"); c.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
    d = ax[3]
    d.vlines(A["rs_n"], 0, 1, color=GREY, lw=0.6, label="resample")
    for k, x in enumerate(A.get("rj_n", [])):
        d.axvline(x, color=TRUTH, lw=0.9, label="rejuvenation" if k == 0 else None)
        d.text(x, 1.12, f"{A['rj_acc'][k]:.2f}", ha="center", fontsize=5, color=TRUTH)
    d.set_ylim(0, 1.45); d.set_yticks([]); d.set_ylabel("events"); d.text(0.005, 0.97, "numbers: MH acceptance at each checkpoint", fontsize=5, color=TRUTH, transform=d.transAxes, va="top")
    d.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    e = ax[4]
    best = np.argmax(A["cand_ig"], axis=1)
    rows = np.arange(len(best))
    e.plot(A["cand_n"], A["cand_bald"][rows, best], color=INK, lw=0.9, label=r"$\mathrm{IG}_{\mathrm{BALD}}$")
    e.plot(A["cand_n"], A["cand_fim"][rows, best], color=ACCENT, lw=0.9, label=r"$\mathrm{IG}_{\mathrm{FIM}}$")
    e.set_ylabel("IG of chosen\ncandidate (nats)"); e.set_xlabel("number of readings"); e.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
    for x in A.get("rj_n", []):
        for axx in list(ax[:3]) + [ax[4]]:
            axx.axvline(x, color=TRUTH, lw=0.4, alpha=0.4)
    _stamp(fig, meta)
    fig.align_ylabels(ax)
    _save(fig, out, "fig_diagnostics")


def _ellipse(ax, mu2, cov2, alpha, color):
    ev, U = np.linalg.eigh(cov2)
    ev = np.maximum(ev, 0)
    ang = np.degrees(np.arctan2(U[1, 1], U[0, 1]))
    ax.add_patch(Ellipse(mu2, 4 * np.sqrt(ev[1]), 4 * np.sqrt(ev[0]), angle=ang, fill=False, ec=color, lw=0.5, alpha=alpha))


def fig_parameter(A, meta, out, ns=(0, 10, 40, 120), width="double"):
    pairs = [(0, 1), (2, 3), (0, 4)]
    ns = [n for n in ns if n in set(A["snap_n"].tolist())]
    fig, axes = plt.subplots(len(ns), 3, figsize=(WIDTH[width], 1.9 * len(ns)), squeeze=False)
    truth = A["truth"]
    lookup = {int(v): i for i, v in enumerate(A["snap_n"])}
    for r, n in enumerate(ns):
        i = lookup[n]
        w, mu, sg = A["snap_w"][i], A["snap_mu"][i], A["snap_sigma"][i]
        al = np.clip(0.12 + 0.88 * w / w.max(), 0, 1)
        for c, (p, q) in enumerate(pairs):
            ax = axes[r, c]
            for k in range(len(w)):
                _ellipse(ax, mu[k, [p, q]], sg[k][np.ix_([p, q], [p, q])], 0.55 * al[k], ACCENT)
            ax.scatter(mu[:, p], mu[:, q], s=6 + 30 * w / w.max(), c=INK, alpha=al, lw=0, zorder=3)
            ax.scatter([truth[p]], [truth[q]], marker="*", s=70, c=TRUTH, ec="white", lw=0.4, zorder=5)
            ax.autoscale_view()
            ax.set_xlabel(PARAM_TEX[p]); ax.set_ylabel(PARAM_TEX[q])
            if c == 0:
                ax.set_title(f"n = {n} readings", loc="left", fontsize=7)
    fig.text(0.5, 0.995, "particle means (opacity ~ weight), 2$\\sigma$ ellipses of each particle's own $\\Sigma$, truth (star); post-step state", ha="center", va="bottom", fontsize=6, color=GREY)
    fig.tight_layout(); _stamp(fig, meta)
    _save(fig, out, "fig_parameter")


def fig_voltage(A, meta, out, ns=(0, 20, 120), width="double"):
    cm = meta["csd"]
    ax_v = np.array(cm["axis"]); extent = [ax_v[0], ax_v[-1], ax_v[0], ax_v[-1]]
    avail = [n for n in ns if f"csd_champ_{n}" in A]
    fig, axes = plt.subplots(2, len(avail), figsize=(WIDTH[width], 2.7 * 2), squeeze=False)
    truth_map = A["csd_truth"]
    for s, (gx, gy) in enumerate(cm["pairs"]):
        occ_t = truth_map[s][..., [gx, gy]].sum(-1)
        for c, n in enumerate(avail):
            ax = axes[s, c]
            ax.imshow(occ_t, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=max(2.0, np.nanmax(occ_t)), aspect="equal", interpolation="nearest")
            occ_c = A[f"csd_champ_{n}"][s][..., [gx, gy]].sum(-1)
            if np.isfinite(occ_c).any():
                levels = np.arange(0.5, np.nanmax(occ_t) + 0.5, 1.0)
                ax.contour(np.linspace(extent[0], extent[1], occ_c.shape[1]), np.linspace(extent[2], extent[3], occ_c.shape[0]), occ_c, levels=levels, colors=[ACCENT], linewidths=0.6)
            pts = A["obs_vg"][:n]
            ax.scatter(pts[:, gx], pts[:, gy], s=3, c=np.arange(len(pts)), cmap="autumn_r", lw=0, zorder=4)
            ax.set_xlabel(f"$V_{{g{gx + 1}}}$"); ax.set_ylabel(f"$V_{{g{gy + 1}}}$")
            if s == 0:
                ax.set_title(f"n = {n}", loc="left", fontsize=7)
    fig.text(0.5, 0.995, f"grey: true device, soft occupation $n_i+n_j$ at T={cm['T']:g} (QArrayEnv.soft_prediction); blue lines: highest-weight particle's device\n"
             f"dots: readings so far, projected from 4-D (colour = order); the other two gates held at {cm['background']:.1f} in the maps", ha="center", va="bottom", fontsize=5.5, color=GREY)
    fig.tight_layout(); _stamp(fig, meta)
    _save(fig, out, "fig_voltage")


def make_all(prefix, out, width="double", allow_synthetic=False):
    A, meta = load_trace(prefix)
    if meta.get("synthetic_fixture") and not allow_synthetic:
        raise SystemExit("refusing: this trace is a synthetic plumbing fixture (pass --allow-synthetic to render it, watermarked)")
    fig_diagnostics(A, meta, out, width)
    fig_parameter(A, meta, out, width=width)
    if "csd_truth" in A:
        fig_voltage(A, meta, out, width=width)
    print("wrote figures to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix"); ap.add_argument("--out", required=True)
    ap.add_argument("--width", default="double", choices=list(WIDTH)); ap.add_argument("--allow-synthetic", action="store_true")
    a = ap.parse_args()
    make_all(a.prefix, a.out, a.width, a.allow_synthetic)
