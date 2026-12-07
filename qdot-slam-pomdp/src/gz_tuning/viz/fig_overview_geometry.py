#!/usr/bin/env python
# src/gz_tuning/viz/fig_overview_geometry.py
"""Geometry for the TikZ overview figure (fig_overview.tex), computed from the project's own QArray code; nothing is hand-placed.

  python fig_overview_geometry.py --out <dir that holds fig_overview.tex>      -> writes fig_overview_geometry.tex

  panel (b)  the charge-stability lines of DQD 1 (gates 1, 2; half-integer contours of n1, n2 of QArrayEnv.query, T = 0) with DQD 2 empty
             ((n3, n4) = (0, 0)) and loaded ((1, 1)); gates 3, 4 are set to the middle of the stretch in which DQD 2 holds that state.
             The arrow joins the triple point of the (0,0) cell before and after loading (located by bisection on QArrayEnv.query).
  panel (d)  the TARGET polytope exactly as task_success.DeviceGeometry builds it (u = Cgd v, region {A u >= b} inside the gate box), its
             Chebyshev centre and radius from the same linear program, cut by the plane (u1, u2) through the centre with u3, u4 held at the
             centre's values; the other cell boundaries in that plane are contours of the 4-dot ground state.  The plotted u* = Cgd v* is a
             chosen illustrative point in that plane (so d and r are true in-plane distances); it is NOT a result.
Panel (c) glyphs (GlyphBelief ... GlyphWAfter) are ILLUSTRATIVE: they carry no data and use a fixed seed; only their counts (40 particles,
20 candidates) and the noise-to-level-spacing ratio (0.05) are real.
The device is ONE illustrative QArray device (DEVICE below); change it here and the figure follows.  The numbers quoted in the caption
(triple-point shift) are printed when this script runs: re-check the caption against that printout after any change.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G = os.path.dirname(HERE)
for sub in ("simulator", "experiment"):
    sys.path.insert(0, os.path.join(G, sub))
from qarray_env import DeviceParams, QArrayEnv  # noqa: E402
from task_success import DeviceGeometry, TARGET  # noqa: E402
from contourpy import contour_generator  # noqa: E402

DEVICE = DeviceParams(E_c1=2.1, E_c2=2.1, alpha1=0.06, alpha2=0.06, E_cm_intra1=0.3, E_cm_intra2=0.3, cross_capacitance=0.12)
VMAX = 25.0                # gate box of the benchmark in this convention (alpha = 0.06: 1.5 / 0.06 = 25 V)
VB = 16.0                  # panel (b) window: V1, V2 in [0, VB]
NG = 360
B_SIDE = 3.10              # cm: side of each panel-(b) square
D_SIDE = 2.85              # cm: side of the panel-(d) square
D_HALF = 0.75              # panel (d) window: u1, u2 in [0, 2*D_HALF] = the gate box (alpha * 25 V = 1.5 electrons)


def rdp(pts, eps):
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    n = np.hypot(*ab)
    d = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / n if n > 0 else np.hypot(*(pts - a).T)
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([rdp(pts[:i + 1], eps)[:-1], rdp(pts[i:], eps)])
    return np.vstack([a, b])


def draw_polylines(lines, style, eps=0.004):
    out = []
    for p in lines:
        q = rdp(np.asarray(p), eps)
        out.append(f"\\draw[{style}] " + " -- ".join(f"({x:.3f},{y:.3f})" for x, y in q) + ";")
    return "\n".join(out)


def contours(ax_x, ax_y, occ, channels):
    out = []
    for k in channels:
        cg = contour_generator(ax_x, ax_y, occ[..., k])
        for lev in np.arange(0.5, np.nanmax(occ[..., k]) + 0.5, 1.0):
            out += [np.asarray(p) for p in cg.lines(lev)]
    return out


# ------------------------------------------------------------------ panel (b)
def occ_slice(g3, g4):
    env = QArrayEnv(DEVICE)
    ax = np.linspace(0.0, VB, NG)
    X, Y = np.meshgrid(ax, ax)
    vg = np.stack([X, Y, np.full_like(X, g3), np.full_like(X, g4)], -1).reshape(-1, 4)
    return ax, np.asarray(env.query(vg)).reshape(NG, NG, 4)


def dqd2_setting(target):
    """(V3, V4) on the diagonal (V1 = V2 = 0) in the middle of the stretch where DQD 2 is in `target`."""
    env = QArrayEnv(DEVICE)
    vs = np.linspace(0.0, VMAX, 501)
    ok = [v for v in vs if tuple(np.round(env.query(np.array([0.0, 0.0, v, v]))[2:]).astype(int)) == target]
    if not ok:
        raise RuntimeError(f"DQD 2 never reaches {target} on the diagonal")
    v = float(0.5 * (min(ok) + max(ok)))
    return v, v


def flip(env, point, near, g3, g4, a, b, n=2501, tol=1e-7):
    ts = np.linspace(0.0, VMAX, n)
    pts = np.array([[*point(t), g3, g4] for t in ts], float)
    st = np.rint(env.query(pts)).astype(int)[:, :2]
    hit = [i for i in range(n - 1) if tuple(st[i]) == a and tuple(st[i + 1]) == b]
    if not hit:
        raise RuntimeError(f"no {a}->{b} flip along this cut")
    i = min(hit, key=lambda j: abs(ts[j] - near))
    lo, hi = ts[i], ts[i + 1]
    s = lambda t: tuple(int(x) for x in np.rint(env.query(np.array([*point(t), g3, g4], float)))[:2])
    for _ in range(80):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if s(m) == a else (lo, m)
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def triple_point(g3, g4, ax, occ):
    """Triple point (00|01|10): intersection of the two straight edges of the (0,0) cell, each from two bisected crossings."""
    st = np.rint(occ[..., :2]).astype(int)
    m = (st[..., 0] == 0) & (st[..., 1] == 0)
    yy, xx = np.nonzero(m)
    j = int(np.argmax(ax[xx] + ax[yy]))
    vx, vy = float(ax[xx[j]]), float(ax[yy[j]])
    env = QArrayEnv(DEVICE)
    ya, yb, xa, xb = 0.30 * vy, 0.65 * vy, 0.30 * vx, 0.65 * vx
    P = [(flip(env, lambda t, y=y: (t, y), vx, g3, g4, (0, 0), (1, 0)), y) for y in (ya, yb)]
    Q = [(x, flip(env, lambda t, x=x: (x, t), vy, g3, g4, (0, 0), (0, 1))) for x in (xa, xb)]
    d1, d2 = np.subtract(P[1], P[0]), np.subtract(Q[1], Q[0])
    t = np.linalg.solve(np.array([d1, -d2]).T, np.subtract(Q[0], P[0]))
    return np.asarray(P[0], float) + t[0] * d1


def state_of(g):
    return tuple(int(x) for x in np.rint(QArrayEnv(DEVICE).query(np.array([0.0, 0.0, g[0], g[1]])))[2:])


def panel_b(rep):
    s0 = dqd2_setting((0, 0)); s1 = dqd2_setting((1, 1))
    ax, o0 = occ_slice(*s0)
    _, o1 = occ_slice(*s1)
    px = lambda v: np.asarray(v) / VB * B_SIDE
    to_cm = lambda L: [np.column_stack([px(p[:, 0]), px(p[:, 1])]) for p in L]
    L0, L1 = to_cm(contours(ax, ax, o0, (0, 1))), to_cm(contours(ax, ax, o1, (0, 1)))
    t0, t1 = triple_point(*s0, ax, o0), triple_point(*s1, ax, o1)
    rep["b_setting_empty"], rep["b_setting_loaded"] = s0, s1
    rep["b_triple_empty"], rep["b_triple_loaded"], rep["b_shift_V (caption: dv1, dv2)"] = t0.tolist(), t1.tolist(), (t1 - t0).tolist()
    rep["b_check_states (must be (0,0), (1,1))"] = (state_of(s0), state_of(s1))
    return {
        "GeomBEmpty": draw_polylines(L0, "very thick, blue!70!black"),
        "GeomBLoaded": draw_polylines(L1, "very thick, blue!70!black"),
        "GeomBGhost": draw_polylines(L0, "thick, blue!40, dashed"),
        "GeomBArrow": f"\\draw[-{{Stealth[length=3pt,width=3pt]}}, very thick, red!75!black] ({px(t0[0]):.3f},{px(t0[1]):.3f}) -- ({px(t1[0]):.3f},{px(t1[1]):.3f});",
        "GeomBSide": f"{B_SIDE:.3f}",
    }


# ------------------------------------------------------------------ panel (d)
def clip_halfplanes(poly, A2, rhs):
    """Sutherland-Hodgman: keep {x : A2 x >= rhs} (rows) of a convex polygon (list of 2-vectors)."""
    for a, r in zip(A2, rhs):
        out = []
        for i in range(len(poly)):
            p, q = poly[i], poly[(i + 1) % len(poly)]
            fp, fq = a @ p - r, a @ q - r
            if fp >= 0:
                out.append(p)
            if (fp >= 0) != (fq >= 0):
                out.append(p + (q - p) * (fp / (fp - fq)))
        poly = out
        if not poly:
            break
    return poly


def panel_d(rep):
    geo = DeviceGeometry(DEVICE, VMAX)
    A, b, c, r = geo.target_polytope(TARGET)
    if c is None:
        raise RuntimeError("target polytope empty within the gate box")
    rep["d_centre_u"], rep["d_radius_u"] = c.tolist(), float(r)
    rep["d_centre_v"] = (geo.cgd_inv @ c).tolist()
    lo = np.zeros(2)
    scale = D_SIDE / (2 * D_HALF)
    to_cm = lambda U: np.column_stack([(U[:, 0] - lo[0]) * scale, (U[:, 1] - lo[1]) * scale])
    # --- target cell in the plane
    big = [np.array(p, float) for p in ((lo[0] - 1, lo[1] - 1), (lo[0] + 2 * D_HALF + 1, lo[1] - 1), (lo[0] + 2 * D_HALF + 1, lo[1] + 2 * D_HALF + 1), (lo[0] - 1, lo[1] + 2 * D_HALF + 1))]
    rhs = b - A[:, 2:] @ c[2:]
    poly = clip_halfplanes(big, A[:, :2], rhs)
    P = to_cm(np.array(poly))
    # --- all cell boundaries in the plane: contours of the 4-dot ground state over (u1, u2) with (u3, u4) = centre
    env = QArrayEnv(DEVICE)
    n = 360
    g1 = np.linspace(lo[0], lo[0] + 2 * D_HALF, n); g2 = np.linspace(lo[1], lo[1] + 2 * D_HALF, n)
    U1, U2 = np.meshgrid(g1, g2)
    U = np.stack([U1, U2, np.full_like(U1, c[2]), np.full_like(U1, c[3])], -1).reshape(-1, 4)
    V = U @ geo.cgd_inv.T
    inside_box = np.all((V >= -1e-9) & (V <= VMAX + 1e-9), axis=1)
    occ = np.full((n * n, 4), np.nan)
    occ[inside_box] = env.query(V[inside_box])
    occ = occ.reshape(n, n, 4)
    rep["d_window_inside_box_fraction (must be 1)"] = float(inside_box.mean())
    L = contours(g1, g2, occ, (0, 1, 2, 3))
    Lcm = [to_cm(p) for p in L]
    # --- illustrative u* = Cgd v*: a point of the plane, inside the cell, offset from the centre
    ustar = c[:2] + r * np.array([-0.52, 0.30])
    full = np.concatenate([ustar, c[2:]])
    inside = bool(np.all(A @ full >= b - 1e-12))
    d = float(np.linalg.norm(ustar - c[:2]))
    rep["d_ustar_inside_cell (must be True)"], rep["d_d"], rep["d_margin_d_over_r"] = inside, d, d / r
    rep["d_ground_state_at_vstar (must be 1,1,1,1)"] = tuple(int(x) for x in np.rint(env.query(geo.cgd_inv @ full)))
    cc = to_cm(c[None, :2])[0]; sc = to_cm(ustar[None])[0]
    pts = " -- ".join(f"({x:.3f},{y:.3f})" for x, y in P)
    return {
        "GeomDSide": f"{D_SIDE:.3f}",
        "GeomDLines": draw_polylines(Lcm, "thick, blue!60!black", eps=0.004),
        "GeomDPoly": f"\\fill[teal!16] {pts} -- cycle;\n\\draw[very thick, teal!75!black] {pts} -- cycle;",
        "GeomDCentre": f"{cc[0]:.3f},{cc[1]:.3f}", "GeomDStar": f"{sc[0]:.3f},{sc[1]:.3f}", "GeomDRadius": f"{r * scale:.3f}",
    }


# ------------------------------------------------------------------ panel (c) glyphs: ILLUSTRATIVE (carry no data), but sized to the real counts
N_PARTICLES, N_CANDIDATES, SIGMA = 40, 20, 0.05       # frozen benchmark configuration (utils/frozen_config.json, claim1_rmse.py)


def glyphs():
    rng = np.random.default_rng(7)
    out = {}
    # belief: N_PARTICLES Gaussians (mean, own covariance, weight); opacity ~ weight; dashed ellipse = the prior's extent
    ang0 = -22.0
    w = rng.dirichlet(np.full(N_PARTICLES, 0.7)); w = w / w.max()
    R0 = np.array([[np.cos(np.radians(ang0)), -np.sin(np.radians(ang0))], [np.sin(np.radians(ang0)), np.cos(np.radians(ang0))]])
    cmds = ["\\draw[gray!60, dashed, rotate=%.0f] (0,0) ellipse (0.95 and 0.62);" % ang0]
    for i in range(N_PARTICLES):
        mu = R0 @ (rng.normal(0, 1, 2) * np.array([0.36, 0.22]))
        a_, b_ = rng.uniform(0.12, 0.28), rng.uniform(0.07, 0.16)
        ang = ang0 + rng.normal(0, 18)
        o = 0.22 + 0.74 * w[i]
        cmds.append("\\draw[blue!65!black, opacity=%.2f, rotate around={%.1f:(%.3f,%.3f)}] (%.3f,%.3f) ellipse (%.3f and %.3f);" % (o, ang, mu[0], mu[1], mu[0], mu[1], a_, b_))
        cmds.append("\\fill[black!80, opacity=%.2f] (%.3f,%.3f) circle (%.3f);" % (o, mu[0], mu[1], 0.016 + 0.022 * w[i]))
    out["GlyphBelief"] = "\n".join(cmds)
    # candidates: N_CANDIDATES uniform draws (drawn as a 2-D projection of the gate box); one chosen
    pick_xy = np.array([0.0, -0.10])                       # the chosen candidate; the area right of it is kept free for its label
    pts = [pick_xy]
    while len(pts) < N_CANDIDATES:                       # uniform draws, rejected only if they would overlap a neighbour or the label
        p = np.array([rng.uniform(-0.92, 0.92), rng.uniform(-0.52, 0.52)])
        if all(np.hypot(*(p - q)) > 0.26 for q in pts) and not (0.0 < p[0] - pick_xy[0] < 0.62 and abs(p[1] - pick_xy[1]) < 0.24):
            pts.append(p)
    pts = np.array(pts)
    pick = 0
    cmds = []
    for i, (x, y) in enumerate(pts):
        if i != pick:
            cmds.append("\\draw[blue!65!black] (%.3f,%.3f) circle (0.05);" % (x, y))
    out["GlyphCands"] = "\n".join(cmds)
    out["GlyphCandPick"] = "%.3f,%.3f" % tuple(pts[pick])
    # readout: integer levels k (hollow) and y = k + eta, eta ~ N(0, SIGMA^2), drawn at the TRUE ratio to the level spacing
    ks = np.array([1, 0, 1, 2]); eta = rng.normal(0, SIGMA, 4); sp = 0.42
    cmds = []
    for j, (k, e) in enumerate(zip(ks, eta)):
        x = -0.78 + 0.52 * j
        cmds.append("\\draw[black!70, thick] (%.3f,%.3f) circle (0.075);" % (x, (k - 1) * sp))
        cmds.append("\\fill[red!75!black] (%.3f,%.3f) circle (0.036);" % (x, (k + e - 1) * sp))
    out["GlyphRead"] = "\n".join(cmds)
    out["GlyphReadSpacing"] = "%.3f" % sp
    # update: weights before and after one reweighting (w <- w * L^beta, renormalised); heights share one scale
    n = 8
    w0 = rng.dirichlet(np.full(n, 6.0)); Lk = np.exp(rng.normal(0, 0.9, n)); w1 = w0 * Lk; w1 /= w1.sum()
    top = max(w0.max(), w1.max())
    h0, h1 = 0.62 * w0 / top, 0.62 * w1 / top
    c0, c1 = [], []
    for j in range(n):
        x = -0.70 + 0.2 * j
        c0.append("\\fill[blue!35] (%.3f,0.14) rectangle (%.3f,%.3f);" % (x - 0.07, x + 0.07, 0.14 + h0[j]))
        c1.append("\\fill[blue!75!black] (%.3f,-0.62) rectangle (%.3f,%.3f);" % (x - 0.07, x + 0.07, -0.62 + h1[j]))
    out["GlyphWBefore"], out["GlyphWAfter"] = "\n".join(c0), "\n".join(c1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = {}
    macros = {**panel_b(rep), **panel_d(rep), **glyphs()}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "fig_overview_geometry.tex"), "w") as f:
        f.write("% generated by fig_overview_geometry.py from QArray -- do not edit by hand\n")
        f.write(f"% device: E_c1={DEVICE.E_c1} E_c2={DEVICE.E_c2} alpha1={DEVICE.alpha1} alpha2={DEVICE.alpha2} E_cm={DEVICE.E_cm_intra1} C_cross={DEVICE.cross_capacitance}; gate box [0, {VMAX:g}]\n")
        for k, v in macros.items():
            f.write(f"\\gdef\\{k}{{{v}}}\n")
    for k, v in rep.items():
        print(f"{k}: {v}")
