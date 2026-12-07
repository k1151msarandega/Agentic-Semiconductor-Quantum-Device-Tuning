#!/usr/bin/env python
# src/gz_tuning/viz/fig_overview.py
"""Overview schematic (no results): two capacitively coupled double dots, the unknown theta, and the measurement loop that runs
THROUGH the device.  Hand-built SVG (every element is placed by this script; no plotting library draws it), then PDF/PNG via rsvg-convert.

  python fig_overview.py --out <figdir>            # needs qarray (+ scipy, contourpy); imports the project's simulator/qarray_env.py

What is real and what is illustrative
  real          the charge-transition lines in the coupling-shift panels and in the decision glyph are contours of QArrayEnv.query (T=0
                ground state) for ONE illustrative device (E_c=2.1, alpha=0.06, E_cm=0.3, C_cross=0.12, gate box [0, 25] = 1.5/alpha);
                the Chebyshev centre and radius of the target cell are computed from that same map.
  illustrative  the particle cloud, the candidate scatter, the readout bars and the weight bars are drawn by hand to show structure.
                They carry no data and no axis values.  The footnote in the figure says so and can be deleted (id="footnote").
Numbers quoted in the text (N=40, 20 candidates, sigma=0.05, T=100, checkpoints) are the frozen configuration in utils/frozen_config.json.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(G, "simulator"))
from qarray_env import DeviceParams, QArrayEnv  # noqa: E402
from contourpy import contour_generator  # noqa: E402
from scipy import ndimage  # noqa: E402

W, H = 1008, 576                      # viewBox units; 144 units = 1 inch, so 1 unit = 0.5 pt and 12 units = 6 pt
INK, MUTED, FAINT = "#1d2430", "#6b7482", "#c9d1db"
TRACK = "#2b3a4f"
A_COL, A_FILL = "#1f6fb4", "#dbe9f6"
B_COL, B_FILL = "#d9822b", "#fbe8d3"
UNK = "#c0392b"                       # unknown parameters theta
CARD = "#f6f8fb"
FONT = "DejaVu Sans, Arial, Helvetica, sans-serif"
VMAX = 25.0


# ------------------------------------------------------------------ svg helpers
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rich(s):
    """'E_{c1}' -> subscript, 'x^{2}' -> superscript (baseline-shift tspans)."""
    out, i = [], 0
    while i < len(s):
        ch = s[i]
        if ch in "_^" and i + 1 < len(s):
            if s[i + 1] == "{":
                j = s.index("}", i)
                tok, i = s[i + 2:j], j + 1
            else:
                tok, i = s[i + 1], i + 2
            shift = "sub" if ch == "_" else "super"
            out.append(f'<tspan baseline-shift="{shift}" font-size="70%">{esc(tok)}</tspan>')
        else:
            out.append(esc(ch)); i += 1
    return "".join(out)


class Svg:
    def __init__(self):
        self.d = []

    def add(self, s):
        self.d.append(s)

    def text(self, x, y, s, size=12, fill=INK, weight="normal", anchor="start", style="normal", extra=""):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" font-style="{style}" text-anchor="{anchor}" {extra}>{rich(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke=INK, w=1.0, dash=None, extra=""):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w}"{da} {extra}/>')

    def path(self, d, stroke=INK, w=1.0, fill="none", dash=None, extra=""):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" stroke="{stroke}" stroke-width="{w}" fill="{fill}"{da} stroke-linejoin="round" stroke-linecap="round" {extra}/>')

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1.0, rx=0, extra=""):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')

    def circle(self, x, y, r, fill="none", stroke="none", sw=1.0, extra=""):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')

    def ellipse(self, x, y, rx, ry, ang=0, fill="none", stroke="none", sw=1.0, dash=None, extra=""):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" transform="rotate({ang:.1f} {x:.1f} {y:.1f})" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da} {extra}/>')

    def star(self, x, y, r, fill, stroke="white", sw=0.8):
        pts = []
        for k in range(10):
            rr = r if k % 2 == 0 else r * 0.42
            a = -math.pi / 2 + k * math.pi / 5
            pts.append(f"{x + rr * math.cos(a):.1f},{y + rr * math.sin(a):.1f}")
        self.add(f'<polygon points="{" ".join(pts)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def group(self, gid=None, extra=""):
        self.add(f'<g {"id=" + chr(34) + gid + chr(34) if gid else ""} {extra}>')

    def end(self):
        self.add("</g>")


def rdp(pts, eps):
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    n = np.hypot(*ab)
    d = np.abs(np.cross(ab, pts - a)) / n if n > 0 else np.hypot(*(pts - a).T)
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([rdp(pts[:i + 1], eps)[:-1], rdp(pts[i:], eps)])
    return np.vstack([a, b])


# ------------------------------------------------------------------ the real physics (QArray)
DEVICE = DeviceParams(E_c1=2.1, E_c2=2.1, alpha1=0.06, alpha2=0.06, E_cm_intra1=0.3, E_cm_intra2=0.3, cross_capacitance=0.12)
N_GRID = 360


def occupation_map(g3, g4):
    """Ground-state occupations of the four dots over the (V1, V2) plane, gates 3 and 4 held at (g3, g4)."""
    env = QArrayEnv(DEVICE)
    ax = np.linspace(0.0, VMAX, N_GRID)
    X, Y = np.meshgrid(ax, ax)
    vg = np.stack([X, Y, np.full_like(X, g3), np.full_like(X, g4)], -1).reshape(-1, 4)
    return ax, np.asarray(env.query(vg)).reshape(N_GRID, N_GRID, 4)


def dqdb_setting(target):
    """A (V3, V4) on the diagonal at which DQD B is in `target` (the middle of that stretch), with V1=V2=0."""
    env = QArrayEnv(DEVICE)
    vs = np.linspace(0.0, VMAX, 501)
    ok = [v for v in vs if tuple(np.round(env.query(np.array([0.0, 0.0, v, v]))[2:]).astype(int)) == target]
    if not ok:
        raise RuntimeError(f"DQD B never reaches {target} on the diagonal")
    return float(0.5 * (min(ok) + max(ok)))


def transition_polylines(ax, occ):
    """Charge-transition lines of DQD A: half-integer contours of n1 and n2 (the ground state is integer-valued)."""
    lines = []
    for k in (0, 1):
        cg = contour_generator(ax, ax, occ[..., k])
        for lev in np.arange(0.5, np.nanmax(occ[..., k]) + 0.5, 1.0):
            lines += [np.asarray(p) for p in cg.lines(lev)]
    return lines


def lines_to_path(lines, px, py, eps=0.35):
    """map volts -> svg and simplify; px, py are functions volt->svg"""
    segs = []
    for p in lines:
        q = np.column_stack([px(p[:, 0]), py(p[:, 1])])
        q = rdp(q, eps)
        segs.append("M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in q))
    return " ".join(segs)


class Panel:
    """Square plot window mapping volts (0..VMAX) to an svg rectangle."""
    def __init__(self, x0, y0, w, h):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
    def px(self, v):
        return self.x0 + np.asarray(v) / VMAX * self.w
    def py(self, v):
        return self.y0 + self.h - np.asarray(v) / VMAX * self.h


# ------------------------------------------------------------------ pieces of the picture
def card(s, x, y, w, h, num, title, sub=None):
    s.rect(x, y, w, h, fill=CARD, stroke=FAINT, sw=1.2, rx=12)
    s.circle(x + 20, y + 21, 11, fill=TRACK)
    s.text(x + 20, y + 25.5, str(num), size=13, fill="white", weight="bold", anchor="middle")
    s.text(x + 38, y + 26, title, size=15.5, weight="bold")
    if sub:
        s.text(x + 14, y + 47, sub, size=12.5, fill=MUTED)


def arrow(s, d, w=4.2, color=TRACK, head=True, dash=None):
    s.path(d, stroke=color, w=w, dash=dash, extra='marker-end="url(#ah)"' if head else "")


def glyph_belief(s, x, y):
    gx, gy, gw, gh = x + 12, y + 54, 84, 84
    s.rect(gx, gy, gw, gh, fill="white", stroke=FAINT, sw=1, rx=4)
    cx, cy = gx + gw * 0.52, gy + gh * 0.52
    s.ellipse(cx, cy, 40, 31, ang=-18, stroke="#9aa4b2", sw=1, dash="3 3")               # prior
    rng = np.random.default_rng(11)
    w = rng.dirichlet(np.full(14, 1.6)); w = w / w.max()
    for i in range(14):
        px_, py_ = cx + rng.normal(0, 15), cy + rng.normal(0, 11)
        ang = rng.uniform(-40, 10)
        s.ellipse(px_, py_, rng.uniform(6, 11), rng.uniform(4, 7), ang=ang, stroke=A_COL, sw=0.9, extra=f'stroke-opacity="{0.25 + 0.6 * w[i]:.2f}"')
        s.circle(px_, py_, 1.6 + 1.5 * w[i], fill=INK, extra=f'fill-opacity="{0.35 + 0.6 * w[i]:.2f}"')
    s.text(gx + gw - 5, gy + gh - 5, "E_{c}", size=11, fill=UNK, anchor="end")
    s.text(gx + 5, gy + 12, "α", size=11, fill=UNK)
    s.text(gx + gw - 5, gy + 11, "prior", size=10, fill="#7d8794", anchor="end", style="italic")
    s.text(gx + gw / 2, gy + gh + 13, "a slice of θ-space", size=10.5, fill=MUTED, anchor="middle", style="italic")
    tx = x + 106
    for i, (t, wt) in enumerate((("40 particles,", "bold"), ("each with its own", "normal"), ("Gaussian over θ", "normal"), ("(μ_{i}, Σ_{i}, w_{i})", "normal"))):
        s.text(tx, y + 68 + 16 * i, t, size=12.5 if i == 0 else 12, weight=wt, fill=INK)
    s.text(tx, y + 140, "a mixture belief", size=11, fill=MUTED, style="italic")


def glyph_choose(s, x, y):
    gx, gy, gw, gh = x + 12, y + 54, 84, 84
    s.rect(gx, gy, gw, gh, fill="white", stroke=FAINT, sw=1, rx=4)
    rng = np.random.default_rng(5)
    pts = np.column_stack([rng.uniform(8, gw - 8, 20), rng.uniform(8, gh - 8, 20)])
    sc = rng.uniform(0, 1, 20)
    best = int(np.argmax(sc)); sc[best] = 1.2
    for i, (a, b) in enumerate(pts):
        if i == best:
            continue
        s.circle(gx + a, gy + b, 2 + 3.2 * sc[i], fill="#dbe9f6", stroke=A_COL, sw=0.8)
    bx, by = gx + pts[best][0], gy + pts[best][1]
    s.line(bx - 12, by, bx + 12, by, stroke=UNK, w=0.8, dash="2 2"); s.line(bx, by - 12, bx, by + 12, stroke=UNK, w=0.8, dash="2 2")
    s.star(bx, by, 7.5, UNK)
    s.text(gx + gw / 2, gy + gh + 13, "gate-voltage space", size=10.5, fill=MUTED, anchor="middle", style="italic")
    tx = x + 106
    for i, (t, wt) in enumerate((("20 candidates,", "bold"), ("scored by", "normal"), ("IG_{BALD} + IG_{FIM}", "normal"), ("v* = argmax", "normal"))):
        s.text(tx, y + 68 + 16 * i, t, size=12.5 if i == 0 else 12, weight=wt)
    s.text(tx, y + 140, "v ∈ [0, 25]^{4}", size=11, fill=MUTED)


def glyph_read(s, x, y):
    gx, gy, gw, gh = x + 12, y + 54, 84, 84
    s.rect(gx, gy, gw, gh, fill="white", stroke=FAINT, sw=1, rx=4)
    for lev, lab in ((0, "0"), (1, "1"), (2, "2")):
        yy = gy + gh - 12 - lev * 32
        s.line(gx + 14, yy, gx + gw - 6, yy, stroke=FAINT, w=0.8, dash="2 2")
        s.text(gx + 9, yy + 3.5, lab, size=10, fill=MUTED, anchor="end")
    ks = (1, 1, 0, 2)
    eps = (0.18, -0.22, 0.12, -0.15)
    for i, (k, e) in enumerate(zip(ks, eps)):
        xx = gx + 22 + i * 17
        s.circle(xx, gy + gh - 12 - k * 32, 3.6, fill="white", stroke=INK, sw=1)
        s.circle(xx + 4, gy + gh - 12 - (k + e) * 32, 3, fill=UNK)
    s.text(gx + gw / 2, gy + gh + 13, "dots 1 2 3 4", size=10.5, fill=MUTED, anchor="middle", style="italic")
    tx = x + 106
    for i, (t, wt) in enumerate((("noisy charges", "bold"), ("y = k + ε", "normal"), ("ε ~ N(0, 0.05^{2})", "normal"), ("k sampled, T = 100", "normal"))):
        s.text(tx, y + 68 + 16 * i, t, size=12.5 if i == 0 else 12, weight=wt)
    s.text(tx, y + 140, "○ k   ● y", size=11, fill=MUTED)


def glyph_update(s, x, y):
    gx, gy, gw, gh = x + 12, y + 54, 84, 84
    s.rect(gx, gy, gw, gh, fill="white", stroke=FAINT, sw=1, rx=4)
    rng = np.random.default_rng(2)
    before = rng.uniform(0.25, 1.0, 9); after = before ** 3; after = after / after.max() * 0.95
    for row, (vals, lab) in enumerate(((before, "w"), (after, "w · L^{β}"))):
        base = gy + 40 + row * 42
        for i, v in enumerate(vals):
            s.rect(gx + 8 + i * 8.2, base - 30 * v, 6, 30 * v, fill=A_COL if row else "#9bbbdb")
        s.line(gx + 6, base, gx + gw - 6, base, stroke=INK, w=0.8)
        s.text(gx + gw - 6, base - 31, lab, size=10, fill=MUTED, anchor="end")
    s.path(f"M{gx + 22} {gy + 41} v7", stroke=TRACK, w=1.6, extra='marker-end="url(#ahs)"')
    tx = x + 106
    for i, (t, wt) in enumerate((("reweight (β),", "bold"), ("EKF per particle,", "normal"), ("resample, ESS<N/2,", "normal"), ("MH moves at n =", "normal"))):
        s.text(tx, y + 68 + 16 * i, t, size=12.5 if i == 0 else 12, weight=wt)
    s.text(tx, y + 132, "10, 20, 40, … 120", size=12)


def draw_device(s):
    xs = (340, 430, 610, 700)
    cols = (A_COL, A_COL, B_COL, B_COL)
    fills = (A_FILL, A_FILL, B_FILL, B_FILL)
    ydot, ybus, ypad, yro = 132, 64, 82, 178
    s.text(385, 46, "DQD A", size=13.5, fill=A_COL, weight="bold", anchor="middle")
    s.text(655, 46, "DQD B", size=13.5, fill=B_COL, weight="bold", anchor="middle")
    s.line(322, ybus, 722, ybus, stroke="#55657a", w=2.2)
    for i, x in enumerate(xs):
        s.line(x, ybus, x, ypad, stroke="#55657a", w=2.2)
        s.rect(x - 19, ypad, 38, 9, fill="#8c99ab", stroke="#55657a", sw=1, rx=2)
        s.text(x, 56, f"V_{{{i + 1}}}", size=13, anchor="middle")
        s.text(x + 24, ypad + 8, "α_{1}" if i < 2 else "α_{2}", size=12.5, fill=UNK)
        s.line(x, ydot + 26, x, yro, stroke="#9aa4b2", w=1.6)
        s.circle(x, ydot, 26, fill=fills[i], stroke=cols[i], sw=2.4)
        s.text(x, ydot + 4.5, "E_{c1}" if i < 2 else "E_{c2}", size=13, fill=UNK, anchor="middle", weight="bold")
    s.line(322, yro, 722, yro, stroke="#9aa4b2", w=1.6)
    # couplings: capacitor symbols between dots
    def cap(xa, xb, label, col, lab_col, y=ydot):
        m = (xa + xb) / 2
        s.line(xa + 26, y, m - 4, y, stroke=col, w=1.8); s.line(m + 4, y, xb - 26, y, stroke=col, w=1.8)
        s.line(m - 4, y - 11, m - 4, y + 11, stroke=col, w=2.4); s.line(m + 4, y - 11, m + 4, y + 11, stroke=col, w=2.4)
        s.text(m, y - 17, label, size=12.5, fill=lab_col, anchor="middle", weight="bold" if lab_col == UNK else "normal")
    cap(340, 430, "E_{cm}", A_COL, INK)
    cap(610, 700, "E_{cm}", B_COL, INK)
    cap(430, 610, "C_{cross}", "#7a4e9a", UNK)
    s.text(520, ydot + 24, "coupling between", size=11, fill=UNK, anchor="middle", style="italic")
    s.text(520, ydot + 36, "the pairs", size=11, fill=UNK, anchor="middle", style="italic")
    # legend
    s.text(282, 200, "θ = (E_{c1}, E_{c2}, α_{1}, α_{2}, C_{cross})", size=12, fill=UNK, weight="bold")
    s.text(486, 200, "unknown;", size=12, fill=UNK)
    s.text(552, 200, "known: E_{cm}, σ, T, v", size=12, fill=INK)


def coupling_panels(s):
    gA = dqdb_setting((0, 0)); gB = dqdb_setting((1, 1))
    ax, occ0 = occupation_map(gA, gA)
    _, occ1 = occupation_map(gB, gB)
    L0, L1 = transition_polylines(ax, occ0), transition_polylines(ax, occ1)
    y0, hh = 238, 112
    P0, P1 = Panel(286, y0, hh, hh), Panel(450, y0, hh, hh)
    for P, ttl, lines, ghost in ((P0, "DQD B empty", L0, None), (P1, "DQD B loaded", L1, L0)):
        s.rect(P.x0, P.y0, P.w, P.h, fill="white", stroke="#8c99ab", sw=1.2)
        if ghost is not None:
            s.path(lines_to_path(ghost, P.px, P.py), stroke="#9aa4b2", w=1.1, dash="3 2.5")
        s.path(lines_to_path(lines, P.px, P.py), stroke=A_COL, w=1.5)
        s.text(P.x0 + P.w / 2, P.y0 - 6, ttl, size=12.5, anchor="middle", weight="bold")
        s.text(P.x0 + P.w / 2, P.y0 + P.h + 13, "V_{1}", size=11, fill=MUTED, anchor="middle")
        if P is P0:
            s.text(P.x0 - 5, P.y0 + P.h / 2 + 3, "V_{2}", size=11, fill=MUTED, anchor="end")
    s.path(f"M{P0.x0 + P0.w + 6} {y0 + hh / 2} H{P1.x0 - 6}", stroke=TRACK, w=1.6, extra='marker-end="url(#ahs)"')
    s.text((P0.x0 + P0.w + P1.x0) / 2, y0 + hh / 2 - 8, "n_{3}n_{4}", size=11, fill=MUTED, anchor="middle")
    tx = 598
    for i, (t, wt, col) in enumerate((("Charge on DQD B", "bold", INK), ("slides the lines of", "bold", INK), ("DQD A (dashed: where", "normal", MUTED),
                                      ("they were). The filter", "normal", INK), ("must learn this link", "normal", INK), ("from readings; it is", "normal", INK), ("not compensated away.", "normal", INK))):
        s.text(tx, y0 + 6 + 15.5 * i, t, size=12.5 if wt == "bold" else 12, weight=wt, fill=col)
    return gB


def decision_card(s, gB):
    x, y, w, h = 252, 380, 450, 160
    card(s, x, y, w, h, "✓", "Plug-in decision", "after n = 120 readings: act on the posterior as if it were true")
    ax, occ = occupation_map(gB, gB)
    mask = (np.rint(occ[..., 0]) == 1) & (np.rint(occ[..., 1]) == 1)
    pad = np.pad(mask, 1, constant_values=False)
    edt = ndimage.distance_transform_edt(pad)[1:-1, 1:-1]
    iy, ix = np.unravel_index(np.argmax(edt), edt.shape)
    dv = ax[1] - ax[0]
    cx, cy, r = ax[ix], ax[iy], float(edt[iy, ix] * dv)
    P = Panel(x + 16, y + 56, 86, 86)
    s.rect(P.x0, P.y0, P.w, P.h, fill="white", stroke="#8c99ab", sw=1.2)
    cg = contour_generator(ax, ax, mask.astype(float))
    for poly in cg.lines(0.5):
        q = np.column_stack([P.px(poly[:, 0]), P.py(poly[:, 1])])
        s.path("M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in rdp(q, 0.3)) + " Z", stroke="none", fill="#d6efdd", w=0)
    s.path(lines_to_path(transition_polylines(ax, occ), P.px, P.py), stroke=A_COL, w=1.1)
    s.rect(P.x0, P.y0, P.w, P.h, fill="none", stroke="#8c99ab", sw=1.2)
    s.circle(float(P.px(cx)), float(P.py(cy)), r / VMAX * P.w, stroke="#2e8b57", sw=1.2, extra='stroke-dasharray="3 2.5"')
    s.add(f'<text x="{float(P.px(cx)):.1f}" y="{float(P.py(cy)) + 4:.1f}" font-size="13" fill="#2e8b57" text-anchor="middle" font-weight="bold">+</text>')
    sx = sy = None
    for deg in (35, 80, 125, 170, 215, 260, 305, 350):
        tx_, ty_ = cx + 0.6 * r * math.cos(math.radians(deg)), cy + 0.6 * r * math.sin(math.radians(deg))
        if 1.5 < tx_ < VMAX - 1.5 and 1.5 < ty_ < VMAX - 1.5:
            sx, sy = tx_, ty_; break
    s.line(float(P.px(cx)), float(P.py(cy)), float(P.px(sx)), float(P.py(sy)), stroke=INK, w=1.0, dash="2 2")
    s.star(float(P.px(sx)), float(P.py(sy)), 7, UNK)
    s.text(P.x0 + P.w / 2 + 14, P.y0 + P.h + 12, "slice of the target cell", size=10.5, fill=MUTED, anchor="middle", style="italic")
    tx = x + 126
    rows = (("v* chosen from the final belief,", "bold"), ("then graded on the TRUE device:", "normal"), ("success: ground state at v* is (1, 1, 1, 1)", "normal"),
            ("margin: d / r  (larger = worse), where", "normal"), ("d: v* to cell centre (+), r: Chebyshev radius", "normal"))
    for i, (t, wt) in enumerate(rows):
        s.text(tx, y + 70 + 16 * i, t, size=12.5 if wt == "bold" else 12, weight=wt)


def surveyor_inset(s, cx, cy, r):
    s.add(f'<clipPath id="clipS"><circle cx="{cx}" cy="{cy}" r="{r}"/></clipPath>')
    s.add('<g clip-path="url(#clipS)">')
    s.rect(cx - r, cy - r, 2 * r, 2 * r, fill="#f2f5f9")
    s.path(f"M{cx - r} {cy + 8} C{cx - 20} {cy - 14} {cx + 6} {cy + 10} {cx + r} {cy - 6} L{cx + r} {cy + r} L{cx - r} {cy + r} Z", fill="#dfe6ee", stroke="none")      # far hills
    s.path(f"M{cx - r} {cy + 26} C{cx - 24} {cy + 14} {cx + 4} {cy + 30} {cx + r} {cy + 20} L{cx + r} {cy + r} L{cx - r} {cy + r} Z", fill="#c9d4e0", stroke="none")  # near hill
    # fog over the far side
    s.rect(cx - 2, cy - r, r + 2, 2 * r, fill="url(#fog)")
    # two stakes with flags (landmarks)
    for fx, fy in ((cx + 22, cy + 6), (cx + 38, cy - 2)):
        s.line(fx, fy, fx, fy - 12, stroke=MUTED, w=1.2)
        s.path(f"M{fx} {fy - 12} l7 3 l-7 3 z", fill=UNK, stroke="none")
    # sight lines
    s.line(cx - 12, cy + 12, cx + 22, cy - 6, stroke=A_COL, w=1.0, dash="2.5 2")
    s.line(cx - 12, cy + 12, cx + 38, cy - 14, stroke=A_COL, w=1.0, dash="2.5 2")
    # tripod + instrument
    s.line(cx - 20, cy + 40, cx - 12, cy + 10, stroke=INK, w=1.6); s.line(cx - 4, cy + 40, cx - 12, cy + 10, stroke=INK, w=1.6); s.line(cx - 12, cy + 40, cx - 12, cy + 10, stroke=INK, w=1.6)
    s.rect(cx - 17, cy + 5, 10, 6, fill=INK, rx=1)
    s.line(cx - 8, cy + 7, cx + 4, cy + 2, stroke=INK, w=2.2)
    # surveyor
    s.circle(cx - 26, cy + 8, 3.6, fill=INK)
    s.path(f"M{cx - 26} {cy + 12} L{cx - 26} {cy + 28} M{cx - 26} {cy + 16} L{cx - 18} {cy + 11} M{cx - 26} {cy + 28} L{cx - 31} {cy + 40} M{cx - 26} {cy + 28} L{cx - 22} {cy + 40}", stroke=INK, w=1.6)
    s.text(cx + 30, cy - 20, "?", size=15, fill="#8794a5", anchor="middle", weight="bold")
    s.text(cx + 12, cy - 30, "?", size=11, fill="#a3adba", anchor="middle", weight="bold")
    s.add("</g>")
    s.circle(cx, cy, r, stroke=TRACK, sw=2)
    s.text(cx, cy + r + 15, "like a surveyor:", size=12, anchor="middle", weight="bold")
    s.text(cx, cy + r + 29, "never sees the terrain,", size=11.5, anchor="middle", fill=INK)
    s.text(cx, cy + r + 42, "only sightings from", size=11.5, anchor="middle", fill=INK)
    s.text(cx, cy + r + 55, "chosen standpoints", size=11.5, anchor="middle", fill=INK)


def build():
    s = Svg()
    s.add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="7in" height="{7 * H / W:.3f}in" font-family="{FONT}">')
    s.add('<defs>'
          f'<marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{TRACK}"/></marker>'
          f'<marker id="ahs" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{TRACK}"/></marker>'
          '<linearGradient id="fog" x1="0" x2="1"><stop offset="0" stop-color="#f2f5f9" stop-opacity="0"/><stop offset="1" stop-color="#f2f5f9" stop-opacity="0.93"/></linearGradient>'
          '</defs>')
    s.rect(0, 0, W, H, fill="white")
    # ---- loop track (drawn first, under the cards)
    arrow(s, "M126 40 V20 H885 V38")                       # 1 -> 2 (over the top of the device)
    arrow(s, "M885 196 V378")                               # 2 -> 3 (down the right side)
    arrow(s, "M885 540 V560 H60 V542")                      # 3 -> 4 (along the bottom)
    arrow(s, "M200 380 V198")                               # 4 -> 1 (up the left side)
    arrow(s, "M238 462 H250", w=3.4)                       # 4 -> decision (exit)
    # ---- the device in the middle, and the two wires through it
    draw_device(s)
    s.path("M770 64 H722", stroke="#55657a", w=2.2, extra='marker-end="url(#ahs)"')          # voltage into the gate bus
    s.path("M722 178 H742 V448 H768", stroke="#9aa4b2", w=2.0, extra='marker-end="url(#ahs)"')   # readout leaves the dots
    s.text(752, 312, "y", size=13, fill=INK, anchor="start", style="italic")
    s.text(744, 54, "v", size=13, fill=INK, anchor="start", style="italic")
    gB = coupling_panels(s)
    # ---- the four stations
    cw, ch = 230, 156
    for (x, y, n, t, sub, fn) in ((8, 40, 1, "Belief", "p(θ | readings so far)", glyph_belief), (770, 40, 2, "Choose a voltage", "informative, not just promising", glyph_choose),
                                  (770, 380, 3, "Read", "the device answers in charges", glyph_read), (8, 380, 4, "Update", "weigh each hypothesis", glyph_update)):
        card(s, x, y, cw, ch, n, t, sub)
        fn(s, x, y)
    decision_card(s, gB)
    surveyor_inset(s, 104, 276, 40)
    s.add('<g id="footnote">')
    s.text(W / 2, 573, "Schematic. Transition lines: QArray ground state of one illustrative device (C_{cross} = 0.12); particle, candidate, readout and weight glyphs are illustrative and carry no data.", size=9.5, fill="#8a93a0", anchor="middle")
    s.add("</g>")
    s.add("</svg>")
    return "\n".join(s.d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    svg = build()
    p = os.path.join(a.out, "fig_overview.svg")
    open(p, "w", encoding="utf-8").write(svg)
    for fmt, ext in (("pdf", "pdf"), ("png", "png")):
        cmd = ["rsvg-convert", "-f", fmt, "-o", os.path.join(a.out, f"fig_overview.{ext}"), p] + (["-z", "2.2"] if fmt == "png" else [])
        try:
            subprocess.run(cmd, check=True)
        except FileNotFoundError:
            print("rsvg-convert not found: open the SVG in Inkscape/Illustrator to export a PDF"); break
    print("wrote", p)
