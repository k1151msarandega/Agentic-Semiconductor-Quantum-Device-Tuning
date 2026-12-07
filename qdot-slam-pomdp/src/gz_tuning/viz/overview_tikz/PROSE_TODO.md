# Prose to update after the overview figure (checked against the draft of Nov 21)

Figure file: `fig_overview.tex` (self-contained; `\input{fig_overview}`).

## Notation (decide once, then apply everywhere)
1. **u\*** — Fig. 1(d) labels the plotted point `u* = C_g v*` (caption defines it). Text uses `C_g v*_t` (Sec. 4.4 "Margin") and Fig. 5 caption has no symbol.
   Either add `u*` to the notation table (next to `u = C_g v`) or ask for the label to go back to `C_g v*`.
2. **C_cross vs C_x** — Figs. 1 and 2 use `C_cross`; Sec. 4.1 (theta equation + text), Table 2, Fig. robust caption use `C_\times`. Pick one. Neither is in the notation table.
3. **E_cm** — Fig. 1 uses `E_cm` (both pairs); Fig. 2 uses `E_{cm,1}, E_{cm,2}`; text/Table say one fixed `E_cm = 0.3`. Pick one form.
4. **n\* vs n^star** — notation table writes the ground state as `n^{*}` (asterisk) and the target as `n^{\star}` (`\ntarget`). They look almost identical in print. Use two clearly different symbols.
5. **Margin symbols** — Fig. 5 caption (b) uses `d_centre / r_Chebyshev`; Sec. 4.4 and Fig. 1 use `d / r`. Harmonise.
6. **Notation table gaps** — no rows for `E_c`, `alpha`, `C_cross`/`C_x`, `E_cm`, `u*`.

## Wording
7. **Panel (b) title "Inter-pair coupling"** — text says "inter-device" (Fig. 2 caption) and "inter-double-dot" (Sec. 4.2). Harmonise (e.g. "Inter-DQD coupling").
8. **DQD naming** — draft uses DQD_1 / DQD_2 (kept in the figure). Do not mix with "pair", "A/B", "2x2 block".
9. **"2x2"** — gone from the Fig. 1 caption. Check the intro/abstract for any "2x2 block" wording; the evaluated array is a chain 1-2-3-4 with the only inter-DQD link between dots 2 and 3 (Sec. 4.1 already says this).
10. **Illustrative device** — figure and caption give no numbers; caption (b) says only "QArray, illustrative device". Drop that clause if you want it fully general; the generator records the device.

## Things I verified against the code (do not need changing)
- C_dd couples 1-2, 2-3, 3-4 only; C_g is diagonal (alpha1, alpha1, alpha2, alpha2); no 1-4 term; no gate cross-talk; no charge sensor in the model.
- Loading DQD_2 from (0,0) to (1,1) shifts DQD_1's triple point along v2 only.
- Plug-in rule = argmax of belief-averaged target probability (Eq. plugin); the Chebyshev centre is only its starting point and the margin reference.
