# Ground-Zero POMDP+SLAM Charge Tuning — Coding Primer

**Purpose of this document:** this is a standalone project spinning out of a larger pipeline
(`Agentic-Semiconductor-Quantum-Device-Tuning`, path in Section 11) but deliberately kept separate.
Sections 1–5, 7, 9–11 record design decisions settled before and during implementation; **Section 0
is the current state of the experimental programme (updated 2026-11-08) and wins over any older
section that disagrees with it.** Treat every decision below as settled unless flagged "OPEN."

---

## 0. Where the project stands (updated 2026-11-08) — read this first

**How to read this document.** Sections 1–13 below were written during the design phase; the
design decisions in Sections 2–5, 7, 9–11 still hold, but the *experimental programme* moved on
a long way. Where an older section is superseded, it carries a banner saying so. When this
section and an older one disagree, this section wins. The numbers quoted here come from files in
`results/tables` (written by `bash reproduce.sh tables`); when a number matters for the paper,
re-read the table, not this summary.

### 0.1 The benchmark ("v2") and the method under test

- **Task.** Two capacitively coupled double quantum dots (4 dots, 4 gates), true joint cold
  start: the filter knows the prior over 5 device parameters `(E_c1, E_c2, α1, α2, C_cross)` and
  nothing else. **Truths are drawn from the filter's own prior** (`--truth prior`, recorded as
  `truth_mode: "prior"` in every result file; v1 used one fixed device, `E_c=2.1, 2.1, α=0.06, 0.06,
  C_cross=0.05`). `particle_init.sample_prior_truth` draws from the same distribution as the particle
  means: `E_c ~ N(2.0, 0.3·s)`, `α ~ N(0.06, 0.015·s)`, and `C_cross` from three strata with means
  0 / 0.05 / 0.12, SDs 0.01 / 0.02 / 0.03 times `s`, weights 0.34 / 0.33 / 0.33, where `s` is
  `prior_scale` (**2.0 in every reported run**, i.e. the 2× benchmark: `E_c` SD 0.6). Devices QArray
  cannot construct are rejected (truncation), and the draw is seeded with `10000 + seed`. **The nRMSE
  scale is the empirical SD of this truncated prior** (`prior_stats`, 3000 draws, seed 123, cached as
  `prior_stats_x2.npz`), not the nominal SD. Example: `E_c1=0.66` is −2.2 SD at `s=2`; it would be
  −4.5 SD at `s=1`, so values like that occur only in the 2× benchmark.
- **Fixed, and known to the filter in the primary benchmark:** `T=100` (Section 4e units),
  readout `σ=0.05`, intra-DQD mutual charging energy `E_cm=0.3`. Mismatching any of these is an
  experiment (0.4), not the baseline.
- **Method.** Rao-Blackwellized particle filter, `N=40` particles, each with its own EKF over the
  5 parameters; **unscented statistical linearisation ("UT-B")** of the observation model for
  the Kalman update and the noise inflation; matched shrink-geometry initial belief (`--init matched`, recorded as `init: "matched"`, `init_lambda: 0.5`: particle means drawn from the prior shrunk by √(1−λ), per-particle covariance `λ·` prior variance; the code default `INIT="legacy"` is NOT what the reported runs use);
  adaptive ESS tempering; Bernoulli readout noise model; the **sampled readout channel** is what
  the generator actually uses. Measurements chosen by the two-dial acquisition (Section 5).
  **Rejuvenation:** at 7 checkpoints `n ∈ {10,20,40,60,80,100,120}` each does 24 exact-likelihood
  Metropolis–Hastings sweeps (cloud-scale and inflated-global random walks; per-particle covariance
  rebuilt as `0.25 ×` the cloud's sample covariance — a different constant from the initial `λ=0.5`). Budget `n=120` measurements.
- **Outcome measures, in the order to lead with:** (1) **`m2`**, the Mahalanobis² of the truth
  under the filter's full reported covariance (within + between); a calibrated 5-parameter belief
  has `E[m2]≈5`, `m2 ≫ 5` with a shrinking covariance is the "confidently wrong" failure mode.
  (2) **nRMSE** in prior-SD units. (3) **90% coverage** of each parameter (PIT of the truth under
  the particle mixture). (4) Task outcome: a **plug-in decision** at the posterior, graded on the
  true device; **success** over *reachable* truths only (167 of 200 primary truths are
  reachable), and **margin** = distance of the chosen point from the target centre divided by
  the target's Chebyshev radius. **Sign convention: a larger margin is WORSE, so a positive log2
  ratio of margins means the numerator row is worse.**
- **Wording rules adopted:** say "indistinguishable on task success" (not "equivalent"); call
  effects from several comparisons "directional"; lead with continuous `m2`/nRMSE, not tail
  counts; never write "3× faster" (the frontier result is about equal-compute accuracy, below);
  avoid the phrase "honest limits" (state each limit plainly, with its evidence).

### 0.2 Claim 1 — status

- **Primary result (fresh seeds 2000–2199, 200 seeds).** At `n=120`: trimmed `m2` 5.5, median
  4.7, nRMSE 0.057, tails (`m2>45`) 0/200, 90% coverage 0.94 / 0.91 / 0.92 / 0.94 / 0.86 for
  `E_c1, E_c2, α1, α2, C_cross`. Calibration is already near-nominal at `n=20` (trimmed 5.1) and
  stays there; nRMSE falls 0.716 (n=5) → 0.272 → 0.140 → 0.076 → 0.057 (n=120).
- **Against blind controls** (same readings budget, same filter): at `n=120` the control's margin
  is larger than the active arm's by median log2 +2.35 [+1.91,+2.69] (×5.1) for random-from-the-
  same-proposals and +1.83 [+1.39,+2.58] (×3.6) for scrambled Sobol over 4D. Plug-in success is
  1.00 in every arm — **indistinguishable on task success**; the acquisition's value shows in
  margin and in calibration speed, not in success.
- **The superseded evidence.** The Section 6b "active-vs-raster belief-covariance gap ≈10" came
  from the *filter's own reported covariance*; the programme was re-instrumented
  (`claim1_rmse.py`) to grade against ground truth. Cite the `m2`/nRMSE/margin numbers above,
  not the covariance-gap numbers.

### 0.3 Claim 2 — run (seeds 3000–3059, pre-registered `claim2_spec.json`)

Decoupled baseline = two independent single-DQD filters. Coupling sweep `C_cross ∈ {0, 0.05, 0.12}`.
- **P1 (equal at zero coupling):** success equal; margin at `n=120` median log2(dec/joint) −0.23
  with CI [−0.86,+0.02] — a **pre-registered partial miss**, report it as such.
- **P2 (joint advantage grows with coupling):** at `n=120` joint vs decoupled success 1.00 vs
  0.94 (0.05) and 1.00 vs 0.88 (0.12, p=0.031); median log2(dec/joint) margin −0.23 / +3.23 /
  +3.86; decoupled `E_c`-family coverage 0.92 / 0.31 / 0.09. Spearman dose-response +0.52
  (fixed-background decoupled arm +0.49; crashes-counted-as-failures worst case +0.49).
- **Crash handling (symmetric, spec-amended 2026-11-05):** decoupled crashes were repaired and
  retried like the joint arm's; a worst-case row counts any remaining crash as a failure.
- **Cost:** joint ≈63 s/seed vs decoupled ≈100 s/seed (two workers sharing the machine); do not
  turn this into a speed claim — the decoupled arm runs two filters.

### 0.4 Robustness programme (all 60 seeds 2000–2059, `n=120`, matched row = primary)

Pre-registered "breaks" (`mismatch_spec.json`): **B1** trimmed (10%) mean `m2` > 10; **B2** any
parameter's 90% coverage < 0.75; **B3** plug-in success drop > 0.05 vs matched. B1/B2 detect only
*overconfidence*, so "holds" under a conservative belief (e.g. T×2, `m2` 2.5 < median 4.35 of
`χ²(5)`) is a statement about overconfidence, not about accuracy.
- **Matched:** trimmed `m2` 4.9, coverage 0.87–0.95, success 1.00, median margin 0.014.
- **E_cm mismatch (filter assumes `E_cm`×0.5…×1.5 of truth): all break calibration**
  (trimmed `m2` 55–2464; `E_c` coverage 0.03–0.08; α coverage ≈0.8–0.97), success unchanged,
  margin degraded 2–6× (log2 +1.05…+1.33 in ×0.5/×1.5).
- **T×0.5:** borderline (trimmed `m2` 12.6 [10.2,15.6]; minimum coverage 0.73 [0.60,0.75]).
  **T×2:** holds (conservative). **σ rows:** hold. Predictions P-a, P-d held, P-b, P-c failed.
- **Mechanism — an `E_cm` scale degeneracy.** By homogeneity (`F` is linear in the energies, the
  `T=0` diagram is invariant), a filter assuming `E_cm·m` recovers `E_c/m`, `C_cross·m`, and `α`
  unchanged. Pre-specified regression of `Ê/E_true` on `1/(1+δ)` (`identifiability_table.py`):
  `E_c` slope 0.937 [0.903,0.965], intercept −0.008; `C_cross` slope 0.925 [0.816,0.992]; `α`
  slope 0.004; negative controls (T, σ rows) pass. `E_c` slope slightly below 1 is consistent with
  prior shrinkage. **State this in the paper as an identifiability limitation with an empirical test
  of a derived prediction**, not as a bug.
- **`E_cm` remedy** (`ecm_remedy_spec.json`; truths `E_cm` 0.21 / 0.30 / 0.39): per-particle
  discrete `E_cm` on the grid 0.15…0.45 (step 0.05), grouped unscented moments, a ridge move
  `(E_cm·r, E_c/r, C_cross·r)` with Jacobian `1/r`, pooled within-group covariance. Remedy trimmed
  `m2` 4.3 / 4.6 / 5.3, minimum coverage 0.88 / 0.92 / 0.83; nominal 840 / 4.9 / 367. `E_c`
  posterior SD ×2^(3.01/2.65/2.08) wider (the price of not knowing `E_cm`); success
  unchanged; posterior `E_cm` 0.218 / 0.309 / 0.385. Caveat to state: the `E_c` *prior* is correct
  by construction in the simulator, and the remedy slows each run by about 4×.

### 0.5 Frontier (cost vs. quality) — what the figure supports

Paired replay of the logged readings at `k ∈ {3,5,7,12,24}` rejuvenation checkpoints
(`k=7` = the frozen non-uniform schedule) for three kernels: **full** (the filter's Kalman layer
plus MH), **SMC-floor**, **SMC-ensemble**; paired differences with seed-bootstrap CIs
(`frontier_paired.txt`), idle-machine timing, inference only, 6 seeds. Findings: the full filter
is flat in `k`; the SMC-floor kernel needs `k≥12` to approach it (`k=3`: `d log2 m2 = +11.2`);
no crossing of the curves; the SMC-ensemble kernel is worse on accuracy at low `k`. At equal
wall-clock (≈27–29 s) the full filter sits at `m2≈4–5`, nRMSE≈0.04 vs the floor kernel at ≈13 /
0.09 and the ensemble kernel at ≈3.2 / 0.07; the curves meet near 47 s. **Sentence the figure
supports: at equal compute the Kalman layer wins on accuracy.** Do not claim an exact budget
threshold, and say which kernel each curve is. Note the layer is *not* better on median nRMSE at
high sweep counts.

### 0.6 Gate-voltage offsets (exploratory; `offsets_aug_spec.json`, `offsets_aug_fresh_spec.json`)

The generator observes at `v+o` (`o` = magnitude × random ±1 per gate, `rng(555000+seed)`), the
filter assumes `o=0`, and success is judged at `v*+o` on the true device.
- **Descriptive arm (20 seeds, 2000–2019):** median `m2` 745 / 3322 / 23011 at magnitude
  0.5 / 1 / 2; `E_c1` coverage 0.35 / 0.10 / 0.05; success 1.00 / 0.94 / 0.94. Plug-in success
  hides the damage; the belief is badly overconfident.
- **Attempt 1 (offset *labels* updated only by resampling/MH) failed** on dev seeds 100–101
  (`m2` 749 / 27 773 at N=40, 397 / 253 at N=120); labels started at the true offsets restored
  nominal behaviour (`m2` 5.4 / 15.8), so the shifted likelihood/Jacobian/acquisition paths were
  correct and the failure was *inference of the labels*.
- **Diagnostics before the second attempt.** 9-D Fisher spectrum (coordinates
  `(log θ, b=α·o)`): offsets are identifiable, weakest for the first DQD's gates
  (`offsets_fisher.py`). Exact 9-D tempered-SMC reference posterior on the dev readings
  (`offsets_ref.py`): covers the truth for all five parameters (and all four offsets on seed 101);
  not multimodal. So the failed belief was wrong and overconfident, not irreducibly ambiguous.
- **Attempt 2 — offsets in the Gaussian state** (`offsets_aug.py`): per-particle 9-D `(θ, b)`,
  `b=α·o`, potential `C_gd v + b`; 9-D unscented moments generated from the frozen function's
  own source; exact-likelihood MH over `(θ,b)`; prior `o~N(0,2²)`; the frozen code sees the 5-D θ
  marginal. Stopping rule fixed *before* the code was written; dev seeds 100–109: trimmed `m2`
  8.3 (< 10) and offset coverage 0.90–1.00 (≥ 0.75) → **pass**; nominal on the same seeds
  trimmed `m2` 3401, paired log2 margin ratio −2.75 [−4.37,−1.78].
- **Fresh-seed test (seeds 2100–2139; pre-registered, hashed): a partial result.**

  | offset magnitude | trimmed `m2` aug / nominal | lowest offset coverage | lowest θ coverage | success aug / nom | paired log2 margin (aug/nom) |
  |---|---|---|---|---|---|
  | 1 | 9.1 / 6018 | 0.70 | 0.78 | 1.00 / 0.94 | −3.38 [−4.32,−2.30] |
  | 2 | 49.1 / 25087 | 0.53 | 0.60 | 0.97 / 0.97 | −3.20 [−3.84,−2.31] |
  | 0 | 9.1 / 5.1 | 0.80 | 0.72 | 1.00 / 1.00 | +1.36 [+0.54,+2.51] |

  Sign convention: **a negative log2 margin ratio means a smaller margin, which is better.** Dev-seed
  result for comparison (seeds 100–109, magnitude 1): trimmed `m2` 8.3, offset coverage ≥ 0.90 — against
  9.1 and 0.70 on fresh seeds, which is why the protocol was frozen before the fresh run. Only 32
  truths are reachable (of 40) and there are two margin tests, so the margin result is directional.

  Predictions: O1 (augmented passes at magnitude 1 and 2) **failed** (magnitude 1 narrowly: one
  offset's coverage 0.70 = 28 of 40 against the 0.75 bar — the binomial interval, roughly 0.55 to 0.82,
  includes 0.75, but the verdict under the rule as written is "failed"; magnitude 2 clearly); O2 (success not lower by > 0.05) held;
  O3 (margin improves, CI excludes 0; directional) held; O4 (calibration holds at zero offsets)
  failed narrowly (`C_cross` coverage 0.72). Runtime 113 s vs 84 s per seed. **Practical rule: when
  the offsets are known to be zero, use the nominal filter.** **Frame as a partial
  remedy:** calibration improves by orders of magnitude and margins by ≈9×, but the filter is
  still mildly overconfident at magnitude 1 and clearly so at 2; at zero offsets it pays a cost
  (margin ×2.6, `m2` 9.1 vs 5.1). Implementation note to disclose: the offset block's initial split uses `λ=0.25`, while the θ block
  uses the matched `λ=0.5` (both give the same marginal prior variance for `b`). Known limitations: the acquisition information is computed on the
  θ marginal (offset uncertainty does not drive measurement choice); the prior `N(0,2²)` is wider
  than the simulated ±m. Next steps (not done; would need a new spec and fresh seeds): acquisition
  on the full 9-D information; a prior matched to the offset magnitude; a protocol mode (a short
  per-gate 1-D scan to locate first transitions) reported separately because it costs measurements.

### 0.7 Seeds, hashes, reproduction

- **Seed ledger:** 1000–1039 spent (early development); 100–159 dev (offsets diagnostics and the
  dev stopping-rule test used 100–109); 2000–2199 fresh primary (2000–2059 reused for the
  robustness programme and the E_cm remedy; 2000–2019 for the descriptive offsets arm);
  2100–2139 the fresh offsets test; 3000–3059 Claim 2. **No retuning after seeing results.**
- **Pre-registration pattern:** write the spec (predictions, criteria, seeds) and SHA-1 the code
  files into a `*_spec.json` *before* running; `--verify` re-checks. Frozen-method files stay
  frozen: new behaviour is added by wrapping (read the source, inject a patch before
  `if __name__ == "__main__":`, exec), so old hashes stay valid. The only two frozen files that
  legitimately changed are `claim1_rmse.py` and `rejuvenation.py` (the readout-σ amendment of
  2026-11-05); `freeze.py --verify` flags exactly those.
- **Statistics:** cluster bootstrap over seeds; paired differences; multi-comparison effects
  called "directional."
- **Determinism:** same-machine reruns are bit-identical (even with different worker splits);
  across different hardware only numerically close (a hardware change in the sandbox moved a
  stored seed by 1e-14, then chaotically) — compare rows run together on one machine.
- **Reproduction:** `reproduce.sh` (repo root; modes `check`, `smoke`, `full`, `tables`; about 40
  hours of 2-core compute in the sandbox (the timing stage 11 must run last on an idle machine); stages resumable, per-seed files skipped if present),
  `smoke_check.py` + `smoke_reference.json`, `requirements.txt` (Python 3.12.3, jax/jaxlib
  0.11.2, numpy 2.2.4, scipy 1.18.1, qarray 1.6.0, qarray_rust_core 1.3.1, jaxopt 0.8.5,
  scikit-learn 1.9.1, pandas 3.0.6, matplotlib 3.11.2). The final reproduction is run by the
  author on QBraid.
- **Release layout (checked 2026-11-10 in a clean clone with the repo's sub-package layout).** The
  code imports its modules flat (`from kalman import …`) but the repo keeps them in `belief\`,
  `acquisition\`, `simulator\`, `init\`, so `reproduce.sh` exports a `PYTHONPATH` that lists those folders
  (never `utils\`: its `logging.py` would shadow the standard library). The pre-registration scripts
  hash and read files beside themselves, so `reproduce.sh check` stages symlinks to every `.py/.json`
  in a flat `_flat/` directory and verifies there. The frozen code hard-codes
  `/home/claude/results/prior_stats*`; a generated `sitecustomize` shim redirects that prefix to the
  results root, so no hashed file is edited. `run_metadata` hashes only the `.py` files in the
  experiment folder, so a stored `code_sha1` does not cover the filter code in the repo layout; trust
  `reproduce.sh check` and the spec hashes, not `code_sha1`. `reproduce.sh check` and `smoke` pass in
  that layout (smoke compares against `smoke_reference.json`).
- **Operational lesson:** background processes only advance while a turn is active; poll inside
  the turn, and make drivers resumable (container recycles kill processes).

### 0.8 Claim 3 as a new claim (measured 2026-11-12; `claim3_timing_spec.json`, `claim3_timing_table.txt`)

Frozen primary configuration, active arm, 120 measurements, one process at a time on an idle
2-core machine, single-threaded XLA, warm-up seed 2010 dropped, 10 timed seeds (2011–2020) at
`N=40` and `N=80`. Pre-registered predictions, all held:
- **T1 (step cost between checkpoints is flat in t):** log-log slope −0.049 [−0.069, −0.037] at
  `N=40` and −0.056 [−0.072, −0.041] at `N=80`; about 0.30 s/step at `N=40` (acquisition ≈0.17,
  update ≈0.12) and 0.58 s/step at `N=80`.
- **T2 (rejuvenation cost grows with t):** at `N=40` the checkpoint costs are 0.31, 0.42, 0.68, 1.14,
  1.64, 1.98, 2.36 s at `t=10…120` (ratio 7.6 between t=120 and t=10, sublinear because of a fixed
  overhead; `N=80`: 7.7).
- **T3 (cost scales with N):** per-run cost ratio `N=80 / N=40` is 1.99 [1.94, 2.03] (paired).
- **Amortised cost:** 45.6 s per run at `N=40` (IQR 44.7–46.5) and 90.7 s at `N=80`; rejuvenation is
  about 19–20% of the run. (The ≈80 s/seed quoted elsewhere was with two workers sharing the
  machine; the idle figure is 45.6 s.)

**How to state the claim.** Per-measurement cost between checkpoints does not grow with the number
of readings; the move cost at a checkpoint does (the exact likelihood is re-evaluated over all `t`
readings), growing about 7.6× from `t=10` to `t=120` and about one fifth of the run in total. Do not
compare against GP cost (no GP was measured here; a GP at `t≈120` is milliseconds); the defensible
point is about physics and sample efficiency. Absolute seconds are hardware-specific; the shapes and
the ratios are the claim.

### 0.9 Plan

Stop adding experiments; write (Nov 5–14), repo cleanup / pinned environment / release
(Nov 14–15). Still unbuilt, deliberately roadmap: telegraph-noise and charge-latching mismatch
arms; an adaptive relocation trigger (Section 5b); full-9-D offset acquisition. Outstanding
non-experiment items: arXiv endorsement and the Basis application; confirm the Schuff et al.
venue before citing it; a final cross-check of the related-work list against QADAPT's citations.

---

## 1. Scope and north star

**Claim 1 (primary, headline) — revised framing, precisely scoped after a real preemption
check:** active FastSLAM-style exploration (particle-filter belief + information-gain-driven
action selection) can tune **two capacitively-coupled double quantum dots (4 dots total) from a
true joint ground-zero start** — no assumed device parameters, no proportional patch sizing, no
pre-existing coarse localization, and critically, **the cross-DQD coupling is inferred live
rather than compensated away via virtual gates** — more efficiently (measurements-to-convergence)
than a raster-scan baseline. **Do not claim unqualified "ground-zero" as the novelty** — Schuff
et al. (arXiv:2402.03931, Ares/Zumbühl groups) demonstrated literal grounded-device-to-Rabi-
oscillations full autonomy on a single device. Single-device ground-zero is closed; this
project's actual, still-open claim is **joint ground-zero for coupled multi-device systems
without virtual-gate decoupling** — contrast specifically against MAVIS (Zwolak/Delft —
compensates cross-talk away) and Schuff (single device, not joint-coupled). State the claim this
specifically every time, not as bare "ground-zero." Anchored on an independently verified
literature gap: no existing work does explicit information-theoretic/particle-filter active
exploration for *ground-zero spatial* tuning specifically, as opposed to RL-reward-based
exploration (Nguyen et al. 2021) or methods that assume a coarse-tuning starting point.

**Verification status on this citation:** confirmed directly via search — arXiv:2402.03931,
"Fully autonomous tuning of a spin qubit," Schuff, Carballido, et al., Ares (Oxford) and
Zumbühl (Basel) groups, is real, and its abstract matches the claimed content ("first fully
autonomous tuning of a semiconductor qubit, from a grounded device to Rabi oscillations").
**Not yet independently confirmed: the specific journal venue ("Nature Electronics").** The
verified record shows it as an arXiv preprint; check the actual publication venue before citing
it that specifically in the paper, rather than carrying the venue claim forward unverified.

**Terminology, settled, stop relitigating:** say **"FastSLAM-style joint discrete-continuous
belief architecture,"** never bare "SLAM." This is the technically correct claim, not a
watered-down one — you're borrowing a specific, citable algorithmic factorization (Montemerlo et
al. 2002: particles for discrete multimodal state, per-particle Kalman for continuous
parameters), not claiming the full SLAM problem (localization + mapping + loop closure), which
this system genuinely doesn't have: voltage is a controlled, precisely-known input (no pose
drift to localize), and the "map" (Section 4's 5-parameter vector) is one small tightly-coupled
global calibration, not a spatial landmark set. The factorization still earns the FastSLAM
comparison — via conditional independence given discrete occupation state, not spatial/landmark
independence, which is the correct justification to give if pressed, not the robotics-standard
one. Loop closure is explicitly out of scope (Section 2) and should not be reframed as
hysteresis-correction to rescue the SLAM label — that mapping is imprecise (loop closure
corrects *pose*-drift under an assumed-static map; hysteresis is a *non-stationary map* problem,
a structurally different thing) and a careful technical reader (Havoutis specifically) will catch
the mismatch.

**Evidence status for the core mechanism — superseded; see Section 0.2.** The original
6-seed active-vs-raster comparison of the filter's *own reported covariance* (Section 6b: mean gap
≈10 after the 4d correction, from ≈25 before) was real but graded the filter against itself. The
programme was re-instrumented to grade against ground truth: on 200 fresh seeds the active arm is
calibrated (`m2` trimmed 5.5, nRMSE 0.057, 90% coverage 0.86–0.94 at `n=120`) and reaches smaller
plug-in margins than the blind controls (×3.6–×5.1), with task success indistinguishable (1.00 in
every arm). Cite those numbers, not the covariance-gap figures.

**Claim 2 (supporting):** joint modeling of the cross-DQD coupling term outperforms a
naive-decoupled baseline (run the single-DQD ground-zero method twice, ignoring the coupling
term) — quantifies that coupling-awareness was worth the added complexity, with a coupling-
strength sweep including a **zero-coupling control** (joint method should gracefully reduce to
matching naive-decoupled performance there).
**Status (2026-11-08): run, see Section 0.3.** Joint beats decoupled with a dose-response in
coupling strength (success 1.00 vs 0.88 at `C_cross=0.12`, n=120); equal at zero coupling on success,
with a pre-registered partial miss on margin at zero coupling.

**Claim 3 (supporting):** the two-dial (BALD + FIM) acquisition design avoids the `O(N³)` GP
wall documented empirically in QADAPT (De Nicolo, Marchand, Carlsson, Vaidhyanathan, Ares,
arXiv:2607.09422, Oxford/Ares group) at exactly 4 dots — a citable, quantitative point against
a specific, verified, very recent paper from the same lab whose simulator (QArray) this project
also uses.
**Status (2026-11-10): the original wording no longer holds for the frozen configuration — treat Claim 3
as a new, narrower claim (Section 0.8).** The "flat per-step cost" measurement in Section 9 predates
v2: every rejuvenation checkpoint now re-evaluates the exact likelihood over all readings so far, so
cost between checkpoints is flat but cost *at* a checkpoint grows with the number of readings `t`. The
old white-paper timing also mislabelled units (about 2 s reported as 2 ms). The v2 frontier
(Section 0.5) is a separate, equal-compute accuracy statement, not a GP comparison.

**Explicitly demoted from headline status:** the phase-switch trigger (Section 5) is a solid
methods detail, not a claim — it answers a question posed by *this* architecture, not literally
Natalia Ares's stated GP-over-raw-current framing (see Section 8, expert input).

**Calibrate ambition accordingly** — Natalia Ares stated directly that a working, published
ground-up result took her PhD student their entire PhD. This is a feasibility demonstration,
not a full pipeline.

---

## 2. What is explicitly OUT of scope, and why (don't reintroduce these)

- **Hysteresis / charge-latching / loop-closure / factor-graph SLAM.** Real physical effect,
  but not generated by any of the three simulators actually in use (QArray, QDarts, QDFlow all
  assume static electrostatics). Modeling it would mean solving a problem the simulation doesn't
  pose. Flagged as future work. A GraphSLAM/factor-graph implementation is also a materially
  heavier engineering lift than what's designed here (comparable to QADAPT's own implementation
  scale). **Update:** QArray+ (arXiv:2609.02736, Sept 2026 — see Section 3) can simulate a
  *related but physically distinct* history-dependent effect (non-equilibrium charge latching
  from slow tunnel rates vs. measurement rate, via a stochastic Markov-jump model) — not the
  same mechanism as oxide-charge-trap hysteresis discussed here, but a genuine, now-simulable
  source of scan-history-dependence. This does **not** retroactively reopen scope — the decision
  to exclude hysteresis stands, made deliberately (Natalia's PhD-timescale calibration warning),
  not simply because no tool could produce it. Revisit only as a deliberate scope decision if
  QArray+ becomes usable and timeline allows, not automatically because the capability now exists.
- **GP/BO for action selection.** Explicitly rejected, not merely deprioritized. The parent
  pipeline's `bayesian_opt.py` (`MultiResBO`, GP-UCB) is exactly the method class QADAPT found
  degrades catastrophically beyond 4 dots due to cubic GP complexity in accumulated
  observations. This project's whole justification (ground-zero, no assumed scale) is in
  tension with GP/BO's implicit justification (no physics-informed belief yet) — the tension
  resolves in favor of the physics-informed belief once you're building one on purpose.
- **A unified/generalized-BALD acquisition metric** that folds continuous-parameter uncertainty
  into one entropy term via marginalization. Tried and rejected: entropy of a mixture of
  discrete-labeled Gaussians has no closed form, forcing nested Monte Carlo (particles ×
  continuous-parameter samples) — the same intractability class GP-based EIG methods hit, i.e.
  reintroducing the exact problem the two-dial design exists to avoid. (Real alternative for
  later: amortized/neural EIG estimators, e.g. Deep Adaptive Design-style — not this paper.)
- **Shared / global Kalman filter** across particles for continuous device parameters. Rejected
  because of genuine data-association ambiguity: the same observed transition implies a
  different correction to `E_c`/`t_c`/cross-capacitance depending on which discrete occupation
  cell a particle believes it's near. A shared filter would average updates computed under
  contradictory discrete assumptions, contaminating good hypotheses. **Independent per-particle
  Kalman filters are required** (see Section 4).
- **Virtual-gate compensation** to decouple cross-talk between the two DQDs. Deliberately not
  built. This means DQD-2's navigation is allowed to physically perturb DQD-1's occupation via
  the cross-term — this is in scope *to happen*, not something to prevent. See Section 6.
  **Confirmed visually and numerically:** with DQD-B's occupation held fixed, DQD-A's entire
  charge-stability diagram shifts by a uniform, rigid translation across 100% of a swept 2D
  plane — expected, not a red flag: with the other DQD's occupation fixed, the cross-capacitance
  term is linear in that fixed occupation number, so it acts as a constant additive offset to
  DQD-A's effective chemical potential everywhere in the sweep. A perfectly rigid shift is the
  correct signature of a properly-wired bilinear cross-term, confirming Section 4b's capacitance
  recipe is behaving as designed for this specific case.
- **The parent pipeline's 6-stage state machine, DQC gatekeeper, HITL manager, governance
  logging, LLM narrator.** Confirmed via direct code read (not just inherited from the primer)
  that these are tightly coupled to a different phase's assumptions (fine-tuning, assumed-known
  scale, proportional window sizing). Do not import.
- **Any closed-form target-location formula without independently verifying sign/magnitude
  first.** Cautionary precedent: an earlier session used `V_centre = -E_c_mean/lever_arm`
  (wrong sign) to approximate the `(1,1)` cell center; correct is `+E_c_mean/lever_arm`. For
  `E_c1=2.5, E_c2=2.7, t_c=0.3, lever_arm=0.65`, true center ≈ `(+3.76, +3.85)`; the wrong-sign
  formula gave `(-4.00, -4.00)` — ~7.8V error, ~2 full periods off. A ground-zero method must
  never assume a closed-form target location — it has to earn its scale estimate from
  measurement.

---

## 3. Simulator choice

**Primary: QArray** (`pip install qarray`, package `qarray`, class `qarray.DotArray`).
Chosen because it's the one candidate simulator confirmed to satisfy both properties a
ground-zero method needs:
- **Point-queryable at arbitrary voltage locations**, not grid-locked: `DotArray.ground_state_open(vg)`
  takes a `(..., n_gate)` array (single point or batch) and returns `(..., n_dot)` ground-state
  occupations. No pre-generated grid required.
- **Does not require specifying max charge carriers a priori** (`max_charge_carriers=None`) —
  the one property among all candidates most directly consistent with "no assumed scale."
- Peer-reviewed (arXiv:2404.04994, van Straaten, Hickie, Schorling, Schuff, Fedele, Ares —
  Natalia Ares's own group), GPU/Rust-backed, constant-capacitance model (same physics family
  as the parent pipeline's `ConstantInteractionDevice`, so directly comparable, just validated
  and without the sign-bug risk documented in Section 2).

**Secondary / cross-check: QDarts.** Extends CIM with finite tunnel coupling (`t_c`) and
non-constant charging energy via a many-body Hamiltonian; also natively point-queryable
(polytope-finding algorithm handles arbitrary voltage combinations). Good mid-fidelity
validation layer. **Important correction (see Section 4a):** `t_c` is *not* actually in
QArray's ground-state formula — QArray's `F(n,vg)` is a pure bilinear quadratic form in `n`,
structurally incapable of representing the discrete, occupation-conditional bonding correction
tunnel coupling produces. QDarts's Hamiltonian formulation is the only one of the three primary
simulators that can represent `t_c` at all; this is *why* QDarts exists as a named cross-check
tier, not an optional nicety.

**Tracked for possible future adoption, not yet usable: QArray+** (van Straaten, Ares,
Marchand, De Nicolo, et al., arXiv:2609.02736, published Sept 2 2026 — same lab as QArray and
QADAPT). Extends QArray with a proper charge-basis Hamiltonian for tunnel coupling (structurally
resolves the `t_c` non-identifiability problem *within the QArray family*, no QDarts hand-off
needed), gate-voltage-dependent capacitances, a stochastic latching model (see Section 2), and
an open-quantum-system (Lindblad) formulation unifying both. GPU/JAX, scales to 64 dots. **As of
this check, no installable package (`qarray+`/`qarray-plus`) exists on PyPI or GitHub** — the
paper is two days old at time of writing. Do not switch simulators now. Worth re-checking for
public release before the writing phase; if available by then, it's a strong, specific
limitations/future-work citation for the `t_c`-drop decision below, not a reason to redo the
current architecture.

**Top-tier validation, small subset only: QTCAD and/or QDFlow.** QTCAD = full
Poisson-Schrödinger device electrostatics (commercial/licensed, slow per-query — not for the
inner loop). QDFlow = self-consistent Thomas-Fermi solver, physically deeper (dynamic
capacitance tied to actual charge density) but per-query expensive (self-consistent solve) —
better suited to mass-producing labeled synthetic data than serving as a cheap oracle inside a
tight active-learning loop.

**Explicitly ruled out for the inner loop: SimCATS.** Confirmed via QDarts's own paper: SimCATS
is a geometric (Bézier-curve) CSD generator built for pre-defined 2D sweeps, explicitly *not*
suited to arbitrary-voltage-combination queries. Architecturally wrong for ground-zero.

**Terminology trap to avoid:** NeuroQD's "cold-start" means simulating from device physical
turn-on (pinch-off → Coulomb peaks → charge stability), **not** "algorithm starts with zero
prior knowledge of device parameters." Different meaning than this project's "ground-zero" —
don't conflate them when reading related work.

---

> **Status banner (2026-11-08).** The 5-parameter tracked vector stands. In the primary benchmark `E_cm`
> is fixed at 0.3 and *assumed known*; mismatching it breaks calibration through an `E_cm` scale
> degeneracy that is derived, tested and partly remedied (Section 0.4). Gate offsets are a separate
> unmodelled nuisance with a partial remedy (Section 0.6).

## 4. Belief architecture: Rao-Blackwellized particle filter (FastSLAM-style)

- **Discrete part:** particle filter over joint occupation state `(n1, n2, n3, n4)` — genuinely
  multimodal, no meaningful gradient, entropy/BALD-style IG is the right tool.
- **Continuous part:** each particle carries its **own independent** Kalman filter over
  **5 continuous device parameters** — `E_c1, E_c2, α1 (lever arm 1), α2 (lever arm 2)`, and
  the **cross-capacitance term** between the two DQDs (`t_c1`/`t_c2` dropped — see 4a).
  Independent per particle, *not* shared (see Section 2 for why). This closes a real gap versus
  the parent pipeline: there, `CIMObservationModel` takes `device_params` as a fixed input,
  never estimated — here it's estimated live, per-hypothesis.
- **Why FastSLAM structure specifically:** textbook Rao-Blackwellized particle filtering
  (Montemerlo et al. 2002) — discrete states via particles, continuous states via per-particle
  Kalman filter, arrived at independently from the requirements (Step 1 of the acquisition
  redesign), not inherited from the parent repo. Structurally resembles QADAPT's Kalman-filtered
  Φ cross-capacitance matrix, but differs: QADAPT runs one global Kalman filter feeding
  decoupled per-agent control; this design runs one Kalman filter *per particle*, feeding a
  still-fully-joint belief.

**Joint, not decoupled, ground-zero.** The physics forces this: if DQDs are genuinely
capacitively coupled, DQD-2's occupation shifts where DQD-1's degeneracy lines sit (an
`E_cm·n1·n2`-style cross-term, same structural form as the existing intra-DQD interaction term
in the CIM formula). A particle filter tracking only `(n1,n2)` and ignoring DQD-2 is running
inference against a physics model missing a real term in the generative process — not a
simplification, a model mismatch that gets worse (not just slower) as coupling strength grows.

### 4a. `t_c` dropped from the tracked state — decided, not deferred

**Finding:** QArray's ground-state solver computes `F(n, vg) = (n − Cgd·vg)ᵀ·Cdd_inv·(n − Cgd·vg)`
— a pure bilinear quadratic form in `n`. Quantum tunnel coupling, per the parent pipeline's own
original physics (`ground_state_energy = chemical_potential − t_c`, **only if** `n1==1 and
n2==1`), is a discrete, occupation-conditional correction — not expressible as any choice of
`Cdd`/`Cgd`, no matter how tuned. This is a missing mechanism, not a units or convention issue.

**Decision (adopted):** drop `t_c1`/`t_c2` from the tracked continuous-parameter vector while
QArray is the primary simulator. Rename the intra-DQD off-diagonal `Cdd` term to `E_cm,intra`
(classical mutual charging energy — the physically real, QArray-representable quantity that was
being conflated with tunnel coupling). Tracked vector is now **5-dimensional**:
`(E_c1, E_c2, α1, α2, cross_capacitance)`. If `t_c` estimation becomes necessary later, either
add it back as QDarts-only (frozen/unobserved under QArray particles) or revisit once QArray+
(Section 3) is public and usable.

> **Superseded numbers (2026-11-08).** The locked `α≈0.05–0.075, E_c≈2.0–2.2` values below were for the
> early single-device experiments. Benchmark v2 draws truths from the prior with the feasibility
> guardrail below enforced (truths such as `E_c≈0.66, 2.84`, `α≈0.03, 0.06` occur). The recipe and the
> guardrail itself are unchanged.

### 4b. Capacitance-matrix construction: `(E_matrix, α_matrix) → (Cdd, Cgd)`

QArray takes capacitances, not energies — every continuous parameter above needs mapping to
`Cdd`/`Cgd` before it can drive a simulated measurement. **Verified directly against QArray
source** (`_helper_functions.py`'s `convert_to_maxwell`, `python_implementations/helper_functions.py`'s
`free_energy`) — not re-derived on paper and trusted blindly, after an earlier hand-derived
version (which claimed a factor of 2) was checked empirically and found wrong:

```
E_matrix = Cdd_maxwell⁻¹                      # NOT 2·Cdd_inv — verified against the textbook
                                                 # single-electron-box result: 0→1 transition
                                                 # lands at E_c/(2·α) under this convention,
                                                 # matching exactly with no factor of 2.
```

Construction recipe, given a target `E_matrix` (diagonal = `E_c` per dot, off-diagonal =
`E_cm,intra`/cross-capacitance) and `α_matrix` (gate→dot lever arms, off-diagonal = deliberate
cross-gate leakage if any — not an arbitrary fixed fraction):

```python
def build_capacitance_matrices(E_matrix, alpha_matrix):
    Cdd_maxwell = np.linalg.inv(E_matrix)          # no factor of 2
    Cgd_raw = Cdd_maxwell @ alpha_matrix
    cgd_sum = Cgd_raw.sum(axis=1)

    Cdd_raw = -Cdd_maxwell.copy()
    np.fill_diagonal(Cdd_raw, 0)
    off_diag_row_sum = Cdd_raw.sum(axis=1)
    diag = np.diag(Cdd_maxwell) - cgd_sum - off_diag_row_sum
    np.fill_diagonal(Cdd_raw, diag)
    return Cdd_raw, Cgd_raw
```

**A real feasibility constraint exists — verified empirically, not just in theory.** `Cdd_raw`'s
diagonal can go negative for some `(E_matrix, α_matrix)` combinations, and QArray's constructor
rejects negative-diagonal input (`PositiveValuedMatrix` check → `ValueError`). This is not an
edge case: **confirmed structural** — lever arm and charging energy are not independent knobs,
because the gate is itself part of a dot's total capacitance (`E_c ~ 1/C_total`, gate included).
`α` needs real headroom below 1, with margin left over for coupling terms. **The illustrative
values used throughout this project's early discussion (`E_c≈2.5`, `α≈1.0`) are confirmed
infeasible** — at `α=1.0` with realistic coupling already in use, max achievable `E_c≈0.81`, not
2.5. Root cause: `α=1.0` was picked in the Section 9 benchmark script purely to make
`ground_state_open` return *something* fast, never claimed as calibrated, and quietly propagated
into every "ground truth" default downstream.

**Required guardrail, not optional** — add before accepting *any* new `(E_matrix, α_matrix)`
pair as ground truth, particle-initialization draw (Section 7), or coupling-sweep point
(Claim 2):

```python
def assert_feasible(E_matrix, alpha_matrix, margin=0.1):
    M = np.linalg.inv(E_matrix)
    diag = M @ (1 - alpha_matrix.sum(axis=1))
    if (diag < margin).any():
        raise ValueError(f"Infeasible: alpha too large relative to E_c/coupling for dots {np.where(diag<margin)[0]}")
```

**RESOLVED — real 90×90 grid sweep run against actual `QArrayEnv` construction, confirming by
measurement rather than formula:**
- The closed-form estimate above checks out closely: real sweep gives max `E_c≈0.757` at
  `α=1.0` (vs. the `~0.81` estimated analytically) — same conclusion, consistent numbers.
- **Final ground-truth values, locked in:** `α≈0.05–0.075`, `E_c≈2.0–2.2` — confirmed to sit
  with real margin (`~0.144`, minimum diagonal `Cdd` entry, comfortably above the `margin=0.1`
  guardrail). Use these going forward, not the originally-illustrative `E_c≈2.5, α≈1.0` values.
- **Secondary finding:** QArray's own condition-number check emits a warning that
  `algorithm='default'` isn't recommended at this device's coupling strength. The suggested
  alternative, `algorithm='brute_force'`, requires `max_charge_carriers` to be set explicitly —
  conflicting with Section 3's entire reason for choosing QArray — so switching wholesale isn't
  a real option. A 500-point spot check found zero disagreement between `default` and
  `brute_force`. **Not yet checked: 3+-state near-degenerate points (triple points)** — worth
  one targeted check before treating this warning as fully resolved.

### 4c. Observability: `E_c` is only learnable near interdot transitions — verified, load-bearing

**Finding, confirmed empirically and matching the textbook result exactly:** a same-dot
transition's addition voltage is `V_add = e/C_g` — independent of `E_c`. Differentiating the
model's occupation prediction with respect to `E_c` at a single-dot transition gives **exactly
zero** sensitivity; at an interdot/multi-dot boundary, sensitivity is real and nonzero.

**This is a hard constraint on the acquisition design, not a footnote:** `IG_FIM`'s candidate
search must actually reach interdot boundaries to learn `E_c` at all.

**Analytic Jacobian rewrite — DONE, validated directly against the real production (rust)
backend, not just derived on paper.** Implemented via `jax.jacobian` chained through QArray's
own JAX ground-state code (confirmed cleanly differentiable, no rewrite needed there) and a
log-space-reparameterized `jaxopt.LevenbergMarquardt` solve for the self-capacitance step
(guarantees positivity by construction — a naive `GaussNewton` attempt on the raw variables
converged to a spurious negative-capacitance root on the first real test). Getting this correct
required finding and fixing three separate bugs along the way, each caught by checking against
QArray's real behavior rather than trusting the derivation: (1) skipping the raw-to-Maxwell
capacitance conversion QArray applies internally, (2) a wrong sign convention on `Cgd`, (3)
forgetting QArray internally rescales `T` by the Boltzmann constant before use — the last one
being how the Section 4e temperature bug below was actually found. Final version matches the
rust backend exactly on every test point checked. See `qarray_jax.py`.

**Confirms the original motivation directly, not just in principle:** at a real point this
project's own acquisition search had used, the old adaptive-FD Jacobian returned three exactly-
zero rows and one absurd `8042`-magnitude spike in the fourth, while the analytic Jacobian gives
smooth, consistent values (`~1e-4` to `~1e-5`) across all four rows at the same point.

### 4d. Discrete occupation state: diagnosis confirmed, fix reconciled and validated — no longer blocking

**Diagnosis, unchanged and independently reconfirmed:** `OccupationParticle` had no discrete
label; occupation was computed on the fly as a deterministic function of each particle's
continuous parameters and voltage. Under readout noise `σ=0.05`, two particles predicting
categorically different occupations at the same voltage could differ by a residual costing
`1²/(2·0.0025) = 200` nats of log-likelihood — enough to collapse weights to `[1,0,0,...]`
after a single measurement. Confirmed directly: `min_ess = 1.0` in 15/15 sweep runs, mean
parameter error flat across particle counts (10/20/40 → 20.1%/17.2%/19.4%, no trend).

**A competing hypothesis was tested and refuted first, worth keeping as a documented negative
result so it isn't re-tried.** Before finding the real mechanism, a divergent run (`E_c1`
collapsing to ~0.02 against a true value of 2.1) was suspected to be driven by the particle
walking up against the `assert_feasible` capacitance-feasibility boundary. Traced directly via
`min_c_self` at every step of the divergent particle's lineage: it stayed at 20–56 throughout,
nowhere near the ~0.1 margin. **Refuted, not just unconfirmed.**

**Actual mechanism, found via GC-safe particle-lineage tracing** (an `id()`-keyed trace
initially gave a spurious result — Python reused a garbage-collected object's memory address,
making it look like one particle's `mu` jumped impossibly between steps; fixed by storing a
persistent trace ID on each object instead of trusting `id()`): a diffuse ground-zero prior,
evaluated against the very first real measurement, collapses to one surviving lineage almost
immediately — confirmed directly, every original particle received exactly one `update()` call
before the first resample discarded all of them. Everything after that is one trajectory's
random walk (plus cosmetic roughening jitter on resample) replicated across the ensemble, not
real diversity — which is how a 40-particle ensemble can end up unanimously, confidently wrong
without ESS ever looking degenerate by the end of a run.

**Reconciled fix — a lighter-weight implementation of the same underlying repair the original
diagnosis called for, not a different fix competing with it.** The root cause named in the
original diagnosis was "no mechanism for a particle to get credit across nearby discrete
hypotheses." Two changes address exactly that, using machinery already built for Section 5a's
`IG_BALD` joint-entropy fix rather than a new persistent schema field:

1. **Mixture likelihood over local discrete candidates.** `local_candidate_states` (the
   Section 5a machinery, extracted into a shared `local_candidates.py` so `particle_filter.py`
   can reuse it without a circular import with `bald.py`) enumerates the small local set of
   discrete occupation hypotheses each particle's continuous parameters are actually uncertain
   between, weights them by `softmax(-F/T)`, and scores the particle against that full mixture
   rather than a single point prediction. A particle just barely on the wrong side of a
   razor-thin transition boundary now gets partial credit instead of a catastrophic 200-nat
   penalty.
2. **Adaptive ESS-targeted likelihood tempering** (standard SMC-sampler technique, not a
   bespoke patch): per update, find the largest tempering exponent `β ≤ 1` via bisection such
   that the resulting ensemble ESS doesn't drop below a target fraction (`0.5`) of particle
   count. This was necessary *in addition to* the mixture likelihood — the mixture fix alone
   still let a maximally diffuse prior collapse on its very first real measurement, since
   softening helps a particle near *its own* boundary but not a particle whose entire predicted
   occupation pattern is simply wrong. Tempering affects only the weight update, not each
   particle's own Kalman mean/covariance update.

**Both were necessary; neither alone was sufficient** — confirmed by testing incrementally
(mixture likelihood alone still showed `min_ess=1.0` in 15/15 runs; mixture + tempering fixed
it) rather than assumed.

**Validated directly against a real 15-run multi-seed sweep** (10/20/40 particles × 5 seeds,
`stability_sweep.py`, raw results in `sweep_results_tempered.jsonl`):
- `ESS/n = 0.501` in every single run — hitting the tempering target exactly, not by luck.
- No more catastrophic single-seed divergence (the worst pre-fix case, 172% error on one
  parameter, is now a real ensemble with the same seed/settings recovering to reasonable
  values).
- For the first time this session, particle count behaves the way theory says it should under
  a fixed measurement budget: mean error 30.4% → 19.9% → 20.8% going 10 → 20 → 40 particles,
  with the flattening past 20 consistent with a fixed-information-budget ceiling rather than a
  filter artifact.

**Correction to a previous primer draft's specific wording:** it stated *"Standard mitigations
(tempered likelihood, inflated observation covariance, resample-move rejuvenation) would mask
the collapse, not fix it — agreed these are not the right move here."* That blanket claim is
now known false as written — it was a judgment call carried forward as if it were a proven
impossibility result. Tempering, specifically, demonstrably fixes the diagnosed mechanism on
real data. The corrected framing: a persistent discrete-state schema field *may still be worth
building eventually* as a more explicit, more directly inspectable architecture — but it is not
currently required to close the practical gap, since the lighter-weight fix already does,
verified.

**Status: downgraded from "highest-priority blocking item" to "resolved, verified."** The
persistent-discrete-state schema redesign moves to the open-items list as a possible future
architectural cleanup, not a blocker.

**Verification path, for anyone who wants to check this directly rather than trust this
summary:** `particle_filter.py` (mixture likelihood + `_find_tempering_beta`),
`local_candidates.py` (shared candidate enumeration), `coarse_sweep.py` (Phase-0 resampling,
which needed the same fix for the same reason), `run_active_slam.py` (wiring),
`stability_sweep.py` (the sweep script), `sweep_results_tempered.jsonl` (raw per-run output,
15 lines).

### 4e. Temperature convention — corrected, and it retroactively affects prior visualization magnitudes

**Bug found and fixed, empirically derived rather than picked by feel:** the only dimensionless
quantity governing thermal softening is `E_c/(kB·T)`. `E_c=2.1` was chosen purely as a
feasibility number (Section 4b) with no claim to being a literal energy in eV; `T=0.05` was
picked as if it meant 50 mK. QArray reads `E_c` as eV regardless of that intent (internally
computing `kB_T = 8.617333262145e-5 · T` before use — found while porting the Jacobian to JAX,
Section 4c), so the combination gave `E_c/(kB·T) ≈ 5×10⁵` — a real semiconductor dot sits around
`100–600` (1–5 meV over 50–300 mK). Result: the simulated device was ~2000× colder than any
physical one, producing transitions `~9×10⁻¹⁶ V` wide with only ~0.5% of candidates carrying any
gradient at all.

**Fix: `T≈100` in this project's `E_c` units** reproduces a realistic ratio. **Critical framing,
required wherever this constant appears:** this is *not* a claim the simulated device sits at
100 Kelvin — it's a correction for `E_c` itself being an arbitrary feasibility-driven number
rather than a literal eV value. The physically meaningful quantity is the *ratio*
`E_c/(kB·T)`, not either factor alone. `T` is a device property here, not a free tuning knob —
raising it further trades away the discrete charge structure the POMDP is built on (past
`T≈3000`, transitions smear across ~37% of an addition voltage).

**This means Section 4c's `T ≈ α·σ` recommendation was incomplete, not superseded.** It
correctly tied `T` to the noise floor but didn't account for `E_c`'s own convention mismatch.
The full derivation needs both steps: pick `T` so `E_c/(kB·T)` matches a realistic physical
ratio, *given whatever convention `E_c` is using* — not a single proportionality.

**Also found and fixed in the same pass:** `vg_range=(0,15)` doesn't cover a full addition-
voltage period (`V_add = 1/α ≈ 16.67V` at this project's `α` — confirmed by direct measurement,
matching the `1/α` prediction exactly) — part of the state space was unreachable by
construction.

**Retroactive consequence, real but bounded:** the earlier visualization round's severity
findings (`IG_FIM` near-zero almost everywhere except isolated single-pixel spikes; the 14-step
greedy trap) were generated at `T=0.05` — now known to be ~2000× too cold. The *qualitative*
claim (interdot-only observability, Section 4c) is real physics independent of temperature and
stands. The *magnitude* of how razor-thin the informative regions appeared may have been
exaggerated by the unphysical cold rather than being a pure property of the device. **Re-run
the landscape and trajectory visualizations at corrected `T` and `vg_range` before treating the
earlier severity numbers as final.**

---

## 5. Acquisition function: two-dial, closed-form

```
IG_total(v) = w_discrete(t) · IG_BALD(v)  +  w_continuous(t) · IG_FIM(v)
```

Evaluated over the **full joint 4D voltage space** in one shot (not two 2D spaces alternated) —
this is what avoids the alternating-navigation-doesn't-scale problem by construction, not by
looping back and forth. A query near DQD-1 that happens to be informative about the coupling
term gets credit for that jointly, in one evaluation.

- **`IG_BALD(v)`** — standard BALD over the particle mixture: `H[mixture prediction] − mean[per-particle
  entropy]`. High when hypotheses disagree about what a measurement at `v` would show; correctly
  goes to zero (not just low) when a window is uninformative for all live hypotheses. Needs an
  outer loop to relocate candidates when IG stalls (aliasing) rather than assuming IG alone
  always points somewhere useful. **Implementation trap, found and fixed (see 5a):** constructing
  the "prediction" as independent per-dot marginals and summing their entropies double-counts
  joint uncertainty near interdot transitions — use the true local joint entropy instead.
- **`IG_FIM(v)`** — Fisher-information-based, closed form, **no outcome-averaging needed** (the
  Kalman covariance update is deterministic given `v`, doesn't depend on what's actually
  observed): `IG_FIM(v) = Σᵢ wᵢ · 0.5·[logdet(Σᵢ) − logdet(Σᵢ'(v))]`, where `Σᵢ'(v)` is the
  post-update covariance from the standard Kalman covariance-update equation using the
  observation-model Jacobian `Hᵢ(v)`. **The `0.5` factor is required.**
- **Aggregation for acquisition purposes is weighted mean, not min/max** — between-particle
  disagreement in current parameter *means* is candidate-independent (doesn't vary with `v`),
  so it's a constant offset that drops out of `argmax_v` entirely. Weighted mean of
  *within*-particle terms is sufficient for choosing where to measure next.

**Candidate proposal — a real, separate gap, found and closed.** Section 5 as originally
written specifies how to *score* a candidate voltage but never how one gets *proposed* from a
literal blank start. Confirmed as a real, not hypothetical, gap by a live run: with candidates
drawn uniformly over the full 4-gate range, `IG_total` scored exactly `0.0` on 18/20 steps,
because interdot transitions occupy a thin slice of a 4D range that blind uniform sampling
essentially never lands near. **Fix, implemented: a deterministic Phase-0 bootstrap sweep**
(`coarse_sweep.py`) — per-gate 1D probes at multiple background settings, implementing Natalia
Ares's own original expert-input framing (Section 6) literally rather than assuming candidates
are already reachable. Every point is a real (noisy) measurement fed into the particle filter,
not a separate diagnostic pass. Detected transitions seed subsequent candidate proposal
(`candidate_search.py`). "Just draw more random candidates" is not a substitute — the
probability of a uniform sample landing near a lower-dimensional transition manifold shrinks
combinatorially with dimension; a deterministic sweep that crosses every gate's full range is
the only proposal method guaranteed to cross every transition line that gate participates in at
least once.

### 5a. `IG_BALD` construction: per-dot marginal sum is a real bug, not just an approximation

**The bug, confirmed against actual behavior:** constructing each particle's "prediction" as 4
independent per-dot Bernoulli marginals, then summing binary entropies across dots, **exactly
double-counts** joint uncertainty at a clean anti-correlated interdot boundary. True joint
entropy is `ln(2)`; summing two identical marginal entropies gives `2·ln(2)` — exactly double.
This is guaranteed by entropy subadditivity, and the bias is **largest exactly at interdot
boundaries** — the only place `E_c` is observable at all.

**Fix, implemented:** enumerate the small local candidate set, evaluate `F` at each,
`softmax(−F/T)`, compute the true joint entropy from that distribution directly. Cheap,
closed-form, no sampling. (This same machinery is what Section 4d's mixture-likelihood fix
reuses.)

**Consequence for `IG_BALD`'s dynamic-range bound:** the per-dot-marginal-sum construction is
bounded by `N_DOT·log(2) ≈ 2.77` nats; the joint-entropy fix changes this bound to
`log(n_states)` in the enumerated local set, not `N_DOT·log(2)` and not `log(N_particles)`
(both incorrect prior framings). Re-derive `w(t)`'s dynamic-range argument against this
corrected bound.

### 5b. Greedy single-step selection can trap on a locally-rich, globally-narrow vein

**Confirmed via a real FIM-only trajectory.** `IG_FIM` stayed genuinely nonzero for 14
consecutive steps while the policy repeatedly re-selected the same candidate, which had real
sensitivity to `α1` but exactly zero sensitivity to `E_c1` (same-dot-like point). `α1`'s error
collapsed almost immediately; `E_c1`'s error stayed flat the entire run. **Note (Section 4e):**
this trajectory was generated at the unphysically cold `T=0.05` — the qualitative finding
(greedy trapping is a real failure mode of single-step lookahead) stands independent of
temperature, but re-run at corrected `T`/`vg_range` before citing the specific 14-step figure.

**Why this matters:** a single-step-lookahead greedy policy has no structural pressure to seek
interdot boundaries once it's found *some* nonzero signal nearby. An outer relocation/
diversification mechanism needs to trigger on **information becoming narrow** (concentrated in
one parameter direction for many consecutive steps), not only on **information vanishing**
(`IG≈0`, Section 5's aliasing case) — two different triggers, still not implemented.

### Units — resolved, not an invented exchange rate

Both terms are in **nats**, exactly, provided continuous parameters are in **normalized/whitened
coordinates**:

```
IG_FIM = 0.5 · [logdet(Σ_prior,normalized) − logdet(Σ_posterior,normalized)]
```

**What normalization does *not* solve:** `IG_BALD` is bounded above (Section 5a); `IG_FIM`'s
differential-entropy term is unbounded as posterior covariance shrinks. `w(t)` still has a real
job: dynamic-range management between two commensurate-but-differently-bounded quantities.

---

> **Status banner (2026-11-08).** Sections 6, 6a, 6b and 8 describe the phase-switch / goal-directed /
> convergence machinery built before the benchmark was re-instrumented. **Benchmark v2 does not use it:**
> it runs a fixed measurement budget (`n=120`), rejuvenates at fixed checkpoints, and grades by `m2`,
> nRMSE, coverage and a plug-in decision (Section 0.1); `claim1_rmse.py` contains no phase-switch or
> convergence-monitor code. Keep these sections as methods background and as the record of the bugs
> found (stale Jacobian call sites, shared blue/red threshold, tempering pinned at β≈0, no protection
> of converged particles from pruning). The "blue-protected resample" and 5-seed Phase-2 items are
> closed as *not pursued*, not as solved.

## 6. Phase-switch trigger (methods detail, not a headline claim)

**Working hypothesis from expert input (Natalia Ares):** raw-signal/GP phase → feature-based
classification phase, switching once enough distinct transitions are located to *fit*
`E_c/lever_arm` from spacing (not assume it). This project's implementation of that switch:

**Dual-line hard threshold with hysteresis**, both conditions required to clear before
switching Phase 1 → Phase 2:
- **Blue line — within-particle certainty:** `Σᵢ wᵢΣᵢ` (weighted-average per-particle
  covariance, normalized coordinates).
- **Red line — between-particle agreement:** `Cov_i[μᵢ]` (covariance of particle means around
  the grand mean).

**Why both are needed:** if all particles started from an identical shared prior, each
particle's *own* covariance can shrink nicely while particles still substantially disagree with
each other about true device scale — a false "converged" signal. Law of total covariance:
`Σ_total = within + between`. Tracking them as two separate thresholds is more debuggable than
one combined number.

**Hysteresis banding**, not a knife-edge: enter Phase 2 when both lines drop below
`threshold_low`; only revert to Phase 1 if either climbs back above a higher `threshold_high`.

**Aggregation must be mass-based, not simple particle-weighted mean**: switch only once some
fraction (e.g. ≥90%) of particle weight has both normalized-trace terms below threshold.

**Threshold value derivation:** should come from the simulated sensor-noise model (Section 6a).

### 6a. Noise model and threshold derivation — final, corrected form

**Correct, final form** — distance from the mean estimate (a deterministic, positional fact),
with the covariance term correctly redeployed as noise *inflation*, not distance substitute:

```
distance_to_boundary(v*) = 0.5 − |frac(μ(v*)) − 0.5|      # from the current mean prediction
sigma_eff(v*)² = R + diag(H·Σ_total·Hᵀ)                    # sensor noise + parameter-uncertainty spread
p_flip = P(|noise| > distance_to_boundary),  noise ~ N(0, sigma_eff²)
```

**Must use `Σ_total` (within + between, Section 6), not a single particle's own `Σ`.**

**Dimensionality — flagged, not yet resolved:** per-dot vector combined via a union bound, or
collapsed to one scalar? Not yet decided.

**Threshold-derivation formula:** `Σ_floor ≈ (HᵀR⁻¹H)⁻¹` is not well-posed as a single-shot
formula (`H` is `4×5`, rank ≤4 against 5 parameters from any single query — generically
singular). **Adopted resolution: empirical calibration** — run a batch of deliberately-
informative measurements offline, read off the achieved `logdet(Σ)`, use that as
`threshold_low`'s reference scale. `threshold_low` is a function of
`(sigma, particle_count, prior_width)`, not a universal constant — recompute per experiment
configuration.

### 6b. Goal-directed policy — built, tested, Phase 2 confirmed reachable; active-vs-raster claim independently verified (corrected numbers); real bugs found and fixed along the way

**What actually checks out by inspection, independent of any run:** Section 5's acquisition
function, `IG_total(v) = w_d·IG_BALD(v) + w_c·IG_FIM(v)`, is purely information-maximizing —
nothing in that formula rewards proximity to a target occupation. Section 8's convergence
criterion presupposes goal-directed behavior (it checks belief mass *on a target* and
actuation quiescence *near that target*). This is a real, checkable-by-reading structural gap
between two sections of this primer, and stands regardless of everything below.

**A previous primer draft asserted two specific empirical claims from another session's
narrative summary with unwarranted confidence** ("Holds — validated directly," with no
corresponding script or result file traceable in this project's actual codebase at the time —
the same failure mode as a fabricated docstring quote caught earlier in this project's history,
just harder to catch because it read as careful, hedged analysis). Both have now been checked
against real, independently-supplied artifacts, with two different outcomes:

**Claim A — "6-seed active-vs-raster belief-covariance comparison" — now independently
verified, original numbers superseded.** The originating session supplied the actual script,
raw per-seed JSON traces, and a snapshot of the exact code state used, packaged specifically so
it could be checked rather than trusted (consistent with this project's own standing policy).
Checking the snapshot directly confirmed its own stated caveat: it predates the Section 4d
discrete-state fix, the Section 4c JAX Jacobian, and the Section 4e temperature correction —
`T=0.05` throughout, no mixture-likelihood/tempering machinery in `particle_filter.py`, no
JAX Jacobian module present. The comparison was then re-run directly against this project's
current code, in two stages:
- **Stage 1 — isolate just the 4d fix** (same `T=0.05`, same `vg_range` as the original run,
  tempering explicitly engaged): the dramatic gap **essentially vanished** — `0.08, 0.61, 0.74,
  0.00, -0.00, -0.00` across the 6 seeds, versus the original claim's `14.07` to `42.96`. This
  directly confirms the concern the originating session itself raised: the original result was
  substantially an artifact of the since-fixed discrete-state collapse, not a clean measurement
  of the active policy's advantage.
- **Stage 2 — fully current pipeline** (`T=100`, corrected `vg_range`, 4c/4d/4e all engaged): a
  real, positive, 6/6-consistent gap reappears — `10.12, 17.16, 6.72, 6.89, 10.84, 8.57`, mean
  ≈10. Active genuinely does beat raster under the trustworthy configuration — about 2.5×
  smaller than the original inflated claim (mean gap ≈25 → ≈10), consistent with the original
  effect being partly real signal and partly collapse artifact.

**Conclusion: Claim A holds, with corrected numbers.** Cite "active exploration reduces belief
uncertainty faster than raster, consistently across 6 seeds, mean gap ≈10 in normalized
log-covariance units, verified against the current pipeline" — not the original ≈25 figure.
Scripts and raw JSON for both stages are checked in alongside `stability_sweep.py`, same
verification standard.

**Claim B — "an attempt to build a goal-directed convergence criterion broke" — superseded,
not resolved.** No script or trace for that specific external claim was ever supplied or
checked. It's now moot rather than answered: this round built and directly tested an actual
goal-directed policy implementation against this project's own code, which is strictly better
evidence than checking someone else's unsupplied attempt would have been. Treat Claim B as
withdrawn, not vindicated or debunked.

**The fix proposal (hard-switch to MAP-navigation once Section 6's phase-switch triggers) is
now built, not a sketch.** `control/phase_switch.py` gained `elect_champion()` (the highest-weight
particle — the actual MAP-estimate proxy, deliberately **not** a weighted mean, which is the
MMSE estimate, a different quantity: adaptive tempering (4d) deliberately keeps multiple live
discrete hypotheses alive, so an arithmetic mean of disagreeing particles' `mu` can land in a
physically meaningless region between two real hypotheses) and champion-identity tracking on
`PhaseSwitchController` (elected on Phase 1→2 entry, held fixed between steps to avoid
target-jitter between near-tied top-weight particles, force-re-elected only when a `resample()`
has invalidated the held object — `resample()` replaces `pf.particles` wholesale, so a bare
object reference is guaranteed stale afterward, not just risk-of-stale). A new module,
`control/goal_directed_policy.py`, implements the actual navigation: `argmax_v
target_occupation_probability(champion.kalman, v, target)` over a local candidate batch around
the current voltage — reusing Section 6a's existing per-dot `p_flip` machinery rather than
inventing new acquisition math, exactly as this section originally proposed. `experiment/
run_active_slam.py` wires `PhaseSwitchController` into the measurement loop and hard-switches
acquisition at the Phase 1→2 boundary.

**Two real, load-bearing bugs were found and fixed while getting this working — both via
actually running the code, not by review:**

1. **Stale finite-difference Jacobian in two call sites Section 4c's JAX rewrite missed.**
   `control/convergence.py`'s `target_occupation_probability` (which both the goal-directed
   policy's scoring *and* `belief_stable` depend on) and `simulator/noise_model.py`'s
   `calibrate_threshold_low` were still importing `qarray_env.observation_jacobian` — the
   finite-difference Jacobian found unreliable near sharp transitions — instead of `qarray_jax.
   jax_observation_jacobian`. Both also defaulted to `T=0.05`, the pre-4e cold-regime bug,
   silently inherited by any caller that didn't override it explicitly. Fixed: both now import
   the JAX Jacobian; `T` is passed explicitly at every call site in the active-policy loop
   rather than relying on any default.
2. **`PhaseSwitchController` applied one shared `threshold_low`/`threshold_high` pair to both
   the blue (within-particle) and red (between-particle) lines.** Confirmed a real bug, not a
   design choice, by a real Phase-2 run: blue's mass fraction climbed 0.18→0.83 over 60 steps
   while red sat flat around -4.1, against a shared `threshold_low` of -57.36 — about 53 nats
   away, not trending toward it. Root cause: the only threshold-producing function that existed
   (`calibrate_threshold_low`) constructs a single `ParticleKalmanFilter`, so between-particle
   covariance is mathematically undefined there, not just uncalibrated — it was structurally
   incapable of yielding a red-scaled number. Fixed on two sides: `PhaseSwitchController` now
   takes separate `blue_threshold_low/high` and `red_threshold_low/high` pairs, and
   `noise_model.py` gained `calibrate_red_threshold()`, which actually instantiates a population
   via `init_particle_filter` and reads off `pf.between_particle_covariance()` — driven by the
   real two-dial acquisition (`select_next_measurement`), not a simplified proxy, since red's
   trajectory through resampling and tempering is exactly the thing being calibrated. After the
   fix, `red_threshold_low` calibrated in the same neighborhood as real runtime values (≈-5 to
   -10, not -57) — confirming the fix, not just patching the symptom.

**Phase 2 is now confirmed reachable, and a second real mechanism was found underneath it.**
Even with both calibrations fixed, red plateaued rather than converged in the first corrected
run — flat around -7.6 to -8.5 for 60 steps, not trending toward threshold. Diagnosed, not
guessed: instrumented `RBParticleFilter` with a `last_beta` field exposing the adaptive-
tempering beta `_find_tempering_beta` actually used each step (previously nothing exposed this
at all). Result: **β was pinned near 0 on essentially every step (mean 0.009, 93% of steps
below 0.01) — not occasional throttling, but tempering finding room to clamp down indefinitely,
every single step.** A live hypothesis — that acquisition success (finding high-disagreement,
informative points) was itself forcing the throttle — was tested and **disconfirmed**: Phase 0
(a blind deterministic per-gate sweep with no information-gain reasoning at all) showed the
*same* near-zero β distribution (mean 0.0125, 97.5% of steps below 0.01) as the IG-driven Phase
1 loop. Since a dumb sweep throttles exactly as hard as smart acquisition, the cause is the
prior/noise configuration itself keeping raw likelihood disagreement high, not acquisition
quality — which matters because it rules out any fix that touches candidate scoring.

**Fix built: a periodic forced resample, decoupled from the ESS/tempering signal entirely.**
`run_active_slam`'s `forced_resample_period` parameter resamples on a fixed schedule regardless
of what β or ESS currently say. Deliberately *not* a loosened `ess_resample_frac` — that would
directly fight the quantity tempering uses to judge "is a resample safe right now," risking
exactly the early-collapse failure 4d's tempering fix exists to prevent, just on a slower
schedule. A periodic forced resample is decoupled from the belief-quality signal entirely, so
its only failure mode is pruning at a locally bad moment — recoverable, not catastrophic.
**Confirmed working:** in the seed first tested, red fell from a stuck -7.84 to -47.46 within 15
steps of the first forced resample firing, and Phase 2 triggered for the first time in this
entire investigation. **Across 5 seeds: 3/5 reached Phase 2 cleanly** (first-step range 11–23).

**The 2/5 failures are informative, not noise, and surfaced a second, separate tension.** In
both non-reaching seeds, `final red` was well past `red_threshold_low` by the end of the run —
red was never the blocker for these seeds; blue (`mass_fraction_required=0.9`) was, and had
never previously been the binding constraint in any run before the resample fix, since red
always failed first. Root cause, confirmed against the code rather than assumed: `within_
particle_mass_fraction_below` is **weight**-mass-based by design (Section 6), and each
particle's own Kalman `update()` never *inflates* Sigma (only rejects outright or leaves it
unchanged on a non-finite result) — so the metric's instability isn't a particle's belief
getting worse, it's weight reallocating away from already-converged particles toward
better-fitting-but-less-informed ones. Systematic resampling selects purely on weight, with
**no mechanism protecting an already-converged (low-Sigma) particle from being pruned** just
because its current `mu` scored poorly on one recent reading — weight (fit to the latest
measurement) and Sigma-tightness (accumulated information) are different axes, and periodic
resampling, built to fix red, has no awareness of the second axis. In one seed this produced a
27-consecutive-step collapse to `blue_mass_fraction = 0.000` with no recovery in the run's
remaining length. **Candidate fix, logged but not built:** exclude any particle whose own
`normalized_logdet(Sigma)` already clears `blue_threshold_low` from the periodic-resample pool,
so it survives automatically regardless of weight. Narrow by construction — it only shields
particles that have already converged, so it shouldn't reopen the early-collapse problem
tempering exists to prevent.

**Explicitly rejected regardless of the above: importing the parent pipeline's navigation
stage (`bayesian_opt.py`, `MultiResBO`) to "close the loop."** Two independent reasons: it's
exactly the GP/BO mechanism Claim 3 exists to avoid, and it's structurally mismatched
regardless — it consumes an already-coarsely-localized starting point, never built to take a
joint particle-filter-plus-per-particle-Kalman belief as input.

**Sequencing, updated:** this section is no longer blocked on anything. 4d is verified fixed,
the goal-directed policy is built and tested (not a sketch), and Phase 2 is confirmed reachable
(3/5 seeds clean). What remains open is narrower and better-specified than before: the
blue-protected-resample fix above (not built), and confirming robustness beyond 5 seeds before
citing this as settled behavior rather than a result in the one configuration tested.

---

## 7. Particle initialization for coupling strength

Two genuinely separate decisions — keep them separate in implementation:

**(a) Ground-truth sweep** (for Claim 2): run the algorithm across a range of *true*
cross-capacitance values, including **exactly zero as a control** (the joint method should
gracefully reduce to naive-decoupled performance there — state this explicitly as a result: "
coupling-aware costs nothing when there's no coupling"). Use QADAPT's tested coupling-strength
regime as an externally-calibrated reference for what counts as "strong" cross-talk.

**(b) Prior seeding, within any single run:** the coupling term specifically needs a
**stratified draw** across particles (some particles seeded near-zero, some moderate, some
strong coupling hypotheses) — NOT a shared diffuse Gaussian prior identical across all
particles. Coupling specifically warrants this because zero is a real, physically plausible,
interesting hypothesis boundary — unlike `E_c`, which is always positive and bounded away from
zero by construction. **Implemented:** `particle_init.py`'s `CouplingStratum`/
`init_particle_filter`.

**Methodological invariant — do not violate:** the prior scheme from (b) must be **identical
across every point in the sweep from (a)**, regardless of what true coupling value that run is
actually testing.

---
**Status:** (a) the sweep is run for Claim 2 (Section 0.3) with the stratified coupling prior
identical across the sweep; zero coupling is included as the control.


## 8. Convergence criterion under coupling

**Two failure modes, need different guards, not one combined counter:**
- **A — statistical false positive:** a noisy measurement momentarily favors `(1,1,1,1)`, next
  reading swings back. Artifact of observation noise.
- **B — genuine physical perturbation:** navigating DQD-2 shifts DQD-1's chemical potential via
  the cross-term enough to actually change its occupation.

**Dual criterion, both required, sustained for `N` consecutive steps:**
1. **Belief stability** (guards A): posterior mass on joint MAP `(1,1,1,1)` exceeds confidence
   threshold `p_conf`.
2. **Actuation quiescence** (guards B): the policy's own chosen step magnitude drops below `ε`
   on **any** gate. **Implemented:** `convergence.py`'s `ConvergenceMonitor`.

**`N` derivation:** smallest `N` such that `P(N consecutive spurious "stable" reads by chance)
< p` for some small target `p`.

**Fairness requirement for the baseline comparison:** the raster baseline must use a
**comparably rigorous stopping rule**, fed by raster-order measurements instead of IG-chosen
ones.

**Reportable, not hideable, result:** if failure-mode-B perturbation turns out severe at high
coupling strength, that's a real boundary of the method worth reporting directly.

---

## 9. Verified computational facts (QArray, benchmarked directly)

Environment: `pip install qarray --break-system-packages` (v1.6.0), `implementation='rust'`,
4-dot/4-gate `DotArray`, `max_charge_carriers=None`.
> **Cost note (2026-11-08).** Benchmark v2 at `N=40`, `n=120` measurements runs at roughly 80–85 s per
> seed for the nominal filter and 113 s with the 9-D offsets augmentation (sandbox, 2 cores, idle
> machine for the timings). The measurements below are from the pre-v2 pipeline.
> **The "flat vs step number" finding below no longer describes the frozen v2 configuration** (rejuvenation re-evaluates the likelihood over all readings at each checkpoint); see Section 0.8.


- **Single-point loop (naive, one call at a time):** ~26 µs/call.
- **Batched query, floors at batch size ≳50:** ~14.3 µs/point.
- **Per-particle capacitance-matrix swap cost:** ~270 µs/particle — dominates per-step cost,
  not the candidate query.

**SUPERSEDED — the old "197 ms/step at 200×50" figure was an estimate, not a measurement, and
was off by roughly 50×.** Claim 3's actual requirement — flat per-step cost against
*accumulated observations* (step number), as opposed to a GP's cubic growth — is now measured
directly, not estimated, at two scales, isolating just `select_next_measurement` + `pf.update()`
from phase-switch/convergence bookkeeping:

| `n_particles` | steady-state mean/step | relative std | corr(step, time) |
|---|---|---|---|
| 40 | 2023 ms | 3.1% | flat (sign-unstable across reruns, not a real trend) |
| 200 | 10192 ms | 2.6% | flat (-0.28) |

**Flat confirmed at both scales** — this is the actual complexity property the claim needs, and
it now has real evidence instead of an estimate. Particle-count scaling is roughly linear (5×
particles → ~5× cost), as expected for a fixed-size belief.

**But the absolute cost is far higher than the old estimate, and only partly explained so far.**
A real, confirmed bug was found and fixed along the way: `QArrayEnv.soft_prediction()`
unconditionally reconstructed the underlying rust model on *every call*, even when called
repeatedly on the same particle at the same `T` — invisible to the fix below (which solved
reconstructing the *outer* `QArrayEnv` object per candidate) because this was a cost one layer
deeper, inside the object. `compute_ig_bald` calls `soft_prediction` once per particle per
candidate at a fixed `T` across the whole batch, so this was 10,000 redundant full rust-model
constructions per step at the 200×50 configuration. Fixed: cached and keyed on `T`, kept *valid*
(not just invalidated) across Kalman updates by calling `update_capacitance_matrices` on the
cached model too, mirroring how the primary model already stays valid — verified directly that
cache reuse gives bit-identical predictions and that a post-update call matches a freshly-built
env with the new parameters exactly, so this isn't just faster, it's still correct. **Measured
impact: real, but partial** — about a 24–28% reduction (200-particle case: 13.4s → 10.2s/step),
leaving the absolute cost still ~52× the old 197ms estimate, barely moved from ~68× before the
fix. **The dominant cost is not yet identified** — most likely the rust solver's `ground_state_
open(vg)` call itself (the physics optimization, not the matrix setup around it), called
~10,000 times per step at this configuration, but this is inference from elimination, not
profiled directly. Worth profiling before treating 200-particle runs as practically tractable at
this candidate-batch size.

**RESOLVED — the "fresh QArrayEnv per particle per candidate" question, confirmed real and
fixed.** Early `bald.py`/`fim.py` implementations did reconstruct fresh per call inside the
acquisition loop — confirmed via direct code read. Fixed: `candidate_search.py`'s
`build_particle_envs` builds one `QArrayEnv` (and self-capacitance warm-start) per particle
*once per acquisition step*, reused across every candidate in that step's batch and handed
through to the subsequent belief update so it isn't solved a third time either.

**Not yet checked:** whether `implementation='jax'` does better on the swap-heavy access
pattern at higher particle counts than currently tested; whether `ground_state_open` itself is
reducible (see above).

---

## 10. QADAPT (arXiv:2607.09422) — key facts to reuse, verified directly

De Nicolo, Marchand, Carlsson, Vaidhyanathan, Ares (Oxford, July 2026). Simulates using QArray.
Confirmed real by direct fetch of the paper and independently by the user having attended
Natalia Ares's presentation of these results in person.

- **Benchmarked joint GP-based Bayesian optimization** and found it "suffers greatly,"
  catastrophic slowdown beyond 4 dots — attributed to cubic complexity with accumulated
  observations. **Four dots is exactly this project's scale.**
- **Their actual architecture does not solve the joint problem jointly** — decouples agents via
  a learned factored action-space representation: a Kalman filter incrementally estimates the
  cross-capacitance matrix Φ online, then executes **decoupled** per-gate control in the
  resulting virtualized basis.
- **Ablation:** removing the Kalman-filtered virtualization drops convergence from ~93–95% to
  ~10–89% — online coupling estimation is load-bearing, not optional.
- **Not a ground-zero comparison** — QADAPT is trained via RL across many episodes with
  randomized device parameters, then zero-shot transferred. Cite as related work and as the
  source of the GP-wall benchmark; don't present as a directly comparable baseline.

---

## 11. Reference repo — what to reuse as pattern vs. what NOT to import

**Parent pipeline** (reference only, per Section 2): `C:\Users\ual-laptop\OneDrive\Documents\Agentic-Semiconductor-Quantum-Device-Tuning`

**This project's actual code:**
`C:\Users\ual-laptop\OneDrive\Documents\Agentic-Semiconductor-Quantum-Device-Tuning\qdot-slam-pomdp\src\gz_tuning\` (experiment drivers, specs and tables live in `experiment\`; `reproduce.sh` and `requirements.txt` at the repo root)
— `qarray_env.py`, `qarray_jax.py`, `kalman.py`, `particle_filter.py`, `local_candidates.py`,
`noise_model.py`, `particle_init.py`, `convergence.py`, `acquisition/` (`bald.py`, `fim.py`,
`two_dial.py`, `candidate_search.py`), `coarse_sweep.py`, `run_active_slam.py`,
`baselines/raster_scan.py`.

**Do NOT import:**
- `state_machine.py` — 6-stage orchestrator, HITL escalation, backtracking, DQC gatekeeper,
  governance logging. Assumes a scale-informed window from the start, exactly what ground-zero
  can't assume.
- `bayesian_opt.py` (`MultiResBO`) — GP/BO navigation, explicitly rejected (Section 2, 6b).
- `physics.py`'s `coulomb_centre()` — contains the documented wrong-sign formula.
- Any device-parameter values treated as fixed/known inputs to `CIMObservationModel` — this
  project estimates them live (Section 4).

---

## 12. Open items and roadmap (rewritten 2026-11-08; the earlier list was mostly closed or superseded)

**Closed since the earlier list:** Claim 2's sweep and baseline (Section 0.3); the discrete-state
collapse, tempering, JAX Jacobian, temperature convention (Sections 4c–4e); multi-seed robustness
(200 fresh seeds, Section 0.2); the blue-protected-resample and 5-seed Phase-2 items (not pursued,
Section 6 banner); the landscape re-run at corrected `T` (superseded by the v2 benchmark).

**Experiments deliberately NOT done (roadmap; say so in the paper):**
- **Telegraph noise and charge-latching mismatch arms** — design work not started; a latching arm
  would be a deliberate scope decision (Section 2), not an automatic consequence of QArray+.
- **Acquisition on the full 9-D information** for the offsets filter, and a prior matched to the
  offset magnitude (each needs a new pre-registered spec and fresh seeds).
- **Adaptive relocation trigger** for the narrow-information trap (Sections 5, 5b) — not built.
- **Protocol mode for offsets** (a short per-gate 1-D calibration scan), reported separately because
  it costs measurements.

**Known limitations to state plainly in the paper (each has its evidence in Section 0):**
`E_cm` is assumed known and mismatching it breaks calibration through an `E_c`/`C_cross` scale
degeneracy (remedy exists, ~4× slower, the `E_c` prior being correct by construction); gate offsets
are only partly remedied (augmented filter mildly overconfident at magnitude 1, clearly at 2, and
costs margin at zero offsets); T×0.5 is borderline; `T×2` "holds" only in the conservative
direction; Claim 1's success metric cannot separate the arms (1.00 everywhere), so the case rests on
calibration and margin; Claim 2's zero-coupling margin check was a partial miss.

**Still-open design items carried from the early list (unchanged in substance):**
- **`p_conf`/`ε` derivation** and the distance-to-boundary dimensionality (Sections 6a, 8) — only
  relevant if the phase-switch machinery is revived.
- **`w(t)` schedule** (Section 5a): fixed equal weights in all reported runs.
- **`algorithm='default'` vs `brute_force`** at triple points (Section 4b) — 500-point spot check
  passed, triple points not specifically covered.
- **QArray+ public release** (Section 3) — check before the writing phase ends.
- **`ground_state_open` per-call cost** (Section 9) — inferred, not profiled.
- **Persistent discrete-state schema field** — optional cleanup, not required.
- **Verification hygiene:** confirm the "Nature Electronics" venue for Schuff et al. (Section 1);
  cross-check the related-work list against QADAPT's citations; any claim entering this primer from
  outside verified code or data stays provisional until checked.

**Administrative:** arXiv endorsement and the Basis application; final reproduction on QBraid
(`bash reproduce.sh check`, then `full`, then `tables`); repo cleanup, pinned environment and
release on Nov 14–15.

---

---

## 13. One process note worth carrying forward

Multiple design proposals in this project originated from consulting other chats/models.
Several were genuinely useful; others were overclaimed or structurally mismatched to this
project's actual state representation. The pattern that worked, and that this round
reconfirmed under harder conditions than before: treat proposals — and summaries of what
another session found — as hypotheses to be checked against the actual physics/math/code, not
adopted on the strength of how principled or careful they sound. This round specifically showed
that careful, hedged prose is not a safe signal to relax scrutiny on: a fabricated docstring
quote and an unverified "6-seed comparison, holds — validated directly" both made it into a
primer draft before being caught, and the second one specifically got through *because* it read
as measured analysis rather than a flashy claim. The fix each time was the same one this project
has used from the start: go read the actual file, run the actual sweep, check the actual number
— not re-reason about which summary sounds more credible.

**Worth noting the outcome isn't always "debunked" — sometimes it's "partly right, now
stronger."** When the active-vs-raster claim's originating session supplied its actual script,
raw data, and code snapshot rather than just a narrative summary, checking it directly didn't
just confirm or deny the claim — it separated a real effect from a collapse-bug artifact that
had been inflating it, and the corrected number is more defensible than the original unchecked
one could ever have been. The lesson isn't "distrust other sessions" — it's that verification
against real artifacts is what makes a claim usable at all, in either direction.

**This round's version of the same lesson: running code finds things reviewing it doesn't, and
a hypothesis is cheap to kill before it's built on.** Several real bugs in this round
(Section 6b's stale-Jacobian imports, the shared blue/red threshold, a `soft_prediction` caching
bug) were only found because the code was actually executed against the real `qarray`/`jax`
stack, not because anyone reasoned their way to suspecting them — each looked fine on inspection.
The reverse also held: a plausible, well-argued mechanism (acquisition quality forcing tempering
to throttle) was treated as a hypothesis requiring a cheap diagnostic check before any fix was
built around it, and the check disconfirmed it — which meant the actual fix (periodic forced
resample) didn't need to touch acquisition logic at all, avoiding a redesign aimed at the wrong
cause. A second cross-check caught this round's own error too: an initial read of the forced-
resample result ("not clearly moving") came from measuring the wrong time window and was wrong;
re-examining the full trajectory rather than a single before/after delta corrected it. The
standing rule hasn't changed, just been reconfirmed under more moving parts at once: a claim —
including this session's own first-pass diagnostic — is provisional until checked against a
real run or a real re-read of the code, regardless of how sound the reasoning behind it sounds.

**Lessons added in the 2026-11 programme (same rule, new evidence):**
- *A pre-registered prediction is worth most when it fails.* The offsets filter passed its dev
  stopping rule (trimmed `m2` 8.3) and then partly failed on fresh seeds (magnitude 1: one offset's
  coverage 0.70 against 0.75; magnitude 2: clearly). The dev result had been optimistic on ten
  seeds; the fresh-seed table, not the dev table, is what goes in the paper.
- *Diagnose before building.* Offset labels updated only by resampling failed; labels set to the
  truth worked (so the shifted paths were correct), the 9-D Fisher spectrum and the exact reference
  posterior showed the target was attainable, and only then was the augmented-state filter written.
  Reading the same move off a reference posterior is what diagnosed seed 152 earlier.
- *Signs and conventions are where errors hide:* a margin-ratio sign error ("better" rows that were
  actually worse) was caught by the reader and corrected; keep "larger margin = worse" in every table
  header.
- *Environment, not method:* a container recycle changed hardware and moved a stored seed's result by
  1e-14 (then chaotically); drivers must be resumable and controls rerun together; a driver launched
  without the virtual environment ran 12 minutes of failing jobs before anyone noticed — check the
  first job's log before waiting.

