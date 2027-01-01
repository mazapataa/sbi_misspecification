# 6. Results

One subsection per work package or milestone. Each gives:
- the question;
- what was run;
- the **registered verdicts**, with numbers and intervals;
- the figure;
- what the result means (INFERRED).

**EXPLORATORY** diagnostics (post hoc, computed after an opening or after the result) are kept in a separate block at the end of each subsection and never count as verdicts.

Every number carries the committed file it comes from. "Dev" marks values from the development simulator; "held-out" marks confirmatory verdicts on a sealed set, which are final (section 4.4). Formulas are in section 3 and the protocol in section 4.

---

## 6.1 WP1 / H1: how detectable are realistic discrepancies?

**Question.** Detectability is measured by γ² = λ / max_k b_k² (section 3.2.3). Protecting a 0.3σ tolerance at power 0.5 needs γ² ≥ 130 (`configs/thresholds.yaml`; derivation in section 3.A.3). Does any summary reach that for smooth, baryon-like discrepancies? Do higher-order statistics raise γ² tenfold?

**What was run** (dev; CLAUDE.md §3a, §3b).
- Gaussian and per-map normalised lognormal fields, N ∈ {64, 128, 256, 512} at pixel size 0.4, k ∈ [2k_f, 5].
- Three fixed summaries: binned power spectrum, peak counts, wavelet ℓ1.
- Profiles S1–S5 (plus T1 and O1 as controls).
- 2,000 common-random-number maps per cell (`n_sims`, `configs/wp1_lognormal.yaml`), Hartlap-corrected C, bootstrap intervals (B = 300, same file).
- The corrected area scan M2c: P(k) = 0 below k = 0.49, analysed over [0.49, 5].
- A held-out rerun on the sealed M7 family (M7 Part B).

**Registered verdicts.**

| Clause | Dev | Held-out | Source |
|---|---|---|---|
| Clause 1: γ² < 130 everywhere (DP1) | Branch A STANDS: 0 of 24 DP1 cells reach 130; largest upper limit 4.39 (S5, lognormal, PS, N = 256) | Branch A STANDS: largest upper limit 22.4 (H-osc, lognormal, ℓ1, N = 64) | `results/summary/wp1_dp1_evidence.csv`; `results/summary/m7_partB_verdicts_dev_heldout.csv` |
| Tenfold clause | FALSIFIED: max HOS/PS ratio 3.57 [3.08, 4.17] (S3, ℓ1, N = 64); 0 of 40 cases ≥ 10 | FALSIFIED: max 7.79 [5.35, 11.4] (H-osc, ℓ1, N = 64); 0 of 40 ≥ 10 | `results/summary/wp1_hos_over_ps.csv`; `results/summary/m7_partB_verdicts_dev_heldout.csv` |
| Area clause (M2c, fixed k range) | does NOT fail: γ² ratio across N 1.19–1.38 (largest upper limit 1.63) | does NOT fail: 1.16–1.37 (largest upper limit 1.85) | `results/summary/wp1c_corrected_falsifier.csv`; `results/summary/m7_partB_verdicts_dev_heldout.csv` |
| DP1 conditional on the learned (CNN) summary | does NOT fire: largest S1–S5 γ² 1.43 / 2.18 / 2.11 (MPS seeds), 1.70 (CPU); largest upper limit 2.51; N = 64 only | not evaluated | `results/summary/m5_norm_cnn_gamma2_*.csv` |

The original area test fired, but was confounded by the analysis range moving with the box (claims table H1-area-original; `results/summary/wp1_area_dependence.csv`). It was superseded by M2c (§3b).

![F2](../figures/F2_wp1_gamma2.png)

*F2: γ² against area for S1–S5, three summaries, two field types, with the 130 and 280 lines (caption: `report/figures/F2_wp1_gamma2.txt`).*

**What it means (INFERRED).**
- At these discrepancy amplitudes, nearly all of the discrepancy lies along the model's tangent space. It biases the parameters without degrading the fit enough to be caught.
- Higher-order statistics raise γ² several-fold but stay two orders of magnitude short of 130.
- A goodness-of-fit scale-cut rule therefore cannot protect the 0.3σ tolerance in this toy, which is why DP1 chose Branch A.
- Two caveats:
  - The 130 requirement was derived for an 18-dof χ² test. Summaries of larger effective dimension need a larger λ for the same power, so this caveat makes the verdict more conservative, not less (§3b).
  - The WP1 bootstrap intervals under-cover at 86–88%, and the planned independent-batch intervals were not made (§3b). The margins to 130 are large enough that this does not change a verdict.

> **EXPLORATORY** (post hoc, opened M7 held-out family; `results/summary/m7_partB_diag_e_h1_gamma2.csv`).
> - The held-out maximum comes from the oscillatory profile H-osc with ℓ1, at most 22.4.
> - pixel_window, a large effect on the maps, has γ² of at most 0.25 in every summary × field × N cell. It is almost entirely absorbed (see 6.7).

---

## 6.2 M3: NPE calibration (precondition for WP2 and M7)

**Question.** Are the amortised posteriors calibrated well enough to build influence maps and remedies on?

**What was run** (dev; §3c).
- 24 NPEs (sbi MAF): PS and ℓ1 × Gaussian and lognormal × N ∈ {64, 128} × 3 seeds, on the wide prior.
- Lognormal NPEs retrained after m5-fix.
- HPD coverage of the 3-seed ensemble on 5,000 fresh prior-drawn simulations per configuration.

**Registered verdicts.**
- The per-NPE ±0.03 test was replaced: 23 of 24 pass, and the failures do not reproduce across test sets (claims table M3-per-NPE; `results/summary/npe_retest.csv`, `results/summary/npe_retest_5000.csv`).
- Ensemble criterion:
  - pooled offset HPD68 +0.0030, HPD95 +0.0006 (criterion ±0.01, **met**);
  - 7 of 8 configurations within ±0.02;
  - Gaussian N = 128 PS over-covers at HPD68 0.708, accepted as a conservative baseline.

  Source: `results/summary/npe_ensemble.csv`.

![F4](../figures/F4_npe_calibration.png)

*F4: per-seed coverage curves and ensemble points (caption: `report/figures/F4_npe_calibration.txt`).*

**What it means (INFERRED).** The ensembles are calibrated to within a few thousandths on average. Any residual miscalibration is inherited by influence estimator (a): a 2% error in the s.d. moves b̂ by a few percent, inside the 25% tolerance (§3c).

---

## 6.3 WP2 / H2: predicting the absorbed bias from a few runs (M4, M4b)

**Question.** With K ≤ 5 paired runs of an alternative simulator, do amortised influence maps predict the bias within 25% on 0.1 ≤ |b| ≤ 1? Do they do better than the direct estimate (the NPE applied to the same K runs) and the Fisher formula?

**What was run** (dev; §3c, §3d).
- Profiles S1–S5, T1 and O1 at several amplitudes and five θ0, in 8 cells (PS and ℓ1 × Gaussian and lognormal × N ∈ {64, 128}); 799 band cases enter the paired comparison (`results/summary/m4_paired_difference.csv`, column `n`).
- Paired templates with K ∈ {1, 5, 25}; methods map (a), map (b), direct and Fisher (section 3.3).
- M4b added unpaired templates (1,000 base runs, K alternative runs with independent seeds) and flag v2.
- Held-out rerun in M7 Part B.

**Registered verdicts.**

| Clause | Dev | Held-out | Source |
|---|---|---|---|
| Accuracy (≤ 0.25 on the band), summary NPEs | map (b) PASS. Band median K = 1 / 5 / 25: map (b) 0.032 / 0.015 / 0.011; direct 0.032 / 0.013 / 0.007; Fisher 0.034 / 0.021 / 0.018; map (a) 0.138 / 0.142 / 0.141 (799 cases) | map (b) PASS: map (b) 0.056 / 0.029 / 0.017; direct 0.063 / 0.032 / 0.013; Fisher 0.059 / 0.043 / 0.035; map (a) 0.139 / 0.115 / 0.128 | `results/summary/m4b_median_error.csv` (paired, band); `results/summary/m7_partB_verdicts_dev_heldout.csv` |
| Comparative (map (b) better than direct and Fisher) | NOT MET. Map (b) − direct: K = 1 +0.0002 [−0.0012, +0.0012], K = 5 +0.0010 [+0.0003, +0.0018], K = 25 +0.0027 [+0.0020, +0.0034]. Map (b) − Fisher: −0.0023 [−0.0033, −0.0009], −0.0042 [−0.0066, −0.0030], −0.0053 [−0.0071, −0.0042] | NOT MET. Map (b) − direct: −0.0010 [−0.0032, +0.0006], +0.0001 [−0.0013, +0.0011], +0.0018 [+0.0011, +0.0028]; map (b) − Fisher: −0.0100, −0.0118, −0.0169 (intervals in the source) | `results/summary/m4_paired_difference.csv`; `results/summary/m7_partB_verdicts_dev_heldout.csv` |
| Unpaired (registered prediction: no method meets 0.25 at K ≤ 5) | HOLDS: best K = 5 band median 0.886 (Fisher) | HOLDS: 1.009 (Fisher) | `results/summary/m4b_median_error.csv` (unpaired); `results/summary/m7_partB_verdicts_dev_heldout.csv` |
| Flag v2 (hit ≥ 0.8 at false alarms ≤ 10%), paired | MET: K = 1 hit 0.89, false alarms 0.055; K = 5 0.96 / 0.027; K = 25 0.85 / 0.007 (46 failures) | MET: 0.89 / 0.088; 0.96 / 0.043; 0.85 / 0.011 | `results/summary/m4b_flag_v2.csv`; `results/summary/m7_partB_verdicts_dev_heldout.csv` |
| DP2 (Gaussian-field error > 50% where the exact control succeeds) | does NOT fire; exact-likelihood control passes except S5 at N = 64 (6.6–6.9%) | — | `results/summary/m4_median_error.csv`; `results/summary/m4b_exact_control_S5.csv` |

**Unpaired noise floor.** The A1 template noise has a per-component s.d. of 1.00–1.02, 0.46–0.47 and 0.21 at K = 1, 5, 25 (direct method), against 1/√K = 1, 0.447, 0.2 (`results/summary/m4b_a1_noise_floor.csv`).

![F3](../figures/F3_wp2_accuracy.png)

*F3: median relative error against K, NPE (left) and CNN (right) (caption: `report/figures/F3_wp2_accuracy.txt`).*

**What it means (INFERRED).**
- With paired templates, bias prediction from one to five runs is accurate to a few percent by any linear method. The influence map is not more accurate than passing the runs through the posterior directly.
- Its distinct value is attribution (which scales carry the bias) and the paired first-order flag, not accuracy (§3e).
- With unpaired templates every method sits on the method-independent noise floor 1/(|b|_σ√K) (section 3.A.6). **Pairing, not the choice of method, is the operational condition.**

---

## 6.4 M4c: why does map (a) have an error floor?

**Question.** Is the error floor of the covariance estimator (a) explained by its Gaussian, θ-independent-covariance assumption (section 3.A.5)?

**What was run** (dev; §3e). A likelihood ladder on the 64² PS geometry, with 80,000 forward simulations and 3 seeds:
- L0: Gaussian with fixed C;
- L1: Gaussian with C(θ);
- L2: per-bin gamma;
- L2-merged: bins of ≥ 32 modes.

It was run in the raw and log variables.

**Registered verdict: holds in part** (claims table M4c-ladder).
- At L0 the error of (a) against the exact derivative is at Monte Carlo level: 0.39–1.09% per profile (mean over 3 seeds; both variables).
- The error appears at L1 in the raw variable: 20.1%, 22.4% and 18.5% for S1, S2 and S5.
- L2 in the log variable gives 3.9–4.9% (S1, S2, S5); L2-merged gives 0.7–1.7%.

Source: `results/summary/m4c_ladder.csv`, `err_vs_exact_derivative`.

**What it means (INFERRED).** The estimator is exact where its assumptions hold. A θ-dependent covariance is enough to break it. The remaining gap against the NPE's own map (b) has another cause, which was not pursued: the raw-variable remedy F5 did not lower it (0.168 against 0.155 at N = 64; `results/summary/m5fix_f5_raw_variable.csv`).

---

## 6.5 M5 and m5-fix: a learned (CNN) summary, and a simulator artifact

**Question.** Does a learned summary make the absorbed part detectable, and does the influence map work on it?

**What was run** (dev; §3f).
- A CNN with a 16-dimensional output (66k parameters; `src/msbi/nets.py` docstring), trained end to end with a zuko MAF on lognormal 64² maps: 3 MPS seeds plus 1 CPU seed.
- γ² of the learned summary; WP2 on the CNN summary.

**A simulator artifact found during M5.** The original lognormal maps fixed mean(ln x) = −σ²(θ)/2 exactly: the s.d. across maps was 3.1 × 10⁻⁸, against 0.044 for mean(x) (§3f F1; the record `results/m5fix/f1.json` is not committed, the script is `scripts/m5fix_f1.py`). Every map is now normalised by its own mean, and every committed lognormal number was rerun (§3f D1). Pre-fix values remain at tags `m4` and `m4b`.

**Registered verdicts (post-fix).**

| Item | Value | Source |
|---|---|---|
| DP1 conditional (γ² ≥ 280 would re-open M2b) | does NOT fire: largest upper limit 2.51, N = 64 | `results/summary/m5_norm_cnn_gamma2_*.csv` |
| Device (revised criterion: CPU–MPS ≤ seed-to-seed) | met: CPU–MPS seed 0 0.294 σ_post; MPS seed-to-seed 0.293–0.362 | `results/summary/m5_norm_pairs_device_pairs.csv`, `results/summary/m5_norm_pairs_seeds_mps.csv` |
| Coverage (M3 criteria) | per seed HPD68 0.700 / 0.712 / 0.670 (CPU 0.683); pooled offset of the 3 MPS seeds HPD68 +0.014 (NOT met; accepted as conservative, §3f D2) | `results/summary/m5_norm_cnn_coverage_mps.csv`, `results/summary/m5_norm_cnn_coverage_cpu.csv` |
| H2 accuracy, CNN (dev) | map (b) PASS. Band median K = 1 / 5 / 25: map (b) 0.072 / 0.036 / 0.023; direct 0.035 / 0.018 / 0.007; Fisher 0.098 / 0.052 / 0.038; map (a) 0.302 / 0.218 / 0.215 (332 cases) | `results/summary/m5fix_wp2_cnn_median_error.csv` |
| H2 accuracy, CNN (held-out) | map (b) PASS: 0.145 / 0.058 / 0.034 | `results/summary/m7_partB_verdicts_dev_heldout.csv` |
| H2 comparative, CNN | NOT MET: direct beats map (b) at every K | `results/summary/m5fix_wp2_cnn_median_error.csv` |
| Flag v2, CNN | dev UNDEFINED (0 genuine failures in 525 cases); held-out NOT MET (hit 2 of 7, 0.29) | `results/summary/m5fix_wp2_cnn_flag_v2.csv`; `results/summary/m7_partB_verdicts_dev_heldout.csv` |

**What it means (INFERRED).**
- The learned summary does not rescue detectability: γ² stays below 3.
- On the CNN, influence maps are accurate but clearly worse than the direct estimate.
- The artifact mainly made the old CNN overconfident. In θ units its biases barely changed (S1, ln A: about −0.10 before, −0.064 after; §3f D2). What changed is the σ units, because σ_post rose 3.7×.

---

## 6.6 WP3 / M6: diagnosing the regime (analytic location model)

**Question (H3).**
- Can a prior-predictive check, a model check and the influence-projected bias classify an observation as well specified (A1), absorbed (D1), prior-misspecified (D2) or detectable-but-harmless (D3), at balanced accuracy ≥ 0.8 wherever the regimes are detectable?
- Does routing each regime to its remedy beat the best always-on remedy?

**What was run** (dev, analytic; pre-registered in §3h before the full run).
- 240 scenarios; 4,000 test datasets per class.
- Classifiers: C1 (pilot two-check), C1x (x only), C2 (lookup on three binary features), C3 (gradient boosting, the upper reference).
- Remedies: none, widen, contamination-model posterior.

**Registered verdicts.**
- **Pilot reproduced:** 0.696 (x only) and 0.866 (x and y) (`results/summary/m6_pilot_reproduction.csv`).
- **DP3 rule does NOT fire.** C2 balanced accuracy over the 108 detectable scenarios is 0.846 [0.832, 0.859]; C1 0.841, C3 0.886, C1x 0.680. Only 62% of the scenarios reach 0.8 individually (`results/summary/m6_classifier_summary.csv`, `frac_scenarios_ge_0p8` = 0.6204).
- **Recall falsifier not triggered.** C2 recalls: A1 0.92, D1 0.81 [0.78, 0.84], D2 0.95, D3 0.70 [0.65, 0.75] (scenario bootstrap; `results/summary/m6_recall_bootstrap.csv`).
- **Routing falsified for C1 and C2.**
  - The best always-on remedy is the contamination-model posterior: mean |error| 0.854, coverage error 0.022.
  - Routing by C2 is worse in error by 0.097 [0.065, 0.135], and routing by C1 by the same margin.
  - C3 routing beats it by 0.031.

  Source: `results/summary/m6_routing.csv`.
- **Influence feature: UNTESTABLE** in this model. b̂ is a deterministic function of s², and C1 and C2 agree on 99.2–99.4% of datasets (claims table H3-influence-feature; `scripts/diagnostics/m6_evidence.py`).
- **The user chose to continue to M7 (§3i).**

**What it means (INFERRED).**
- The two checks separate the regimes well on average but unevenly across scenarios.
- Routing loses because only D1 does large harm, and the robust remedy costs almost nothing elsewhere. A classifier that sometimes misroutes D1 then does worse than always applying the robust remedy (§3h, §3i).
- This motivated the M7 design: compare remedies, do not route (user decision, 28 Dec 2026).

---

## 6.7 M7: remedies on fields, development and held-out

**Question.** Which remedy helps which class?
- Widen: retrain on a 3× prior box.
- Template correction: q(θ | s − Δ̂_K(θ_ref)), with θ_ref the posterior mean.
- Trust mixture: p q_c + (1 − p) q.

Does the template correction remove absorbed bias on held-out discrepancies?

**What was run** (§3k).
- *Part A (dev):* 8 cells; classes A1 (matched and prior-drawn), D1 (S1–S4, T1 × 5 amplitudes), O1 and D2; 705,600 rows (§3k).
- *Mixture addendum (dev):* pre-registered, 40,000 pairs.
- *Part B (held-out):* the sealed family H-osc, H-lowk, H-floor, pixel_window, sparse_artifacts, opened 2026-12-29T17:08:22Z.

**Registered verdicts, Part A (dev predictions P1–P4; §3k).**
- **P1 FAILED as registered:** the median ratio of corrected to uncorrected error is 0.94 (CLAUDE.md §3k; no summary CSV holds the per-group ratio). The ratio includes the irreducible noise floor of a posterior mean. The noise floor is a calibrated 0.801 [0.772, 0.828], against √(2/π) = 0.798 (`results/summary/m7_dev_noise_floor.csv`; derivation in section 3.A.7). Post hoc, the residual bias norm after correction is 0.184 over 537 groups, against a floor of 0.160 (`results/summary/m7_dev_posthoc_bias_removal.csv`, `results/summary/m7_dev_44_residual.csv`).
- **P2 MET:** p* lies in [0.4, 0.6] in 44 of 44 groups (median 0.498) (`results/summary/m7_dev_44_pstar_groups.csv`).
- **P3 partly met:** widen lowers the D2 error in 64 of 64 cases. A1 costs error +0.027 [+0.013, +0.042], and the A1 HPD68 change of −0.0025 [−0.027, +0.025] is not confirmed at the registered ±0.02 (`results/summary/m7_dev_paired_differences.csv`).
- **P4 MET:** O1's own template changes its error by +0.002 [0.001, 0.003] (`results/summary/m7_dev_paired_differences.csv`).

**Registered verdicts, mixture addendum (dev, pre-registered EXPLORATORY; §3k addendum).**
- M1 met: the mixture beats the better pure remedy under trust p by −0.0060 [−0.0079, −0.0041] at p = 0.25, −0.0414 [−0.0424, −0.0385] at p = 0.5 and −0.0043 [−0.0063, −0.0023] at p = 0.75 (`results/summary/m7_mix_M1_pooled.csv`).
- M2 met: coverage error at evaluation mix = p is within 0.006 (`results/summary/m7_mix_M2_check.csv`).
- M4(ii) failed as worded: the p = 0.5 mixture is within 0.03 at every π, not only at π = p (`results/summary/m7_mix_M4_grid.csv`). The mirror argument of section 3.A.9 explains this.

**Registered verdicts, Part B (held-out, final; `results/summary/m7_partB_verdicts_dev_heldout.csv`).**

| Row | Dev | Held-out |
|---|---|---|
| Template-corrected bias removal (residual ≤ floor + 0.05) | PASS: residual 0.184 against 0.160 + 0.05 (n = 537); margin +0.024 [−0.045, +0.061] | **FAIL**: residual 0.278 (n = 546); margin +0.118 [+0.048, +0.164] |
| Harm/gain symmetry (all p* in [0.4, 0.6]) | PASS: 44 of 44 | **FAIL**: 60 of 70; min 0.367, median 0.490 |
| Widen | PASS | **PASS**: D2 64 of 64; A1 +0.027 [+0.013, +0.042], D1 −0.032 [−0.033, −0.030], O1 −0.012 [−0.014, −0.009] |
| Equal-weight mixture (p = 0.5; max \|coverage error\| ≤ 0.03) | PASS: 0.0051 | **FAIL**: 0.0477; max-loss none 1.987, corrected 1.876, mixture 1.328 |

Sampling failures: 4 of 880 cases, all Gaussian PS pixel_window (same file).

**What it means (INFERRED).**
- On development discrepancies the template correction removes the absorbed bias down to the noise floor of a calibrated posterior. The harm of a misapplied template mirrors its gain, so p* ≈ 0.5.
- On the held-out family it does not. Something about the held-out discrepancies breaks the one-step correction.
- Widening is the only remedy that passes held-out. Its price on well-specified data is +0.027σ.

> **EXPLORATORY** (post hoc, opened M7 held-out family; none of this re-scores a verdict).
> - *Oracle check (table h):* with θ_ref = the true θ instead of the posterior mean, the pooled residual falls from 0.278 to 0.187. pixel_window goes from 0.665 to 0.137 and sparse_artifacts from 0.272 to 0.187, while the k-space profiles barely change (`results/summary/m7_partB_diag_h_oracle_ref.csv`; figure F5).
> - *Hypothesis recorded then:* the template is built at the wrong θ for operators whose effect on the summary depends on θ. M7b tested it.
> - *Outside the p\* band:* all 10 p* values outside [0.4, 0.6] are pixel_window (`results/summary/m7_partB_diag_a_pstar.csv`).
>
> ![F5](../figures/F5_m7_oracle_residual.png)
>
> - *Copy-weighting deviation (30 Dec 2026).* The remedy rows counted each amplitude-free pixel family 5 times (the same observations with independent templates). With the copies collapsed:
>   - residual 0.221 (n = 310), against 0.210: still FAIL;
>   - p* 28 of 30 in the band: still FAIL;
>   - mixture max |coverage error| 0.0168: **would PASS**.
>
>   The recorded verdicts stand as registered (`results/summary/m7b_s4_0_collapsed.csv`; CLAUDE.md §3k).

---

## 6.8 M7b: θ-dependence of the template

**Question.** Does the template sensitivity D predict where the one-step template correction fails? D is the spectral norm of (Π ∂Δ/∂θ_k) σ_k/σ_j (section 3.6). Does iterating θ_ref remove the failure inside the registered gate P = D_max⁵ × bias ≤ 0.1, on new sealed operators?

**What was run** (§3l, §3m).
- *Stage 1:* D for the M7 profiles.
- *Stage 2:* dev candidates Kb, Ks, Pc and Pt, filling a 2×2 of domain (k-space or pixel) × D class, and a dev test of the iterated template.
- *Stage 3:* validity limits.
- *Registration:* 30 Dec 2026.
- *Held-out:* four sealed operators (HKt, HKm in k-space; HPb, HPm in pixel space), 112 units (operator × strength × summary × field × N). Two-phase opening (section 4.4).

**Phase 1 (committed before any residual; `results/summary/m7b_heldout_phase1.csv`).**

| Domain | low D | middle D | high D |
|---|---|---|---|
| k-space | 20 | 18 | 26 |
| pixel | 12 | 0 | 36 |

- 82 units have a P (at least one population group).
- No pixel unit is both low-D and has a P, so the pixel × low corner is empty.

**Registered verdicts (held-out, final; `results/summary/m7b_heldout_phase2_claims.csv`; 90% cluster-bootstrap intervals; the point estimate decides).**

| Claim | Rule | Statistic [90% interval] | Verdict |
|---|---|---|---|
| C1 low-D control: pooled one-step excess, low-D units | ≤ 0.05 | 0.0003 [0.0012, 0.0202] | PASS |
| C2 mechanism: one-step excess, high-D units, bias ≥ 2σ | > 0.05 | 0.4751 [0.4377, 0.5650] | PASS |
| C3 remedy: iterated excess, high-D units with P ≤ 0.1 | ≤ 0.05 | 0.0087 [−0.0050, 0.0273] | PASS |
| C4 limit: (iterated − oracle), units with P > 0.1 | > 0.05 | 0.0642 [0.0485, 0.1149] | PASS |
| C5a domain: \|k − pixel\| iterated excess, high-D P ≤ 0.1 | ≤ 0.05 | 0.0056 [0.0039, 0.0732] | PASS |
| C5b domain: \|k − pixel\| one-step excess, low-D | ≤ 0.05 | NaN (empty pixel corner) | UNDEFINED |
| C6 mixture: max \|coverage error\|, low-D units | ≤ 0.03 | 0.0144 [0.0072, 0.0339] | PASS |
| C6, high-D units (reported, not judged) | — | 0.1046 [0.0992, 0.1132] | reported |
| Secondary: Spearman(one-step excess, D_max × bias), D_max > 0.03 | expected ≥ 0.5 | 0.816 (63 units) | secondary |

- The C1 interval excludes its point estimate. Resampled group-mean norms are biased upward near zero (section 3.7, T29), and the point estimate decides as registered.
- Counts: population 338 groups; 130 of 560 excluded at 3σ; 11 above 10σ (descriptive); 0 non-finite values (CLAUDE.md §3m).

![F6](../figures/F6_m7b_mechanism.png)

*F6: left, stage 1 D × bias against the oracle gap (EXPLORATORY); right, stage 2 contraction on the dev high-D cells (dev).*

![F7](../figures/F7_m7b_claims.png)

*F7: the claims with their intervals and bars.*

![F8](../figures/F8_m7b_units.png)

*F8: per-unit excess against P (captions in `report/figures/`).*

**What it means (INFERRED).**
- The one-step template correction fails where the discrepancy's effect on the summary depends on θ (high D, C2). It does not fail where D is low (C1).
- Iterating θ_ref removes the failure inside the gate (C3), equally in k-space and pixel space (C5a).
- Beyond the gate the iteration stops short of the oracle (C4), but only just: the C4 interval reaches below the bar.
- The equal-weight mixture is calibrated where D is low (C6). Where D is high its calibration is not restored (0.105, reported), even though the point estimate is (C3).
- On dev, more iterations did not help for the strongly non-linear operator Pt: residual 0.207 at 5 corrections, 0.255 at 20, against an oracle of 0.154 (`results/summary/m7b_s3b_pt_T20.csv`, row `cell = all`). The contraction picture of section 3.A.10 holds only for the first few steps.

> **EXPLORATORY** (post hoc, opened M7b held-out outputs; `results/summary/m7b_diag_*.csv`).
> - *Per operator:*
>   - C2 holds for every operator: HKm 0.335, HKt 0.118, HPb 0.639, HPm 1.435.
>   - C3 is ≤ 0.05 for every operator, with HKt 0.036 and HPm 0.040 close to the bar.
>   - **C4 rests on HPm alone:** HPm 0.066, HKm 0.035; HKt and HPb have no unit with P > 0.1.
>
>   Source: `results/summary/m7b_diag_a_operator.csv`.
> - *Observable gate:* P̂ (no truth needed) agrees with P in all 82 units, Spearman 1.000 (`results/summary/m7b_diag_b_units.csv`).
> - *Fallback to one-step where P̂ > 0.1:* it makes things worse. In units with P > 0.1, excess one-step 0.860 against iterated 0.127 (`results/summary/m7b_diag_c_fallback.csv`).

---

## 6.9 Relevant results, ranked

The starting point is the ranking in the M8 P4 brief. Every number was checked against the CSV cited, and the numbers below are the CSV values. Confirmatory (held-out) results come first within each item; EXPLORATORY material is marked.

1. **M7b: template correction fails exactly when the discrepancy's effect on the summary depends on θ.** The sensitivity D predicts the failure, and the iterated template removes it inside P = D_max⁵ b ≤ 0.1. Confirmed on sealed held-out operators (`results/summary/m7b_heldout_phase2_claims.csv`):
   - C1 PASS, 0.0003;
   - C2 PASS, 0.475 [0.438, 0.565];
   - C3 PASS, 0.0087 [−0.0050, 0.0273];
   - C5a PASS, 0.0056;
   - C6 PASS, 0.0144;
   - C4 passes marginally, 0.0642 against > 0.05, with interval [0.0485, 0.1149] reaching below the bar (`results/summary/m7b_heldout_phase2_claims.csv`). It rests on one operator, HPm (EXPLORATORY, `results/summary/m7b_diag_a_operator.csv`);
   - C5b is UNDEFINED (empty corner).
2. **M7: the same failure was seen first on the held-out family** (template-corrected residual 0.278 against 0.210, FAIL; `results/summary/m7_partB_verdicts_dev_heldout.csv`). It was diagnosed post hoc with the oracle reference point, residual 0.278 → 0.187, concentrated in the pixel families (EXPLORATORY; `results/summary/m7_partB_diag_h_oracle_ref.csv`). That diagnosis motivated M7b.
3. **WP1/H1: realistic discrepancies are mostly absorbed.**
   - γ² stays far below the 130 requirement in every cell: dev largest upper limit 4.39, held-out 22.4.
   - Field-level statistics raise detectability several-fold but not enough: HOS/PS maximum 3.57 [3.08, 4.17] dev and 7.79 [5.35, 11.4] held-out, 0 of 40 cases ≥ 10.

   Sources: `results/summary/wp1_dp1_evidence.csv`, `results/summary/wp1_hos_over_ps.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`.
4. **WP2/H2: paired templates predict the absorbed bias at K ≤ 5.**
   - Accuracy passes: map (b) band median at K = 1 is 0.032 dev and 0.056 held-out (`results/summary/m4b_median_error.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`).
   - Map (b) beats Fisher but not the direct estimate, so the comparative clause is not met. Dev map (b) − direct at K = 25 is +0.0027 [+0.0020, +0.0034] (`results/summary/m4_paired_difference.csv`).
   - Unpaired templates are noise-limited: best K = 5 band median 0.886 dev and 1.009 held-out (`results/summary/m4b_median_error.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`).
5. **The mixture.**
   - p = 0.5 is calibrated where harm and gain mirror each other: M7 dev 0.0051; M7b low-D C6 0.0144, PASS.
   - At high D, calibration is not restored (M7b high-D 0.1046, reported, not judged) even where the point estimate is (C3 0.0087).
   - On the M7 held-out family the registered row FAILS (0.0477).

   Sources: `results/summary/m7_dev_mix50_row.csv`, `results/summary/m7b_heldout_phase2_claims.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`.
6. **Negative or unexpected.**
   - **pixel_window was absorbed rather than detectable.** Its held-out γ² is at most 0.25 in every cell (EXPLORATORY, `results/summary/m7_partB_diag_e_h1_gamma2.csv`), against the qualitative expectation "large and detectable" written at opening (SPECULATIVE, CLAUDE.md §3k).
   - **Widening costs +0.027 [+0.013, +0.042] σ on A1** (`results/summary/m7_partB_verdicts_dev_heldout.csv`).
   - **The CNN flag:** untestable on dev (0 genuine failures), NOT MET held-out with hit 2 of 7 (`results/summary/m7_partB_verdicts_dev_heldout.csv`).
   - **The copy-weighting deviation:** collapsing the amplitude-free copies would reverse the M7 mixture row, 0.0477 → 0.0168. The registered verdict FAIL stands (EXPLORATORY, `results/summary/m7b_s4_0_collapsed.csv`).
