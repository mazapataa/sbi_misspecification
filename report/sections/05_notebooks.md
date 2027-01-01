# 5. The notebooks

The notebooks are the project's narrative (CLAUDE.md §4). Each is a jupytext pair (`notebooks/NN_name.py` and `.ipynb`) that runs top to bottom in under about two minutes and **loads** heavy results rather than computing them.

For each notebook, this section gives:
- what it does and the question it answers;
- its inputs;
- its key figure, taken from `report/figures/` where one exists;
- its main result in one line, with the source file;
- its execution status.

**Execution status.**
- Notebooks 00–09 were executed in P0 (`report/inventory.md`, execution-check table, kernel `msbi`, `jupyter nbconvert --execute`).
- Notebooks 10 and 11 were created in P3. They were executed the same way, with the times reported in the P3 commit message.

**Labels.**
- Each result line carries SOURCED or INFERRED.
- "Confirmatory" marks a verdict on a sealed held-out set (final). "Dev" marks a development-simulator value. "EXPLORATORY" marks post hoc analysis of opened outputs.

---

## 5.0 `00_overview`: the project in one page

- **What it does.** States the absorbed/detectable split, the three work packages (WP1–WP3) and the hypotheses, and gives a map of the later notebooks. It runs no analysis.
- **Question.** What is being tested, and how do the pieces fit?
- **Inputs.** `reference/proposal.md`, CLAUDE.md §1–§2.
- **Key figure.** None.
- **Result.** None. The hypotheses and their tests are in `report/objectives.md` and `report/claims_table.md`.
- **Execution (P0).** PASS, 6 s.

## 5.1 `01_testbeds`: the Gaussian-field testbed

- **What it does.**
  - Builds Gaussian (and lognormal) maps from FFT white noise.
  - Checks the binned spectrum against its exact gamma law.
  - Compares continuum and lattice mode counts.
  - Reproduces the pilot's analytic geometry: θ†, F, b_lin and the residual identity.
- **Question.** Is the simulator what the analytic formulas assume?
- **Inputs.** Computed inline from `msbi.fields`, `msbi.spectra`, `msbi.discrepancy` and `msbi.geometry`.
- **Key figure.** F1 (example maps and their power spectra; illustrative, drawn with the same functions).

  ![F1](../figures/F1_testbed.png)

- **Result.** The binned estimates agree with the gamma law bin by bin (SOURCED: `tests/test_fields.py`, whose 3-standard-error check the notebook repeats). The residual identity holds to machine precision (SOURCED: `tests/test_geometry.py:test_residual_identity`).
- **Execution (P0).** PASS, 4 s.

## 5.2 `02_wp1_geometry_analytic`: WP1 analytic geometry on the fixed-pixel grids

- **What it does.** Computes the per-mode lattice geometry (θ†, F, b_lin, λ, γ², γ²_M) for S1–S5, T1 and O1 at N ∈ {64, 128, 256, 512}, pixel size 0.4, k ∈ [2k_f, 5].
- **Question (H1, clause 1).** Does the Gaussian power spectrum stay below γ² = 130 at every area?
- **Inputs.** Computed inline (about 20 s).
- **Key figure.** None in `report/figures/`. The Gaussian-PS panel of F2 shows the simulated counterpart.
- **Result.** Clause 1 is met, with a maximum of 1.0 against 130 (SOURCED: CLAUDE.md §3b, H1 status).
- **Execution (P0).** PASS, 12 s.

## 5.3 `03_wp1_geometry_simulated`: WP1 geometry by simulation (three summaries, two field types)

- **What it does.** Loads the WP1 grid:
  - 2,000 common-random-number maps per cell;
  - summaries: power spectrum, peak counts, wavelet ℓ1;
  - Gaussian and lognormal fields;
  - Hartlap-corrected C and bootstrap intervals.

  It shows γ² against area, the ratio of higher-order summaries to PS, the corrected area test (M2c) and the b/√n_modes check.
- **Question (H1, all clauses; DP1).**
  - Does any summary reach 130?
  - Do higher-order summaries raise γ² tenfold?
  - Is γ² area-independent over a fixed k range?
- **Inputs.** `scripts/run_wp1.py` runs (`configs/wp1_lognormal.yaml`); `results/summary/wp1_*.csv`, `wp1c_*.csv`.
- **Key figure.** F2.

  ![F2](../figures/F2_wp1_gamma2.png)

- **Result.**
  - The largest S1–S5 upper limit is 4.39 (S5, lognormal, PS, N = 256), against 130.
  - The largest HOS/PS ratio is 3.57 [3.08, 4.17] (S3, ℓ1, lognormal, N = 64), so the tenfold clause is falsified.
  - In the controlled scan, the lognormal-PS γ² varies across N by a factor of 1.19–1.38, below 2.

  SOURCED: `results/summary/wp1_geometry_all.csv` (via the F2 caption), `wp1_hos_over_ps.csv`, `wp1c_area_dependence.csv`. Label: dev. The held-out confirmation is in notebook 10 §3.
- **Execution (P0).** PASS, 4 s.

## 5.4 `04_npe_calibration`: NPE calibration (M3)

- **What it does.** Loads the 24 NPEs:
  - summaries PS and ℓ1 × Gaussian and lognormal × N ∈ {64, 128} × 3 seeds;
  - first the ±0.5 prior runs, then the wide-prior retraining `wp2npe2`.

  It shows HPD and TARP coverage, SBC ranks, and the 3-seed ensemble criterion on 5,000 fresh simulations.
- **Question.** Are the posteriors calibrated well enough that influence maps and remedies can be built on them?
- **Inputs.** `results/wp2npe/`, `results/wp2npe2/` run arrays; `results/summary/npe_ensemble.csv`, `npe_retest*.csv`.
- **Key figure.** F4.

  ![F4](../figures/F4_npe_calibration.png)

- **Result.** Pooled ensemble offset HPD68 +0.0030 and HPD95 +0.0006 (criterion ±0.01, met). One of the 8 configurations lies outside ±0.02: Gaussian N = 128 PS at 0.708, which is conservative. SOURCED: `results/summary/npe_ensemble.csv`. Label: dev.
- **Execution (P0).** PASS, 2 s.

## 5.5 `05_wp2_influence`: influence maps against the information-matched baselines (M4)

- **What it does.** Loads the M4 cases:
  - 7 profiles × 5 amplitudes × 5 θ0 per cell;
  - paired templates with K ∈ {1, 5, 25}.

  It compares map (a), map (b), direct and Fisher by median relative error on the 0.1–1σ band, and reports sign agreement and the first-order flag.
- **Question (H2).** Can an amortised influence map predict the absorbed bias from K ≤ 5 runs, better than the baselines?
- **Inputs.** `results/wp2inf/` runs; `results/summary/m4_*.csv`, `m4b_median_error.csv`.
- **Key figure.** F3, left panel.

  ![F3](../figures/F3_wp2_accuracy.png)

- **Result.** At K = 1 on the band (799 cases), map (b) is 0.032, direct 0.032 and Fisher 0.034. The accuracy clause is met; the comparative clause is not met against direct. SOURCED: `results/summary/m4b_median_error.csv` (paired, band). Label: dev.
- **Execution (P0).** PASS, 4 s, with a numpy All-NaN RuntimeWarning.

## 5.6 `06_wp2_unpaired_m4b`: unpaired templates, flag v2, estimator (a) under non-Gaussianity (M4b)

- **What it does.**
  - Repeats M4 with unpaired templates (K alternative runs with independent seeds against 1,000 base runs).
  - Compares the errors with the pre-registered floor 1/(|b|_σ√K).
  - Tests flag v2.
  - Scans estimator (a) against the lognormal variance σ_G².
- **Question.** Is bias prediction from K ≤ 5 runs possible without pairing? Does the first-order flag work?
- **Inputs.** `results/wp2inf/` (both designs); `results/summary/m4b_*.csv`.
- **Key figure.** None in `report/figures/`.
- **Result.** Unpaired, no method meets 0.25 at K ≤ 5 on the band. The best ratio to the floor at K = 5 is 0.886 (Fisher). Flag v2 is met paired only. SOURCED: `results/summary/m7_partB_verdicts_dev_heldout.csv` (dev column, H2 unpaired and flag rows), `m4b_flag_v2.csv`. Label: dev.
- **Execution (P0).** PASS, 3 s.

## 5.7 `07_m4c_ladder`: a likelihood ladder for estimator (a) (M4c)

- **What it does.** Runs estimator (a) on four likelihood rungs with 80,000 forward simulations and three seeds, on the 64² PS geometry:
  - L0: Gaussian, fixed C;
  - L1: Gaussian, C(θ);
  - L2: per-bin gamma;
  - L2-merged.
- **Question.** Is the error floor of map (a) explained by its Gaussian, θ-independent-covariance assumption (derived in report 3.A.5)?
- **Inputs.** `results/summary/m4c_ladder.csv`.
- **Key figure.** None in `report/figures/`.
- **Result.** At L0, map (a) is at Monte Carlo level: the seed-mean error against the exact derivative is 0.39–1.03% per profile, raw variable. SOURCED: `results/summary/m4c_ladder.csv` (rung L0, variable raw, `err_vs_exact_derivative`). Label: dev.
- **Execution (P0).** PASS, 1 s.

## 5.8 `08_m5_cnn`: the CNN summary (M5, post-fix)

- **What it does.** Loads the post-fix M5 tables, from the CNN retrained on per-map normalised lognormal 64² maps (3 MPS seeds plus 1 CPU seed; m5-fix, tag `m5`, CLAUDE.md §3f). It shows:
  - the revised device criterion (CPU against MPS vs MPS seed-to-seed);
  - coverage on 5,000 fresh simulations;
  - γ² of the learned summary (the DP1 conditional);
  - WP2 on the CNN (paired, flag v2, unpaired K = 5);
  - the unweighted and whitened map differences;
  - the Gaussianity of the whitened summaries.

  A banner at the top states that the pre-fix tables are superseded. Those tables appear only in a final "Superseded" section.
- **Question.** Does a learned summary make the absorbed part detectable (γ² ≥ 280 would re-open M2b)? Does the influence map work on it?
- **Inputs.** `results/summary/m5_norm_*.csv`, `m5fix_wp2_cnn_*.csv`, `m5fix_map_difference_whitened.csv`. The Superseded section loads the pre-fix tables `m5_mps_check.csv`, `m5_pairs_mps_vs_cpu_converged.csv`, `m5_cnn_*.csv` and `m5_gaussianity.csv`.
- **Key figure.** The CNN panels of F3 (right) and F4 (panel 9).
- **Result.**
  - The DP1 conditional does not fire: the largest CNN γ² upper limit is 2.51, N = 64 only (SOURCED: `results/summary/m5_norm_cnn_gamma2_*.csv`).
  - At K = 1 on the band, direct beats map (b): 0.035 against 0.072, from 332 cases (SOURCED: `results/summary/m5fix_wp2_cnn_median_error.csv`).
  - The device criterion is met: the CPU–MPS seed-0 shift is 0.294 σ_post, within the MPS seed-to-seed range 0.293–0.362 (SOURCED: `m5_norm_pairs_device_pairs.csv`, `m5_norm_pairs_seeds_mps.csv`).

  Label: dev.
- **Execution.**
  - P0: PASS, 3 s, with two All-NaN RuntimeWarnings, on the old pre-fix version.
  - P3b: the rewritten post-fix version PASS, 1.5 s, no warnings.
- **Fixed in P3b.** The old notebook looked for `m5_mps_vs_cpu_converged.csv`, a name `scripts/train_cnn.py` never writes (it writes `m5_pairs_mps_vs_cpu_converged.csv`), and so skipped that comparison without saying so. The rewritten notebook loads the real file in the Superseded section, and states in section 1 where the post-fix device result is.

## 5.9 `09_wp3_location_model`: WP3 on the location model (M6)

- **What it does.** On the analytic location model it:
  - reproduces the pilot confusion matrices;
  - evaluates the classifiers C1, C1x, C2 and C3 over 240 scenarios;
  - reports check power, the routing policies against always-on remedies, and the DP3 evidence.
- **Question (H3).** Can prior and model checks plus the influence feature classify the four regimes at balanced accuracy ≥ 0.8? Does routing beat the best always-on remedy?
- **Inputs.** `results/wp3/` run; `results/summary/m6_*.csv`.
- **Key figure.** None in `report/figures/`.
- **Result.**
  - C2's balanced accuracy over the 108 detectable scenarios is 0.846 [0.832, 0.859] (C3 0.886, C1x 0.680), so the DP3 rule does not fire (SOURCED: `results/summary/m6_classifier_summary.csv`, subset = detectable, n = all).
  - The routing clause is falsified for C1 and C2 (SOURCED: `results/summary/m6_routing.csv`; CLAUDE.md §3i). Label: dev (analytic).
- **Execution (P0).** PASS, 5 s.

## 5.10 `10_m7_remedies`: M7 remedies, dev and held-out

- **What it does.** Loads, and does not compute:
  - the Part A (dev) class × remedy table;
  - the noise floor check against √(2/π);
  - the bias-removal and p* results;
  - widen on the D2 truths;
  - the trust-mixture addendum (M1–M4, including the loss and coverage curves against the evaluation mix π);
  - the Part B confirmatory verdict table;
  - the oracle table h (EXPLORATORY);
  - the 30 Dec copy-weighting deviation, as registered against collapsed, side by side (EXPLORATORY).
- **Question.** Which remedy helps which class? Does the template correction remove absorbed bias on held-out discrepancies? Why did it fail there?
- **Inputs.** `results/summary/m7_dev_*.csv`, `m7_mix_*.csv`, `m7_partB_verdicts_dev_heldout.csv`, `m7_partB_diag_h_oracle_ref.csv`, `m7b_s4_0_collapsed.csv`.
- **Key figure.** F5.

  ![F5](../figures/F5_m7_oracle_residual.png)

- **Result.**
  - On held-out data the template-corrected residual is 0.278 against floor + 0.05 = 0.210, so the verdict is FAIL (confirmatory, final).
  - With the true θ as reference the residual would be 0.187 (EXPLORATORY), and most of the excess is in the two pixel families.

  SOURCED: `results/summary/m7_partB_verdicts_dev_heldout.csv`, `results/summary/m7_partB_diag_h_oracle_ref.csv` (via the F5 caption).
- **Execution (P3).** PASS, 3.8 s.

## 5.11 `11_m7b_theta_dependence`: θ-dependence of the template (M7b)

- **What it does.** Loads:
  - D for every profile (M7 dev and held-out, the stage-2 dev candidates, and the sealed M7b operators);
  - D × bias against the oracle gap (stage 1);
  - the contraction of the iterated template and the stage-3b Pt check;
  - the 2×2 domain × D class table;
  - the confirmatory claims C1–C6 with their 90% intervals;
  - the diagnostics (per operator, P against P̂, fallback).
- **Question.** Does the template sensitivity D predict where the one-step template fails? Does iterating θ_ref fix it, within the registered gate P = D_max⁵ × bias ≤ 0.1?
- **Inputs.** `results/summary/m7b_*.csv`.
- **Key figures.** F6, F7, F8.

  ![F6](../figures/F6_m7b_mechanism.png)

  ![F7](../figures/F7_m7b_claims.png)

  ![F8](../figures/F8_m7b_units.png)

- **Result.** C1, C2, C3, C4, C5a and C6 PASS, and C5b is UNDEFINED (empty pixel × low-D corner). For example, C3 iterated excess is 0.0087 [−0.0050, 0.0273] against ≤ 0.05, and C2 one-step excess is 0.475 [0.438, 0.565] against > 0.05 (confirmatory, final). SOURCED: `results/summary/m7b_heldout_phase2_claims.csv`.
- **Execution (P3).** PASS, 3.7 s.
