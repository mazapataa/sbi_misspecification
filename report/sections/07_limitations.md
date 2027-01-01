# 7. Deviations, difficulties and limitations

This section covers:
- **Deviations from the registered plan**: every one that was logged, with whether it affects a verdict.
- **Difficulties met during implementation**, with the commits that fixed them.
- **Limitations of the conclusions.**

Sources are CLAUDE.md (section given), the commit messages of the history shown by `git log --all` (hash given), and committed CSVs (path given).

**Labels.**
- "Affects a verdict?" is INFERRED, from comparing the deviation's timing with the registration and opening records (section 4.2–4.4).
- A verdict recorded on a sealed set is never re-scored. Where a later recomputation would have reversed it, that recomputation is EXPLORATORY.

## 7.1 Deviations

| # | Date | What changed | Why | Affects a verdict? | Source |
|---|---|---|---|---|---|
| D-1 | 24 Dec 2026 | H1 area falsifier replaced by the controlled scan M2c (P(k) = 0 below k = 0.49, fixed analysis range). The test was registered before the scan ran. | The original scan was confounded: 2k_f moved from 0.49 to 0.061 with the box, and lognormal pixel variance rose from 0.89 to 1.63. | Yes, by design: the area verdict is M2c's. The original firing is reported as confounded. | CLAUDE.md §3b; `results/summary/wp1_area_dependence.csv` |
| D-2 | 24 Dec 2026 | GoF reference distribution χ²(j − 2) replaced by a Monte Carlo null (20,000 replicates per field, N and j). | The χ² approximation is off for merged bins of 8–50 modes: drift 0.046 → 0.061 at N = 512, −4.9 s.e. at N = 64, j = 5. | No DP1 verdict depends on it. DP1 rests on γ². | CLAUDE.md §3b, §3c; `results/summary/a1_rejection.csv`, `results/summary/a1_rejection_mc.csv` |
| D-3 | 24 Dec 2026 | Peak thresholds set at quantiles of the A1 peak-height distribution, not at multiples of σ, from M2c on. | Not stated beyond the decision. | No: the σ-binned M2 results are kept as they were. | CLAUDE.md §3b |
| D-4 | 25 Dec 2026 | Training prior widened to ln A ∈ [−1, 1], n ∈ [1, 3] before M4. | The ±0.5 box was smaller than the pseudo-true shifts: \|Δ ln A\| ≈ 0.29, \|Δn\| ≈ 0.31 at amplitude ×2. | No verdict had been computed on the old box. | CLAUDE.md §3c |
| D-5 | 25 Dec 2026 | Per-NPE ±0.03 calibration test replaced by the 3-seed ensemble criterion on 5,000 fresh simulations. | The per-NPE test is noisy: its failures did not reproduce across test sets. | Changes the M3 precondition, not a hypothesis verdict. | CLAUDE.md §3c; `results/summary/npe_retest.csv`, `results/summary/npe_ensemble.csv` |
| D-6 | 26 Dec 2026 | M4b (unpaired templates) and M4c (likelihood ladder) added after DP2. | Paired templates are nearly noise-free, so `direct` is almost the truth estimator. | Adds a verdict (H2-unpaired); changes none. | CLAUDE.md §3d |
| D-7 | 27 Dec 2026 | Flag v1 dropped; flag v2 kept as a paired-only diagnostic. | v1 is unstable: hit rate 0.24, then 0.14 after seeding. | v1 has no verdict; v2's was registered before it ran. | CLAUDE.md §3d, §3e; `results/summary/m4_flag.csv` |
| D-8 | 27 Dec 2026 | θ† ± 3σ inclusion primary from M5 on, 4σ secondary. M4/M4b keep 4σ as registered. | 199 of 245 4σ exclusions had shifts under 0.1, and the method ranking was the same in every subset. | No: registered before any M5 result, and the ranking is unchanged. | CLAUDE.md §3e, §3j |
| D-9 | 28 Dec 2026 | Lognormal simulator changed: each map is normalised by its own mean. Every committed lognormal number was rerun. | The old maps had mean(ln x) = −σ²(θ)/2 exactly, a noise-free function of θ (§7.2, I-1). | Lognormal numbers changed. No H1/H2 verdict changed kind. Pre-fix numbers stay at tags `m4` and `m4b`. | CLAUDE.md §3f F1–F4, D1; `results/summary/m5fix_rerun_compare.csv` |
| D-10 | 28 Dec 2026 | MPS criterion revised post hoc: CPU–MPS ≤ seed-to-seed, instead of ≤ 0.1 σ_post. It was set before the rerun, after the first check failed. Seed-to-seed was measured on MPS only. | The 0.1 σ_post criterion tested determinism, not device bias. | Decides that the CNN runs on MPS. No hypothesis verdict depends on the device (CPU seed: same WP2 ordering). | CLAUDE.md §3f, §3j; `results/summary/m5_norm_pairs_device_pairs.csv` |
| D-11 | 28 Dec 2026 | CNN HPD68 over-coverage (pooled +0.014 against ±0.01) accepted as a conservative property; no variance inflation. | Inflation would change the estimator whose influence maps are measured. | M3 criterion for the CNN recorded as not met. H2 verdicts use per-seed posteriors. | CLAUDE.md §3c, §3f D2 |
| D-12 | 28 Dec 2026 | Whitened map-difference metric replaces the unweighted norm as the headline. | The unweighted norm (7–28 for the CNN) was dominated by directions of tiny summary variance that no template excites. | No verdict: the map difference is descriptive. | CLAUDE.md §3f D3, §3j; `results/summary/m5fix_map_difference_whitened.csv` |
| D-13 | 28 Dec 2026 | WP3 routing dropped on fields; M7 compares remedies instead. No classifier or routing policy is built for M7. | User decision after M6: routing by C1/C2 lost to always-robust. | H3 on fields and held-out data was never tested (no verdict). | CLAUDE.md §3k; `report/objectives.md` |
| D-14 | 28–29 Dec 2026 | Influence feature untestable in M6, and not tested on fields. | In the location model b̂ is a deterministic function of s², so C1 = C2 on 99.2–99.4% of datasets. The field test became redundant once routing was dropped. | H3 third feature: no verdict. | CLAUDE.md §3i, §3j |
| D-15 | 29 Dec 2026 | M7 Part A: posteriors sampled as raw flow samples projected onto the box, not by rejection. σ taken from the raw samples. | Rejection sampling stalled at 0.000% acceptance for D2 truths far outside the box (§7.2, I-5). | Part A is dev. The projection agrees with rejection to the leaked mass (< 0.2%) in every included A1/D1/O1 group. | CLAUDE.md §3k; commit 4e40f42 |
| D-16 | 29 Dec 2026 | Erratum to the Part A registration: "for \|b\| ≳ 2σ both ≈ \|b\|" is wrong for the error metric. The gain is \|b\| − 0.80σ. | Analytic (section 3.A.7), tested in `tests/test_m7.py`. | No: the registered p* and symmetry claims are unaffected. | CLAUDE.md §3k |
| D-17 | 29 Dec 2026 | Mixture addendum: the pair bootstrap was replaced by a cluster bootstrap over (cell, θ0, realisation), amended before the run. | The 25 (profile, m) pairs of one realisation share their noise. | No: amended before the run; the addendum is EXPLORATORY by registration. | CLAUDE.md §3k addendum |
| D-18 | 29 Dec 2026 | Part B analysis fixes before opening (§7.2, I-3). | Bugs found in a pre-opening review. | No: the fixes came before the sealed files were opened. | CLAUDE.md §3j; commit 2200aa6 |
| D-19 | 29 Dec 2026 | Part B decisions after opening, before any held-out run: (I-1) `map_index` for the sparse-artifact positions; (I-2) pixel families act on the final map the summary sees; H-floor implemented as written; sampling failures isolated per (profile, case) with a secondary box-projected table. | Needed to implement the opened specification. | Made after the operators were seen but before any held-out result (section 7.3, M7b blinding applies here too). | CLAUDE.md §3j; commit e86aa7f |
| D-20 | 29 Dec 2026 | Part B acceptance rule: a call counts as "outside the prior box" if < 10⁻⁴ acceptance in the first 10⁶ proposals. User decision after opening; only failure counts had been seen. | A near-zero acceptance call could run for hours without meeting sbi's zero-acceptance stop (§7.2, I-6). | Defines which calls are failures: 4 of 880 cases. It does not change what is computed for a successful call (bitwise identical, commit 82d7580). | CLAUDE.md §3j; `results/summary/m7_partB_verdicts_dev_heldout.csv` |
| D-21 | 29 Dec 2026 | Part B residual row uses a point-estimate rule with the margin interval reported. | User decision 29 Dec, before the held-out run. | The rule decides the template-corrected row (held-out FAIL with interval [+0.048, +0.164], so the interval agrees). | CLAUDE.md §3k; `docs/M7_protocol_DRAFT.md` §4.4 |
| D-22 | 30 Dec 2026 (found in M7b stage 4) | Copy weighting: the M7 remedy rows (residual, p*, mixture) counted each amplitude-free pixel family 5 times (the same observations with independent templates). `dedupe_amplitude_free` was applied only to the H1/H2/CNN tables. | An oversight in `scripts/m7_partB_verdicts.py` at 2200aa6. | **The recorded verdicts stand.** Collapsed (EXPLORATORY): residual 0.221 against 0.210, still FAIL; p* 28 of 30, still FAIL; mixture max \|coverage error\| 0.0168, **which would PASS**. | CLAUDE.md §3k deviation note; `results/summary/m7b_s4_0_collapsed.csv` |
| D-23 | 30 Dec 2026 | M7b units classified at the profile × summary × field (× strength × N) level, not per profile. | D depends on the summary: pixel_window has D = 0.003 in PS and 0.13 in ℓ1. | Part of the registration (§3m), made before opening. | CLAUDE.md §3l stage 2 |
| D-24 | 30 Dec 2026 | T = 5 corrections fixed by the technical lead from dev (engineering choice). | Stage 3b: more iterations made Pt worse (0.207 at T = 5, 0.255 at T = 20). | Registered before opening. | CLAUDE.md §3m; `results/summary/m7b_s3b_pt_T20.csv` |
| D-25 | 30 Dec 2026 | M7b implementation notes (user-accepted before opening), summarised below the table. | Needed to turn the registration into code. | Registered before opening. The C1 note on intervals is in §7.3. | CLAUDE.md §3m |

**D-25, the M7b implementation notes:**
- the unit median bias is taken over population groups only;
- units without a population group get no P and enter no claim;
- the floor is the median over the five θ0 of the matched-A1 `none` norm;
- cluster bootstrap B = 1000 at 90%;
- C5 is reported in two parts;
- posteriors are box-projected, with no rejection sampling, so the failure cache and the 10⁻⁴ rule cannot trigger;
- template seeds use tag 9000 + g.

**Post-fix M5 seed roles.** The first M5 run (commit 32515d8) had 3 CPU seeds as primary and 3 MPS seeds as supplementary. After m5-fix, MPS is primary and one CPU seed is the cross-check (CLAUDE.md §3f). This follows from D-10.

## 7.2 Difficulties during implementation

Each difficulty is given as symptom, root cause (SOURCED where the record states it, INFERRED where it is marked so there), fix and commit.

**I-1. Lognormal simulator artifact.**
- *Symptom.* The CNN posteriors were far too narrow (s.d. ≈ 0.024), and CPU–MPS and seed-to-seed differences were large (0.43–0.66 σ_post).
- *Root cause.* exp(g − σ²(θ)/2) with the k = 0 Gaussian mode set to zero gives mean(ln x) = −σ²(θ)/2 **exactly** in every map: s.d. across maps 3.1 × 10⁻⁸, a noise-free function of θ that the CNN could read.
- *Fix.* Each map is normalised by its own mean; everything was rerun on normalised maps (D-9).
- *Commits.* 77e60d2 (F1/F2), ee9f446 (F3/F5), 20b3ad5 (F4), 82f7e4c (D1–D3); merged in 99b0e03.
- *Source.* CLAUDE.md §3f.

**I-2. MPS versus CPU differences in the CNN.**
- *Symptom.* The plan criterion failed: mean shift 0.30 σ_post, HPD68 difference 0.044 (`results/summary/m5_mps_check.csv`).
- *Root cause.* INFERRED in the record: network-to-network variability (same device, different seed) is as large as the device difference. Before the fix both were inflated by I-1. After it: CPU–MPS 0.294 against seed-to-seed 0.293–0.362.
- *Fix.* Criterion revised (D-10).
- *Commits.* 32515d8 (first check), 20b3ad5 (rerun).
- *Source.* CLAUDE.md §3f; `results/summary/m5_norm_pairs_device_pairs.csv`, `results/summary/m5_norm_pairs_seeds_mps.csv`.

**I-3. NaN propagation and the other pre-opening fixes.**
- *Symptom.* Found in the pre-opening review of the Part B pipeline:
  - raw non-finite inputs could be silently dropped or averaged;
  - a NaN statistic could be read as a number;
  - the amplitude-free pixel families produced identical copies per amplitude;
  - no guard checked that the held-out hook actually ran.
- *Fix.*
  - raw non-finite values are propagated and counted;
  - NaN means UNDEFINED in a verdict;
  - `dedupe_amplitude_free` on the H1/H2/CNN tables;
  - a hook sentinel;
  - warning capture.
- *Commit.* 2200aa6.
- *Follow-up.* The dedupe did not reach the remedy rows (D-22).
- *Source.* CLAUDE.md §3j; commit message 2200aa6.

**I-4. Tests with all-NaN slices.**
- *Record.* The commit that isolates sampling failures also adds "All-NaN filter on two tests". The record gives no further symptom.
- *Fix.* The filter.
- *Commit.* e86aa7f.
- *Source.* Commit message.

**I-5. Rejection sampling stalls outside the prior box (M7 Part A).**
- *Symptom.* Acceptance of 0.000% for D2 truths far outside the training box.
- *Root cause.* The flow's posterior mass lies outside the box, and sbi's rejection sampler keeps only samples inside it.
- *Fix.* Projection onto the box (D-15).
- *Commit.* 4e40f42.
- *Side problem (CLAUDE.md §3k).* The first Part A launch was killed and its four orphaned workers were stopped by PID. The rerun reproduced from scratch.

**I-6. Repeated rejection failures in Part B, and the exact cache.**
- *Symptom.* The first full Part B run would have taken 9 h or more:
  - each failing sbi rejection call took about 7 min before raising LowAcceptanceError;
  - pixel_window failed at every m in the Gaussian PS cells;
  - the amplitude-free copies repeated identical failing calls.
- *Fix.* Aborted after H1 and 6 of 8 H2 cells, outputs kept unread. Technical-lead option C: an exact cache of failed calls, keyed by the SHA-256 of the inputs plus member parameters, seed, sample count and batch. What counts as a failure was unchanged.
- *Commit.* bc366a9.
- *Source.* CLAUDE.md §3k, first abort (29 Dec 2026, 23:46:55Z).

**I-7. Near-zero-acceptance stall, and the 10⁻⁴ rule.**
- *Symptom.* In the second full run, the Gaussian N = 64 PS cell ran for over 80 min with no log line.
- *Root cause.* INFERRED in the record: acceptance too low to finish but above zero, so sbi's zero-acceptance stop never fired. The case was not identified.
- *Fix.* Aborted with outputs kept unread, then the acceptance rule (D-20), implemented as a counting wrapper. Passing calls stay bitwise identical, and the wrapper is tested at 10⁻⁵, 10⁻³ and 0.
- *Commit.* 82d7580.
- *Outcome.* The Gaussian N = 64 θ0 #1 case accepted 1, 6 and 17 samples in the first 10⁶ proposals.
- *Source.* CLAUDE.md §3k, second abort (30 Dec 2026, 01:53:21Z).

**I-8. Amplitude-free copies.**
- *Symptom.* pixel_window and sparse_artifacts do not depend on the amplitude m, so each appears 5 times per condition.
- *Effects.*
  - In Part B this multiplied failing calls (I-6);
  - it was deduplicated in H1/H2/CNN (I-3);
  - it was left in the remedy rows (D-22).
- *Resolution.* In M7b none of the four operators is amplitude-free, so no collapse was needed (CLAUDE.md §3m).
- *Recomputation.* EXPLORATORY: `scripts/diagnostics/m7b_s4_collapse_copies.py`, in commit 04d6714 (item 0), and the deviation note in abb88c8.

**I-9. The `m7b` branch/tag name clash.**
- *Symptom.* `git rev-parse m7b` prints `warning: refname 'm7b' is ambiguous.`
- *Root cause.* A branch `m7b` (45339da, the last M7b commit) and an annotated tag `m7b` (pointing to the merge 2b81d86) have the same name. Both exist locally and on origin (`git ls-remote origin`: `refs/heads/m7b`, `refs/tags/m7b`).
- *Fix.* None is recorded in a commit. Refer to them as `refs/tags/m7b` and `refs/heads/m7b`. Earlier tags did not clash because their branches had different names (e.g. `m6-wp3` against tag `m6`).
- *Source.* The git refs themselves (INFERRED from them).

**Other difficulties from the record** (not in the brief):

**I-10. Unreachable estimator-(a) reference.**
- *Symptom.* arXiv:2611.33282 could not be retrieved on 27 Dec 2026.
- *Effect.* The θ-independent-covariance condition was derived here instead, then tested in M4c.
- *Resolved.* The technical lead verified the reference in M8 P3b (`report/references_verified.csv`).
- *Source.* CLAUDE.md §3e.

**I-11. Pre-fix file-name mismatch in notebook 08.**
- *Symptom.* The notebook silently skipped a table.
- *Root cause.* It looked for `m5_mps_vs_cpu_converged.csv`, while `scripts/train_cnn.py` writes `m5_pairs_mps_vs_cpu_converged.csv`.
- *Fix.* Commit 1b74a04 (M8 P3b).
- *Source.* section 5.8.

## 7.3 Limitations of the conclusions

**Scope of the model.**
- **Toy model (INFERRED).** Every result is on a two-parameter (ln A, n) power-law random field, Gaussian or per-map normalised lognormal, on a periodic 2-D grid of N ≤ 512 pixels (CLAUDE.md §2, §3a).
  - There is no mask, noise model, redshift evolution, tomography or real survey systematic. Poisson catalogs were implemented but not used in any claim (`report/objectives.md`, untested item 6).
  - The discrepancies are synthetic operators chosen to mimic baryon-like suppression, pixel effects and artifacts. Whether real simulator differences have the same geometry (absorbed versus detectable) or the same θ-dependence (D) is untested (SPECULATIVE).
- **Two parameters.** The tangent space is two-dimensional. With more parameters, more of a discrepancy can be absorbed, so γ² could be smaller still (INFERRED from T6, section 3.2), and D_max is a maximum over more directions. Neither was tested.

**WP1 / H1.**
- **Bootstrap intervals under-cover** at 86–88%. The switch to ≥ 20 independent simulation batches (PLAN l.81) was never made (CLAUDE.md §3b; `report/objectives.md`, item 1). The margins to 130 are large, with largest upper limits 4.39 dev and 22.4 held-out (`results/summary/m7_partB_verdicts_dev_heldout.csv`), so the Branch A verdict is robust to this (INFERRED). The tenfold clause is not: its held-out interval [5.35, 11.4] crosses 10, and its verdict rests on the point estimate 7.79 (same file).
- **Dimension caveat.** The 130 requirement was derived for an 18-dof χ² test. Higher-dimensional summaries need a larger λ, which makes Branch A more conservative, not less (CLAUDE.md §3b).
- **Learned summary at N = 64 only.** The CNN DP1 conditional was not run at N > 64, and the optional 128² training was not done (CLAUDE.md §3f F4).

**WP2 / H2.**
- **Paired templates only.** The accuracy pass holds only for paired templates. Unpaired, every method sits on the 1/(\|b\|_σ√K) floor (`results/summary/m4b_median_error.csv`). In practice, pairing needs two simulators that accept the same random numbers, which real codes may not (SPECULATIVE).
- **Negative control not judged.** The rule "\|b̂\| ≤ 0.05" for the A1 template was never judged: the paired version is trivially 0 (`report/objectives.md`, item 2).
- **Attribution untested as a claim.** The claimed distinct value of the influence map (attribution by scale band) has no registered test (`report/objectives.md`, item 5).

**WP3 / H3.**
- **Location model only.** Classification was tested only on the analytic location model. H3 on fields and held-out data was not run (D-13).
- **Third feature untested.** The influence feature was untestable (D-14).

**M7.**
- **Pooled floor.** The template-corrected row compares residuals with one pooled floor, 0.160. The cell-matched floors differ: the median matched-A1 floor is 0.287 in lognormal PS cells, against 0.13–0.18 elsewhere (EXPLORATORY, `results/summary/m7_partB_diag_g_residual_pstar.csv`, `cell_floor_median`). A cell-matched rule was adopted for M7b (CLAUDE.md §3m). The M7 verdict stands as registered.
- **Copy weighting.** See D-22: the recorded mixture FAIL would be a PASS with the copies collapsed (EXPLORATORY).
- **Post hoc diagnosis.** The oracle diagnosis (residual 0.278 → 0.187 with θ_ref = true θ; `results/summary/m7_partB_diag_h_oracle_ref.csv`) is post hoc and uses the true θ. It motivated M7b but is not a remedy.

**M7b.**
- **The analyst was not blind to the held-out operators.** The operators were designed, written and sealed by the same team that wrote the registration, on the same day (commit 04d6714; CLAUDE.md §3m). The seal guarantees that neither the operators nor the rules were changed after opening. It does not guarantee that the operators were chosen without expectations about where they would fall in the 2×2 (INFERRED).
- **Empty pixel × low corner, a design error.**
  - All 12 low-D pixel units are HPb PS units. Of their 60 groups, 58 fall outside the 3σ inclusion box and 2 lie above 10σ. None enters the population, so none has a P (`results/summary/m7b_heldout_phase1.csv`, columns `n_inc3`, `n_pop`, `n_above10`).
  - The HPb strengths gave biases too large for the registered population [0.5, 10]σ. This was not checked before sealing (INFERRED).
  - Consequences:
    - C5b is UNDEFINED.
    - **C1 and C6 rest on k-space units only** (19 k-space low-D units with a P; same file).
    - The claim that low D implies a working one-step correction is shown for k-space operators only.
- **C4 rests on one operator.** HPm 0.066 carries it; HKm alone gives 0.035, below the bar (EXPLORATORY, `results/summary/m7b_diag_a_operator.csv`).
- **Intervals that cross their bars** (point estimate decides, as registered; `results/summary/m7b_heldout_phase2_claims.csv`):
  - C4 (0.0642, interval [0.0485, 0.1149] against > 0.05);
  - C5a (0.0056, interval [0.0039, 0.0732] against ≤ 0.05).
  
  A rule on the interval would have left both undecided (INFERRED).
- **D is local.**
  - D is a linear sensitivity at a reference θ, maximised over the five θ0. For Pt-like operators D varies widely across θ0: 0.49–0.79 at factor 1 (CLAUDE.md §3l stage 2, `results/summary/m7b_s2b_D_dev_by_theta.csv`).
  - The iteration can converge to a fixed point that is not θ_true: Pt lognormal drifts from 0.207 at 5 corrections to 0.255 at 20 (`results/summary/m7b_s3b_pt_T20.csv`).
  - D_max^t × bias did not predict the outcome at large t (7 of 13 Pt cells fail although the predictor says success; CLAUDE.md §3l stage 3b).
  - The gate P ≤ 0.1 was tuned on dev for T = 5 only.
- **Calibration is not restored at high D.** Even where the iterated template restores the point estimate (C3 0.0087), the equal-weight mixture's max \|coverage error\| in high-D units is 0.1046 [0.0992, 0.1132] (reported, not judged; `results/summary/m7b_heldout_phase2_claims.csv`). The remedy corrects the mean, not the posterior shape.
- **Percentile intervals of a norm are biased upward near zero.** The resampled group-mean norm has a positive bias, so the C1 interval [0.0012, 0.0202] excludes its own point estimate 0.0003 (same file; CLAUDE.md §3m record note; section 3.7). Near-zero excesses and their intervals should be read with this in mind.
- **Gate found on dev.** The observable gate P̂ agrees with P in every unit (EXPLORATORY, `results/summary/m7b_diag_b_units.csv`), but mostly because D_max⁵ spans orders of magnitude (CLAUDE.md §3m interpretation, INFERRED). Its group-level split is weak.

**Extreme-bias failure (> 10σ).**
- **What is established.**
  - Above 10σ the oracle-corrected residual stays above the cell floor in some conditions. HPb PS at s = 1 gives 0.379 and 0.460 against floors of 0.195 and 0.341 (`results/summary/m7b_heldout_phase2_above10.csv`).
  - In M7 Part B, pixel_window PS ≥ 5σ keeps an oracle excess (CLAUDE.md §3l stage 2a).
  - The excess does not shrink with K: K1/K5 excess ratio 0.96–1.22, against √5 = 2.24 for template noise (`results/summary/m7b_s2a_K_extreme.csv`).
  - It is not tied to the box edge: oracle means are 8–15σ from the edge (`results/summary/m7b_s3c_edge.csv`).
- **What is not.** The remaining candidate, NPE error at the corrected input, is INFERRED and untested. The projected mass was not stored for M7 (CLAUDE.md §3k diagnostic c).
- **How little data.** The evidence rests on very few conditions: 11 groups in 6 units above 10σ in M7b (`results/summary/m7b_heldout_phase2_above10.csv`), and 10 pixel_window PS groups at ≥ 5σ in M7 Part B, all at one θ0 (CLAUDE.md §3l stage 3c).

**Unfinished PLAN items** (from `report/objectives.md`, "Objectives in PLAN.md that no claim tests"; still open at f8f5071):
1. WP1 interval switch to ≥ 20 independent batches.
2. Negative control at \|b̂\| ≤ 0.05.
3. CNN at 128².
4. The original M7 plan (routing on fields, MMD domain alignment, robust-NPE baseline, H3 on held-out data, notebook 07). Superseded, not done.
5. A registered claim for the scale-band decomposition; no multi-channel data.
6. Poisson-catalog and multi-channel testbeds.
7. A separate report of the parameter-degenerate tilt T1 as the expected-failure control.
8. SBC and TARP computed (notebook 04) but not used as criteria.
9. `scripts/make_summary.py` as a pass/fail collector and `notebooks/08_decisions`, which are M8 deliverables.
