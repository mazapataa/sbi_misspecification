# 4. Methods: the protocol behind the results

This section describes how the results were produced and guarded: pre-registration, sealed held-out sets, final verdicts, the statistics and the engineering checks. The formulas are in section 3.

Everything below is SOURCED from CLAUDE.md (section given), from the git history of `main` (commit hash and date, `git log`), or from the committed files named. Where a step did not go as planned, the deviation is listed in §4.8.

## 4.1 Thresholds fixed before any result

- **Where they live.** Every hypothesis threshold is in `configs/thresholds.yaml`, added in the M0 commit `b5b1983` (23 Dec 2026):
  - b_tol = 0.3;
  - γ²_req = 130 (β = 0.5) and 280 (β = 0.9);
  - H2 pass ≤ 0.25, fail > 0.5;
  - H3 balanced accuracy ≥ 0.8;
  - chance recall 0.25;
  - coverage tolerance 0.03.
- **Rule** (CLAUDE.md §5, rule 5). A threshold is not changed after results are seen. Implementation-test tolerances in `tests/` are not hypothesis thresholds; each is pinned to an analytic or pilot value, with the source in a comment.

## 4.2 Pre-registration before runs

Each confirmatory design was written into CLAUDE.md and committed **before** the run that tests it. Predictions that can fail are labelled INFERRED in the registration text itself.

| Milestone | What was registered | Commit (date) | Where |
|---|---|---|---|
| M2c | Corrected area test: fields with P(k) = 0 below k = 0.49, the factor-2 rule | recorded 24 Dec 2026, before the scan ran | §3b |
| M4 / M4b | Inclusion rule θ† ± 4σ; unpaired floor 1/(\|b\|_σ√K); flag v2 rule; estimator (a) under non-Gaussianity | 25–26 Dec 2026 | §3c, §3d |
| M4c | Likelihood ladder L0–L2-merged and its reading | 27 Dec 2026 | §3e |
| M5 | 3σ inclusion primary from M5 on, registered before any M5 result | 27 Dec 2026 | §3e |
| M6 (WP3) | Design, classifiers and the DP3 rule | `d80febc` (28 Dec 2026 19:48 −0600) | §3h |
| M7 Part A | Remedy-comparison design, predictions P1–P4 | `a919666` (28 Dec 2026 23:49 −0600) | §3k |
| M7 §4.4 | Confirmatory held-out rows, including the p = 0.5 mixture row | `7416199` (29 Dec 2026 09:53 −0600) | `docs/M7_protocol_DRAFT.md` §4.4 |
| M7 mixture | Addendum M1–M4 (EXPLORATORY but pre-registered); cluster bootstrap amended before the run | 29 Dec 2026 | §3k addendum |
| M7b | 2×2 design by measured D; claims C1–C6; gate P ≤ 0.1; bias ≤ 10σ | `04d6714` (30 Dec 2026 19:27 −0600) | §3m |

**Disclosure** (SOURCED, CLAUDE.md §3h). A smoke run of `run_wp3.py` was executed once before §3h was written. Its output was deleted unread.

## 4.3 Sealed held-out files

**What was sealed.**
- The M7 held-out discrepancy family: `configs/heldout.yaml` (k-space) and `configs/heldout_pixel.yaml` (pixel space).
- The M7b held-out operators: `configs/m7b_heldout.yaml`.
- Their SHA-256 hashes are committed next to them:

| File | SHA-256 (`configs/heldout.sha256`, `configs/m7b_heldout.sha256`) | Added | Opened |
|---|---|---|---|
| `configs/heldout.yaml` | `658f1e99a8a76e9dbf5598f2732dbd722fb416abd6efee5dcf24b4d37328db1f` | `b5b1983`, 23 Dec 2026 | 2026-12-29T17:08:22Z at HEAD `2200aa6` (§3k) |
| `configs/heldout_pixel.yaml` | `79def62f3322f4765c8e1fa6a1ea7e299673d24a93548bbc51aa3f0ef6cefe59` | `b5b1983`, 23 Dec 2026 | same opening |
| `configs/m7b_heldout.yaml` | `582ef0280fef165e762a2a130e3a58cc9b39d2bc3d3b1ff60021187247b2d17c` | `04d6714`, 30 Dec 2026 | 2026-12-31T01:59:36Z at HEAD `2bde268` (§3m) |

**Rules** (CLAUDE.md §5, rule 6).
- Development code does not load the sealed files.
- Tests may hash them but do not parse them (`tests/test_heldout.py`, `tests/test_m7b_heldout.py`).
- Each driver parses a sealed file only after a seal check: hash match, plus the opening line present in CLAUDE.md for M7b (§3m, implementation notes).
- The seal check was logged at each opening (§3k, §3m).
- The M7b operator parameters that depend on data (HPm's μ0, σ0) were computed from base maps only, before any operator was run (§3m).

## 4.4 Two-phase opening (M7b) and final verdicts

**M7b opened in two committed phases (§3m).**
1. **Phase 1.** D_max was computed for every unit, and each unit's class (low ≤ 0.03, high ≥ 0.1, middle otherwise) and gate value P were committed **before any residual was computed**. Commit `daf6ae5` (30 Dec 2026 20:02 −0600); table `results/summary/m7b_heldout_phase1.csv`.
2. **Phase 2.** The evaluation ran. The driver refused to start unless the phase-1 table was tracked and unchanged since its commit. Record commit `7a6530f` (30 Dec 2026 20:30 −0600); tables `results/summary/m7b_heldout_phase2_*.csv`.

**Dry run.** The driver was first run end to end on the DEV operators (`results/summary/m7b_dev_phase*.csv`) as a code check. Those numbers are labelled dev, because the rules were tuned on those operators (§3m).

**Final verdicts.**
- The verdicts of M7 Part B (`results/summary/m7_partB_verdicts_dev_heldout.csv`, written by `scripts/m7_partB_verdicts.py`) and of M7b (`results/summary/m7b_heldout_phase2_claims.csv`) are final.
- For the registered rules, the point estimate decides; intervals are reported beside it (§3k, §3m).
- Everything computed after an opening is labelled EXPLORATORY in its CSV's `label` column and never re-scores a verdict:
  - the M7 Part B diagnostics a–h (`results/summary/m7_partB_diag_*.csv`);
  - the M7b diagnostics (`results/summary/m7b_diag_*.csv`);
  - the 30 Dec copy-weighting recomputation (`results/summary/m7b_s4_0_collapsed.csv`).

**Aborted runs** (§3k). The first two full M7 Part B runs were stopped by PID after sampling stalled. Their outputs were kept **unread** in `results/m7partB_aborted*/`. The rules added before the restart (an exact cache of failed calls; the 10⁻⁴ acceptance rule) change only how a failure is detected, not what counts as a failure (§3j).

## 4.5 Development versus held-out separation

- **Tuning on development data.** All design choices were tuned on the development simulator and its discrepancy profiles (S1–S5, T1, O1; the stage-2 candidates Kb, Ks, Pc, Pt for M7b):
  - thresholds of the M7b classes;
  - T = 5 corrections;
  - the gate P ≤ 0.1;
  - inclusion rules;
  - priors;
  - summary choices.
- **Held-out families.** They were used only at evaluation milestones marked "uses held-out" (CLAUDE.md §5, rule 6):
  - M7 Part B (H-osc, H-lowk, H-floor, pixel_window, sparse_artifacts);
  - M7b (HKt, HKm, HPb, HPm).
- **Frozen networks.** The held-out evaluations used the NPEs and CNNs trained on the development simulator, unchanged (§3k Part B: `src/` identical to `m7-dev`).
- **Dev and held-out values side by side.** Both are reported in one table (`results/summary/m7_partB_verdicts_dev_heldout.csv`).

## 4.6 Statistics (formulas in section 3.7)

- **Cluster bootstrap.** Resampling units are chosen so that correlated observations move together:
  - M7 mixture: clusters (cell, θ0, realisation), 1,600 clusters stratified by cell, B = 2000, 95% percentile (§3k addendum; `scripts/make_m7_mixture_summary.py`);
  - M7b: the 40 realisations of each (unit, θ0) group, resampled with the matched A1 copy, B = 1000, 90% percentile (§3m; `scripts/run_m7b_heldout.py:summarize`).
- **Case bootstraps and scenario bootstraps** (95%) were used elsewhere:
  - WP2 cases (`msbi.wp2.median_error_table`);
  - M7 Part A observations (`msbi.m7.case_bootstrap`);
  - M6 scenarios (`msbi.regimes.bootstrap_mean`, B = 2000). M6 used this instead of Wilson intervals, which treat correlated datasets as independent (§3i).
- **Known limitation: WP1 intervals.** The WP1 bootstrap intervals (B = 300, `configs/wp1_lognormal.yaml`) cover 86–88% rather than 95% against the analytic Gaussian-PS values. The planned switch to ≥ 20 independent simulation batches was not made (§3b; `report/objectives.md`, untested item 1).
- **Known limitation: percentile intervals near zero.** The percentile intervals of group-mean norms are biased upward near zero, which is why the M7b C1 interval excludes its own point estimate (§3m record note; section 3.7, T29).
- **Inclusion rules** (registered). A group enters only if θ† ± kσ lies inside the training prior: k = 4 for M4/M4b, k = 3 from M5 on (§3c, §3e). Excluded groups are counted and reported, never dropped silently.
- **Sampling failures** (M7 Part B). These are isolated per (profile, case), counted, excluded from the primary statistics, and shown in a secondary box-projected table (`results/summary/m7_partB_secondary_failed_cases.csv`). There were 4 of 880 cases (`results/summary/m7_partB_verdicts_dev_heldout.csv`).
- **NaN.** A statistic that cannot be computed is reported as NaN or UNDEFINED, never as a number. Examples: γ² when \|b\| < 10⁻¹²; M7b C5b, whose corner is empty (§2, §3m).

## 4.7 Engineering checks: tests, seeds, pairing, reproducibility

- **Test suite.** `tests/` has 26 test files and **390 tests**, all passing (`pytest -q` output: "390 passed"). `tests/`, `src/` and `configs/` are identical between `main` (`2b81d86`) and the current `m8` head (`git diff --stat main -- tests src configs` is empty), so the count at `main` is the same. What the tests cover:
  - the analytic pilot facts of CLAUDE.md §3 (γ² values, the residual identity, A1 → b = 0 and λ = 0);
  - the sampling laws;
  - the geometry estimators;
  - the influence estimators;
  - calibration code;
  - the WP3 model;
  - the M7/M7b remedies (including the gain |b| − √(2/π) erratum, `tests/test_m7.py`);
  - seal checks on the held-out files.

  CLAUDE.md §5, rule 3 requires the suite to pass before each commit.
- **Seeds** (CLAUDE.md §4).
  - Always `numpy.random.default_rng(seed)`, never global numpy state; `torch.manual_seed(seed)` for networks.
  - Simulation seeds are lists such as `[seed, N, tag, batch]` (`msbi.m7.summaries_at`).
  - Posterior sampling is seeded, so reruns reproduce to all decimals (§3d). The M7 mixture run regenerated the Part A posterior samples bit for bit, max \|mean difference\| 2.4–7.2 × 10⁻⁷ (§3k addendum).
- **Pairing (common random numbers).**
  - Simulation seeds do not depend on the discrepancy profile. Base and alternative simulations with the same `tag` and θ therefore share their white noise: they are paired (`msbi.fields.white_noise_ft`, `msbi.m7.summaries_at`).
  - This pairing is used for J (central differences), for Δ, for the paired templates (`msbi.influence.template`, `msbi.m7.paired_template`), and for the matched A1 copies of every D1 observation in M7 and M7b.
  - Template seeds are disjoint from observation seeds (§3k: "common seeds, independent of the observation's seeds"; M7b template tag 9000 + g, §3m).
- **Precision and devices.**
  - float64 for analytic and geometry code, float32 for network training.
  - CPU everywhere, except the CNN stage on MPS under the revised device criterion (§4, §3f D2).
- **Run records.** Every run directory holds:
  - `config.yaml`;
  - `meta.json` (git commit, seed, package versions, device, wall time);
  - its tables or arrays;
  - a `run_id` of the form `<experiment>-<config hash>-s<seed>`.

  A run is skipped if its `meta.json` exists (CLAUDE.md §4). Only small summary CSVs in `results/summary/` are committed (§5, rule 9).
- **Environment.** Python 3.14 with the pins of `requirements-lock-macos-arm64.txt`, in the project `.venv` and in the conda env `msbi` (CLAUDE.md §7).

## 4.8 Recorded deviations

CLAUDE.md §3j keeps the list. The confirmatory record names each deviation beside the result it affects (section 6):
- the lognormal simulator fix and full rerun (§3f);
- the post hoc revision of the MPS criterion, set before the rerun (§3f);
- the 3σ inclusion rule from M5 on (§3e);
- the whitened map-difference metric (§3f D3);
- the influence feature untestable in M6 and not tested on fields (§3i, §3j);
- the Part B analysis fixes and decisions made after opening but before any held-out run (§3j);
- the M7 Part A box projection of posteriors (§3k);
- the M7 remedy rows' counting of amplitude-free copies (§3k, deviation of 30 Dec 2026).
