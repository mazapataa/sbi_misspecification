# M8 P0: inventory

Branch `m8` from `main` at 2b81d86 (31 Dec 2026). Read-only inventory: nothing in `src/`, `configs/`, `results/`, `scripts/` (outside `scripts/report/`), the sealed files or CLAUDE.md §3 was changed.
Labels: **SOURCED** (from a committed file, cited by path), **INFERRED** (reasoning or arithmetic shown), **SPECULATIVE**.

## 1. Notebooks

**Purpose** is taken from each notebook's own opening text. **Inputs** are the files it reads, found by reading its `.py` twin. **Figures** were counted in the executed copy (see §2). SOURCED unless marked otherwise.

| Notebook | Purpose (from its text) | Inputs (results it loads) | Figures | Milestone |
|---|---|---|---|---|
| `00_overview` | Gives the project on one page: the absorbed/detectable split with one diagram, a map of the notebooks, and how to load results. | `results/bench/bench.json` | 1: absorbed vs detectable discrepancy diagram | M0 |
| `01_testbeds` | Shows the Gaussian-field testbed: fields, spectra, discrepancy profiles and the gamma-likelihood check, all computed inline. | none (inline computation with `msbi`) | 6: field maps; mean P̂_b against the lattice mean with z-scores; gamma histograms per bin; discrepancy profiles δ ln P(k); γ² against L; S5 absorbed/detectable split | M1 |
| `02_wp1_geometry_analytic` | Covers WP1 analytic geometry on the fixed-pixel grids (γ², γ²_M, the GoF rule, the A1 rejection check), computed inline. | `results/summary/a1_rejection.csv` | 2: γ² against N per profile; A1 rejection rate against scale cut j (4 panels) | M2 |
| `03_wp1_geometry_simulated` | Covers WP1 geometry by simulation on Gaussian and lognormal fields with three summaries; it loads the `run_wp1.py` runs and does not simulate. | runs `results/wp1`, `results/wp1c`, `results/wp1pq` (via `evidence.load_wp1`, `io.load_run`); `results/summary/a1_rejection_mc.csv`, `wp1_dp1_mc.csv`, `wp1c_dp1_mc.csv`, `wp1_power_at_tolerance.csv` | 4: γ² grid (physical scan); γ²_M grid; γ² grid (controlled scan M2c); area-decomposition ratio against N | M2, M2c, M3 close-out (DP1 evidence) |
| `04_npe_calibration` | Covers NPE calibration (M3); it loads the `train_npe.py` runs and does not train. | runs `results/wp2npe`, `results/wp2npe2`; `results/summary/npe_retest.csv`, `npe_retest_5000.csv`, `npe_ensemble.csv` | 2: HPD coverage curves per configuration and seed; SBC rank histograms | M3 |
| `05_wp2_influence` | Compares amortized influence maps with the information-matched baselines (M4, DP2 evidence), loading the `run_wp2.py` runs. | runs `results/wp2inf` (via `wp2.load_m4`, `io.load_run`); `results/summary/m4_estimator_a_convergence.csv`, `npe_ensemble.csv` | 1: median relative error against K per method | M4 (DP2) |
| `06_wp2_unpaired_m4b` | Covers M4b, the information-matched setting that M4 did not test (unpaired templates, flag v2, estimator (a) under non-Gaussianity, the S5 control). | runs `results/wp2inf` (paired and unpaired); `results/summary/m4b_median_error.csv`, `m4b_error_by_b_bin_unpaired.csv`, `m4b_a1_noise_floor.csv`, `m4b_flag_v2.csv`, `m4_flag.csv`, `m4b_nongaussian_scan.csv`, `m4b_exact_control_S5.csv`, `m4b_exact_control_S5_amplitude.csv`, `wp1_power_cells_diagnostic.csv`, `m4b_inclusion_3sigma_vs_4sigma.csv`, `m4b_sensitivity_3sigma.csv`, `npe_patience_old.csv`, `npe_patience_new.csv`, `npe_patience_ensemble_check.csv` | 2: unpaired error by \|b\| bin against the floor 1/(\|b\|√K) (3 panels); (a) − (b) against σ_G² | M4b |
| `07_m4c_ladder` | Covers M4c, a likelihood ladder for estimator (a). | `results/summary/m4c_ladder.csv` | 0 (tables only) | M4c |
| `08_m5_cnn` | Covers M5, the CNN summary: device check, coverage, DP1 conditional, WP2 on the CNN, and Gaussianity. | runs `results/wp2cnn`, `results/wp2cnninf`, `results/wp2inf`; `results/summary/m5_mps_check.csv`, `m5_mps_vs_cpu_converged.csv` (optional; the file does not exist, so that branch is skipped), `m5_cnn_coverage_{cpu,mps}.csv`, `m5_cnn_gamma2_*.csv`, `m5_gaussianity.csv`, `m4b_nongaussian_scan.csv` | 0 (tables only) | M5 (**pre-fix**, see note) |
| `09_wp3_location_model` | Covers M6, WP3 on the location model (analytic grid); it stops at DP3 without choosing the branch. | run `results/wp3` (latest); `results/summary/m6_classifier_summary.csv`, `m6_confusion_detectable.csv`, `m6_recall_bootstrap.csv`, `m6_routing.csv`, `m6_routing_by_regime.csv`, `m6_mixtures_labels.csv`, `m6_mixtures_outcomes.csv` | 1: confusion matrices per classifier (4 panels) | M6 (DP3) |

**Notes.**
- **Notebook 08 shows the pre-fix M5.** INFERRED from the file and its history. Its last commit is 32515d8 (26 Dec), before m5-fix. It reads `m5_cnn_*`, not `m5_norm_*`, and its text says "CPU runs are therefore primary" and "the CNN posterior is 5–10× tighter". CLAUDE.md §3f replaced both (F4 and D2: normalized maps, MPS primary, posterior s.d. 0.085–0.089). So the notebook does not show the committed M5 record (`m5_norm_*`, `m5fix_wp2_cnn_*`). It also runs `wp2.load_m4` on `results/wp2cnninf`. Whether those run directories hold pre-fix or post-fix CNN runs was not checked (`results/` is not committed).
- **Notebooks 03, 05 and 06 predate the D1 rerun.** Their last commits are 82f7e4c, 32515d8 and d4f29b5. They load run directories and CSVs that D1 regenerated on normalized maps, so what they show is the current data. Some of their hard-coded markdown numbers may be the pre-fix values. INFERRED; the markdown was not checked number by number.
- **M7 and M7b have no notebook.** PLAN.md l.204 plans `notebooks/07_wp3_fields_and_heldout`, and docs/M7_protocol_DRAFT.md §5 item 7 plans `10_wp3_fields_and_heldout`. Neither exists, and 07 was taken by M4c. The M7/M7b record lives in CLAUDE.md §3k–§3m and `results/summary/m7*_*.csv`.
- **`08_decisions` is planned but missing.** PLAN.md l.209 plans it under M8, and it does not exist yet.

## 2. Execution check

Command, per notebook: `jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=1800 --output /tmp/<name>.ipynb notebooks/<name>.ipynb`. The committed notebooks were not overwritten. It ran on 31 Dec 2026 on the Apple M5 with the notebooks' own kernel `msbi`, which points to `/Users/.../miniforge3/envs/msbi/bin/python` (Python 3.14). The wall time is nbconvert's total per notebook, as measured by the driver shell script.

| Notebook | Result | Run time | First error line | stderr |
|---|---|---|---|---|
| 00_overview | PASS | 6 s | – | – |
| 01_testbeds | PASS | 4 s | – | – |
| 02_wp1_geometry_analytic | PASS | 12 s | – | – |
| 03_wp1_geometry_simulated | PASS | 4 s | – | – |
| 04_npe_calibration | PASS | 2 s | – | – |
| 05_wp2_influence | PASS | 4 s | – | `RuntimeWarning: All-NaN slice encountered` (numpy nanfunctions) |
| 06_wp2_unpaired_m4b | PASS | 3 s | – | – |
| 07_m4c_ladder | PASS | 1 s | – | – |
| 08_m5_cnn | PASS | 3 s | – | `RuntimeWarning: All-NaN slice encountered` (2×) |
| 09_wp3_location_model | PASS | 5 s | – | – |

All 10 notebooks pass and run well under the 2-minute budget (CLAUDE.md §4). Nothing was fixed.
- **Kernel environment.** CLAUDE.md §7 ("Environment, 28 Dec 2026") says the conda env `msbi` "exists but is empty". It is in fact populated: it imports `msbi` from `src/`, plus `numpy` and `sbi`, and the notebooks ran in it. SOURCED by this check. CLAUDE.md was not edited (out of scope).
- **Possible silent skips.** A "PASS" only means there was no exception. Notebook 08 skips the `m5_mps_vs_cpu_converged.csv` branch because the file is absent. See the note in §1 on pre-fix content.

## 3. Milestones, branches and tags

From `git log --first-parent main`, `git tag` and `git branch --merged main`. M0–M5 were committed directly on `main`; branches start with m5-fix (CLAUDE.md §9, decided 28 Dec).

| Milestone | Branch | Commits / merge commit | Tag | CLAUDE.md section |
|---|---|---|---|---|
| M0 setup, bench, sealed family | `main` (no branch) | b5b1983 | – | §3 (pilot facts), §7 |
| M1 analytic testbed | `main` | 2863492, 1dacf43 (follow-ups) | – | §3, §3a |
| M2 WP1 geometry / DP1 | `main` | f97d7e6, 2355d9a (close-out, M2c, MC null) | `dp1` = 2355d9a | §3a, §3b |
| M3 NPE calibration | `main` | 12d09e3, 01155d1 (close-out) | – | §3c |
| M4 influence maps / DP2 | `main` | ab47d0a; 4bec63f (DP2 record) | `m4` = ab47d0a, `dp2` = 4bec63f | §3d |
| M4b unpaired, flag v2 | `main` | d4f29b5 | `m4b` = d4f29b5 | §3d, §3e |
| M4c ladder | `main` | 54861b2 | – | §3e |
| M5 CNN (pre-fix) | `main` | 54861b2, 32515d8 | – | §3e (scope), superseded by §3f |
| m5-fix (F1–F5, D1–D3) | `m5-fix` | merge 99b0e03 | `m5` = 99b0e03 | §3f |
| M6 WP3 analytic grid / DP3 | `m6-wp3` | merge 2baff92 | `m6` = 2baff92 | §3h, §3i |
| M7 Part A + mixture + Part B | `m7-heldout` | freeze 84f2ae0; merge 018eddc | `m7-dev` = 84f2ae0, `m7` = 018eddc | §3j, §3k |
| M7b θ-dependence of the template | `m7b` | merge 2b81d86 | `m7b` = 2b81d86 | §3l, §3m |
| M8 write-up (this) | `m8` | – | – | – |

- A branch and a tag are both named `m7b`. `git rev-parse m7b` warns "refname 'm7b' is ambiguous". The tag and the branch tip resolve to different commits: the tag points to the merge 2b81d86, the branch to 45339da. SOURCED: `git rev-parse refs/tags/m7b^{commit}` and `git rev-parse refs/heads/m7b`.
- CLAUDE.md §9's list of existing tags stops at `m5` ("M5 is not tagged until its review is accepted"). The later tags `m5`, `m6`, `m7`, `m7-dev` and `m7b` exist in git.

## 4. results/summary CSVs

Each CSV's writer is the script whose code writes that file name; the map was made by reading `scripts/`. **Label** classifies the content by the CLAUDE.md section that records it:
- *confirmatory*: a held-out verdict record;
- *dev*: development data, pre-registered or not;
- *EXPLORATORY*: post hoc, or registered as exploratory.

The table below is generated by `scripts/report/make_inventory_csv_table.py`.

<!-- CSV-TABLE-START -->
| CSV | writer | milestone | label | first commit | notes |
|---|---|---|---|---|---|
| `a1_rejection.csv` | scripts/a1_calibration.py | M2 | dev | f97d7e6 | record of why the χ² reference was replaced |
| `a1_rejection_mc.csv` | scripts/run_gof_null.py | M2 close-out | dev | 2355d9a |  |
| `m4_estimator_a_convergence.csv` | scripts/estimator_a_convergence.py | M4 | dev | ab47d0a |  |
| `m4_flag.csv` | scripts/make_summary.py | M4 (lognormal rows rerun in m5-fix D1) | dev | ab47d0a |  |
| `m4_median_error.csv` | scripts/make_summary.py | M4 (lognormal rows rerun in m5-fix D1) | dev | ab47d0a |  |
| `m4_paired_difference.csv` | scripts/make_summary.py | M4 (lognormal rows rerun in m5-fix D1) | dev | ab47d0a |  |
| `m4_prior_rule.csv` | scripts/check_prior_rule.py | M3 close-out | dev | 01155d1 |  |
| `m4_prior_rule_cases.csv` | scripts/make_summary.py | M4 (lognormal rows rerun in m5-fix D1) | dev | ab47d0a |  |
| `m4_sign_agreement.csv` | scripts/make_summary.py | M4 (lognormal rows rerun in m5-fix D1) | dev | ab47d0a |  |
| `m4b_a1_noise_floor.csv` | scripts/make_summary.py | M4b | dev | d4f29b5 |  |
| `m4b_error_by_b_bin_unpaired.csv` | scripts/make_summary.py | M4b | dev | d4f29b5 |  |
| `m4b_exact_control_S5.csv` | no committed writer found (computed with msbi.wp2.exact_control) | M4b (d) | dev | d4f29b5 | added in d4f29b5 with no script writing it |
| `m4b_exact_control_S5_amplitude.csv` | no committed writer found (computed with msbi.wp2.exact_control) | M4b (d) | dev | d4f29b5 | added in d4f29b5 with no script writing it |
| `m4b_flag_v2.csv` | scripts/make_summary.py | M4b | dev | d4f29b5 |  |
| `m4b_inclusion_3sigma_vs_4sigma.csv` | scripts/make_summary.py | M4b | dev | d4f29b5 |  |
| `m4b_median_error.csv` | scripts/make_summary.py | M4b | dev | d4f29b5 |  |
| `m4b_nongaussian_scan.csv` | scripts/run_nongaussian_scan.py | M4b (c) | dev | d4f29b5 |  |
| `m4b_sensitivity_3sigma.csv` | scripts/make_summary.py | M4b | dev | d4f29b5 |  |
| `m4c_ladder.csv` | scripts/run_ladder.py | M4c | dev | 54861b2 |  |
| `m5_cnn_coverage_cpu.csv` | scripts/train_cnn.py | M5 / m5-fix F4 | dev | 32515d8 | name built as m5{SUF}_...; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_cnn_coverage_mps.csv` | scripts/train_cnn.py | M5 / m5-fix F4 | dev | 54861b2 | name built as m5{SUF}_...; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_cnn_gamma2_cpu_seed0.csv` | scripts/run_cnn_gamma2.py | M5 (DP1 conditional) / m5-fix F4 | dev | 32515d8 | name built as m5{SUF}_cnn_gamma2_<name>; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_cnn_gamma2_cpu_seed1.csv` | scripts/run_cnn_gamma2.py | M5 (DP1 conditional) / m5-fix F4 | dev | 32515d8 | name built as m5{SUF}_cnn_gamma2_<name>; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_cnn_gamma2_cpu_seed2.csv` | scripts/run_cnn_gamma2.py | M5 (DP1 conditional) / m5-fix F4 | dev | 32515d8 | name built as m5{SUF}_cnn_gamma2_<name>; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_cnn_gamma2_mps_seed0.csv` | scripts/run_cnn_gamma2.py | M5 (DP1 conditional) / m5-fix F4 | dev | 32515d8 | name built as m5{SUF}_cnn_gamma2_<name>; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_gaussianity.csv` | scripts/m5_gaussianity.py | M5 / m5-fix | dev | 54861b2 | name built as m5{SUF}_gaussianity |
| `m5_mps_check.csv` | scripts/train_cnn.py | M5 / m5-fix F4 | dev | 54861b2 | name built as m5{SUF}_...; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_norm_cnn_coverage_cpu.csv` | scripts/train_cnn.py | M5 / m5-fix F4 | dev | 20b3ad5 | name built as m5{SUF}_...; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_norm_cnn_coverage_mps.csv` | scripts/train_cnn.py | M5 / m5-fix F4 | dev | 20b3ad5 | name built as m5{SUF}_...; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_norm_cnn_gamma2_cpu_seed0.csv` | scripts/run_cnn_gamma2.py | M5 (DP1 conditional) / m5-fix F4 | dev | 20b3ad5 | name built as m5{SUF}_cnn_gamma2_<name>; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_norm_cnn_gamma2_mps_seed0.csv` | scripts/run_cnn_gamma2.py | M5 (DP1 conditional) / m5-fix F4 | dev | 20b3ad5 | name built as m5{SUF}_cnn_gamma2_<name>; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_norm_cnn_gamma2_mps_seed1.csv` | scripts/run_cnn_gamma2.py | M5 (DP1 conditional) / m5-fix F4 | dev | 20b3ad5 | name built as m5{SUF}_cnn_gamma2_<name>; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_norm_cnn_gamma2_mps_seed2.csv` | scripts/run_cnn_gamma2.py | M5 (DP1 conditional) / m5-fix F4 | dev | 20b3ad5 | name built as m5{SUF}_cnn_gamma2_<name>; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_norm_gaussianity.csv` | scripts/m5_gaussianity.py | M5 / m5-fix | dev | 20b3ad5 | name built as m5{SUF}_gaussianity |
| `m5_norm_pairs_device_pairs.csv` | scripts/train_cnn.py | M5 / m5-fix F4 | dev | 20b3ad5 | name built as m5{SUF}_...; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_norm_pairs_seeds_mps.csv` | scripts/train_cnn.py | M5 / m5-fix F4 | dev | 20b3ad5 | name built as m5{SUF}_...; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_pairs_mps_vs_cpu_converged.csv` | scripts/train_cnn.py | M5 / m5-fix F4 | dev | 32515d8 | name built as m5{SUF}_...; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5_pairs_same_device_different_seeds.csv` | scripts/train_cnn.py | M5 / m5-fix F4 | dev | 32515d8 | name built as m5{SUF}_...; m5_* = pre-fix, m5_norm_* = normalized maps |
| `m5fix_f3_coverage.csv` | scripts/m5fix_f3_coverage.py | m5-fix F3 | dev | ee9f446 |  |
| `m5fix_f3_m4_median_error.csv` | scripts/m5fix_f3_m4.py | m5-fix F3 | dev | ee9f446 |  |
| `m5fix_f5_raw_variable.csv` | scripts/m5fix_f5.py | m5-fix F5 | dev | ee9f446 |  |
| `m5fix_map_difference_whitened.csv` | scripts/m5fix_map_difference_whitened.py | m5-fix D3 | dev | 82f7e4c |  |
| `m5fix_rerun_compare.csv` | scripts/m5fix_rerun_compare.py | m5-fix D1 | dev | 82f7e4c | old-versus-new comparison |
| `m5fix_rerun_lognormal.csv` | scripts/m5fix_rerun_lognormal.py | m5-fix D1 | dev | 82f7e4c |  |
| `m5fix_wp2_cnn_cases.csv` | scripts/m5fix_wp2_cnn_summary.py | m5-fix F4 (M5 WP2 on CNN) | dev | 20b3ad5 |  |
| `m5fix_wp2_cnn_flag_v2.csv` | scripts/m5fix_wp2_cnn_summary.py | m5-fix F4 (M5 WP2 on CNN) | dev | 20b3ad5 |  |
| `m5fix_wp2_cnn_map_difference.csv` | scripts/m5fix_wp2_cnn_summary.py | m5-fix F4 (M5 WP2 on CNN) | dev | 20b3ad5 |  |
| `m5fix_wp2_cnn_median_error.csv` | scripts/m5fix_wp2_cnn_summary.py | m5-fix F4 (M5 WP2 on CNN) | dev | 20b3ad5 |  |
| `m5fix_wp2_cnn_unpaired_K5.csv` | scripts/m5fix_wp2_cnn_summary.py | m5-fix F4 (M5 WP2 on CNN) | dev | 20b3ad5 |  |
| `m6_classifier_summary.csv` | scripts/make_wp3_summary.py | M6 (DP3) | dev | b55de0c | design pre-registered in CLAUDE.md §3h |
| `m6_confusion_detectable.csv` | scripts/make_wp3_summary.py | M6 (DP3) | dev | b55de0c | design pre-registered in CLAUDE.md §3h |
| `m6_detectability_map.csv` | scripts/make_wp3_summary.py | M6 (DP3) | dev | b55de0c | design pre-registered in CLAUDE.md §3h |
| `m6_mixtures_labels.csv` | scripts/make_wp3_summary.py | M6 (DP3) | dev | b55de0c | design pre-registered in CLAUDE.md §3h |
| `m6_mixtures_outcomes.csv` | scripts/make_wp3_summary.py | M6 (DP3) | dev | b55de0c | design pre-registered in CLAUDE.md §3h |
| `m6_pilot_reproduction.csv` | scripts/make_wp3_summary.py | M6 (DP3) | dev | b55de0c | design pre-registered in CLAUDE.md §3h |
| `m6_power_per_cell.csv` | scripts/make_wp3_summary.py | M6 (DP3) | dev | b55de0c | design pre-registered in CLAUDE.md §3h |
| `m6_recall_bootstrap.csv` | scripts/diagnostics/m6_evidence.py | M6 (DP3) | dev | 08af5bb | replaces Wilson intervals for inference (§3i) |
| `m6_routing.csv` | scripts/make_wp3_summary.py | M6 (DP3) | dev | b55de0c | design pre-registered in CLAUDE.md §3h |
| `m6_routing_by_regime.csv` | scripts/make_wp3_summary.py | M6 (DP3) | dev | b55de0c | design pre-registered in CLAUDE.md §3h |
| `m7_dev_44_pstar_groups.csv` | scripts/diagnostics/m7_44_stats.py | M7 Part A (§4.4 dev values) | dev | c0af1c5 | dev inputs to the Part B verdict script |
| `m7_dev_44_residual.csv` | scripts/diagnostics/m7_44_stats.py | M7 Part A (§4.4 dev values) | dev | c0af1c5 | dev inputs to the Part B verdict script |
| `m7_dev_44_widen_cases.csv` | scripts/diagnostics/m7_44_stats.py | M7 Part A (§4.4 dev values) | dev | c0af1c5 | dev inputs to the Part B verdict script |
| `m7_dev_a1_coverage_by_seed.csv` | scripts/diagnostics/m7_a1_coverage_by_seed.py | M7 Part A | EXPLORATORY | c0af1c5 | cause-under-check diagnostic |
| `m7_dev_class_tables.csv` | scripts/make_m7_summary.py | M7 Part A | dev | 9bc1c72 | pre-registered predictions P1-P4 (§3k) |
| `m7_dev_class_tables_4sigma.csv` | scripts/make_m7_summary.py | M7 Part A | dev | 9bc1c72 | pre-registered predictions P1-P4 (§3k) |
| `m7_dev_d2_per_truth.csv` | scripts/make_m7_summary.py | M7 Part A | dev | 9bc1c72 | pre-registered predictions P1-P4 (§3k) |
| `m7_dev_exclusions.csv` | scripts/make_m7_summary.py | M7 Part A | dev | 9bc1c72 | pre-registered predictions P1-P4 (§3k) |
| `m7_dev_mix50_row.csv` | scripts/diagnostics/m7_mix50_dev.py | M7 Part A (§4.4 dev value) | dev | ac8e0c0 |  |
| `m7_dev_noise_floor.csv` | scripts/diagnostics/m7_closeout_checks.py | M7 Part A close-out | EXPLORATORY | eeb4df2 | read-only checks 2 and 3 |
| `m7_dev_paired_differences.csv` | scripts/make_m7_summary.py | M7 Part A | dev | 9bc1c72 | pre-registered predictions P1-P4 (§3k) |
| `m7_dev_posthoc_bias_removal.csv` | scripts/diagnostics/m7_posthoc.py | M7 Part A | EXPLORATORY | 9bc1c72 | post hoc, labelled POST HOC in §3k |
| `m7_dev_pstar_per_cell.csv` | scripts/make_m7_summary.py | M7 Part A | dev | 9bc1c72 | pre-registered predictions P1-P4 (§3k) |
| `m7_dev_pstar_pooled.csv` | scripts/make_m7_summary.py | M7 Part A | dev | 9bc1c72 | pre-registered predictions P1-P4 (§3k) |
| `m7_dev_selection_check.csv` | scripts/diagnostics/m7_closeout_checks.py | M7 Part A close-out | EXPLORATORY | eeb4df2 | read-only checks 2 and 3 |
| `m7_dev_widen_npe_calibration.csv` | scripts/make_m7_summary.py | M7 Part A | dev | 9bc1c72 | pre-registered predictions P1-P4 (§3k) |
| `m7_field_null_rates.csv` | scripts/build_field_nulls.py | M7 Part A (prep) | dev | da2988c |  |
| `m7_mix_M1_pooled.csv` | scripts/make_m7_mixture_summary.py | M7 mixture addendum | EXPLORATORY | c0af1c5 | pre-registered, labelled EXPLORATORY in §3k |
| `m7_mix_M2_check.csv` | scripts/make_m7_mixture_summary.py | M7 mixture addendum | EXPLORATORY | c0af1c5 | pre-registered, labelled EXPLORATORY in §3k |
| `m7_mix_M3_strata.csv` | scripts/make_m7_mixture_summary.py | M7 mixture addendum | EXPLORATORY | c0af1c5 | pre-registered, labelled EXPLORATORY in §3k |
| `m7_mix_M4_grid.csv` | scripts/make_m7_mixture_summary.py | M7 mixture addendum | EXPLORATORY | c0af1c5 | pre-registered, labelled EXPLORATORY in §3k |
| `m7_mix_class_table.csv` | scripts/make_m7_mixture_summary.py | M7 mixture addendum | EXPLORATORY | c0af1c5 | pre-registered, labelled EXPLORATORY in §3k |
| `m7_partB_diag_a_mixcov.csv` | scripts/diagnostics/m7_partB_diagnostics.py | M7 Part B diagnostics | EXPLORATORY | 4217953 |  |
| `m7_partB_diag_a_pstar.csv` | scripts/diagnostics/m7_partB_diagnostics.py | M7 Part B diagnostics | EXPLORATORY | 4217953 |  |
| `m7_partB_diag_a_residual.csv` | scripts/diagnostics/m7_partB_diagnostics.py | M7 Part B diagnostics | EXPLORATORY | 4217953 |  |
| `m7_partB_diag_b_strata.csv` | scripts/diagnostics/m7_partB_diagnostics.py | M7 Part B diagnostics | EXPLORATORY | 4217953 |  |
| `m7_partB_diag_c_leakage.csv` | scripts/diagnostics/m7_partB_diagnostics.py | M7 Part B diagnostics | EXPLORATORY | 4217953 |  |
| `m7_partB_diag_d_no_pixel_window.csv` | scripts/diagnostics/m7_partB_diagnostics.py | M7 Part B diagnostics | EXPLORATORY | 4217953 |  |
| `m7_partB_diag_e_h1_gamma2.csv` | scripts/diagnostics/m7_partB_diagnostics.py | M7 Part B diagnostics | EXPLORATORY | 4217953 |  |
| `m7_partB_diag_f_cnn_flag.csv` | scripts/diagnostics/m7_partB_diagnostics.py | M7 Part B diagnostics | EXPLORATORY | 4217953 |  |
| `m7_partB_diag_f_cnn_flag_cases.csv` | scripts/diagnostics/m7_partB_diagnostics.py | M7 Part B diagnostics | EXPLORATORY | 4217953 |  |
| `m7_partB_diag_g_residual_pstar.csv` | scripts/diagnostics/m7_partB_diagnostics_gh.py | M7 Part B diagnostics | EXPLORATORY | b221ac7 |  |
| `m7_partB_diag_h_oracle_ref.csv` | scripts/diagnostics/m7_partB_diagnostics_gh.py | M7 Part B diagnostics | EXPLORATORY | b221ac7 |  |
| `m7_partB_meta_failure_calls.csv` | scripts/make_m7_partB_summary.py | M7 Part B | confirmatory (run record) | 251b5b6 |  |
| `m7_partB_meta_failures.csv` | scripts/make_m7_partB_summary.py | M7 Part B | confirmatory (run record) | 251b5b6 |  |
| `m7_partB_meta_nonfinite.csv` | scripts/make_m7_partB_summary.py | M7 Part B | confirmatory (run record) | 251b5b6 |  |
| `m7_partB_meta_run.csv` | scripts/make_m7_partB_summary.py | M7 Part B | confirmatory (run record) | 251b5b6 |  |
| `m7_partB_meta_sentinel.csv` | scripts/make_m7_partB_summary.py | M7 Part B | confirmatory (run record) | 251b5b6 |  |
| `m7_partB_meta_warnings.csv` | scripts/make_m7_partB_summary.py | M7 Part B | confirmatory (run record) | 251b5b6 |  |
| `m7_partB_secondary_failed_cases.csv` | scripts/make_m7_partB_summary.py (copy of scripts/m7_partB_verdicts.py output) | M7 Part B | confirmatory | 251b5b6 | secondary table is EXPLORATORY (box projection) |
| `m7_partB_verdicts_dev_heldout.csv` | scripts/make_m7_partB_summary.py (copy of scripts/m7_partB_verdicts.py output) | M7 Part B | confirmatory | 251b5b6 | secondary table is EXPLORATORY (box projection) |
| `m7_predicted_D1_power.csv` | scripts/m7_predicted_D1_power.py | M7 Part A (prep) | dev | da2988c |  |
| `m7_predicted_O1_amplitude.csv` | scripts/m7_predicted_D1_power.py | M7 Part A (prep) | dev | da2988c |  |
| `m7b_a_oracle_by_cell.csv` | scripts/m7b_a_oracle_by_cell.py | M7b stage 1 | EXPLORATORY | 93fb9c0 | touches the opened M7 held-out family |
| `m7b_b_D.csv` | scripts/m7b_b_D.py | M7b stage 1 | dev + EXPLORATORY | 93fb9c0 | dev profiles dev; held-out profiles and the check EXPLORATORY |
| `m7b_b_check_D_vs_gap.csv` | scripts/m7b_b_D.py | M7b stage 1 | dev + EXPLORATORY | 93fb9c0 | dev profiles dev; held-out profiles and the check EXPLORATORY |
| `m7b_c_iter_dev.csv` | scripts/m7b_c_iter_dev.py | M7b stage 1 | dev | 93fb9c0 |  |
| `m7b_dev_phase1.csv` | scripts/run_m7b_heldout.py (phase 1, set dev) | M7b stage 4 (dry run) | dev | 04d6714 | code check of the driver |
| `m7b_dev_phase2_above10.csv` | scripts/run_m7b_heldout.py (phase 2, set dev) | M7b stage 4 (dry run) | dev | 0c817bb | code check of the driver |
| `m7b_dev_phase2_claims.csv` | scripts/run_m7b_heldout.py (phase 2, set dev) | M7b stage 4 (dry run) | dev | 0c817bb | code check of the driver |
| `m7b_dev_phase2_units.csv` | scripts/run_m7b_heldout.py (phase 2, set dev) | M7b stage 4 (dry run) | dev | 0c817bb | code check of the driver |
| `m7b_diag_a_operator.csv` | scripts/diagnostics/m7b_diag.py | M7b diagnostics | EXPLORATORY | abb88c8 |  |
| `m7b_diag_b_gate.csv` | scripts/diagnostics/m7b_diag.py | M7b diagnostics | EXPLORATORY | abb88c8 |  |
| `m7b_diag_b_units.csv` | scripts/diagnostics/m7b_diag.py | M7b diagnostics | EXPLORATORY | abb88c8 |  |
| `m7b_diag_c_above10_groups.csv` | scripts/diagnostics/m7b_diag.py | M7b diagnostics | EXPLORATORY | abb88c8 |  |
| `m7b_diag_c_fallback.csv` | scripts/diagnostics/m7b_diag.py | M7b diagnostics | EXPLORATORY | abb88c8 |  |
| `m7b_heldout_phase1.csv` | scripts/run_m7b_heldout.py (phase 1, set heldout) | M7b | confirmatory | daf6ae5 | committed before phase 2 |
| `m7b_heldout_phase2_above10.csv` | scripts/run_m7b_heldout.py (phase 2, set heldout) | M7b | confirmatory | 7a6530f | above10 table is descriptive |
| `m7b_heldout_phase2_claims.csv` | scripts/run_m7b_heldout.py (phase 2, set heldout) | M7b | confirmatory | 7a6530f | above10 table is descriptive |
| `m7b_heldout_phase2_units.csv` | scripts/run_m7b_heldout.py (phase 2, set heldout) | M7b | confirmatory | 7a6530f | above10 table is descriptive |
| `m7b_s2a_K_extreme.csv` | scripts/m7b_s2a_K_extreme.py | M7b stage 2 | EXPLORATORY | be19b57 |  |
| `m7b_s2b_D_dev.csv` | scripts/m7b_s2b_D_dev.py | M7b stage 2 | dev | be19b57 |  |
| `m7b_s2b_D_dev_by_theta.csv` | scripts/m7b_s2b_D_dev.py | M7b stage 2 | dev | be19b57 |  |
| `m7b_s2c_iter_dev.csv` | scripts/m7b_s2c_iter_dev.py | M7b stage 2 | dev | be19b57 |  |
| `m7b_s3a_units.csv` | scripts/m7b_s3ac.py | M7b stage 3 | dev (s3c: EXPLORATORY) | fc2ba59 |  |
| `m7b_s3b_pt_T20.csv` | scripts/m7b_s3b_pt_T20.py | M7b stage 3 | dev | fc2ba59 |  |
| `m7b_s3c_edge.csv` | scripts/m7b_s3ac.py | M7b stage 3 | dev (s3c: EXPLORATORY) | fc2ba59 |  |
| `m7b_s4_0_collapsed.csv` | scripts/diagnostics/m7b_s4_collapse_copies.py | M7b stage 4 (M7 deviation note) | EXPLORATORY | 04d6714 | 30 Dec copy-weighting note on the M7 remedy rows |
| `npe_ensemble.csv` | scripts/npe_ensemble.py | M3 close-out (lognormal rerun m5-fix D1) | dev | 01155d1 |  |
| `npe_patience_ensemble_check.csv` | scripts/npe_retest.py (--out, INFERRED) | M4b (Gaussian N=128 PS) | dev | d4f29b5 | the --out flag was added in the same commit |
| `npe_patience_new.csv` | scripts/npe_retest.py (--out, INFERRED) | M4b (Gaussian N=128 PS) | dev | d4f29b5 | the --out flag was added in the same commit |
| `npe_patience_old.csv` | scripts/npe_retest.py (--out, INFERRED) | M4b (Gaussian N=128 PS) | dev | d4f29b5 | the --out flag was added in the same commit |
| `npe_retest.csv` | scripts/npe_retest.py | M3 | dev | 12d09e3 | npe_retest_5000 via --only --n 5000 |
| `npe_retest_5000.csv` | scripts/npe_retest.py | M3 | dev | 12d09e3 | npe_retest_5000 via --only --n 5000 |
| `wp1_area_decomposition.csv` | scripts/make_summary.py | M2 / M2c (lognormal rows rerun in m5-fix D1) | dev | 2355d9a | dev inputs to the H1 verdict rows |
| `wp1_area_dependence.csv` | scripts/make_summary.py | M2 / M2c (lognormal rows rerun in m5-fix D1) | dev | f97d7e6 | dev inputs to the H1 verdict rows |
| `wp1_dp1_evidence.csv` | scripts/make_summary.py | M2 / M2c (lognormal rows rerun in m5-fix D1) | dev | f97d7e6 | dev inputs to the H1 verdict rows |
| `wp1_dp1_mc.csv` | scripts/make_summary.py | M2 / M2c (lognormal rows rerun in m5-fix D1) | dev | 2355d9a | dev inputs to the H1 verdict rows |
| `wp1_geometry_all.csv` | scripts/make_summary.py | M2 / M2c (lognormal rows rerun in m5-fix D1) | dev | f97d7e6 | dev inputs to the H1 verdict rows |
| `wp1_hos_over_ps.csv` | scripts/make_summary.py | M2 / M2c (lognormal rows rerun in m5-fix D1) | dev | f97d7e6 | dev inputs to the H1 verdict rows |
| `wp1_power_at_tolerance.csv` | scripts/run_power_check.py | M3 close-out (DP1 power check) | dev | 01155d1 |  |
| `wp1_power_cells_diagnostic.csv` | scripts/power_cell_diagnostic.py | M4b (e) | dev | d4f29b5 |  |
| `wp1c_area_dependence.csv` | scripts/make_summary.py | M2 / M2c (lognormal rows rerun in m5-fix D1) | dev | 2355d9a | dev inputs to the H1 verdict rows |
| `wp1c_corrected_falsifier.csv` | scripts/make_summary.py | M2 / M2c (lognormal rows rerun in m5-fix D1) | dev | 2355d9a | dev inputs to the H1 verdict rows |
| `wp1c_dp1_evidence.csv` | scripts/make_summary.py | M2 / M2c (lognormal rows rerun in m5-fix D1) | dev | 2355d9a | dev inputs to the H1 verdict rows |
| `wp1c_dp1_mc.csv` | scripts/make_summary.py | M2 / M2c (lognormal rows rerun in m5-fix D1) | dev | 2355d9a | dev inputs to the H1 verdict rows |
| `wp1c_geometry_all.csv` | scripts/make_summary.py | M2 / M2c (lognormal rows rerun in m5-fix D1) | dev | 2355d9a | dev inputs to the H1 verdict rows |
| `wp1c_hos_over_ps.csv` | scripts/make_summary.py | M2 / M2c (lognormal rows rerun in m5-fix D1) | dev | 2355d9a | dev inputs to the H1 verdict rows |
<!-- CSV-TABLE-END -->
