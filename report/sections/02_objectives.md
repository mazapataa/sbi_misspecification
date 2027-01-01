# 2. Objectives and whether they were reached

The research question, the hypotheses H1–H3 and the decision points are quoted verbatim, with line numbers, in `report/objectives.md`. The verdicts come from `report/claims_table.csv` (columns `dev_verdict` and `heldout_verdict`), where each row points to its CSV.

**Labels.**
- The mapping from objectives to tests is INFERRED (ours).
- The verdicts are SOURCED.
- Held-out verdicts are final. Anything post hoc is EXPLORATORY and never counts as a verdict here.

**"Reached?" means:**
- **yes**: the objective's registered test came out as the objective wanted;
- **partly**: some clauses did and some did not, or only in a restricted setting;
- **no**: the test falsified the clause;
- **changed**: the objective or its test was replaced by a recorded decision, with the date given.

**Research question** (proposal l.60). For amortised SBI on field-like data, how much misspecification-induced bias is detectable, and how accurately can the remainder be predicted from a small budget of paired runs?

| Objective / hypothesis | Test (claim id) | Verdict (dev → held-out) | Reached? | Why (source) |
|---|---|---|---|---|
| **H1 clause 1.** Gaussian PS: γ² < 130 for smooth baryon-like discrepancies at every area | H1-detect: DP1 table, 24 S1–S5 cells; held-out rerun in M7 Part B | Branch A STANDS → STANDS | **yes** | No cell comes near the requirement: the largest upper limit is 4.39 (dev) and 22.4 (held-out, H-osc), against 130 (`results/summary/wp1_dp1_evidence.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`; requirement from `configs/thresholds.yaml`). |
| **H1 clause 2.** On lognormal fields some higher-order or learned summary raises γ² tenfold over PS | H1-tenfold (40 cases); DP1-cond-CNN | FALSIFIED → FALSIFIED; CNN conditional does not fire | **no** | The largest HOS/PS ratio is 3.57 [3.08, 4.17] (dev) and 7.79 [5.35, 11.4] (held-out), with 0 of 40 cases ≥ 10 (`results/summary/wp1_hos_over_ps.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`). The CNN's largest γ² upper limit is 2.51 at N = 64 (`results/summary/m5_norm_cnn_gamma2_mps_seed1.csv`). |
| **H1 falsifier, area.** Lognormal-PS γ² varies by less than ×2 across areas | H1-area-original → H1-area-M2c | original FIRED but confounded → corrected: does NOT fail → does NOT fail | **changed** (24 Dec 2026), then **yes** | In the original scan the analysis range moved with the box, so the test was replaced by a scan over a fixed k range registered before it ran (CLAUDE.md §3b). Its ratio is 1.19–1.38 (dev) and 1.16–1.37 (held-out) (`results/summary/wp1c_corrected_falsifier.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`). |
| **DP1 scope.** If some summary reaches 280, add the label-free scale rule (M2b) | DP1 (decided 24 Dec 2026); conditional re-check in M5 | Branch A | **changed** (24 Dec 2026) | Every γ² is below 130, so the detection-based scale rule was dropped and WP1 became the geometry and negative-result note (PLAN l.68–70; CLAUDE.md §3b). The M5 conditional did not re-open it (`results/summary/m5_norm_cnn_gamma2_mps_seed1.csv`). |
| **H2 accuracy.** With K ≤ 5 paired runs, influence maps predict the bias within 25% on 0.1 ≤ \|b\| ≤ 1 | H2-accuracy-NPE, H2-accuracy-CNN | map (b) PASS → PASS (both) | **yes** | Band medians of map (b) at K = 1 are 0.032 (NPE, dev), 0.056 (NPE, held-out), 0.072 (CNN, dev) and 0.145 (CNN, held-out), all ≤ 0.25 (`results/summary/m4b_median_error.csv`, `results/summary/m5fix_wp2_cnn_median_error.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`). |
| **H2 comparative.** The map beats the direct estimate and Fisher on the same K runs | H2-comparative; H2-comparative-CNN | NOT MET → NOT MET; CNN NOT MET | **no** | Map (b) ties direct or loses to it at every K (dev map (b) − direct at K = 25: +0.0027 [+0.0020, +0.0034]). It beats Fisher, but by less than 0.02 (`results/summary/m4_paired_difference.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`). On the CNN, direct beats map (b): 0.035 against 0.072 (`results/summary/m5fix_wp2_cnn_median_error.csv`). |
| **H2, information-matched setting** (added at DP2, 26 Dec 2026): unpaired templates | H2-unpaired (registered prediction: no method meets 0.25 at K ≤ 5) | expectation HOLDS → HOLDS | **changed** (26 Dec 2026), then **yes** | Paired templates are nearly noise-free, so the test was extended to unpaired templates (CLAUDE.md §3d). Unpaired, the best K = 5 band median is 0.886 (dev) and 1.009 (held-out) (`results/summary/m4b_median_error.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`). |
| **H2 first-order flag** (PLAN M4) | M4-flag-v1 → H2-flag-v2; H2-flag-v2-CNN | v1 DROPPED; v2 MET → MET; CNN UNDEFINED → NOT MET | **partly** | v2 meets hit rate ≥ 0.8 at ≤ 10% false alarms, but only with paired templates (`results/summary/m4b_flag_v2.csv`). On the held-out CNN it finds 2 of 7 failures (`results/summary/m7_partB_verdicts_dev_heldout.csv`). |
| **Estimator (a): Gaussian and θ-independent-covariance assumption** (M4c) | M4c-ladder; M4b-c-nonGauss; m5fix-F5 | holds in part; weak; not supported | **partly** | At L0 the error is at Monte Carlo level (0.39–1.09% per profile, the mean over 3 seeds), and the error appears at L1 (raw, 18–22% for S1, S2, S5) (`results/summary/m4c_ladder.csv`). The raw-variable remedy F5 does not lower the NPE floor (`results/summary/m5fix_f5_raw_variable.csv`). |
| **Calibration precondition** (M3, M5) | M3-per-NPE → M3-ensemble; M5-CNN-coverage | per-NPE NOT MET → criterion replaced (25 Dec 2026); ensemble pooled MET; CNN HPD68 NOT MET → accepted as conservative | **changed**, then **yes** (NPE) / **partly** (CNN) | The pooled ensemble offset is +0.0030 / +0.0006 (`results/summary/npe_ensemble.csv`). The pooled CNN HPD68 offset of the 3 MPS seeds is +0.014, which misses ±0.01 (`results/summary/m5_norm_cnn_coverage_mps.csv`; accepted as conservative, CLAUDE.md §3f D2). |
| **Simulator validity** (m5-fix, 28 Dec 2026) | m5fix-F1, F3; rerun D1 | artifact CONFIRMED → every lognormal number rerun | **changed** (28 Dec 2026) | The old lognormal maps had mean(ln x) = −σ²(θ)/2 exactly, a noise-free function of θ. Maps are now normalised by their own mean, and every committed lognormal number was rerun (CLAUDE.md §3f, F1, D1; `results/summary/m5fix_f3_coverage.csv`). |
| **H3 classification.** Balanced accuracy ≥ 0.8 where the regimes are detectable | H3-classify (DP3; location model) | DP3 rule does NOT fire; met pooled, heterogeneous | **partly** | C2's balanced accuracy is 0.846 [0.832, 0.859] over the 108 detectable scenarios (`results/summary/m6_classifier_summary.csv`), but only 62% of them reach 0.8 individually (same file, `frac_scenarios_ge_0p8` = 0.6204). This was tested only on the analytic location model. |
| **H3 falsifier: class recall** | H3-recall | not falsified | **yes** | No C2 recall interval comes near 0.25. The lowest is D3, 0.70 [0.65, 0.75] (`results/summary/m6_recall_bootstrap.csv`, scenario bootstrap). |
| **H3 routing.** Routing beats the best always-on remedy | H3-routing | FALSIFIED (C1, C2) | **no** | Routing by C2 is worse than always-robust in error by 0.097 [0.065, 0.135] (`results/summary/m6_routing.csv`). |
| **H3 third feature:** influence-projected bias | H3-influence-feature | UNTESTABLE (location model); not tested on fields | **no** (untestable) | In the location model b̂ is a deterministic function of s², and C1 and C2 agree on 99.2–99.4% of datasets (claims table, H3-influence-feature; `scripts/diagnostics/m6_evidence.py`). The test on fields was dropped as redundant (CLAUDE.md §3j, 29 Dec 2026). |
| **H3 on fields and held-out data; routing** (PLAN l.201–203) | none | not run | **changed** (28 Dec 2026) | User decision: M7 compares remedies and does not route (CLAUDE.md §3k). The H3 rows were removed from the M7 protocol (`docs/M7_protocol_DRAFT.md` §4.4). |
| **Remedies (M7):** widen | M7-remedy-widen | PASS → PASS | **yes** | Widening lowers the D2 error in 64 of 64 truth × cell cases and costs A1 +0.027 [+0.013, +0.042] σ (`results/summary/m7_partB_verdicts_dev_heldout.csv`). |
| **Remedies (M7):** template correction, harm/gain symmetry, equal-weight mixture | M7-remedy-residual, -pstar, -mix50 | PASS → FAIL (all three) | **no** (held-out) | Held-out residual 0.278 against floor + 0.05 = 0.210; p* inside [0.4, 0.6] in 60 of 70 groups; mixture max \|coverage error\| 0.0477 (`results/summary/m7_partB_verdicts_dev_heldout.csv`). The failures concentrate in the two pixel families (EXPLORATORY, `results/summary/m7_partB_diag_h_oracle_ref.csv`). |
| **θ-dependence of the template** (M7b; decided 29 Dec, registered 30 Dec 2026) | M7b-C1 … C6 | C1, C2, C3, C4, C5a and C6 PASS; C5b UNDEFINED | **yes** (C5b undefined) | On sealed operators the failure appears where D is high (C2 0.475) and not where it is low (C1 0.0003). The iterated template removes it inside the gate P ≤ 0.1 (C3 0.0087) (`results/summary/m7b_heldout_phase2_claims.csv`). C5b has an empty corner: no pixel unit is both low-D and has a P (`results/summary/m7b_heldout_phase1.csv`). |
| **PLAN items with no claim** (`report/objectives.md`, last section) | independent-batch WP1 intervals; negative control at 0.05; CNN at 128²; multi-channel and catalog testbeds; MMD baseline | not done | **no** | Not run. The WP1 intervals are still the bootstrap, which under-covers at 86–88% (CLAUDE.md §3b). |

**Changes of scope, in date order (SOURCED: CLAUDE.md sections as given).**

| Date | Change | Where |
|---|---|---|
| 24 Dec 2026 | DP1 Branch A: detection-based scale rule (M2b) dropped; WP1 becomes the geometry and negative-result note | §3b |
| 24 Dec 2026 | Area test replaced by the controlled scan M2c | §3b |
| 25 Dec 2026 | Training prior widened; calibration judged on 3-seed ensembles | §3c |
| 26 Dec 2026 | DP2: CNN stage goes ahead; M4b (unpaired) and M4c added | §3d |
| 27 Dec 2026 | 3σ inclusion primary from M5 on; flag v2 kept as paired-only | §3e |
| 28 Dec 2026 | m5-fix simulator change and full lognormal rerun | §3f |
| 28 Dec 2026 | MPS criterion revised (post hoc, before the rerun) | §3f, §3j |
| 28 Dec 2026 | WP3 routing dropped on fields; M7 compares remedies | §3k |
| 29 Dec 2026 | Influence feature not tested on fields; M7b added | §3j, §3l |
| 30 Dec 2026 | M7b 2×2 design; claims limited to P ≤ 0.1 and bias ≤ 10σ | §3m |
