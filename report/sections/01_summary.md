# 1. Summary

**Question.** For amortised simulation-based inference (SBI) on field-like data, how much of the bias caused by a misspecified simulator can be detected from the data? Can the rest be predicted, and removed, from a few paired runs of an alternative simulator? (Research question of `reference/proposal.md`, quoted in `report/objectives.md`.)

**Testbed.** A two-parameter (ln A, n) power-law random field, Gaussian or lognormal, on grids of N = 64–512 pixels. Summaries: the power spectrum, peaks, wavelet ℓ1 and a learned CNN summary. Amortised neural posterior estimators (NPEs) are trained on the base simulator (section 3).

**Protocol** (section 4).
- Thresholds were fixed before any result (`configs/thresholds.yaml`).
- Each confirmatory design was pre-registered in CLAUDE.md before its run.
- Two held-out discrepancy families were sealed with SHA-256 hashes and opened only at evaluation. The M7b opening had two committed phases: classification first, residuals second.
- Held-out verdicts are final. Diagnostics computed after an opening are EXPLORATORY and never re-score a verdict.
- The test suite has 390 passing tests.

**Main results** (verdicts SOURCED from the files cited; readings INFERRED; section 6).

1. **Most realistic discrepancies are absorbed** (WP1 / H1).
   - The detectability ratio γ² stays far below the 130 needed to protect a 0.3σ tolerance: the largest upper limit is 4.39 on development data and 22.4 on held-out data (`results/summary/wp1_dp1_evidence.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`). Branch A STANDS.
   - Field-level statistics raise γ² several-fold but never tenfold: maximum 3.57 [3.08, 4.17] on dev, 7.79 [5.35, 11.4] held-out. The tenfold clause is FALSIFIED (`results/summary/wp1_hos_over_ps.csv`, same verdict file).
2. **Paired templates predict the absorbed bias; pairing is the condition, not the method** (WP2 / H2).
   - The influence map (b) is within 25% on the 0.1–1σ band: band median at K = 1 of 0.032 on dev and 0.056 held-out. PASS (`results/summary/m4b_median_error.csv`, same verdict file).
   - It does not beat the direct estimate, so the comparative clause is NOT MET (`results/summary/m4_paired_difference.csv`).
   - Unpaired templates sit on the noise floor: best K = 5 band median 0.886 on dev and 1.009 held-out.
3. **Diagnosis classifies but routing loses** (WP3 / H3, analytic location model only).
   - Balanced accuracy is 0.846 [0.832, 0.859], so the DP3 rule does not fire (`results/summary/m6_classifier_summary.csv`).
   - Routing loses to the always-on robust remedy by 0.097 [0.065, 0.135], so the routing clause is FALSIFIED (`results/summary/m6_routing.csv`).
4. **One-step template correction failed on the held-out family** (M7).
   - Residual 0.278 against floor + 0.05 = 0.210: FAIL. The harm/gain symmetry and equal-weight mixture rows also FAIL. Widening the prior PASSES, at a cost of +0.027 [+0.013, +0.042] σ on well-specified data (`results/summary/m7_partB_verdicts_dev_heldout.csv`).
   - An oracle check located the failure (EXPLORATORY, `results/summary/m7_partB_diag_h_oracle_ref.csv`).
5. **The failure has a data-free validity check** (M7b, on new sealed operators; `results/summary/m7b_heldout_phase2_claims.csv`).
   - The template sensitivity D, computed from the template simulator alone before any data are analysed, separates success from failure of the one-step correction: C1 0.0003 PASS; C2 0.4751 PASS.
   - Iterating the template's reference point removes the failure inside the gate P = D_max⁵ b ≤ 0.1: C3 0.0087 PASS. It works equally in k-space and pixel space: C5a 0.0056 PASS.
   - Beyond the gate the iteration stops just short of the oracle: C4 0.0642 PASS, marginal (`results/summary/m7b_heldout_phase2_claims.csv`). It is carried by one operator (EXPLORATORY, `results/summary/m7b_diag_a_operator.csv`).
   - The equal-weight mixture is calibrated at low D: C6 0.0144 PASS. C5b is UNDEFINED because one corner of the design was empty.
   - The confirmed domain is biases ≤ 10σ. P uses the true bias. Its observable version P̂ agreed with P in all 82 units, but that agreement is EXPLORATORY (`results/summary/m7b_diag_b_units.csv`).
   - The iterated template follows the iterative bias-correction line of statistics (`kuk1995`) and is **not** presented as new. What may be new is D as a validity check and the gate (section 8.4, INFERRED).

**Viability** (section 8; INFERRED / SPECULATIVE).
1. The toy results support a methods paper: absorbed misspecification cannot be seen, so it must be corrected with a template, and template corrections have a data-free validity check, D.
2. For two-point baryon templates, small D is expected. There is prior evidence (`pranjal2025`, abstract only), and in the toy, D ≈ 0 for multiplicative changes of P(k) in the Gaussian power spectrum (`results/summary/m7b_b_D.csv`).
3. The open question for real data is D in field-level and higher-order statistics. The proposed first test is with CAMELS hydrodynamic and N-body maps.

**Main limitations** (section 7).
- Toy model only.
- The analyst was not blind to the held-out operators.
- C1 and C6 rest on k-space units only.
- Calibration is not restored at high D.
