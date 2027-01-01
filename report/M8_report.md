---
title: "Detectable and absorbed misspecification in amortized SBI: toy-model phase (M8 report)"
date: "2027-01-01"
bibliography: references.bib
link-citations: true
---

*Assembled by `scripts/report/assemble_report.py` from `report/sections/` at branch `m8`, HEAD `7d43705`. Labels: SOURCED / INFERRED / SPECULATIVE (CLAUDE.md §5); held-out verdicts are final; post hoc results are EXPLORATORY.*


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
   - The iterated template follows the iterative bias-correction line of statistics ([@kuk1995]) and is **not** presented as new. What may be new is D as a validity check and the gate (section 8.4, INFERRED).

**Viability** (section 8; INFERRED / SPECULATIVE).
1. The toy results support a methods paper: absorbed misspecification cannot be seen, so it must be corrected with a template, and template corrections have a data-free validity check, D.
2. For two-point baryon templates, small D is expected. There is prior evidence ([@pranjal2025], abstract only), and in the toy, D ≈ 0 for multiplicative changes of P(k) in the Gaussian power spectrum (`results/summary/m7b_b_D.csv`).
3. The open question for real data is D in field-level and higher-order statistics. The proposed first test is with CAMELS hydrodynamic and N-body maps.

**Main limitations** (section 7).
- Toy model only.
- The analyst was not blind to the held-out operators.
- C1 and C6 rest on k-space units only.
- Calibration is not restored at high D.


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
| **H1 clause 2.** On lognormal fields some higher-order or learned summary raises γ² tenfold over PS | H1-tenfold (40 cases); DP1-cond-CNN | FALSIFIED → FALSIFIED; CNN conditional does not fire | **no** | The largest HOS/PS ratio is 3.57 [3.08, 4.17] (dev) and 7.79 [5.35, 11.4] (held-out), with 0 of 40 cases ≥ 10 (`results/summary/wp1_hos_over_ps.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`). The CNN's largest γ² upper limit is 2.51 at N = 64 (`results/summary/m5_norm_cnn_gamma2_*.csv`). |
| **H1 falsifier, area.** Lognormal-PS γ² varies by less than ×2 across areas | H1-area-original → H1-area-M2c | original FIRED but confounded → corrected: does NOT fail → does NOT fail | **changed** (24 Dec 2026), then **yes** | In the original scan the analysis range moved with the box, so the test was replaced by a scan over a fixed k range registered before it ran (CLAUDE.md §3b). Its ratio is 1.19–1.38 (dev) and 1.16–1.37 (held-out) (`results/summary/wp1c_corrected_falsifier.csv`, `results/summary/m7_partB_verdicts_dev_heldout.csv`). |
| **DP1 scope.** If some summary reaches 280, add the label-free scale rule (M2b) | DP1 (decided 24 Dec 2026); conditional re-check in M5 | Branch A | **changed** (24 Dec 2026) | Every γ² is below 130, so the detection-based scale rule was dropped and WP1 became the geometry and negative-result note (PLAN l.68–70; CLAUDE.md §3b). The M5 conditional did not re-open it (`results/summary/m5_norm_cnn_gamma2_*.csv`). |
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


# 3. Theory and notation

This section fixes the notation and the formulas behind every number in the report. The source of truth is CLAUDE.md §2 and the code in `src/msbi/`. Each equation carries:
- **Code:** the `file:function` that implements it;
- **Status:** one of
  - *standard*, with a reference verified in `report/references_verified.csv`;
  - *standard, no verified reference*, for textbook results whose classical reference was not verified in P1;
  - *derived here*, with the derivation in Appendix 3.A.

Labels follow CLAUDE.md §5 (**SOURCED**, **INFERRED**, **SPECULATIVE**).

**Citations and their limits.** The keys used here are [@amara2008], [@kennedy2001], [@brynjarsdottir2014], [@frazier2020], [@coles1991], [@cranmer2020], [@tejerocantero2020], [@yao2018] and [@yantovskibarth2026], all verified in `report/references_verified.csv`: the DOIs against Crossref (P1), and arXiv:2611.33282 by the technical lead via the arXiv API on 1 Jan 2027 (P3b; export.arxiv.org is unreachable from this machine).
- Read status (from `report/references_verified.csv`):
  - abstract only: [@amara2008], [@frazier2020], [@coles1991], [@cranmer2020];
  - read in full: [@brynjarsdottir2014] (user's PDF, author manuscript of 9 June 2014) and [@yantovskibarth2026] (READING_LIST);
  - read §1.1: [@yao2018];
  - verified bibliographically but not read: [@kennedy2001], [@tejerocantero2020].
- Statements attributed to a paper that was not read, or read only in the abstract, give the standard form only.
- The pointer to §4.2 of [@brynjarsdottir2014] comes from the M8 task brief. The paper is recorded as read in full by the user, but the pointer was not checked against the text in writing this section.
- Estimator (a) is attributed to [@yantovskibarth2026] (arXiv:2611.33282), §2, where CLAUDE.md §2 and §3e place it: the estimator is exact for a Gaussian likelihood. The condition that $C$ must not depend on $\theta$ is our own derivation and could not be checked against the paper (CLAUDE.md §3e). The derivation is kept in Appendix 3.A.5.

---

## 3.1 Testbed

### 3.1.1 Gaussian random field

$$
P(k;\theta) = A\,(k/k_0)^{-n}, \qquad \ln P(k;\theta) = g(k)^\top\theta, \qquad g(k) = (1,\,-\ln k)^\top, \qquad \theta = (\ln A,\, n),\ \ \theta_0 = (0,\,2). \tag{T1}
$$

**Symbols.**
- $k = |\mathbf k|$ is the wavenumber and $k_0$ the pivot. **The code hard-wires $k_0 = 1$**: it builds $P = \exp(\ln A - n\ln k)$.
- $g$ is the log-tangent (design) vector and $\theta_0$ the fiducial.

**Code.** `spectra.py:design` ($g$); `m7.py:summaries_at` and `fields.py:field_from_ft` (the spectrum that generates the maps); `spectra.py:TH0`.

**Status.** Model definition, SOURCED from CLAUDE.md §2.

**Geometry** (CLAUDE.md §3a, SOURCED; `configs/wp1_lognormal.yaml`, `configs/wp2_npe.yaml`):
- pixel size $\Delta_{\rm pix} = 0.4$ and $N \in \{64, 128, 256, 512\}$, so $L = N\Delta_{\rm pix}$;
- $k_f = 2\pi/L$ and $k_{\rm Nyq} = \pi/\Delta_{\rm pix} \approx 7.85$;
- analysis range $k \in [2k_f,\, k_{\max} = 5]$;
- $N \in \{64, 128\}$ for the NPE stages.

**Prior boxes** (SOURCED: `configs/wp2_npe.yaml`, `configs/m7_npe3x.yaml`):
- training: $\ln A \in [-1, 1]$, $n \in [1, 3]$;
- widened (remedy "widen"): $\ln A \in [-3, 3]$, $n \in [-1, 5]$.

A field realisation is $\delta_{\mathbf k} = \sqrt{P(k)\,N^2/L^2}\;Z_{\mathbf k}$ with $Z$ the FFT of white noise and $\delta_{\mathbf 0} = 0$ (`fields.py:gaussian_field`, `fields.py:field_from_ft`). Reusing the same $Z$ at different $\theta$ or under different discrepancies gives **common random numbers**, and hence paired simulations (`fields.py:white_noise_ft`; `m7.py:summaries_at` seeds by [seed, N, tag, batch] and not by profile).

**Binned spectrum and its exact law.** Bin $b$ holds $n_b$ independent half-plane lattice modes. The grid uses lattice counts, the continuum count $N_b$ is kept only for the pilot geometry, and bins are merged until each holds at least 8 modes:

$$
\hat P_b = \frac{1}{n_b}\sum_{\mathbf k \in b} |\delta_{\mathbf k}|^2, \qquad \hat P_b \sim \mu_b(\theta)\;\mathrm{Gamma}(n_b,\,1/n_b), \qquad \mu_b(\theta) = \frac{1}{n_b}\sum_{\mathbf k\in b} P(k;\theta), \qquad N_b = \frac{(k_{\rm hi}^2 - k_{\rm lo}^2)L^2}{8\pi}. \tag{T2}
$$

**Code.** `spectra.py:lattice`, `Lattice.bins` ($n_b$, merging), `GridBins.mean` ($\mu_b$), `GridBins.sample` and `spectra.py:sample_binned` (gamma draws), `spectra.py:make_bins` ($N_b$, pilot), `fields.py:binned_power_r` ($\hat P_b$ from maps).

**Status.** Standard, no verified reference. The step from the exponential law of $|\delta_{\mathbf k}|^2$ to the gamma law is derived here (3.A.1).

### 3.1.2 Lognormal field and per-map normalisation

$$
x = \frac{e^{g}}{\overline{e^{g}}}, \qquad \overline{e^{g}} = \frac{1}{N^2}\sum_{\text{pixels}} e^{g}, \tag{T3}
$$

**Symbols.** $g$ is a zero-mean Gaussian map with spectrum (T1), possibly modified by a discrepancy profile, and the bar is the mean over the map's own pixels, so that $\bar x = 1$ exactly for every map.

**Code.** `fields.py:lognormal_from_gaussian` (with `normalize=True`, the default).

**Status.**
- The lognormal model of the density field is standard ([@coles1991], abstract read).
- **Per-map normalisation is a project decision** (CLAUDE.md §3f, F2). It replaced $x = e^{g - \sigma^2(\theta)/2}$, which made $\overline{\ln x} = -\sigma^2(\theta)/2$ hold exactly for every map, because the $k = 0$ mode of $g$ is zero. That is a noise-free function of $\theta$, absent from real data. SOURCED: CLAUDE.md §3f, F1, with an s.d. across maps of $3.1\times10^{-8}$.
- `normalize=False` reproduces the old simulator for controls only.

### 3.1.3 Summaries

All NPEs and templates work in log-summary space. **Code:** `m7.py:summaries_at` returns $\ln s$; `summaries.py:summarize` computes the summaries.

$$
s_{\rm PS} = \big(\ln \hat P_b\big)_b, \qquad
s_{\ell_1} = \Big(\ln \tfrac{1}{N^2}\textstyle\sum_{\rm pix}\big|G_{\sigma_j}\!*x - G_{\sigma_{j+1}}\!*x\big|\Big)_{j=1}^{4}, \qquad
z = \mathrm{CNN}\big(\operatorname{asinh}(x-1)\big)\in\mathbb R^{16}. \tag{T4}
$$

**Symbols.**
- $G_\sigma*$ denotes Gaussian smoothing with $\sigma \in \{1,2,4,8,16\}$ pixels. The $\ell_1$ bands are differences of consecutive smoothings.
- **Peak counts** were used in WP1 only: 8-neighbour local maxima of the $\sigma = 1$ px map, counted in 9 height bins. The bins were set in units of the fiducial s.d. in M2, and from M2c on at A1 quantiles.
- The CNN has a 16-dim output and 66k parameters, and is trained end to end with a MAF on $z$.

**Code.** `summaries.py:smooth_bank`, `wavelet_l1`, `peak_counts`, `peak_quantile_edges`, `power_spectrum`; `nets.py:make_cnn`, `nets.py:prep` (the asinh input transform), `nets.py:train_cnn`.

**Status.** Project design choices, fixed a priori (SOURCED: the `summaries.py` module docstring and CLAUDE.md §3b).

---

## 3.2 Misspecification as a summary-space discrepancy

### 3.2.1 Mean model, tangent, covariance, discrepancy

$$
\mu(\theta) = \mathbb E_{P^{(0)}_\theta}[s], \qquad J = \partial\mu/\partial\theta^\top\big|_{\theta_0}\in\mathbb R^{d\times p}, \qquad C = \operatorname{Cov}_{P^{(0)}_{\theta_0}}[s], \qquad \Delta = \mathbb E_{P^*}[s] - \mu(\theta_0). \tag{T5}
$$

**Symbols.** $P^{(0)}$ is the training simulator, $P^*$ the process that generated the observation (emulated by an alternative simulator), $d = \dim s$ and $p = 2$.

**Code.**
- Simulated version: `geometry.py:estimate_geometry` and `_prepare`. $J$ comes from central differences with common random numbers, $C$ from 2,000 fiducial maps.
- Analytic PS version: $J = g$ and $C^{-1} = \mathrm{diag}(n_b)$ to leading order, in `geometry.py:projector` and `spectra.py:binned_info`.
- The inverse covariance is Hartlap-corrected, $\widehat{C^{-1}} = \frac{n-d-2}{n-1}\hat C^{-1}$, in `geometry.py:hartlap_inverse` (status: standard correction, no verified reference).

**Status.** Definitions, SOURCED from CLAUDE.md §2. The link to model discrepancy is below.

**Relation to model discrepancy** (SOURCED, standard form, papers not read). In the calibration framework of [@kennedy2001], an observation is modelled as simulator output plus a discrepancy term plus noise. Here that discrepancy is carried in summary space as $\Delta$. The non-identifiability between the discrepancy and the physical parameters that [@brynjarsdottir2014] discusses (task brief: §4.2, unchecked) is, in first-order form, exactly the component $\Pi\Delta$ below: the part of the discrepancy that a parameter shift can mimic. INFERRED (our mapping).

### 3.2.2 Fisher matrix, projector, absorbed and detectable parts

$$
F = J^\top C^{-1} J, \qquad \Pi = F^{-1}J^\top C^{-1}, \qquad \theta^\dagger - \theta_0 \approx \Pi\Delta, \qquad b_k = \frac{(\Pi\Delta)_k}{\sigma_k},\ \ \sigma_k = \sqrt{(F^{-1})_{kk}}, \qquad \Delta_\perp = (I - J\Pi)\Delta. \tag{T6}
$$

**Symbols.**
- $\Pi$ is the $C^{-1}$-orthogonal projector onto the tangent space, expressed in parameter coordinates.
- $\Pi\Delta$ is the **absorbed** shift and $b$ the standardised first-order bias.
- $\Delta_\perp$ is the **detectable** residual. It satisfies $J^\top C^{-1}\Delta_\perp = 0$.

**Code.**
- `geometry.py:linear_geometry` (general $J$, $C$), `geometry.py:projector` and `geometry.py:analyze` (analytic PS);
- `spectra.py:fisher` (continuum, $F = \sum_b N_b g_b g_b^\top$), `spectra.py:binned_info` (lattice);
- `spectra.py:linear_shift` ($b_{\rm lin} = F^{-1}\sum_b N_b g_b \ln(P^*_b/P_{\theta_0,b})$);
- `influence.py:fisher_prediction` (the same formula used as a WP2 baseline).

**Status.** Standard: the first-order systematic-bias ("Fisher bias") formula of [@amara2008], abstract read. The decomposition into $\Pi\Delta$ and $\Delta_\perp$ is its geometric reading (CLAUDE.md §1, §2).

**Pseudo-true value** (exact, analytic PS):

$$
\theta^\dagger = \arg\min_\theta \sum_b n_b\Big[\ln\mu_b(\theta) + \mu^*_b/\mu_b(\theta)\Big], \tag{T7}
$$

This is the minimiser of the expected Whittle/gamma negative log-likelihood under $P^*$.

**Code.** `spectra.py:pseudo_true_shift` (continuum), `spectra.py:pseudo_true_binned` and `spectra.py:fit_binned` (lattice).

**Status.** Standard: the concentration of a misspecified posterior on a pseudo-true value ([@frazier2020], abstract read). The explicit Whittle form is SOURCED from CLAUDE.md §2.

**Residual identity** (why the fit residual is not a bias estimate):

$$
b_{\rm res} \equiv F^{-1}\sum_b N_b g_b r_b = b_{\rm lin} - (\theta^\dagger - \theta_0), \qquad r = \ln P^* - \ln P_{\theta^\dagger}. \tag{T8}
$$

**Code.** `spectra.py:residual_shift`; tested in `tests/test_geometry.py`.

**Status.** Derived here (3.A.4; SOURCED as a fact in CLAUDE.md §3).

### 3.2.3 Noncentrality and detectability

$$
\lambda = n\,\Delta_\perp^\top C^{-1}\Delta_\perp, \qquad \gamma^2 = \frac{\lambda}{\max_k b_k^2}, \qquad \gamma^2_M = \frac{\lambda}{(\theta^\dagger-\theta_0)^\top F\,(\theta^\dagger-\theta_0)} \le \gamma^2. \tag{T9}
$$

**Symbols.**
- $n$ is the number of independent modes or patches. **In the code $C$ is the covariance of one map's summary, so $n$ is already inside $C^{-1}$** (`geometry.py:LinearGeometry`, the comment on `lam`).
- $\gamma^2$ is the primary definition (decision D, CLAUDE.md §2), and the 130/280 thresholds refer to it.
- Both ratios are NaN when $\max_k|b_k| < 10^{-12}$, because they are then 0/0.

**Code.**
- `geometry.py:linear_geometry` (linear $\lambda$, $\gamma^2$, $\gamma^2_M$) and `geometry.py:gamma2`, `geometry.py:gamma2_fisher` (with the NaN guard);
- analytic PS: `spectra.py:noncentrality`, the exact Whittle form $\lambda = \sum_b N_b(P^*_b/P_{\theta^\dagger,b} - 1)^2$, whose first order is `Decomposition.lam_lin`.

**Status.**
- $\lambda$ as a noncentrality is standard, no verified reference.
- $\gamma^2$ and $\gamma^2_M$ are project definitions (CLAUDE.md §2, decision D). The inequality $\gamma^2_M\le\gamma^2$ is derived here by Cauchy–Schwarz (3.A.2).
- The **area independence** of $\gamma^2$ for Gaussian summaries is derived here (3.A.2).

**The requirement $\gamma^2 \ge 130$.** A goodness-of-fit test has power $\beta$ against noncentrality $\lambda$ when $\lambda \ge \lambda_\beta$. To flag a bias as small as $b_{\rm tol}$, the test needs $\gamma^2 b_{\rm tol}^2 \ge \lambda_\beta$:

$$
\gamma^2 \ \ge\ \gamma^2_{\rm req} = \frac{\lambda_\beta(\nu,\alpha)}{b_{\rm tol}^2}, \qquad \Pr\!\big[\chi'^2_\nu(\lambda_\beta) > \chi^2_{\nu,1-\alpha}\big] = \beta. \tag{T10}
$$

**Values.**
- With $\nu = 18$, $\alpha = 0.05$ and $b_{\rm tol} = 0.3$: $\beta = 0.5$ gives $\lambda_{0.5} = 11.73$ and $\gamma^2_{\rm req} = 130.3$; $\beta = 0.9$ gives $\lambda_{0.9} = 25.16$ and $\gamma^2_{\rm req} = 279.5$. INFERRED: computed with the committed `evidence.py:lambda_beta_chi2`.
- The rounded values 130 and 280 are fixed in `configs/thresholds.yaml` (SOURCED).
- Status: derived here (3.A.3).

**Caveats** (SOURCED: CLAUDE.md §3b, §3c).
- The 18-dof figure is the pilot's GoF test. Summaries with a larger effective dimension need a larger $\lambda$ for the same power, so using 130 is conservative for the verdict "no summary reaches the requirement".
- The verdict tables also report a Monte Carlo $\lambda_\beta$ that does not assume a $\chi^2$ null: `evidence.py:lambda_beta_mc`, reported in `results/summary/wp1_dp1_mc.csv`.

---

## 3.3 Influence maps and templates (WP2)

### 3.3.1 Influence map and template propagation

$$
I = \frac{\partial\,\mathbb E_q[\theta\mid s]}{\partial s^\top}\in\mathbb R^{p\times d}, \qquad \hat b = \frac{I\,\hat\Delta_K}{\sigma}, \qquad \hat\Delta_K = \frac1K\sum_{i=1}^{K}\big[s^{\rm alt}_i - s^{(0)}_i\big]_{\theta_{\rm ref}}. \tag{T11}
$$

**Symbols.**
- $q$ is the amortised posterior, and the division by $\sigma$ is componentwise ($\sigma$ = posterior s.d.).
- $\hat\Delta_K$ is the template: the mean difference between $K$ runs of the alternative simulator and of the training simulator at $\theta_{\rm ref}$.
- *Paired:* both runs use the same seeds (common random numbers).
- *Unpaired:* $K$ alternative runs with independent seeds against $M_{\rm base} = 1000$ base runs.

**Code.**
- `influence.py:template` (paired mean difference), `m7.py:paired_template` (cumulative $K = 1..5$ at $\theta_{\rm ref}$);
- `wp2.py:run_cell_m4` (both designs, `design` = paired / unpaired);
- `influence.py:band_contributions` (scale-band decomposition of $I\hat\Delta$).

**Status.** The influence map is the standard sensitivity of a posterior mean. Its use with templates is SOURCED from CLAUDE.md §2 and the proposal §2. Prediction from the **fit residual** instead of a template is excluded by (T8).

**Estimator (a), covariance form:**

$$
I_a = \operatorname{Cov}_{q(\theta\mid s)}\big(\theta,\; s(\theta)\big)\,C^{-1}, \tag{T12}
$$

**Symbols.** $s(\theta)$ is a forward simulation at a posterior draw $\theta$ (512 draws in M4; 20,000–80,000 in the controls).

**Notation.** CLAUDE.md §2 writes this as $\operatorname{Cov}_q(\theta, C^{-1/2}s)$, i.e. in whitened coordinates. Propagating a whitened template gives the same $\hat b$: $\operatorname{Cov}(\theta, C^{-1/2}s)\,C^{-1/2}\Delta = \operatorname{Cov}(\theta,s)\,C^{-1}\Delta$.

**Code.** `influence.py:influence_covariance`.

**Status.** Standard for a Gaussian likelihood ([@yantovskibarth2026], §2, as attributed in CLAUDE.md §2 and §3e). The condition of a $\theta$-independent $C$ is derived here (3.A.5) and was not checked against the paper. M4c tested the assumption (`results/summary/m4c_ladder.csv`, CLAUDE.md §3e).

**Estimator (b), finite-difference Jacobian:**

$$
(I_b)_{:,j} = \frac{\mathbb E_q[\theta\mid s_0 + h_j e_j] - \mathbb E_q[\theta\mid s_0 - h_j e_j]}{2h_j}, \tag{T13}
$$

**Symbols.** $2d$ posterior evaluations with 2,000 samples each, at the reference summary $s_0$.

**Code.** `influence.py:influence_jacobian`.

**Status.** Standard central difference. It is exact for the map the NPE actually implements, up to Monte Carlo and step error.

**Map comparison** (headline metric from m5-fix D3):

$$
\frac{\|(I_a - I_b)\,C^{1/2}\|_F}{\|I_b\, C^{1/2}\|_F}. \tag{T14}
$$

**Code.** `influence.py:whitened_map_difference`.

**Status.** Project definition (CLAUDE.md §3f D3).

### 3.3.2 Baselines, error and the unpaired floor

$$
\hat b^{\rm direct} = \frac1K\sum_{i}\Big(\mathbb E_q[\theta\mid s^{\rm alt}_i] - \mathbb E_q[\theta\mid s^{(0)}_i]\Big)/\sigma, \qquad
\hat b^{\rm Fisher} = F^{-1}J^\top C^{-1}\hat\Delta_K/\sigma, \qquad
\varepsilon = \frac{\|\hat b - b\|}{\|b\|}. \tag{T15}
$$

**Symbols.** The truth $b$ is the mean paired difference of posterior means over 200 realisations, in $\sigma$ units. The norm runs over $(\ln A, n)$. The "band" is $0.1 \le \|b\| \le 1$.

**Code.** `influence.py:direct_shift`, `influence.py:fisher_prediction`, `influence.py:relative_error`; case-level assembly in `wp2.py:run_cell_m4`.

**Status.**
- The Fisher baseline is [@amara2008] (standard).
- The direct baseline and the relative error are project definitions (CLAUDE.md §2, PLAN M4).

**Unpaired noise floor:**

$$
\operatorname{sd}\big(\hat b_k\big) \approx \frac{1}{\sqrt K}, \qquad \mathbb E\,\varepsilon \;\gtrsim\; \frac{1}{|b|_\sigma\sqrt K}, \tag{T16}
$$

$|b|_\sigma$ is the bias in posterior-s.d. units. The 0.25 bar therefore needs $|b|_\sigma \gtrsim 4/\sqrt K$.

**Code.** Measured by `wp2.py:error_by_bin` and `wp2.py:a1_floor_table`, in `results/summary/m4b_error_by_b_bin_unpaired.csv` and `m4b_a1_noise_floor.csv`.

**Status.** Derived here (3.A.6). It was pre-registered in PLAN.md M4b (a).

**Empirical check.** The A1 floor has a per-component s.d. of 0.98–1.03, 0.44–0.47 and 0.21–0.22 at $K = 1, 5, 25$ (SOURCED: CLAUDE.md §3f D1, `m4b_a1_noise_floor.csv`), which is $1/\sqrt K$.

### 3.3.3 First-order flag v2

$$
\text{flag} = \mathbb 1\Big[\|\hat b^{\rm direct} - \hat b^{(b)}\| > 0.25\,\|\hat b^{(b)}\|\Big], \qquad \text{genuine failure} = \mathbb 1\Big[\|I_b\,d_{\rm true} - b\| > 0.25\,\|b\|\Big]. \tag{T17}
$$

**Symbols.** $d_{\rm true}$ is the noise-free template. The flag measures the gap between the full NPE response and its linearisation, i.e. the second-order term.

**Code.** `wp2.py:flag_v2_table`.

**Status.** Project definition (CLAUDE.md §3d, §3e). The rule "hit ≥ 0.8 at false alarms ≤ 10%" is in `docs/M7_protocol_DRAFT.md` §4.4.

**Why it is paired-only** (INFERRED, CLAUDE.md §3e). The gap is quadratic in the whole template. An unpaired template carries noise of order $\sigma/\sqrt K$, whose own curvature term dominates the gap.

---

## 3.4 Neural posterior estimation and calibration

**Estimator:**

$$
\hat\phi = \arg\max_\phi\ \mathbb E_{\theta\sim\pi,\ x\sim P^{(0)}_\theta}\big[\ln q_\phi(\theta\mid s(x))\big], \qquad q_{\rm ens}(\theta\mid s) = \frac13\sum_{i=1}^3 q_{\phi_i}(\theta\mid s). \tag{T18}
$$

**Symbols.**
- $q_\phi$ is a masked autoregressive flow on the log summary: sbi 0.28.1, $5\times10^4$ prior simulations, early stopping.
- For the CNN, a zuko MAF on $z$ is trained jointly with the CNN.
- The ensemble is the equal-weight mixture of 3 seeds.

**Code.** `npe.py:train_npe`, `npe.py:EnsemblePosterior`, `nets.py:train_cnn`, `nets.py:CnnPosterior`. Box-projected sampling for remedies: `m7.py:BoxEnsemble`.

**Status.** Standard. NPE is surveyed in [@cranmer2020] (abstract read), and the software is [@tejerocantero2020] (verified, not read).

**HPD credibility and coverage:**

$$
f_i = \Pr_{\theta\sim q(\cdot\mid s_i)}\big[q(\theta\mid s_i) > q(\theta^*_i\mid s_i)\big], \qquad \mathrm{cov}(c) = \frac1n\sum_i \mathbb 1[f_i \le c], \qquad \mathrm{se} = \sqrt{c(1-c)/n}. \tag{T19}
$$

**Symbols.** $\theta^*_i$ is the generating value, estimated from 1,000 posterior samples. A truth outside the prior box has density 0 and $f = 1$, i.e. it is not covered.

**Code.** `npe.py:calibration` (f_hpd; also SBC ranks and TARP), `npe.py:coverage`, `npe.py:coverage_report`, `m7.py:evaluate`.

**Status.** Standard Monte Carlo HPD coverage; no verified reference (the TARP and SBC papers were unreachable in P1). The acceptance criteria are in CLAUDE.md §3c.

**Error metric and the noise floor of a calibrated posterior mean:**

$$
e = \frac{1}{p}\sum_{k=1}^{p}\frac{|\mathbb E_q[\theta_k\mid s] - \theta^*_k|}{\sigma_k}, \qquad \mathbb E\,e = \sqrt{2/\pi} = 0.798 \ \ \text{for a calibrated Gaussian posterior.} \tag{T20}
$$

**Symbols.** $\sigma_k$ is the s.d. of the unchanged ("none") posterior at the mean base-simulator summary at $\theta^*$. It is the same unit for every remedy (CLAUDE.md §3k).

**Code.** `m7.py:evaluate` (signed error $(\text{mean}-\theta^*)/\sigma$; scripts take the mean of absolute values).

**Status.** Derived here (3.A.7).

**Empirical check** (SOURCED: `results/summary/m7_dev_noise_floor.csv`). The matched-A1 error is 0.775–0.857 per cell. Every cell's interval contains 0.798, and the pooled value is 0.801 [0.772, 0.828].

**Consequence** (derived in 3.A.7; tested in `tests/test_m7.py`). For a shift $b \gg 1$, removing the shift lowers the error by $|b| - 0.798$, not by $|b|$. This is the erratum to §3k's prediction 2.

---

## 3.5 Remedies (M7)

**Widen.** The same architecture is retrained on the 3× box (T1) and used as a 3-seed mixture.
- **Code:** `configs/m7_npe3x.yaml` and `scripts/train_npe.py`; evaluated in `scripts/run_m7_dev.py`.
- **Status:** project remedy (CLAUDE.md §3k).

**Template-corrected posterior:**

$$
q_c(\theta\mid x) = q\big(\theta \,\big|\, s(x) - \hat\Delta_K(\theta_{\rm ref})\big), \qquad \theta_{\rm ref} = \mathbb E_q[\theta\mid s(x)]\ \ \text{(one step, primary)}, \qquad K = 5. \tag{T21}
$$

**Symbols.** $\hat\Delta_K$ is the paired template (T11) of the assumed discrepancy, at amplitude $m$. The M7 secondary analysis uses $\theta_{\rm ref} = \theta^*$ (the oracle).

**Code.** `m7.py:paired_template`; correction and evaluation in `scripts/run_m7_dev.py`.

**Status.** Project remedy (CLAUDE.md §3k).

**Residual bias and floor.** These are the verdict statistics of §3k Part B and §3m:

$$
\rho_g = \Big\|\frac1R\sum_{r=1}^{R}\frac{\mathbb E_{q_c}[\theta\mid x_{g,r}] - \theta^*_g}{\sigma}\Big\|, \qquad \text{excess}_g = \rho_g - \mathrm{floor}, \tag{T22}
$$

**Symbols.**
- $g$ is a group (cell or unit, $\theta_0$, profile, amplitude) and $R = 40$ realisations.
- The **floor** is the same statistic for the matched A1 group (no discrepancy, no correction). It is pooled in M7 and cell-matched in M7b.

**Code.** `scripts/diagnostics/m7_44_stats.py` (M7 dev values), `scripts/m7_partB_verdicts.py` (M7 verdicts), `scripts/run_m7b_heldout.py:stats_from` (M7b).

**Status.** Project definition (`docs/M7_protocol_DRAFT.md` §4.4; CLAUDE.md §3m).

**Trust mixture:**

$$
q_p(\theta\mid x) = p\,q\big(\theta\mid s - \hat\Delta_5(\theta_{\rm ref})\big) + (1-p)\,q(\theta\mid s), \qquad \mathbb E_{q_p}[\theta] = p\,\mathbb E_{q_c}[\theta] + (1-p)\,\mathbb E_{q}[\theta]. \tag{T23}
$$

**Code.** `m7.py:mixture_remedy`. It takes the first $\mathrm{round}(pS)$ samples of $q_c$ and $S - \mathrm{round}(pS)$ of $q$; the HPD credibility uses the mixture density.

**Status.** Project remedy (CLAUDE.md §3k addendum). It is closely related to averaging predictive distributions, but **not** stacking as defined in [@yao2018]: here $p$ is a trust prior, not weights fitted to data. INFERRED; [@yao2018] is verified but not read, and the relation is only noted here, not used.

**Harm, gain and break-even trust:**

$$
\mathrm{harm}_{A1} = \bar e_{A1}(q_c) - \bar e_{A1}(q), \qquad \mathrm{gain}_{D1} = \bar e_{D1}(q) - \bar e_{D1}(q_c), \qquad p^* = \frac{\mathrm{harm}_{A1}}{\mathrm{harm}_{A1} + \mathrm{gain}_{D1}}, \tag{T24}
$$

**Symbols.** $\bar e$ is the mean error (T20) over a class. D1 is the discrepant data with its own template, and A1 the matched undiscrepant data corrected with the same template.
- $p^* = 0$ if harm ≤ 0, and $p^*$ is undefined if gain ≤ 0.
- Correcting lowers the expected error exactly when the trust probability $p$ that the discrepancy is present exceeds $p^*$.

**Code.** `m7.py:pstar`.

**Status.** Derived here (3.A.8).

**Why $p = 0.5$: minimax, and calibrated at every evaluation mix when harm and gain mirror each other.** Consider the *mirror model*: an exact paired template, a locally linear response, and Gaussian posteriors of fixed shape whose noise is symmetric about the truth. Then:

1. $p^* = \tfrac12$;
2. $\max_{\pi\in[0,1]}\big[\pi\,\bar e_{D1}(q_p) + (1-\pi)\,\bar e_{A1}(q_p)\big]$ is minimised at $p = \tfrac12$;
3. $q_{1/2}$ has the same HPD coverage on D1 and on A1, hence the same coverage at every evaluation mix $\pi$. It is calibrated at every $\pi$ because it is exact at $\pi = \tfrac12$.

**Status.** Derived here (3.A.9).

**Empirical check** (SOURCED: `results/summary/m7_mix_M4_grid.csv`, CLAUDE.md §3k addendum).
- On dev, the $p = 0.5$ mixture's HPD68/95 error lies between −0.005 and −0.001 at every $\pi$.
- On the held-out family the registered row failed: max |coverage error| 0.0477 (`results/summary/m7_partB_verdicts_dev_heldout.csv`; final).
- With amplitude-free copies collapsed (EXPLORATORY) the value is 0.0168 (`results/summary/m7b_s4_0_collapsed.csv`).
- The failures concentrate in pixel operators, where the mirror assumption (exact template) fails (EXPLORATORY diagnostics, CLAUDE.md §3k).

---

## 3.6 Template sensitivity and the iterated template (M7b)

**Template sensitivity:**

$$
A_{jk} = \Big(\Pi\,\frac{\partial\Delta}{\partial\theta_k}\Big)_j\frac{\sigma_k}{\sigma_j}, \qquad D = \|A\|_2, \qquad \frac{\partial\Delta}{\partial\theta_k}\approx\frac{\bar\Delta(\theta_0+\sigma_k e_k) - \bar\Delta(\theta_0-\sigma_k e_k)}{2\sigma_k}. \tag{T25}
$$

**Symbols.**
- $\bar\Delta$ is the mean over $K = 100$ paired runs, with the same seeds at every point.
- $\Pi$ is computed at $\theta_0$, with a Hartlap-corrected $C$.
- $D$ is the largest shift of the absorbed template bias, in $\sigma_j$, per $\sigma_k$ of error in $\theta_{\rm ref}$. $D_{\max}$ is the maximum over the five M7 $\theta_0$.

**Code.** `m7.py:template_sensitivity` (with a 90% bootstrap over the $K$ runs).

**Status.** Project definition (CLAUDE.md §3l, stage 1).

**One-step error and the iteration:**

$$
\theta_{\rm ref}^{(0)} = \mathbb E_q[\theta\mid s], \qquad \theta_{\rm ref}^{(t+1)} = \mathbb E_q\big[\theta \,\big|\, s - \hat\Delta_K(\theta_{\rm ref}^{(t)})\big], \qquad \|\epsilon^{(t)}\| \lesssim D^{\,t}\,\|b\|\ \ (\epsilon^{(t)} = \text{error of }\theta_{\rm ref}^{(t)}\text{ due to }\theta_{\rm ref},\ \sigma\text{ units}). \tag{T26}
$$

**The rule as coded.** The one-step residual is $\approx D\|b\|$. The iteration stops at $\max_j|\Delta\theta_{{\rm ref},j}|/\sigma_j < 0.1$ or after 5 corrections; an observation that has not converged keeps its last iterate.

**Code.** `m7.py:iterate_template`.

**Status.** Derived here (3.A.10): a linearisation plus a contraction (Banach fixed-point) argument. The assumptions are:
- (i) the map $\theta_{\rm ref}\mapsto\mathbb E_q[\theta\mid s-\hat\Delta(\theta_{\rm ref})]$ is a contraction, with Lipschitz constant $D_{\rm path} < 1$ on a region containing the whole path, not only at $\theta_0$;
- (ii) the posterior-mean response to a summary shift is $\approx\Pi$ (linear, efficient summary);
- (iii) template and NPE Monte Carlo noise is small compared with $D^t\|b\|$.

**Where it breaks** (SOURCED: CLAUDE.md §3l stage 3b, `results/summary/m7b_s3b_pt_T20.csv`).
- For the dev operator Pt ($D$ up to 0.79, with a wide spread across $\theta_0$), 20 corrections did worse than 5: the population residual went from 0.207 at $t = 5$ to 0.255 at $t = 20$, against an oracle of 0.154.
- In 7 of 13 cells $D_{\max}^{20}\|b\| \le 0.1$ predicted success, yet the cells missed the floor + 0.05 bar.
- INFERRED reading: when (i) fails because $D$ is large and varies with $\theta$, the iteration converges to a fixed point of the non-linear map that is not $\theta^*$. The bound $D^t\|b\|$ holds only for the first 2–4 corrections, where the linear picture is still valid.

**Gate and its observable version:**

$$
P = D_{\max}^{5}\ \mathrm{median}_g\,\|b_g\|, \qquad \hat P = D_{\max}^{5}\ \mathrm{median}_g\,\hat b_g, \qquad \hat b_g = \Big\|\frac1R\sum_r\frac{\theta_{\rm iter}(x_{g,r}) - \theta_{\rm none}(x_{g,r})}{\sigma}\Big\|. \tag{T27}
$$

**Symbols.**
- The median runs over a unit's population groups; $T = 5$ is the number of corrections.
- The claim is limited to units with $P \le 0.1$ and bias ≤ 10σ; units outside are registered as predicted failures. SOURCED: user decisions of 30 Dec, CLAUDE.md §3m.
- $\hat P$ needs no truth.

**Code.**
- $P$: `scripts/run_m7b_heldout.py:job` (phase 1, with $D_{\max}$ from `m7.py:template_sensitivity`).
- $\hat P$: `scripts/diagnostics/m7b_diag.py` (EXPLORATORY).

**Status.** $P$ is the 3.A.10 bound evaluated at $t = 5$ with $D_{\max}$ in place of $D_{\rm path}$: derived here, heuristic.

**Empirical check** (EXPLORATORY: `results/summary/m7b_diag_b_units.csv`, CLAUDE.md §3m). $P$ and $\hat P$ agree in all 82 units with a $P$ (Spearman 1.000). INFERRED: this is mostly because $D_{\max}^5$ spans orders of magnitude.

---

## 3.7 Statistics used in the verdicts

**Cluster bootstrap with percentile intervals:**

$$
\hat\vartheta^{*}_b = \vartheta\big(\{\text{clusters resampled with replacement}\}\big),\ b = 1..B, \qquad \text{CI}_{1-\alpha} = \big[Q_{\alpha/2}(\hat\vartheta^*),\ Q_{1-\alpha/2}(\hat\vartheta^*)\big]. \tag{T28}
$$

**Code.**
- **M7 mixture** (95%): clusters are (cell, $\theta_0$, realisation), stratified by cell, $B = 2000$. `scripts/make_m7_mixture_summary.py:main`.
- **M7b** (90%): within each (unit, $\theta_0$) group the 40 realisations are resampled, and the matched A1 copy uses the same indices, $B = 1000$. `scripts/run_m7b_heldout.py:summarize` and `stats_from`.
- **Case bootstrap** (95%): `m7.py:case_bootstrap`. M6 scenario bootstrap: `regimes.py:bootstrap_mean`.

**Status.** Standard nonparametric bootstrap; no verified reference.

**Upward bias of a resampled group-mean norm near zero.** For $\hat m = m + \eta$ with $\eta$ zero-mean noise,

$$
\mathbb E\|\hat m\| \ \ge\ \|m\|, \qquad \mathbb E\|\hat m\|^2 = \|m\|^2 + \operatorname{tr}\operatorname{Cov}(\eta), \tag{T29}
$$

The bootstrap applies the same inequality once more, $\mathbb E^*\|\hat m^*\|\ge\|\hat m\|$. Near $\|m\| = 0$ the bootstrap distribution of an excess (norm − floor) therefore shifts upward, and a percentile interval can exclude its own point estimate.

**Example** (SOURCED: `results/summary/m7b_heldout_phase2_claims.csv`, CLAUDE.md §3m). The held-out C1 statistic is 0.0003 with 90% interval [0.0012, 0.0202]. The point estimate decides, as registered.

**Status.** Derived here (3.A.11).

**Wilson interval:**

$$
\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + z^2/n}, \qquad z = 1.96. \tag{T30}
$$

**Code.** `regimes.py:wilson`; `scripts/diagnostics/m7_partB_diagnostics.py:wilson`.

**Status.** Standard; no verified reference.

**Where it is used.**
- In M6 it is reported but **not used for inference**, because treating the 4,000 datasets of a batch as independent makes it 20–70× too narrow (CLAUDE.md §3i). The scenario bootstrap is used instead.
- It gives the CNN flag hit-rate interval [0.08, 0.64] (EXPLORATORY, §3k diag f).

**Spearman rank correlation** ($\rho$ = the Pearson correlation of ranks).

**Code.** `scipy.stats.spearmanr`, called in `scripts/run_m7b_heldout.py:summarize` (the M7b secondary statistic), `scripts/m7b_b_D.py`, `scripts/m7b_s3ac.py` and `scripts/diagnostics/m7b_diag.py`.

**Status.** Standard; no verified reference. It is never a verdict statistic: "secondary, not a verdict" (CLAUDE.md §3m).

---

## Appendix 3.A Derivations (all "derived here"; INFERRED)

**3.A.1 Gamma law of the binned spectrum (T2).**
1. For a Gaussian field, each half-plane Fourier mode has independent real and imaginary parts $\sim N(0, P(k)/2)$ in the normalisation of `fields.py`. Hence $|\delta_{\mathbf k}|^2 = P(k)\,E_{\mathbf k}$ with $E_{\mathbf k}\sim\mathrm{Exp}(1)$, independent across half-plane modes.
2. A sum of $n_b$ independent $\mathrm{Exp}(1)$ variables is $\mathrm{Gamma}(n_b, 1)$.
3. If $P$ is constant on the bin, $\hat P_b = \frac{P_b}{n_b}\sum E_{\mathbf k}\sim P_b\,\mathrm{Gamma}(n_b, 1/n_b)$.
4. On the lattice, `GridBins.sample` draws $\sum_{\mathbf k}P(k)E_{\mathbf k}/n_b$ exactly, without the constant-$P$ step. Its mean is $\mu_b$ and its variance $\sum P^2/n_b^2$ (`GridBins.var`). ∎

**3.A.2 Area independence of $\gamma^2$, and $\gamma^2_M\le\gamma^2$ (T9).**
1. Take a summary averaged over $n$ independent patches, so that $C = C_1/n$ with $C_1$ fixed, and a discrepancy $\Delta$ fixed in the mean. Then $F = nJ^\top C_1^{-1}J$ and $\sigma_k \propto n^{-1/2}$.
2. $\Pi = F^{-1}J^\top C^{-1}$ does not depend on $n$, so $\Pi\Delta$ is fixed and $b_k = (\Pi\Delta)_k/\sigma_k\propto n^{1/2}$.
3. Likewise $\lambda = \Delta_\perp^\top C^{-1}\Delta_\perp \propto n$.
4. Hence $\gamma^2 = \lambda/\max_k b_k^2$ does not depend on $n$.
5. For the inequality, write $\delta\theta = \theta^\dagger - \theta_0$. Apply Cauchy–Schwarz in the inner product $\langle u, v\rangle_F = u^\top F v$ to $u = F^{-1}e_k$ and $v = \delta\theta$:
$$\delta\theta_k^2 = \big(e_k^\top\delta\theta\big)^2 = \langle F^{-1}e_k,\ \delta\theta\rangle_F^2 \le \big(e_k^\top F^{-1}e_k\big)\big(\delta\theta^\top F\delta\theta\big) = \sigma_k^2\,\delta\theta^\top F\delta\theta.$$
6. So $b_k^2 = \delta\theta_k^2/\sigma_k^2 \le \delta\theta^\top F\delta\theta$ for every $k$, hence $\max_kb_k^2\le\delta\theta^\top F\delta\theta$ and $\gamma^2_M\le\gamma^2$. Equality holds when $\delta\theta\propto F^{-1}e_k$.
7. The code guard is `tests/test_geometry.py:test_gamma2_M_not_above_gamma2`.
8. The exact (non-linear) $\lambda$ and $b$ follow the same scaling to leading order. The pilot shows 0.0285 at $L = 250$ and 0.0268 at $L = 2000$ (CLAUDE.md §3).
9. At fixed pixel size, M2 found that $\gamma^2$ is *not* area-independent, because the lower cutoff $2k_f$ moves with $L$ and the analysis range therefore changes with $n$ (CLAUDE.md §3b; H1 in reference/proposal.md l.62). That is why the corrected test M2c fixes $k\in[0.49, 5]$. ∎

**3.A.3 The requirement (T10).**
1. Suppose that under the null the GoF statistic is $\chi^2_\nu$, and under a discrepancy it is $\chi'^2_\nu(\lambda)$.
2. Power $\beta$ at level $\alpha$ requires $\lambda \ge \lambda_\beta$, where $\lambda_\beta$ solves $\Pr[\chi'^2_\nu(\lambda_\beta) > \chi^2_{\nu,1-\alpha}] = \beta$.
3. A bias of size $|b| = b_{\rm tol}$ comes with $\lambda = \gamma^2 b_{\rm tol}^2$, by the definition of $\gamma^2$, taking $\max_k b_k = b_{\rm tol}$.
4. Protection therefore needs $\gamma^2 \ge \lambda_\beta/b_{\rm tol}^2$.
5. With $\nu = 18$, $\alpha = 0.05$: $\lambda_{0.5} = 11.73$ and $\lambda_{0.9} = 25.16$, computed with `evidence.py:lambda_beta_chi2`. With $b_{\rm tol} = 0.3$ this gives 130.3 and 279.5. ∎

**3.A.4 Residual identity (T8).**
1. With $\delta = \ln P^* - \ln P_{\theta_0}$ and $\ln P_\theta = g^\top\theta$, the residual at $\theta^\dagger$ is $r = \delta - g^\top(\theta^\dagger - \theta_0)$.
2. Apply the linear operator $L(v) = F^{-1}\sum_b N_b g_b v_b$. Then $L(\delta) = b_{\rm lin}$, and $L(g^\top x) = F^{-1}\big(\sum_bN_bg_bg_b^\top\big)x = x$.
3. Hence $L(r) = b_{\rm lin} - (\theta^\dagger - \theta_0)$, exactly (in $\theta$ units; divide by $\sigma$ for standardised units). Code guard: `tests/test_geometry.py:test_residual_identity`. ∎

**3.A.5 Estimator (a) (T12).**
1. Let $q(\theta\mid s)\propto\pi(\theta)\,p(s\mid\theta)$. Differentiating $\mathbb E_q[\theta\mid s] = \int\theta\,\pi\,p\,d\theta\big/\int\pi\,p\,d\theta$ under the integral gives
$$\partial_s\mathbb E_q[\theta\mid s] = \mathbb E_q[\theta\,\partial_s\ln p(s\mid\theta)^\top] - \mathbb E_q[\theta]\,\mathbb E_q[\partial_s\ln p^\top] = \operatorname{Cov}_q\big(\theta,\ \partial_s\ln p(s\mid\theta)\big).$$
2. For $p(s\mid\theta) = N(\mu(\theta), C)$ with $C$ independent of $\theta$, the score is $\partial_s\ln p = -C^{-1}(s-\mu(\theta))$. Given $s$, the term $-C^{-1}s$ is constant, so $I = \operatorname{Cov}_q(\theta, \mu(\theta))\,C^{-1}$.
3. A forward simulation $s(\theta) = \mu(\theta) + \eta$ with $\eta$ independent of $\theta$ has $\operatorname{Cov}(\theta, s(\theta)) = \operatorname{Cov}(\theta,\mu(\theta))$. This gives (T12).
4. If $C$ depends on $\theta$ or the likelihood is not Gaussian, extra terms appear. The M4c ladder separates the two cases (`m4c_ladder.csv`, CLAUDE.md §3e). ∎

**3.A.6 Unpaired floor (T16).**
1. Unpaired, $\hat\Delta_K = \bar s^{\rm alt}_K - \bar s^{(0)}_{M}$ carries noise with covariance $C/K + C/M \approx C/K$ for $M = 1000 \gg K$.
2. Propagated by $I\approx\Pi$, valid for an efficient summary, the noise of $I\hat\Delta_K$ has covariance $\Pi C\Pi^\top/K = F^{-1}/K$.
3. So each component has s.d. $\sigma_k/\sqrt K$, i.e. $1/\sqrt K$ in $\sigma$ units, independent of the method, since direct, Fisher and both maps are all linear in $\hat\Delta_K$ to first order.
4. The relative error of a bias $|b|_\sigma$ is then of order $1/(|b|_\sigma\sqrt K)$.
5. Paired templates cancel the common noise: the variance of a paired difference is $\operatorname{Var}(s^{\rm alt}-s^{(0)})$ at equal seeds, which is small for a smooth transform of the same realisation. ∎

**3.A.7 Noise floor (T20).**
1. For a calibrated posterior that is Gaussian with s.d. $\sigma$, $\theta^* - \mathbb E_q[\theta\mid s]\sim N(0,\sigma^2)$ given $s$. So $Z = (\mathbb E_q - \theta^*)/\sigma\sim N(0,1)$.
2. Then $\mathbb E|Z| = 2\int_0^\infty z\,\phi(z)\,dz = 2\phi(0) = \sqrt{2/\pi} = 0.7979$. Averaging over the $p$ components keeps the mean.
3. With a shift $b$: $\mathbb E|b+Z| = b\,(2\Phi(b)-1) + 2\phi(b)$, which tends to $|b|$ for $|b|\gg1$. Removing the shift therefore gains $\mathbb E|b+Z| - \mathbb E|Z|\to|b| - 0.798$. ∎

**3.A.8 Break-even trust (T24).**
1. Let $p$ be the probability that the discrepancy is present. The expected change in error from correcting is
$$p\,(-\mathrm{gain}_{D1}) + (1-p)\,\mathrm{harm}_{A1}.$$
2. This is negative iff $p > \mathrm{harm}/(\mathrm{harm}+\mathrm{gain}) = p^*$, for positive harm and gain. ∎

**3.A.9 $p = 0.5$: mirror symmetry, minimax, calibration at every $\pi$.**
1. *Setting.* Work in $\sigma$ units relative to the truth, with one component (the argument is componentwise for diagonal shapes). Let $e\sim N(0,1)$ be symmetric and independent of class, and $\varphi$ the posterior shape, symmetric and the same in every case.
   - D1 (shift $b$, exact template): $q$ is centred at $e + b$ and $q_c$ at $e$.
   - A1 (no shift, the same template applied): $q$ is centred at $e$ and $q_c$ at $e - b$, because the correction moves the mean by $-b$ under linear response.
2. *$p^* = 1/2$.*
   - $\mathrm{harm}_{A1} = \mathbb E|e-b| - \mathbb E|e|$ and $\mathrm{gain}_{D1} = \mathbb E|e+b| - \mathbb E|e|$.
   - These are equal because $e \overset{d}{=} -e$, so $p^* = 1/2$.
3. *Minimax.*
   - By (T23) the mixture mean is at $e + (1-p)b$ under D1 and at $e - pb$ under A1.
   - So $L_{D1}(p) = \mathbb E|e+(1-p)b|$ and $L_{A1}(p) = \mathbb E|e-pb| = \mathbb E|e+pb|$.
   - $c\mapsto\mathbb E|e+c|$ is even and increasing in $|c|$. Hence $L_{D1}$ decreases and $L_{A1}$ increases in $p\in[0,1]$.
   - The worst case over the evaluation mix $\pi$ is $\max(L_{D1}, L_{A1})$, because the loss is linear in $\pi$. Its minimum is at the crossing $L_{D1}(p) = L_{A1}(p)$, i.e. $(1-p)|b| = p|b|$, so $p = 1/2$.
4. *Coverage at every $\pi$.*
   - At $p = 1/2$ the D1 mixture relative to the truth is $\tfrac12\varphi(\cdot - e) + \tfrac12\varphi(\cdot - e - b)$, and the A1 mixture is $\tfrac12\varphi(\cdot - e + b) + \tfrac12\varphi(\cdot - e)$.
   - The reflection $\theta\mapsto-\theta$ together with $e\mapsto-e$ maps one onto the other. HPD credibility of the truth (at 0) is invariant under reflection, and $e$ is symmetric. So $f$ has the same distribution under D1 and A1, and coverage is equal: $\mathrm{cov}_{D1}(c) = \mathrm{cov}_{A1}(c)$.
   - Coverage at mix $\pi$ is $\pi\,\mathrm{cov}_{D1} + (1-\pi)\,\mathrm{cov}_{A1} = \mathrm{cov}_{D1}$, the same for every $\pi$.
   - At $\pi = p = 1/2$ the mixture is the exact posterior over the two-class model (two exact component posteriors weighted by the true class probability; §3k addendum, M2). There coverage is nominal, hence it is nominal at every $\pi$.
5. *When it fails.* Any failure of the assumptions breaks the mirror: an inexact or $\theta$-dependent template (§3.6), a non-linear response, or shape changes. This is the INFERRED explanation of the held-out failure in the pixel families (EXPLORATORY, CLAUDE.md §3k). ∎

**3.A.10 Iterated template (T26).**
1. *Linearise.* Write $\hat\Delta(\theta_{\rm ref}) \approx \Delta(\theta^*) + G(\theta_{\rm ref}-\theta^*)$ with $G = \partial\Delta/\partial\theta^\top$, and assume a posterior-mean response $\approx\Pi$ to summary shifts (assumption ii).
2. The corrected mean is then $\mathbb E_q[\theta\mid s-\hat\Delta(\theta_{\rm ref})] \approx \theta^* + \sigma e - \Pi G(\theta_{\rm ref}-\theta^*)$.
3. In $\sigma$ units, with $\epsilon = (\theta_{\rm ref}-\theta^* - \sigma e)/\sigma$ the part of the reference error not due to noise: $\epsilon^{(t+1)} = -A\,\epsilon^{(t)}$, with $A$ as in (T25).
4. So $\|\epsilon^{(t+1)}\|\le D\|\epsilon^{(t)}\|$ and $\|\epsilon^{(t)}\|\le D^t\|\epsilon^{(0)}\|$.
5. The uncorrected mean has $\epsilon^{(0)} = b$, so the one-step residual is $\approx\|Ab\|\le D\|b\|$.
6. *Banach fixed point.* If $T(\theta) = \mathbb E_q[\theta\mid s-\hat\Delta(\theta)]$ is a contraction with constant $D_{\rm path}<1$ on a closed set that $T$ maps into itself and that contains the iterates, then $T$ has a unique fixed point there and the iterates converge to it geometrically.
7. In the linear model the fixed point is $\theta^*+\sigma e$, the same as the oracle.
8. *Assumption failures.*
   - With $D_{\rm path}\ge1$, or a non-linear $\Delta(\theta)$, the fixed point of the true map can differ from $\theta^*$, or the iteration can fail to settle.
   - Evaluating $D$ only at $\theta_0$ (locality) can miss that. The per-$\theta$ spread of Pt's $D$ (0.49–0.79 at factor 1; CLAUDE.md §3l stage 2) is an example.
   - Template and NPE noise add a floor of order the matched-A1 residual.
9. *The gate.* $P = D_{\max}^5\|b\|$ is the bound at $t = 5$. It is heuristic because $D_{\max}$ is a maximum over five points, not a path Lipschitz constant. ∎

**3.A.11 Norm of a noisy mean (T29).** $\|\cdot\|$ is convex, so Jensen's inequality gives $\mathbb E\|m+\eta\|\ge\|\mathbb E(m+\eta)\| = \|m\|$. Also $\mathbb E\|m+\eta\|^2 = \|m\|^2 + 2m^\top\mathbb E\eta + \mathbb E\|\eta\|^2 = \|m\|^2 + \operatorname{tr}\operatorname{Cov}\eta$. Resampling realisations adds a second, independent noise layer with the same property. The bias is largest relative to $\|m\|$ when $\|m\|\approx 0$. ∎

---

## Symbol table

Moved to Appendix C.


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

  ![F1](figures/F1_testbed.png)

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

  ![F2](figures/F2_wp1_gamma2.png)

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

  ![F4](figures/F4_npe_calibration.png)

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

  ![F3](figures/F3_wp2_accuracy.png)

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

  ![F5](figures/F5_m7_oracle_residual.png)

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

  ![F6](figures/F6_m7b_mechanism.png)

  ![F7](figures/F7_m7b_claims.png)

  ![F8](figures/F8_m7b_units.png)

- **Result.** C1, C2, C3, C4, C5a and C6 PASS, and C5b is UNDEFINED (empty pixel × low-D corner). For example, C3 iterated excess is 0.0087 [−0.0050, 0.0273] against ≤ 0.05, and C2 one-step excess is 0.475 [0.438, 0.565] against > 0.05 (confirmatory, final). SOURCED: `results/summary/m7b_heldout_phase2_claims.csv`.
- **Execution (P3).** PASS, 3.7 s.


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

![F2](figures/F2_wp1_gamma2.png)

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

![F4](figures/F4_npe_calibration.png)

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

![F3](figures/F3_wp2_accuracy.png)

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
> ![F5](figures/F5_m7_oracle_residual.png)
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

![F6](figures/F6_m7b_mechanism.png)

*F6: left, stage 1 D × bias against the oracle gap (EXPLORATORY); right, stage 2 contraction on the dev high-D cells (dev).*

![F7](figures/F7_m7b_claims.png)

*F7: the claims with their intervals and bars.*

![F8](figures/F8_m7b_units.png)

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


# 8. Viability and scale-up

This section is the brief's text (M8 P6), formatted, with citations and source pointers added. It was revised after review (M8 P6b, technical-lead decision of 1 Jan 2027): §8.1, §8.3, §8.4 (new), the Stage A and C notes, referee question (f), risk (i) and the open questions (§8.9). No other claims were added.

**Labels.** The brief's labels are kept. Editorial notes in square brackets are not claims:
- **[NOTE: …]** points to a verified source that bears on a statement.
- **[UNVERIFIED: …]** marks a factual statement that no verified source supports.

**Citations.** Keys are those of `report/references_verified.csv`; the read status of each is recorded there. External facts were checked on 31 Dec 2026 and 1 Jan 2027 against:
- the Crossref abstracts of [@villaescusanavarro2021] (doi:10.3847/1538-4357/abf7ba), [@pranjal2025] and [@kuk1995];
- the arXiv abstract pages (abstract and comments field) of [@villaescusanavarro2022] (published as doi:10.3847/1538-4365/ac5ab0, ApJS 2022; arXiv:2109.10915), [@villaescusanavarro2021robust] (arXiv:2109.10360) and [@schneider2015] (arXiv:1510.06034).

[@guerrier2019] and [@gourieroux2000] are verified by their Crossref metadata only: no abstract could be read (see their rows). Only abstracts and metadata were read, not full texts. A fact beyond an abstract is marked UNVERIFIED.

## 8.1 What is publishable now (INFERRED)

The strongest result is a **validity condition for template-based bias correction in SBI**:
- The correction fails when the discrepancy's effect on the summaries changes with the parameters.
- The template sensitivity D measures this. D_max is computed from the template simulator alone, before any data are analysed (M7b phase 1, committed before any residual; `results/summary/m7b_heldout_phase1.csv`).
- Iterating the template's reference point removes the failure inside the limit P = D_max⁵ b ≤ 0.1 (C3; `results/summary/m7b_heldout_phase2_claims.csv`).

**What the limit needs.**
- P uses the true bias b, which real data do not give.
- Its observable version P̂ uses b̂ = |θ_iter − θ_none| instead. P̂ agreed with P in all 82 held-out units that have a P, but that agreement is EXPLORATORY (`results/summary/m7b_diag_b_units.csv`).
- The confirmed domain is biases ≤ 10σ (registration, CLAUDE.md §3m). Above 10σ the results are descriptive only (`results/summary/m7b_heldout_phase2_above10.csv`).

**How it was established.**
- Found on one held-out family: M7 Part B, template-corrected row FAIL (`results/summary/m7_partB_verdicts_dev_heldout.csv`).
- Diagnosed with an oracle (EXPLORATORY, `results/summary/m7_partB_diag_h_oracle_ref.csv`).
- Confirmed on a fresh sealed family under a two-phase registration: M7b C1, C2, C3, C4, C5a and C6 pass, C5b undefined (`results/summary/m7b_heldout_phase2_claims.csv`; section 6.8).

**The pitch.** Together with the WP1 result, this makes a coherent methods paper: "absorbed misspecification cannot be seen, so it must be corrected with a template, and template corrections have a measurable validity condition." The WP1 result is that most realistic discrepancies are absorbed and cannot be detected from the data, even with field-level statistics (section 6.1; `results/summary/wp1_dp1_evidence.csv`, `results/summary/wp1_hos_over_ps.csv`).

## 8.2 What a referee will ask (INFERRED)

a. Does it hold on realistic simulations, not a toy field? (Section 7.3, "Toy model".)

b. Is the iterated template new? See `report/novelty_search.csv`; any overlap must be discussed.

   See §8.4 for the statistical precedents and what may be new. The other "possibly overlapping" hits of topic (b) stay in `report/novelty_search.csv`. The search was recorded, not concluded (commit 6851665).

c. Why is calibration not restored at high D? (M7b C6 high-D 0.1046, reported, not judged; `results/summary/m7b_heldout_phase2_claims.csv`.)

d. The weak C4 and the empty pixel × low corner. (Section 7.3; `results/summary/m7b_diag_a_operator.csv`, `results/summary/m7b_heldout_phase1.csv`.)

e. How does D behave for the physical effect of interest?

f. There is prior evidence of small D for two-point baryon templates ([@pranjal2025]). How does the field-level case differ? (§8.3.)

## 8.3 Baryons: where D is expected to matter (INFERRED unless cited)

**Two-point statistics.** Here there is prior evidence that D is small. [@pranjal2025] (abstract read; full text not yet read) reports PCA-template biases in Ωm–S8 of at most 0.3σ, with no correlation with the input cosmology. It uses Magneticum runs across cosmologies at fixed subgrid physics, at LSST Y1 precision.

**Agreement with the toy.** This agrees with the toy result that a multiplicative change of P(k) has D = 0 in the log power spectrum. In the Gaussian PS rows of the development profiles S1–S4 and T1, the measured D is at most 0.0003, which is Monte Carlo level (`results/summary/m7b_b_D.csv`, `set` = dev, `summary` = ps, `field` = gaussian). In lognormal PS the same profiles give D of 0.004–0.027 (same file), small but not zero.

**Field-level summaries.** In the toy, D became large for field-level summaries when the discrepancy was a θ-independent change:
- the same pixel window has D of about 0.003 in PS (0.0026–0.0045) and 0.13 in ℓ1 (0.127–0.137) (same file, held-out rows, EXPLORATORY: opened held-out family).
- This is not the only route to large D. An operator built to depend on θ, or one that acts on the realised map, can have large D in PS as well:
  - dev candidates Ks (up to 0.21) and Pt (up to 0.78) in PS (`results/summary/m7b_s2b_D_dev.csv`);
  - sparse_artifacts, 0.15–0.27 in PS (`results/summary/m7b_b_D.csv`, held-out rows, EXPLORATORY).

**The open question for real data.** It is therefore the size of D for baryonic effects in field-level and higher-order statistics (peaks, ℓ1, wavelet statistics, CNN summaries), where baryon templates are now used ([@tersenov2026]). It is also the size of D for the part of the baryonic effect that depends on cosmology in the two-point case, which [@pranjal2025] bounds for PCA at LSST Y1 precision.

**Templates at a fiducial cosmology.** A template built at a fiducial cosmology, as in PCA-based baryon marginalisation ([@eifler2015], §2.2), is the case our condition addresses.

[UNVERIFIED: that the PCA templates of [@eifler2015] §2.2 are built at a single fiducial cosmology. The read status is "read §2.2", but this statement was not checked in writing.]

## 8.4 Relation to iterated bias correction

**Statistical precedents.** The fixed-point idea (evaluate the bias at the current estimate and iterate) has precedents in statistics: the iterative bootstrap and simulation-based bias correction.
- [@kuk1995] (JRSS-B 1995; abstract read, Crossref; SOURCED) proposes "a general method of adjusting any conveniently defined initial estimates to result in estimates which are asymptotically unbiased and consistent". The method "is motivated by iterative bias correction", can be applied in principle to any parametric model, and is implemented by simulation.
- [@guerrier2019] (JASA, vol. 114, 2019; online 2018) has the title "Simulation-based bias correction methods for complex models". [UNVERIFIED: its content. Crossref has no abstract and the publisher page refused the request, so the paper is cited by title only.]
- [@gourieroux2000] (Gourieroux, Renault and Touzi, the chapter "Calibration by simulation for small sample bias correction" in *Simulation-based Inference in Econometrics*, 2000; found in `report/novelty_search.csv`, query 9) is in the same line. [UNVERIFIED: its content. No abstract is available from Crossref or Cambridge Core.]

**Our iterated template in that light (INFERRED).** It is the same fixed-point construction, applied to a simulator discrepancy: the template is re-evaluated at the current corrected estimate. The idea of iterating is therefore not new and should be credited to this line of work.

**What may be new** (INFERRED, to be argued in the paper rather than claimed; none of it has been checked against the full texts above):
- (a) D as a data-free validity check for template correction under simulator misspecification in SBI.
- (b) The contraction gate P = D_max⁵ b ≤ 0.1 and its observable version P̂ (the latter EXPLORATORY).
- (c) The link to absorbed misspecification: the correction is needed precisely because the absorbed part cannot be detected (WP1, section 6.1).
- (d) Confirmation under a sealed two-phase registration (section 4.4).

## 8.5 Scale-up plan (SPECULATIVE)

### Stage A: D for baryons (cheap, no new NPE training)

**Data.** Hydrodynamic simulations and their N-body counterparts from CAMELS ([@villaescusanavarro2021]), using the 2D maps of the CAMELS Multifield Dataset (Villaescusa-Navarro et al. 2022, ApJS, doi:10.3847/1538-4365/ac5ab0; arXiv:2109.10915, first version 2021; key [@villaescusanavarro2022]).

**Method.**
- Define the discrepancy as hydro minus N-body in summary space: power spectrum, ℓ1 / peaks, and a CNN summary.
- Estimate D with respect to (Ωm, σ8) by finite differences across the simulation sets.
- Report D per summary and per suite.

**Verified** (abstracts):
- CAMELS has 4,233 simulations of (25 h⁻¹ Mpc)³ each: 2,184 (magneto)hydrodynamic simulations with IllustrisTNG and SIMBA subgrid physics, and 2,049 N-body simulations ([@villaescusanavarro2021]).
- They vary Ωm, σ8 and four stellar and AGN feedback parameters (same source).
- CMD contains 2D maps and 3D grids of gas, dark-matter and stellar properties from about 2,000 simulated universes, generated from both hydrodynamic and gravity-only N-body CAMELS simulations ([@villaescusanavarro2022]).

**To check before Stage A:**
- [UNVERIFIED: that each hydrodynamic simulation used has an N-body counterpart with matched initial conditions.]
- [UNVERIFIED: the map size in pixels and the list of fields available as 2D maps in CMD, including whether N-body (gravity-only) 2D maps are provided for the same sets as the hydrodynamic ones. The CMD abstract gives only the physical extent (about 100 million light years) and "many different properties".]
- [UNVERIFIED: which CAMELS parameter sets vary cosmology at fixed astrophysics (and with a common random seed), as needed for finite differences in (Ωm, σ8).]

**Training.** "No new NPE training" holds for PS, ℓ1 and peaks. A CNN summary needs a trained network, either the public weights of arXiv:2109.10360 or a network trained here. The public-weights statement is in the arXiv comments field of [@villaescusanavarro2021robust]: "The 2D maps, codes, and network weights used in this paper are publicly available at this https URL". [UNVERIFIED: that the paper itself says so, and that the weights are still available. Only the arXiv page was read; see §8.9.]

### Stage B: the remedy on one suite

**Design.**
- Train an NPE on N-body maps (θ = Ωm, σ8).
- Treat hydro maps from one suite as the observed data.
- Compare uncorrected, one-step and iterated template correction, with the template from paired hydro-minus-N-body maps.

**Registration.** Predictions are registered first, as in M7b (section 4.4): the gate P̂, the residual against a cell-matched floor, and coverage.

[UNVERIFIED: "paired" hydro-minus-N-body maps require the matched initial conditions of Stage A.]

### Stage C: held-out across suites

**Design.** Build the template from one suite and evaluate on a sealed second suite. Here the template itself is misspecified, which tests the condition where it matters for real surveys.

**Baseline.** arXiv:2109.10360 ([@villaescusanavarro2021robust]) trains on hydrodynamic maps. It is therefore a cross-suite robustness baseline, not a baseline for the N-body-trained posterior of Stages B–C. From its abstract: networks trained on 2D total-mass maps from CAMELS hydrodynamic simulations infer Ωm (±4%) and σ8 (±2.5%) "from simulations completely different to the ones used to train it".

### Stage D (optional)

**Design.** A cheap θ-dependent baryon model, baryonification ([@schneider2015], Schneider & Teyssier), applied to N-body fields to scan D continuously.

[NOTE, from its abstract: the baryonic correction model modifies the density field of dark-matter-only N-body simulations through a displacement field, and it is parametrised mainly by the ejected-gas fraction and the ejection radius.]

[UNVERIFIED: how the model's effect depends on cosmology (Ωm, σ8). The abstract states only the dependence on the baryonic parameters, while D is defined with respect to the inferred (cosmological) parameters.]

## 8.6 Risks (INFERRED)

- **(i) D for two-point statistics is expected to be small.** [@pranjal2025] and the toy's D ≈ 0 for multiplicative P(k) changes both point this way (§8.3). That outcome is not a failure: it says one-step correction is safe there. The informative case is D for field-level and higher-order statistics, which may be small as well (then one-step correction is safe for them too).
- **(ii) D may be non-local.** Then the iteration needs care, as with Pt (section 7.3; `results/summary/m7b_s3b_pt_T20.csv`).
- **(iii) NPE quality on real maps.**
- **(iv) Compute and storage for CAMELS maps.** [NOTE: the CMD abstract gives its total size as more than 70 TB ([@villaescusanavarro2022]). Stages A–C need only a subset, but that subset is not known yet.]
- **(v) Astrophysical parameters act as nuisances** that the template must also handle.

## 8.7 Feasibility estimate (INFERRED)

- Stage A: days.
- Stage B: one to two weeks.
- Stage C: two to three weeks.
- Writing: two weeks.

A first paper could cover the toy results plus Stages A and B. Stage C could be a second paper, or the main result if time allows.

## 8.8 Suggested venue type (SPECULATIVE)

A methods paper in a cosmology journal or a machine-learning-for-science venue. Decide after Stage A.

## 8.9 Open questions for P7

- Read [@pranjal2025] in full before any novelty or baryon statement is finalised. Only its abstract has been read, and the user may need to supply the PDF.
- Confirm the public-weights statement of arXiv:2109.10360 in the paper itself, and that the weights are still available. Only the arXiv comments field has been read.
- Read the abstracts or full texts of [@guerrier2019] and [@gourieroux2000]. Both are cited by title only.
- Resolve the [UNVERIFIED] marks of §8.3 and §8.5 on [@eifler2015] §2.2 and on the CAMELS and CMD details: matched initial conditions, map size and fields, parameter sets at fixed astrophysics, and the cosmology dependence of baryonification.


# 9. Open questions

This list gathers every [UNVERIFIED] mark in the report and every open item recorded in M8 P0–P6. The collection is INFERRED (ours); the source of each item is given.

## 9.1 Items the user can close by supplying a PDF

| # | Item | What to check | Where it is used |
|---|---|---|---|
| Q1 | [@pranjal2025], full text (only the abstract has been read) | The PCA-template bias (at most 0.3σ) and its lack of correlation with cosmology: setting, summaries, precision. Whether the paper already states a condition like ours. | §8.3, §8.6 (i), §1 |
| Q2 | [@guerrier2019] (no abstract readable: Crossref has none, the publisher page gave HTTP 403) | What the simulation-based bias correction is and how it relates to the iterated template | §8.4 |
| Q3 | [@gourieroux2000] (no abstract available) | The same, for the calibration-by-simulation chapter | §8.4 |
| Q4 | [@eifler2015] §2.2 | Whether the PCA templates are built at a single fiducial cosmology | §8.3 [UNVERIFIED] |
| Q5 | [@villaescusanavarro2021robust] (arXiv:2109.10360) | Whether the paper itself says its network weights are public, and whether they are still available. So far this comes only from the arXiv comments field. | §8.5 Stage A [UNVERIFIED] |

## 9.2 Other [UNVERIFIED] marks (all in section 8)

- Whether each CAMELS hydrodynamic simulation used has an N-body counterpart with matched initial conditions (§8.5 Stage A). Stage B's "paired" maps depend on this.
- The map size in pixels and the fields available as 2D maps in the CAMELS Multifield Dataset, including whether N-body maps exist for the same sets (§8.5 Stage A).
- Which CAMELS parameter sets vary cosmology at fixed astrophysics, with a common random seed (§8.5 Stage A).
- How the baryonification model of [@schneider2015] depends on cosmology (§8.5 Stage D).

## 9.3 Open items from M8 P0–P6

**References and novelty.**
- The READING_LIST entries for Gretton et al. 2012 and Gelman et al. 1996 (rows gretton2012 and gelman1996) are **not found**: no identifier was supplied, so they are not cited (`report/references_verified.csv`).
- [@hermans2022] is claimed as 2022 while its arXiv first version is 2021. It was accepted under the P1 rule (publication year within 1 year) and may be re-marked as a mismatch if preferred (same file, `check_note`).
- The pointer to §4.2 of [@brynjarsdottir2014] comes from the brief and was not checked in writing (section 3, citation paragraph).
- Section 3.4 still says that the TARP and SBC papers were "unreachable in P1". Both ([@lemos2023], [@talts2018]) are now verified, so the sentence is stale. It was left unchanged under the P3b "no other changes" instruction.
- The novelty search was recorded, not concluded (`report/novelty_search.csv`; commit 6851665). Section 8.4 names the statistical precedents. The remaining topic-(b) hits stay in the CSV and have not been read.

**Record and numbers.**
- The M7 Part A P1 ratio (0.94) exists only in CLAUDE.md §3k; no committed CSV holds it (section 6.7).
- The M6 routing gap is 0.097 for C2 in `results/summary/m6_routing.csv`, while CLAUDE.md §3i and the claims table give 0.098, which is C1's value rounded (section 6.6).
- The A1 prior-draw HPD68 over-coverage (about +0.03, concentrated in the N = 128 cells) has an unresolved cause (CLAUDE.md §3k; `results/summary/m7_dev_a1_coverage_by_seed.csv`).
- The extreme-bias (> 10σ) residual excess is not template noise and not tied to the box edge. NPE error at the corrected input is the untested candidate (section 7.3).

**Notebooks and repository.**
- Notebooks 03, 05 and 06 load regenerated data, but their hard-coded markdown numbers were not checked against the D1 rerun (`report/inventory.md`, notes).
- `notebooks/08_decisions` and `scripts/make_summary.py` (PLAN M8 deliverables) do not exist (`report/objectives.md`, item 11).
- The branch and tag `m7b` share a name, so `git rev-parse m7b` is ambiguous (section 7.2, I-9). Use `refs/tags/m7b`.
- The pandoc renders of this report were not produced because pandoc is not installed on the machine (Appendix B).

**PLAN items that no claim tests** (`report/objectives.md`, "Objectives in PLAN.md that no claim tests"; section 7.3):
- WP1 intervals from ≥ 20 independent batches;
- the negative control at \|b̂\| ≤ 0.05;
- the CNN at 128²;
- the original M7 plan (routing on fields, MMD baseline, H3 on held-out data);
- a registered scale-band attribution claim;
- the Poisson-catalog and multi-channel testbeds;
- a separate T1 expected-failure report;
- SBC and TARP as criteria.

**Questions for the scale-up** (section 8.2):
- Does the validity condition hold on realistic simulations?
- Why is calibration not restored at high D (C6 high-D 0.1046; `results/summary/m7b_heldout_phase2_claims.csv`)?
- Can a pixel × low-D unit with a bias inside [0.5, 10]σ fill the empty corner, so that C5b becomes defined?
- How large is D for baryonic effects in field-level and higher-order statistics?


# References

Generated from `report/references.bib`, which holds only the rows of `report/references_verified.csv` with status *verified*. The read status of each reference is in that CSV. Pandoc renders use `--citeproc` with the .bib.

- **akhmetzhanova2025**. Akhmetzhanova, Aizhan; Cuesta-Lazaro, Carolina; Mishra-Sharma, Siddharth (2025). *Detecting model misspecification in cosmology with scale-dependent normalizing flows*. Machine Learning: Science and Technology. doi:10.1088/2632-2153/ae107d. <https://doi.org/10.1088/2632-2153/ae107d>
- **amara2008**. Amara, Adam; Réfrégier, Alexandre (2008). *Systematic bias in cosmic shear: extending the Fisher matrix*. Monthly Notices of the Royal Astronomical Society. doi:10.1111/j.1365-2966.2008.13880.x. <https://doi.org/10.1111/j.1365-2966.2008.13880.x>
- **anaumontel2024**. Anau Montel; others (2024). *Tests for model misspecification in simulation-based inference*. arXiv:2412.15100. <https://arxiv.org/abs/2412.15100>
- **bayer2025**. Bayer, Adrian E.; Villaescusa-Navarro, Francisco; Sharief, Sammy; Teyssier, Romain; Garrison, Lehman H.; Perreault-Levasseur, Laurence; Bryan, Greg L.; Gatti, Marco; Visbal, Eli (2025). *Field-level Comparison and Robustness Analysis of Cosmological N -body Simulations*. The Astrophysical Journal. doi:10.3847/1538-4357/adef4e. <https://doi.org/10.3847/1538-4357/adef4e>
- **bissiri2016**. Bissiri, P. G.; Holmes, C. C.; Walker, S. G. (2016). *A General Framework for Updating Belief Distributions*. Journal of the Royal Statistical Society Series B: Statistical Methodology. doi:10.1111/rssb.12158. <https://doi.org/10.1111/rssb.12158>
- **brynjarsdottir2014**. Brynjarsdóttir, Jenný; OʼHagan, Anthony (2014). *Learning about physical parameters: the importance of model discrepancy*. Inverse Problems. doi:10.1088/0266-5611/30/11/114007. <https://doi.org/10.1088/0266-5611/30/11/114007>
- **cannon2022**. Cannon; others (2022). *Investigating the Impact of Model Misspecification in Neural Simulation-based Inference*. arXiv:2209.01845. <https://arxiv.org/abs/2209.01845>
- **coles1991**. Coles, Peter; Jones, Bernard (1991). *A lognormal model for the cosmological mass distribution*. Monthly Notices of the Royal Astronomical Society. doi:10.1093/mnras/248.1.1. <https://doi.org/10.1093/mnras/248.1.1>
- **cranmer2020**. Cranmer, Kyle; Brehmer, Johann; Louppe, Gilles (2020). *The frontier of simulation-based inference*. Proceedings of the National Academy of Sciences. doi:10.1073/pnas.1912789117. <https://doi.org/10.1073/pnas.1912789117>
- **diao2025**. Diao, Kangning; Dai, Biwei; Seljak, Uroš (2025). *Detecting modeling bias with continuous time flow models on weak lensing maps*. Journal of Cosmology and Astroparticle Physics. doi:10.1088/1475-7516/2025/08/004. <https://doi.org/10.1088/1475-7516/2025/08/004>
- **doux2021**. Doux, C; Baxter, E; Lemos, P; Chang, C; Alarcon, A; Amon, A; Campos, A; Choi, A; Gatti, M; Gruen, D; Jarvis, M; MacCrann, N; Park, Y; Prat, J; Rau, M M; Raveri, M; Samuroff, S; DeRose, J; Hartley, W G; Hoyle, B; Troxel, M A; Zuntz, J; Abbott, T M C; Aguena, M; Allam, S; Annis, J; Avila, S; Bacon, D; Bertin, E; Bhargava, S; Brooks, D; Burke, D L; Carrasco Kind, M; Carretero, J; Cawthon, R; Costanzi, M; da Costa, L N; Pereira, M E S; Desai, S; Diehl, H T; Dietrich, J P; Doel, P; Everett, S; Ferrero, I; Fosalba, P; Frieman, J; García-Bellido, J; Gerdes, D W; Giannantonio, T; Gruendl, R A; Gschwend, J; Gutierrez, G; Hinton, S R; Hollowood, D L; Honscheid, K; Huff, E M; Huterer, D; Jain, B; James, D J; Krause, E; Kuehn, K; Kuropatkin, N; Lahav, O; Lidman, C; Lima, M; Maia, M A G; Menanteau, F; Miquel, R; Morgan, R; Muir, J; Ogando, R L C; Palmese, A; Paz-Chinchón, F; Plazas, A A; Sanchez, E; Scarpine, V; Schubnell, M; Serrano, S; Sevilla-Noarbe, I; Smith, M; Suchyta, E; Swanson, M E C; Tarle, G; To, C; Tucker, D L; Varga, T N; Weller, J; Wilkinson, R D; (DES Collaboration); Alarcon, Alex; Compos, Andresa; Park, Youngsoo (2021). *Dark energy survey internal consistency tests of the joint cosmological probes analysis with posterior predictive distributions*. Monthly Notices of the Royal Astronomical Society. doi:10.1093/mnras/stab526. <https://doi.org/10.1093/mnras/stab526>
- **eifler2015**. Eifler, Tim; Krause, Elisabeth; Dodelson, Scott; Zentner, Andrew R.; Hearin, Andrew P.; Gnedin, Nickolay Y. (2015). *Accounting for baryonic effects in cosmic shear tomography: determining a minimal set of nuisance parameters using PCA*. Monthly Notices of the Royal Astronomical Society. doi:10.1093/mnras/stv2000. <https://doi.org/10.1093/mnras/stv2000>
- **elsemuller2025**. Elsemüller; others (2025). *Does Unsupervised Domain Adaptation Improve the Robustness of Amortized Bayesian*. arXiv:2502.04949. <https://arxiv.org/abs/2502.04949>
- **evans2006**. Evans, Michael; Moshonov, Hadas (2006). *Checking for prior-data conflict*. Bayesian Analysis. doi:10.1214/06-BA129. <https://doi.org/10.1214/06-BA129>
- **fang2022**. Fang; others (2022). *Is Out-of-Distribution Detection Learnable?*. arXiv:2210.14707. <https://arxiv.org/abs/2210.14707>
- **frazier2020**. Frazier, David T.; Robert, Christian P.; Rousseau, Judith (2020). *Model Misspecification in Approximate Bayesian Computation: Consequences and Diagnostics*. Journal of the Royal Statistical Society Series B: Statistical Methodology. doi:10.1111/rssb.12356. <https://doi.org/10.1111/rssb.12356>
- **gourieroux2000**. Gourieroux, Christian; Renault, Eric; Touzi, Nizar (2000). *Calibration by simulation for small sample bias correction*. Simulation-based Inference in Econometrics. doi:10.1017/cbo9780511751981.018. <https://doi.org/10.1017/cbo9780511751981.018>
- **greenberg2019**. Greenberg; others (2019). *Automatic Posterior Transformation for Likelihood-Free Inference*. arXiv:1905.07488. <https://arxiv.org/abs/1905.07488>
- **guerrier2019**. Guerrier, Stéphane; Dupuis-Lozeron, Elise; Ma, Yanyuan; Victoria-Feser, Maria-Pia (2018). *Simulation-Based Bias Correction Methods for Complex Models*. Journal of the American Statistical Association. doi:10.1080/01621459.2017.1380031. <https://doi.org/10.1080/01621459.2017.1380031>
- **hermans2022**. Hermans; others (2021). *A Trust Crisis In Simulation-Based Inference?*. arXiv:2110.06581. <https://arxiv.org/abs/2110.06581>
- **huang2023**. Huang; others (2023). *Learning Robust Statistics for Simulation-based Inference under Model Misspecification*. arXiv:2305.15871. <https://arxiv.org/abs/2305.15871>
- **jo2025**. Jo, Yongseok; Genel, Shy; Sengupta, Anirvan; Wandelt, Benjamin; Somerville, Rachel; Villaescusa-Navarro, Francisco (2025). *Toward Robustness across Cosmological Simulation Models IllustrisTNG, SIMBA, Astrid, and Swift-Eagle*. The Astrophysical Journal. doi:10.3847/1538-4357/adec78. <https://doi.org/10.3847/1538-4357/adec78>
- **kelly2025**. Kelly; others (2025). *Simulation-based Bayesian inference under model misspecification*. arXiv:2503.12315. <https://arxiv.org/abs/2503.12315>
- **kelly2026**. Kelly; others (2026). *Preconditioned Robust Neural Posterior Estimation for Misspecified Simulators*. arXiv:2602.18004. <https://arxiv.org/abs/2602.18004>
- **kennedy2001**. Kennedy, Marc C.; O'Hagan, Anthony (2001). *Bayesian Calibration of Computer Models*. Journal of the Royal Statistical Society Series B: Statistical Methodology. doi:10.1111/1467-9868.00294. <https://doi.org/10.1111/1467-9868.00294>
- **kuk1995**. Kuk, Anthony Y. C. (1995). *Asymptotically Unbiased Estimation in Generalized Linear Models with Random Effects*. Journal of the Royal Statistical Society Series B: Statistical Methodology. doi:10.1111/j.2517-6161.1995.tb02035.x. <https://doi.org/10.1111/j.2517-6161.1995.tb02035.x>
- **lemos2023**. Lemos; others (2023). *Sampling-Based Accuracy Testing of Posterior Estimators*. arXiv:2302.03026. <https://arxiv.org/abs/2302.03026>
- **lemos2024**. Lemos; others (2024). *PQMass*. arXiv:2402.04355. <https://arxiv.org/abs/2402.04355>
- **ocallaghan2025**. O'Callaghan; others (2025). *Robust Amortized Simulation-Based Inference via Learned Error Models*. arXiv:2509.05724. <https://arxiv.org/abs/2509.05724>
- **papamakarios2016**. Papamakarios; others (2016). *Fast epsilon-free Inference of Simulation Models with Bayesian Conditional Density Estimation*. arXiv:1605.06376. <https://arxiv.org/abs/1605.06376>
- **pierre2026**. Pierre, Sébastien; Régaldo-Saint Blancard, Bruno; Hahn, ChangHoon; Eickenberg, Michael (2026). *Mitigating model misspecification in simulation-based inference for galaxy clustering*. Physical Review D. doi:10.1103/gypc-sqnx. <https://doi.org/10.1103/gypc-sqnx>
- **pranjal2025**. R.S., Pranjal; Krause, Elisabeth; Dolag, Klaus; Benabed, Karim; Eifler, Tim; Ayçoberry, Emma; Dubois, Yohan (2025). *Impact of cosmology dependence of baryonic feedback in weak lensing*. Journal of Cosmology and Astroparticle Physics. doi:10.1088/1475-7516/2025/03/041. <https://doi.org/10.1088/1475-7516/2025/03/041>
- **ruhlmann2025**. Ruhlmann; others (2025). *Flow Matching Calibration for Simulation-Based Inference under Model Misspecification*. arXiv:2509.23385. <https://arxiv.org/abs/2509.23385>
- **schmitt2024**. Schmitt; others (2024). *Detecting Model Misspecification in Amortized Bayesian Inference with Neural Networks*. arXiv:2406.03154. <https://arxiv.org/abs/2406.03154>
- **schneider2015**. Schneider; others (2015). *A new method to quantify the effects of baryons on the matter power spectrum*. arXiv:1510.06034. <https://arxiv.org/abs/1510.06034>
- **sersante2026**. Sersante; others (2026). *Inverting Fisher biases for fast systematics exploration*. arXiv:2604.15797. <https://arxiv.org/abs/2604.15797>
- **talts2018**. Talts; others (2018). *Validating Bayesian Inference Algorithms with Simulation-Based Calibration*. arXiv:1804.06788. <https://arxiv.org/abs/1804.06788>
- **tejerocantero2020**. Tejero-Cantero, Alvaro; Boelts, Jan; Deistler, Michael; Lueckmann, Jan-Matthis; Durkan, Conor; Gonçalves, Pedro; Greenberg, David; Macke, Jakob (2020). *sbi: A toolkit for simulation-based inference*. Journal of Open Source Software. doi:10.21105/joss.02505. <https://doi.org/10.21105/joss.02505>
- **tersenov2026**. Tersenov; others (2026). *Mitigating baryonic effects in weak lensing with higher-order statistics*. arXiv:2609.09131. <https://arxiv.org/abs/2609.09131>
- **thomsen2025**. Thomsen; others (2025). *Dark Energy Survey Year 3 results: Simulation-based wCDM inference*. arXiv:2511.04681. <https://arxiv.org/abs/2511.04681>
- **villaescusanavarro2021**. Villaescusa-Navarro, Francisco; Anglés-Alcázar, Daniel; Genel, Shy; Spergel, David N.; S. Somerville, Rachel; Dave, Romeel; Pillepich, Annalisa; Hernquist, Lars; Nelson, Dylan; Torrey, Paul; Narayanan, Desika; Li, Yin; Philcox, Oliver; La Torre, Valentina; Maria Delgado, Ana; Ho, Shirley; Hassan, Sultan; Burkhart, Blakesley; Wadekar, Digvijay; Battaglia, Nicholas; Contardo, Gabriella; Bryan, Greg L. (2021). *The CAMELS Project: Cosmology and Astrophysics with Machine-learning Simulations*. The Astrophysical Journal. doi:10.3847/1538-4357/abf7ba. <https://doi.org/10.3847/1538-4357/abf7ba>
- **villaescusanavarro2021robust**. Villaescusa-Navarro; others (2021). *Robust marginalization of baryonic effects for cosmological inference at the field level*. arXiv:2109.10360. <https://arxiv.org/abs/2109.10360>
- **villaescusanavarro2022**. Villaescusa-Navarro, Francisco; Genel, Shy; Anglés-Alcázar, Daniel; Thiele, Leander; Dave, Romeel; Narayanan, Desika; Nicola, Andrina; Li, Yin; Villanueva-Domingo, Pablo; Wandelt, Benjamin; Spergel, David N.; Somerville, Rachel S.; Zorrilla Matilla, Jose Manuel; Mohammad, Faizan G.; Hassan, Sultan; Shao, Helen; Wadekar, Digvijay; Eickenberg, Michael; Wong, Kaze W. K.; Contardo, Gabriella; Jo, Yongseok; Moser, Emily; Lau, Erwin T.; Machado Poletti Valle, Luis Fernando; Perez, Lucia A.; Nagai, Daisuke; Battaglia, Nicholas; Vogelsberger, Mark (2022). *The CAMELS Multifield Data Set: Learning the Universe’s Fundamental Parameters with Artificial Intelligence*. The Astrophysical Journal Supplement Series. doi:10.3847/1538-4365/ac5ab0. <https://doi.org/10.3847/1538-4365/ac5ab0>
- **wang2025**. Wang; others (2025). *Robust Bayesian methods using amortized simulation-based inference*. arXiv:2504.09475. <https://arxiv.org/abs/2504.09475>
- **ward2022**. Ward; others (2022). *Robust Neural Posterior Estimation and Statistical Model Criticism*. arXiv:2210.06564. <https://arxiv.org/abs/2210.06564>
- **wehenkel2024**. Wehenkel; others (2024). *Addressing Misspecification in Simulation-based Inference through Data-driven Calibration*. arXiv:2405.08719. <https://arxiv.org/abs/2405.08719>
- **wu2024**. Wu; others (2024). *Testing and Improving the Robustness of Amortized Bayesian Inference for Cognitive*. arXiv:2412.20586. <https://arxiv.org/abs/2412.20586>
- **yantovskibarth2026**. Yantovski-Barth; others (2026). *When precision exceeds fidelity*. arXiv:2611.33282. <https://arxiv.org/abs/2611.33282>
- **yao2018**. Yao, Yuling; Vehtari, Aki; Simpson, Daniel; Gelman, Andrew (2018). *Using Stacking to Average Bayesian Predictive Distributions (with Discussion)*. Bayesian Analysis. doi:10.1214/17-BA1091. <https://doi.org/10.1214/17-BA1091>


# Appendix A. Claims table

Generated by `scripts/report/make_p0_tables.py` from committed files at base 2b81d86 (branch m8). Machine-readable copy: `report/claims_table.csv`.

Labels: *confirmatory* = verdict on the sealed held-out family, final; *dev* = development data (pre-registered where the section says so);
*EXPLORATORY* = post hoc or registered as exploratory. Every value is transcribed from the cited CSV or from the CLAUDE.md record (SOURCED);
cells marked "computed here" were derived from the cited committed CSV by this script's author (INFERRED, arithmetic only).
Intervals are 95% unless the column says 90% (only M7b registered 90% intervals).

Rows: 61. Every `source_csv` path was checked to exist.

| milestone | claim_id | hypothesis | rule | dev_value | dev_verdict | heldout_value | heldout_verdict | interval | label | source_section | source_csv | source_commit | deviation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 | M1-pilot-gamma2 | Analytic S1 γ² reproduces the pilot (area independence in the continuum geometry) | S1 γ² = 0.0285 ± 0.002 at L = 250 (PLAN M1) | test passes (pinned in tests/test_geometry.py); pilot 0.0285 (L=250), 0.0268 (L=2000) | PASS (pytest) | n/a (no held-out evaluation) | - | - | dev (implementation test) | CLAUDE.md §3; PLAN.md l.49-54 | tests/test_geometry.py | 2863492 | - |
| M1 | M1-residual-identity | b_res = b_lin − (θ† − θ0) exactly, every profile and area (consistency guard, not evidence) | ≤ 1e-10σ for every profile and area | holds (≤ 2e-13σ in the pilot) | PASS (pytest) | n/a (no held-out evaluation) | - | - | dev (implementation test) | CLAUDE.md §3; PLAN.md l.52 | tests/test_geometry.py | 2863492 | - |
| M1 | M1-template-pins | Norm-relative template error of b_lin reproduces pilot regression pins | ±0.02 percentage points at L = 250/1000/2000 (decision A) | pins pass (S4 1.98/2.12/2.14%, S5 0.99/1.02/1.03%) | PASS (pytest) | n/a (no held-out evaluation) | - | - | dev (implementation test) | PLAN.md l.43, l.51 | tests/test_geometry.py | 1dacf43 | Decision A (23 Dec): the original ≤1% / ≤3% template-error criterion was replaced by regression pins (PLAN l.43) |
| M1 | M1-A1-null | A1 gives b = 0 and λ = 0; γ² is NaN (undefined), never a number | \|b\|, λ ≤ 1e-12; γ² NaN | holds | PASS (pytest) | n/a (no held-out evaluation) | - | - | dev (implementation test) | CLAUDE.md §3; PLAN.md l.53 | tests/test_geometry.py | 2863492 | - |
| M2 (DP1) / M7 | H1-detect | H1 clause 1: γ² of smooth baryon-like discrepancies stays below the 130 requirement (Branch A of DP1) | Branch A contradicted if any profile's upper 95% bootstrap limit reaches 130 (β=0.5) or 280 (β=0.9) | largest S1-S5 upper limit 4.39 (S5, lognormal, PS, N=256); 0 of 24 DP1 cells reach 130 | Branch A STANDS | largest upper limit 22.4 (H-osc, lognormal, ℓ1, N=64); non-finite 0 | Branch A STANDS | 95% bootstrap upper limit (in value) | confirmatory (held-out, M7 Part B) | CLAUDE.md §3b, §3f D1, §3k Part B | results/summary/wp1_dp1_evidence.csv; results/summary/m7_partB_verdicts_dev_heldout.csv | 2355d9a (tag dp1); 82f7e4c (D1 rerun); 251b5b6 (Part B record) | §3f D1 lognormal simulator fix: dev value 4.59 → 4.39 after rerun; §3b bootstrap intervals cover 86-88% not 95% (PLAN l.81, open) |
| M2 / M7 | H1-tenfold | H1: on lognormal fields a higher-order or learned summary raises γ² ≥ 10× over the power spectrum | ratio γ²(HOS)/γ²(PS) ≥ 10 anywhere ⇒ clause not falsified | max 3.57 [3.08, 4.17] (S3, ℓ1, N=64); 0 of 40 cases ≥ 10 | clause FALSIFIED | max 7.79 [5.35, 11.4] (H-osc, ℓ1, N=64); 0 of 40 ≥ 10 | clause FALSIFIED | 95% bootstrap (in value) | confirmatory (held-out, M7 Part B) | CLAUDE.md §3b, §3f D1, §3k Part B | results/summary/wp1_hos_over_ps.csv; results/summary/m7_partB_verdicts_dev_heldout.csv | 2355d9a; 82f7e4c; 251b5b6 | §3f D1: dev max 3.29 → 3.57 after the lognormal fix; learned (CNN) summary not in the 40-case ratio table (M5 gives γ² only at N=64) |
| M2 | H1-area-original | H1 falsifier: lognormal-PS γ² changes by > 2× across areas (as originally written) | factor > 2 across N ⇒ falsified | fired, but confounded (analysis range moved with the box; pixel variance 0.89 → 1.63) | FIRED (confounded; superseded by M2c) | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3b | results/summary/wp1_area_dependence.csv | f97d7e6; 2355d9a | Replaced by the pre-registered controlled scan M2c (§3b) |
| M2c / M7 | H1-area-M2c | H1 area clause (corrected): lognormal-PS γ² varies by ≤ 2× across N in the controlled scan k ∈ [0.49, 5] | factor > 2 for any S1-S5 ⇒ the area clause fails | ratio across N 1.19-1.38 (max upper limit 1.63) | area clause does NOT fail | ratio across N 1.16-1.37 (max upper limit 1.85) | area clause does NOT fail | 95% bootstrap (upper limit in value) | confirmatory (held-out, M7 Part B) | CLAUDE.md §3b, §3f D1, §3k Part B | results/summary/wp1c_corrected_falsifier.csv; results/summary/m7_partB_verdicts_dev_heldout.csv | 2355d9a; 82f7e4c; 251b5b6 | §3f D1: 1.21-1.43 → 1.19-1.38 after the lognormal fix |
| M2c | M2c-super-sqrtA | Toy mechanism for super-√A bias growth (SPECULATIVE) | physical-scan b_k/√n_modes rises with N while controlled stays flat | lognormal PS N=512/64: physical 0.40, controlled 1.07; ℓ1 0.82, 0.99 | NOT SHOWN (no super-√A claim) | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3c, §3f D1 | results/summary/wp1_area_decomposition.csv | 01155d1; 82f7e4c | - |
| M2 | M2-A1-GoF | GoF scale-cut rule is calibrated under A1 | per-test rejection within 0.05 ± 3 binomial s.e. at each N and j | χ²(j−2) reference: N=512 drift 0.046→0.061, N=64 j=5 −4.9 s.e. (fails); Monte Carlo null adopted. MC file: 7 of 324 rows with \|z\| > 3 (computed here) | χ² version FAILED → replaced; MC excursions documented, not re-judged | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3, §3b, §3c | results/summary/a1_rejection.csv; results/summary/a1_rejection_mc.csv | f97d7e6; 2355d9a | §3b: χ²(j−2) replaced by a 20,000-replicate Monte Carlo null; §3c: excursions kept, null not rerun at 1e5 |
| M5 (DP1 conditional) | DP1-cond-CNN | Learned CNN summary reaches γ² ≥ 280 on lognormal fields (would re-open M2b) | any S1-S5 cell γ² ≥ 280 ⇒ re-open M2b | largest γ² 1.43 / 2.18 / 2.11 (MPS seeds), 1.70 (CPU); largest upper limit 2.51; N=64 only | does NOT fire | n/a (no held-out evaluation) | - | 95% bootstrap upper limit | dev | CLAUDE.md §3b, §3f F4 | results/summary/m5_norm_cnn_gamma2_mps_seed1.csv; results/summary/m5_norm_cnn_gamma2_mps_seed2.csv | 20b3ad5 | §3f: pre-fix value 0.25 (all N); post-fix run at N=64 only (N>64 not run) |
| M3 | M3-smoke | NPE trained to convergence recovers the analytic posterior on the M0 toy | mean within 0.05, s.d. within 10% of 0.30, coverage ±0.03 | passes | PASS (pytest) | n/a (no held-out evaluation) | - | - | dev (implementation test) | PLAN.md l.99 | tests/test_npe_smoke.py | 12d09e3 | - |
| M3 | M3-per-NPE | Every NPE used downstream passes HPD coverage ±0.03 (1,000 tests) | \|HPD68 − 0.68\|, \|HPD95 − 0.95\| ≤ 0.03 | 23 of 24 pass; failures not reproducible across test sets | NOT MET as written → criterion replaced | n/a (no held-out evaluation) | - | - | dev | PLAN.md l.89, l.101; CLAUDE.md §3c | results/summary/npe_retest.csv; results/summary/npe_retest_5000.csv | 12d09e3 | §3c: replaced by the 3-seed ensemble criterion on 5,000 fresh simulations |
| M3 close-out | M3-ensemble | 3-seed ensembles are calibrated | each configuration within ±0.02 at 68%/95%; pooled offset within ±0.01 (else recorded baseline, no inflation) | pooled offset +0.003 / +0.001; all within ±0.02 except Gaussian N=128 PS (HPD68 0.708) | pooled MET; Gaussian N=128 PS accepted conservative baseline | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3c, §3e, §3f D1 | results/summary/npe_ensemble.csv | 01155d1; 82f7e4c | §3f D1: lognormal rows rerun on normalized maps; §3e Gaussian N=128 PS over-coverage accepted |
| M4b | M4b-patience | Gaussian N=128 PS over-coverage is an early-stopping artifact | patience-40 retrain moves HPD68 into 0.66-0.70 ⇒ retrain all; else accept | over-coverage reproducible (ensemble HPD68 0.705-0.717); patience 40 does not change it | not an artifact → accepted baseline | n/a (no held-out evaluation) | - | - | dev | PLAN.md l.141, l.151; CLAUDE.md §3e | results/summary/npe_patience_old.csv; results/summary/npe_patience_new.csv; results/summary/npe_patience_ensemble_check.csv | d4f29b5 | - |
| M4 (DP2) | DP2 | Amortization diagnosis needed (Gaussian-field error > 0.5 while the exact-likelihood control passes) | error > 0.5 on Gaussian fields with control passing ⇒ diagnose before CNN | Gaussian-field error ≈ 0.03; control passes except S5 at N=64 | does NOT fire (CNN stage goes ahead) | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3d; PLAN.md l.131 | results/summary/m4_median_error.csv | 4bec63f (tag dp2) | - |
| M4 | M4-pos-control | Exact-likelihood estimator (a) reproduces b_lin within 5% (positive control) | relative error ≤ 5% | passes except S5 at N=64: 6.6-6.9% at 80,000 and 320,000 forward sims, amplitude-independent; N=128 1.9-2.2% | PASS with one known failure (S5, N=64) | n/a (no held-out evaluation) | - | - | dev | PLAN.md l.119, l.139, l.149; CLAUDE.md §3d | results/summary/m4b_exact_control_S5.csv; results/summary/m4b_exact_control_S5_amplitude.csv | ab47d0a; d4f29b5 | M4b(d): second-order-template explanation not supported (PLAN l.149) |
| M4 / M7 | H2-accuracy-NPE | H2: influence maps predict realized bias within 25% for 0.1 ≤ \|b\| ≤ 1 with K ≤ 5 paired runs (summary NPEs) | band median relative error ≤ 0.25 pass, ≥ 0.5 fail | band median K=1/5/25: infl_b 0.032/0.015/0.011, direct 0.032/0.013/0.007, fisher 0.034/0.021/0.018, infl_a 0.138/0.142/0.141 | map (b) PASS | infl_b 0.056/0.029/0.017, direct 0.063/0.032/0.013, fisher 0.059/0.043/0.035, infl_a 0.139/0.115/0.128; sampling failures 4 of 880 | map (b) PASS | 95% case bootstrap (in CSV) | confirmatory (held-out, M7 Part B) | CLAUDE.md §3d, §3e, §3f D1, §3k Part B | results/summary/m4_median_error.csv; results/summary/m7_partB_verdicts_dev_heldout.csv | ab47d0a (tag m4); 82f7e4c; 251b5b6 | §3f D1 lognormal rerun (pre-fix at tag m4); §3j Part B acceptance rule for sampling failures (4 of 880 cases) |
| M5 / M7 | H2-accuracy-CNN | H2 accuracy on the learned CNN summary | band median relative error ≤ 0.25 pass, ≥ 0.5 fail | 3 MPS seeds K=1/5/25: infl_b 0.072/0.036/0.023, direct 0.035/0.018/0.007, fisher 0.098/0.052/0.038, infl_a 0.302/0.218/0.215 | map (b) PASS (infl_a intermediate) | infl_b 0.145/0.058/0.034, direct 0.139/0.056/0.035, fisher 0.182/0.074/0.049, infl_a 0.294/0.175/0.130 | map (b) PASS | 95% case bootstrap (in CSV) | confirmatory (held-out, M7 Part B) | CLAUDE.md §3f F4/D2, §3k Part B | results/summary/m5fix_wp2_cnn_median_error.csv; results/summary/m7_partB_verdicts_dev_heldout.csv | 20b3ad5; 251b5b6 | §3f: pre-fix CNN (32515d8) superseded by normalized-map CNN; §3f D2 MPS primary (post-hoc device criterion, §3j) |
| M4 / M7 | H2-comparative | H2: influence map is more accurate than direct and Fisher with the same K runs | paired difference (map (b) − baseline) 95% interval entirely below 0 against direct AND Fisher, per K | vs direct K=1 +0.0002 [−0.0012, +0.0012], K=5 +0.0010 [+0.0003, +0.0018], K=25 +0.0027 [+0.0020, +0.0034]; vs fisher −0.0023/−0.0042/−0.0053 (all below 0) | NOT MET (K 1, 5, 25) | vs direct K=1 −0.0010 [−0.0032, +0.0006], K=5 +0.0001 [−0.0013, +0.0011], K=25 +0.0018 [+0.0011, +0.0028]; vs fisher −0.0100/−0.0118/−0.0169 | NOT MET (K 1, 5, 25) | 95% paired bootstrap | confirmatory (held-out, M7 Part B) | CLAUDE.md §3d, §3k Part B | results/summary/m4_paired_difference.csv; results/summary/m7_partB_verdicts_dev_heldout.csv | ab47d0a; 82f7e4c; 251b5b6 | §3j Part B sampling-failure handling (4 of 880 cases) |
| M5 | H2-comparative-CNN | H2 comparative clause on the CNN summary | map (b) better than direct and Fisher | direct beats map (b): 0.035 vs 0.072 at K=1 (non-overlapping intervals); (b) beats Fisher | NOT MET | not a separate Part B row (CNN accuracy row only) | - | 95% case bootstrap | dev | CLAUDE.md §3f F4, D2 | results/summary/m5fix_wp2_cnn_median_error.csv | 20b3ad5 | - |
| M4 | M4-neg-control | Negative control: the A1 (well-specified) template gives \|b̂\| ≤ 0.05 | \|b̂\| ≤ 0.05 | paired A1 template identically 0 (trivial); unpaired A1 floor per-component s.d. 0.98-1.03 / 0.44-0.47 / 0.21-0.22 at K=1/5/25 (= 1/√K) | NOT TESTED AS WRITTEN (PLAN box open) | n/a (no held-out evaluation) | - | - | dev | PLAN.md l.125; CLAUDE.md §3f D1 | results/summary/m4b_a1_noise_floor.csv | d4f29b5; 82f7e4c | Proposal §6 control replaced in practice by the M4b unpaired noise floor |
| M4 | M4-flag-v1 | First-order flag v1 (\|I·r_obs\| > 0.25\|b̂\|) detects first-order failures | (no numeric rule at M4; v2 rule hit ≥ 0.8 at FA ≤ 10% applied retrospectively) | hit 0.24 (0.14 after seeding), FA 0.08 | DROPPED (unstable) | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3d, §3e | results/summary/m4_flag.csv | ab47d0a; d4f29b5 | - |
| M4b / M7 | H2-unpaired | M4b(a) prediction: unpaired templates follow 1/(\|b\|√K); no method meets 0.25 on 0.1-1σ at K ≤ 5 | no method ≤ 0.25 on the band at K ≤ 5 (ratio to floor reported, not judged) | best K=5 band median 0.886 (fisher) | expectation HOLDS | best K=5 band median 1.009 (fisher); sampling failures 4 of 880 | expectation HOLDS | 95% case bootstrap (in CSV) | confirmatory (held-out, M7 Part B) | CLAUDE.md §3d, §3e, §3f D1, §3k Part B | results/summary/m4b_median_error.csv; results/summary/m4b_error_by_b_bin_unpaired.csv; results/summary/m7_partB_verdicts_dev_heldout.csv | d4f29b5 (tag m4b); 82f7e4c; 251b5b6 | §3f D1 lognormal rerun (0.93 → 0.886 best band median at K=5) |
| M4b / M7 | H2-flag-v2 | Flag v2 (‖b̂_direct − b̂_(b)‖ > 0.25‖b̂_(b)‖) detects first-order failures (paired templates) | hit ≥ 0.8 at false alarms ≤ 10% (else dropped from WP3) | K=1 hit 0.89 FA 0.055; K=5 0.96 / 0.027; K=25 0.85 / 0.007 (46 failures, all PS) | MET at every K | K=1 0.89 / 0.088; K=5 0.96 / 0.043; K=25 0.85 / 0.011 (46 failures) | MET at every K | 95% bootstrap (in CSV) | confirmatory (held-out, M7 Part B) | CLAUDE.md §3d, §3e, §3f D1, §3k Part B | results/summary/m4b_flag_v2.csv; results/summary/m7_partB_verdicts_dev_heldout.csv | d4f29b5; 82f7e4c; 251b5b6 | Unpaired: hit 0.22-0.28 at FA 7-9% (rule not met) → paired-only diagnostic (§3e) |
| M5 / M7 | H2-flag-v2-CNN | Flag v2 on the CNN summary | hit ≥ 0.8 at FA ≤ 10%; undefined without genuine failures | 0 genuine first-order failures; FA 0.2-0.6% | UNDEFINED | hit 0.29 (2 of 7, all H-floor), FA 0.000 at every K | NOT MET | Wilson 95% [0.08, 0.64] (EXPLORATORY diag f) | confirmatory (held-out, M7 Part B) | CLAUDE.md §3f F4, §3k Part B and diag (f) | results/summary/m5fix_wp2_cnn_flag_v2.csv; results/summary/m7_partB_verdicts_dev_heldout.csv; results/summary/m7_partB_diag_f_cnn_flag.csv | 20b3ad5; 251b5b6; 4217953 | - |
| M4b | M4b-c-nonGauss | Estimator (a) − (b) → 0 at σ_G² = 0 and grows with σ_G² | qualitative (pre-registered expectation) | map diff PS 0.155 → 0.295, ℓ1 0.113 → 0.144 (σ_G² 0 → 1); floor ≈ 0.11-0.16 at σ_G² = 0 | holds weakly for PS, not clearly for ℓ1; '→ 0' holds only to a floor | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3d, §3f D1; PLAN.md l.148 | results/summary/m4b_nongaussian_scan.csv | d4f29b5; 82f7e4c | §3f D1: pre-fix curve 0.155 → 0.681 (PS) was mostly the lognormal artifact |
| M4c | M4c-ladder | The (a)-vs-(b) floor and the S5 anomaly come from estimator (a)'s Gaussian / θ-independent-covariance assumption | holds if L0 ≤ 1% every profile, error appears at L1 and/or L2, and L2-merged brings S5 < 5%; if L0 fails: numerical, stop | L0 seed-mean error vs exact derivative 0.4-1.1%; raw L1 18-22% (S1, S2, S5); log L2 3.9-4.9%; L2-merged 0.7-1.7% (computed here from the CSV) | holds in part (shape yes, θ-independent covariance no) | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3e; PLAN.md l.144 | results/summary/m4c_ladder.csv | 54861b2 | - |
| M5 | M5-device | MPS training is equivalent to CPU for the CNN | plan: means within 0.1 σ_post and coverage within 0.03; revised (post hoc, §3j): CPU-MPS difference ≤ seed-to-seed difference | plan criteria: 0.30 σ_post, ΔHPD68 0.044 (FAIL); revised: CPU-MPS 0.294 vs MPS seed-to-seed 0.293-0.362 | plan FAIL; revised criterion MET → MPS primary | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3f, D2, §3j | results/summary/m5_mps_check.csv; results/summary/m5_norm_pairs_device_pairs.csv; results/summary/m5_norm_pairs_seeds_mps.csv | 54861b2; 20b3ad5 | §3j: MPS criterion revised post hoc; seed-to-seed measured on MPS only |
| M5 | M5-CNN-coverage | CNN posteriors pass the M3 ensemble calibration criteria | each within ±0.02 at 68/95%; pooled offset ±0.01 | per seed HPD68 0.700/0.712/0.670 (CPU 0.683); pooled +0.014 / +0.002; mixture 0.738 / 0.971 | NOT MET on HPD68 → accepted conservative property (D2) | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3f F4, D2 | results/summary/m5_norm_cnn_coverage_mps.csv; results/summary/m5_norm_cnn_coverage_cpu.csv | 20b3ad5 | Pre-fix M5 (32515d8) also failed (HPD68 0.72-0.76) |
| m5-fix | m5fix-F1 | Old lognormal simulator has a noise-free mean(ln x) = −σ²(θ)/2 artifact | s.d. across maps of mean(ln x) ≲ 1e-5 ⇒ artifact | 3.1e-8 (θ0), 6.7e-8 float32 | artifact CONFIRMED | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3f F1 | CLAUDE.md (record: results/m5fix/f1.json is not committed); scripts/m5fix_f1.py | ee9f446 | Led to F2 (per-map normalization) and the D1 rerun |
| m5-fix | m5fix-F3 | Committed M4/M4b lognormal N=64 cells survive the simulator fix | posterior s.d. changes < 5% and errors inside committed bootstrap intervals | ln A s.d. −23% (PS), −38% (ℓ1); several medians outside intervals | NOT MET → D1 rerun | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3f F3 | results/summary/m5fix_f3_coverage.csv; results/summary/m5fix_f3_m4_median_error.csv | ee9f446 | - |
| m5-fix | m5fix-F4-sd | Normalized-map CNN posterior s.d. ≳ 0.05 for ln A (not 4× tighter than PS) | post_sd(ln A) ≳ 0.05 | 0.085-0.089 (vs 0.095 Gaussian PS NPE) | MET | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3f F4 | results/summary/m5_norm_cnn_coverage_mps.csv | 20b3ad5 | - |
| m5-fix | m5fix-F5 | Estimator (a) in the raw P̂ variable lowers the (a)-vs-(b) floor (INFERRED hypothesis) | qualitative | 0.168 (raw) vs 0.155 (log) at N=64; 0.120 vs 0.117 at N=128 | NOT SUPPORTED | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3f F5, D2 | results/summary/m5fix_f5_raw_variable.csv | ee9f446 | - |
| M6 | M6-pilot | Location-model classifiers reproduce the pilot confusion matrices | balanced accuracy 0.70 and 0.87 ± 0.02 (seed 7) | 0.696 (x only), 0.866 (x and y) | MET | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3, §3h | results/summary/m6_pilot_reproduction.csv | b55de0c | - |
| M6 (DP3) | H3-classify (DP3) | H3: three features classify the four regimes with balanced accuracy ≥ 0.8 where detectable at 50% power | C2 balanced accuracy averaged over detectable scenarios < 0.8 ⇒ WP3 becomes a characterization note | 0.846 [0.832, 0.859] over 108 detectable scenarios; 62% of scenarios individually ≥ 0.8 | rule does NOT fire; clause met pooled, heterogeneous | not run (M7 design: remedy comparison, no classification; user decision 28 Dec) | - | 95% bootstrap over scenarios | dev (analytic grid; pre-registered §3h) | CLAUDE.md §3h, §3i | results/summary/m6_classifier_summary.csv | b55de0c; 2baff92 (tag m6) | §3j: DP3's 'test in M7' superseded by the no-routing decision |
| M6 | H3-recall | H3 falsifier: any class recall interval includes chance (0.25) | interval includes 0.25 ⇒ falsified | C2 recall A1 0.92, D1 0.81 [0.78, 0.84], D2 0.95, D3 0.70 [0.65, 0.75] | not falsified (no interval near 0.25) | n/a (no held-out evaluation) | - | 95% scenario bootstrap (B=2000) | dev | CLAUDE.md §3h, §3i | results/summary/m6_recall_bootstrap.csv | 08af5bb | §3i: registered Wilson intervals replaced by the scenario bootstrap for inference (Wilson 20-70× too narrow) |
| M6 | H3-routing | H3: routing each regime to its remedy beats the best always-on remedy on both bias and coverage error | routed C2 must beat the best always-on on mean \|error\| AND coverage error | route_C2 − always_robust: error +0.098 [0.065, 0.135]; coverage +0.002 [−0.001, +0.004]; C3 and oracle beat it | FALSIFIED for C1/C2 | n/a (no held-out evaluation) | - | 95% bootstrap over scenarios | dev | CLAUDE.md §3h, §3i | results/summary/m6_routing.csv; results/summary/m6_routing_by_regime.csv | b55de0c | - |
| M6 | H3-influence-feature | The influence-projected bias adds information to the two checks | (C2 vs C1 comparison) | b̂ is a deterministic function of s² (Spearman 1.000 for s² > 1); C1 = C2 on 99.2-99.4% of datasets | UNTESTABLE in the location model | not tested on fields (redundant by construction) | - | - | dev | CLAUDE.md §3i, §3j | results/summary/m6_classifier_summary.csv; scripts/diagnostics/m6_evidence.py | 08af5bb | §3j 29 Dec: influence feature not tested on fields |
| M6 | M6-power | Every check has power ≥ α in the location model (GoF-power note) | power ≥ 0.05 per cell (expectation, can fail) | matched 0.13-1.00; unmatched 0.042-0.058 (at α within noise) | no power clearly below α | n/a (no held-out evaluation) | - | - | dev | CLAUDE.md §3h | results/summary/m6_power_per_cell.csv | b55de0c | - |
| M7 Part A | M7A-P1 | Template correction (K=5, θ_ref = posterior mean) removes most D1 bias | median corrected/none error ≤ 0.25 over D1 groups with none-error ≥ 0.5σ; K=5 no worse than K=1 | median ratio 0.94 (1.2% of groups ≤ 0.25); post hoc: residual bias 0.17-0.18σ vs floor 0.16σ | FAILED as registered | see M7-remedy-residual | - | - | dev (pre-registered §3k) | CLAUDE.md §3k (value quoted from the record) | results/summary/m7_dev_class_tables.csv; results/summary/m7_dev_posthoc_bias_removal.csv | 9bc1c72 | Erratum to the registered text ('both ≈ \|b\|'); ratio contains the 0.80σ noise floor (§3k) |
| M7 Part A | M7A-P2 | Harm on A1 ≈ gain on D1 (p* ≈ 0.5) | groups with gain ≥ 0.3σ: \|harm − gain\| ≤ 0.25 max, p* ∈ [0.4, 0.6] | 44 of 44 within; median p* 0.498 | MET | see M7-remedy-pstar | - | - | dev (pre-registered §3k) | CLAUDE.md §3k | results/summary/m7_dev_44_pstar_groups.csv; results/summary/m7_dev_pstar_per_cell.csv | 9bc1c72; c0af1c5 | - |
| M7 Part A | M7A-P3 | Widen helps only D2 | lowers D2 error in every truth × cell; moves A1/D1/O1 error < 0.1σ and coverage error < 0.02 (intervals included) | D2 64 of 64 (4.46 → 1.33σ); A1 error +0.027 [0.013, 0.042]; A1 HPD68 −0.0025 [−0.027, +0.025] | PARTLY MET (A1 HPD68 not confirmed at registered precision) | see M7-remedy-widen | - | 95% case bootstrap | dev (pre-registered §3k) | CLAUDE.md §3k | results/summary/m7_dev_d2_per_truth.csv; results/summary/m7_dev_paired_differences.csv | 9bc1c72 | Box projection instead of rejection sampling (§3k deviation i) |
| M7 Part A | M7A-P4 | O1's own-template correction is harmless | O1 error change < 0.1σ | +0.002 [0.001, 0.003] | MET | n/a (no held-out evaluation) | - | 95% case bootstrap | dev (pre-registered §3k) | CLAUDE.md §3k | results/summary/m7_dev_paired_differences.csv | 9bc1c72 | - |
| M7 (§4.4) | M7-remedy-residual | Template-corrected bias removal reaches the no-discrepancy floor | median residual (groups with uncorrected bias ≥ 0.5σ) ≤ floor + 0.05σ (point estimate decides) | residual 0.184 vs floor 0.160 + 0.05 (n=537); margin +0.024 [−0.045, +0.061] | PASS | residual 0.278 vs 0.160 + 0.05 (n=546); margin +0.118 [+0.048, +0.164] | FAIL | 95% bootstrap (reported, not deciding) | confirmatory (held-out, M7 Part B) | CLAUDE.md §3k Part B; docs/M7_protocol_DRAFT.md §4.4 | results/summary/m7_dev_44_residual.csv; results/summary/m7_partB_verdicts_dev_heldout.csv | 251b5b6 | 30 Dec copy-weighting note (§3k end): amplitude-free pixel copies counted 5×; collapsed (EXPLORATORY) 0.221 (n=310) — still FAIL; m7b_s4_0_collapsed.csv |
| M7 (§4.4) | M7-remedy-pstar | Harm/gain symmetry of the template correction (p* ∈ [0.4, 0.6]) | p* ∈ [0.4, 0.6] for every group with gain ≥ 0.3σ (K=5) | 44 of 44; min 0.447, median 0.498, max 0.547 | PASS | 60 of 70; min 0.367, median 0.490, max 0.556 (all 10 outside are pixel_window) | FAIL | - | confirmatory (held-out, M7 Part B) | CLAUDE.md §3k Part B; docs/M7_protocol_DRAFT.md §4.4 | results/summary/m7_dev_44_pstar_groups.csv; results/summary/m7_partB_verdicts_dev_heldout.csv | 251b5b6 | 30 Dec copy-weighting note: collapsed (EXPLORATORY) 28 of 30 — still FAIL |
| M7 (§4.4) | M7-remedy-widen | Prior widening fixes D2 without harming A1/D1/O1 | (a) D2 widen − none < 0 in every truth × cell; (b) A1/D1/O1 pooled difference interval inside [−0.05, +0.05]σ | (a) 64/64 (least −0.901); (b) A1 +0.027 [+0.013, +0.042], D1 −0.011, O1 −0.012 | PASS | (a) 64/64 (least −0.902); (b) A1 +0.027 [+0.013, +0.042], D1 −0.032 [−0.033, −0.030], O1 −0.012 | PASS | 95% case bootstrap | confirmatory (held-out, M7 Part B) | CLAUDE.md §3k Part B; docs/M7_protocol_DRAFT.md §4.4 | results/summary/m7_dev_44_widen_cases.csv; results/summary/m7_dev_paired_differences.csv; results/summary/m7_partB_verdicts_dev_heldout.csv | 251b5b6 | - |
| M7 (§4.4) | M7-remedy-mix50 | Equal-weight mixture (p=0.5) is calibrated at every mix and beats both pure remedies in worst-case loss | all 10 \|coverage errors\| ≤ 0.03 AND max-loss(mix) < min(max-loss none, corrected) | max \|cov err\| 0.0051; max-loss none 1.042, corr 1.039, mix 0.880 (diff −0.160 [−0.163, −0.150]) | PASS | max \|cov err\| 0.0477; max-loss none 1.987, corr 1.876, mix 1.328 (diff −0.549) | FAIL | 95% cluster bootstrap | confirmatory (held-out, M7 Part B) | CLAUDE.md §3k addendum and Part B; docs/M7_protocol_DRAFT.md §4.4 | results/summary/m7_dev_mix50_row.csv; results/summary/m7_partB_verdicts_dev_heldout.csv | 251b5b6 | 30 Dec copy-weighting note: collapsed (EXPLORATORY) max \|cov err\| 0.0168 — would PASS; recorded verdict stands (FAIL) |
| M7 mixture addendum | MIX-M1 | Trust-weighted mixture beats the better pure remedy in expected loss under trust p | p = 0.25 and 0.75: E_p[mix] − min(E_p[none], E_p[corr]) < 0 with 95% cluster interval entirely below 0 (pooled) | p=0.25 −0.0060 [−0.0079, −0.0041]; p=0.75 −0.0043 [−0.0063, −0.0023]; p=0.5 −0.0414 | MET | n/a (no held-out evaluation) | - | 95% cluster bootstrap | EXPLORATORY (pre-registered addendum, dev) | CLAUDE.md §3k addendum | results/summary/m7_mix_M1_pooled.csv | 49a008d; c0af1c5 | §3k: interval amended to cluster bootstrap before the run |
| M7 mixture addendum | MIX-M2 | Mixture is exactly calibrated when the evaluation mix equals p (implementation check) | \|HPD68 − 0.68\| and \|HPD95 − 0.95\| ≤ 0.03 at π = p, p ∈ {0.25, 0.5, 0.75} | HPD68 −0.004/−0.003/−0.006; HPD95 −0.001/−0.003/−0.002 | MET | n/a (no held-out evaluation) | - | 95% cluster bootstrap | EXPLORATORY (pre-registered addendum, dev) | CLAUDE.md §3k addendum | results/summary/m7_mix_M2_check.csv | 49a008d; c0af1c5 | - |
| M7 mixture addendum | MIX-M3 | Mixture gain is a noise-smoothing effect below ≈ 3.5σ bias (analytic) | difference negative in every bias stratum < 3σ (secondary) | negative in every stratum < 3σ for every p; ≥ 3σ positive at p=0.25 (+0.019) and 0.75 (+0.027) | as predicted | n/a (no held-out evaluation) | - | 95% cluster bootstrap | EXPLORATORY (pre-registered addendum, dev) | CLAUDE.md §3k addendum | results/summary/m7_mix_M3_strata.csv | 49a008d; c0af1c5 | - |
| M7 mixture addendum | MIX-M4 | (i) mixture loss ≤ worse pure remedy at every π; (ii) coverage error ≤ 0.03 only where π = p | qualitative grid | (i) 15 of 15; (ii) within 0.03 at π = p (3/3) and also at 4 of 12 off-diagonal cells (all p = 0.5) | (i) MET by construction; (ii) FAILED as worded | n/a (no held-out evaluation) | - | 95% cluster bootstrap | EXPLORATORY (pre-registered addendum, dev) | CLAUDE.md §3k addendum | results/summary/m7_mix_M4_grid.csv | 49a008d; c0af1c5 | - |
| M7b | M7b-C1 | Low-D control: one-step template correction already reaches the cell floor where D ≤ 0.03 | pooled one-step excess, low-D units ≤ 0.05 | 0.0001 (dry run on the DEV operators the rules were tuned on; code check) | PASS | 0.0003 | PASS | 90% cluster bootstrap: dev [-0.0017, 0.0108]; held-out [0.0012, 0.0202] | confirmatory (held-out, M7b) | CLAUDE.md §3m (registration and confirmatory record) | results/summary/m7b_dev_phase2_claims.csv; results/summary/m7b_heldout_phase2_claims.csv | 0c817bb (dev dry run); 7a6530f (record) | Held-out 90% interval [0.0012, 0.0202] does not contain the point estimate (note in §3m; point estimate decides) |
| M7b | M7b-C2 | Mechanism: one-step correction leaves excess where D ≥ 0.1 and bias ≥ 2σ | pooled one-step excess, high-D, bias ≥ 2σ > 0.05 | 0.7924 (dry run on the DEV operators the rules were tuned on; code check) | PASS | 0.4751 | PASS | 90% cluster bootstrap: dev [0.6475, 0.7929]; held-out [0.4377, 0.5650] | confirmatory (held-out, M7b) | CLAUDE.md §3m (registration and confirmatory record) | results/summary/m7b_dev_phase2_claims.csv; results/summary/m7b_heldout_phase2_claims.csv | 0c817bb (dev dry run); 7a6530f (record) | - |
| M7b | M7b-C3 | Remedy: iterated template reaches the floor in high-D units with P = D_max^5 × bias ≤ 0.1 | pooled iterated excess, high-D P ≤ 0.1 ≤ 0.05 | -0.0088 (dry run on the DEV operators the rules were tuned on; code check) | PASS | 0.0087 | PASS | 90% cluster bootstrap: dev [-0.0259, 0.0058]; held-out [-0.0050, 0.0273] | confirmatory (held-out, M7b) | CLAUDE.md §3m (registration and confirmatory record) | results/summary/m7b_dev_phase2_claims.csv; results/summary/m7b_heldout_phase2_claims.csv | 0c817bb (dev dry run); 7a6530f (record) | EXPLORATORY diag (a): HKt 0.036 and HPm 0.040 close to the bar |
| M7b | M7b-C4 | Limit: where P > 0.1 the iteration stops short of the oracle | pooled (iterated − oracle), P > 0.1 > 0.05; UNDEFINED if none | 0.0967 (dry run on the DEV operators the rules were tuned on; code check) | PASS | 0.0642 | PASS | 90% cluster bootstrap: dev [0.0454, 0.1322]; held-out [0.0485, 0.1149] | confirmatory (held-out, M7b) | CLAUDE.md §3m (registration and confirmatory record) | results/summary/m7b_dev_phase2_claims.csv; results/summary/m7b_heldout_phase2_claims.csv | 0c817bb (dev dry run); 7a6530f (record) | EXPLORATORY diag (a): pooled pass carried by HPm alone (HKm 0.035) |
| M7b | M7b-C5a | Domain: k-space and pixel operators behave alike (high-D, P ≤ 0.1, iterated) | \|k − pixel\| pooled iterated excess ≤ 0.05; UNDEFINED if a corner is empty | 0.0341 (dry run on the DEV operators the rules were tuned on; code check) | PASS | 0.0056 | PASS | 90% cluster bootstrap: dev [0.0131, 0.0799]; held-out [0.0039, 0.0732] | confirmatory (held-out, M7b) | CLAUDE.md §3m (registration and confirmatory record) | results/summary/m7b_dev_phase2_claims.csv; results/summary/m7b_heldout_phase2_claims.csv | 0c817bb (dev dry run); 7a6530f (record) | - |
| M7b | M7b-C5b | Domain: k-space and pixel operators behave alike (low-D, one-step) | \|k − pixel\| pooled one-step excess ≤ 0.05; UNDEFINED if a corner is empty | 0.0005 (dry run on the DEV operators the rules were tuned on; code check) | PASS | nan | UNDEFINED | - | confirmatory (held-out, M7b) | CLAUDE.md §3m (registration and confirmatory record) | results/summary/m7b_dev_phase2_claims.csv; results/summary/m7b_heldout_phase2_claims.csv | 0c817bb (dev dry run); 7a6530f (record) | Held-out pixel × low-D corner empty (no unit with a population group) |
| M7b | M7b-C6 | Equal-weight mixture with the iterated template is calibrated in low-D units | max \|coverage error\| over π and both levels, low-D ≤ 0.03 | 0.0060 (dry run on the DEV operators the rules were tuned on; code check) | PASS | 0.0144 | PASS | 90% cluster bootstrap: dev [0.0033, 0.0152]; held-out [0.0072, 0.0339] | confirmatory (held-out, M7b) | CLAUDE.md §3m (registration and confirmatory record) | results/summary/m7b_dev_phase2_claims.csv; results/summary/m7b_heldout_phase2_claims.csv | 0c817bb (dev dry run); 7a6530f (record) | - |
| M7b | M7b-C6-high | Mixture coverage in high-D units (reported, not judged) | - | 0.0878 (dry run on the DEV operators the rules were tuned on; code check) | reported | 0.1046 | reported | 90% cluster bootstrap: dev [0.0775, 0.0991]; held-out [0.0992, 0.1132] | confirmatory (held-out, M7b) | CLAUDE.md §3m (registration and confirmatory record) | results/summary/m7b_dev_phase2_claims.csv; results/summary/m7b_heldout_phase2_claims.csv | 0c817bb (dev dry run); 7a6530f (record) | - |
| M7b | M7b-secondary | Spearman(one-step excess, D_max × bias) over units with D_max > 0.03 | expected ≥ 0.5 (not a verdict) | 0.9121 (n units 51) (dry run on the DEV operators the rules were tuned on; code check) | secondary | 0.8160 (n units 63) | secondary | - | confirmatory (held-out, M7b) | CLAUDE.md §3m (registration and confirmatory record) | results/summary/m7b_dev_phase2_claims.csv; results/summary/m7b_heldout_phase2_claims.csv | 0c817bb (dev dry run); 7a6530f (record) | - |


# Appendix B. Reproducibility

**Repository state.** Branch `m8`, assembled at HEAD `7d43705` on 2027-01-01. `src/`, `configs/` and `tests/` are identical to `main` (`2b81d86`).

**Tags** (`git tag -l -n1`; the branch `m7b` and the tag `m7b` share a name, so write `refs/tags/m7b`, section 7.2, I-9):

```
dp1             DP1: Branch A
dp2             DP2: CNN stage goes ahead; M4b/M4c decisions recorded
m4              M4: amortized influence maps
m4b             M4b: unpaired templates, flag v2
m5              M5 closed: CNN stage and m5-fix (lognormal maps normalized by their own mean), lognormal cells rerun
m6              M6 closed: WP3 analytic grid; DP3 rule does not fire; continue to M7
m7              M7 closed: held-out verdicts final
m7-dev          M7 freeze: Part A + mixture + registered section 4.4 (29 Dec 2026)
m7b             M7b closed: held-out verdicts final
m8              M8: report
```

**Environment** (CLAUDE.md §7).
- Conda env `msbi` (`~/miniforge3/envs/msbi`, Python 3.14.11), with the 138 pins of `requirements-lock-macos-arm64.txt` and `pip install -e .`. To recreate it: `conda env create -f environment.yml`, then `pip install -r requirements-lock-macos-arm64.txt` and `pip install -e .`.
- The project `.venv` (Python 3.14.6, the same lock) also works.
- The Jupyter kernel `msbi` runs the conda env.
- Machine: Apple M5, 10 cores, 16 GB. CNN stage on MPS (section 4.7).

**Tests.** `pytest -q`, 390 passed (section 4.7).

**Report figures F1–F8** (`report/figures/`; numbers in the captions are read from the CSVs):

```
# F4 data from the NPE run directories (needs results/wp2npe2, not committed):
python scripts/report/export_f4_data.py          # writes report/data/F4_coverage_curves.csv (sha256 of each source in its header)
# all eight figures and their caption files, from committed CSVs and report/data only:
python scripts/report/make_figures.py
```

**Notebooks** (load-only or light; each under about 2 minutes, section 5):

```
jupyter nbconvert --execute --to notebook --ExecutePreprocessor.kernel_name=msbi \
    --output /tmp/<name>.ipynb notebooks/<name>.ipynb
```

**Report tables and checks.**

```
python scripts/report/make_p0_tables.py          # claims table, inventory tables (P0)
python scripts/report/verify_refs.py             # references_verified.csv and references.bib (Crossref / arXiv)
python scripts/report/assemble_report.py         # this file (and pandoc renders if pandoc is installed)
python scripts/report/check_report.py            # numbers vs CSVs, citations, links, figures, EXPLORATORY labels, priority words
```

**Confirmatory records** (not re-run for the report): M7 Part B verdicts by `scripts/m7_partB_verdicts.py` (`results/summary/m7_partB_verdicts_dev_heldout.csv`); M7b by `scripts/run_m7b_heldout.py` phases 1 and 2 (`results/summary/m7b_heldout_phase1.csv`, `results/summary/m7b_heldout_phase2_claims.csv`). Their inputs need the `results/` run directories, which are not committed.


# Appendix C. Symbol table

| Symbol | Meaning | Where |
|---|---|---|
| $\theta = (\ln A, n)$, $\theta_0 = (0,2)$ | parameters, fiducial | T1; `spectra.py:TH0` |
| $k_0 = 1$, $g(k) = (1,-\ln k)$ | pivot (hard-wired), log-tangent | T1; `spectra.py:design` |
| $\Delta_{\rm pix} = 0.4$, $N$, $L = N\Delta_{\rm pix}$, $k_f$ | pixel size, grid size, box, fundamental | T1; `configs/*.yaml` |
| $k_{\max} = 5$, $[2k_f, k_{\max}]$ | analysis range | T1; `spectra.py:lattice` |
| $n_b$, $N_b$, $\mu_b(\theta)$, $\hat P_b$ | lattice / continuum mode count, bin mean, estimate | T2 |
| $x$, $g$ | lognormal map (unit mean per map), Gaussian map | T3 |
| $s$, $z$ | log summary (PS, $\ell_1$, peaks), CNN summary | T4 |
| $P^{(0)}$, $P^*$ | training simulator, data-generating process | T5 |
| $\mu(\theta)$, $J$, $C$, $\Delta$ | mean summary, tangent, covariance, discrepancy | T5 |
| $F$, $\Pi$, $\sigma_k$ | Fisher matrix, projector, posterior s.d. | T6 |
| $\theta^\dagger$, $b$, $b_{\rm lin}$, $b_{\rm res}$ | pseudo-true value, standardised bias, first-order bias, residual-propagated | T6–T8 |
| $\Delta_\perp$, $\lambda$, $n$ | detectable residual, noncentrality, mode/patch count | T6, T9 |
| $\gamma^2$, $\gamma^2_M$, $\gamma^2_{\rm req}$ | detectability, Fisher-norm version, requirement (130/280) | T9, T10 |
| $\lambda_\beta$, $\nu$, $\alpha$, $\beta$, $b_{\rm tol}$ | power noncentrality, dof (18), level, power, tolerance (0.3) | T10 |
| $I$, $I_a$, $I_b$ | influence map, covariance / Jacobian estimators | T11–T13 |
| $\hat\Delta_K$, $K$, $\theta_{\rm ref}$ | template from $K$ runs, reference point | T11, T21 |
| $\hat b$, $\varepsilon$, band | predicted bias, relative error, $0.1\le\|b\|\le1$ | T11, T15 |
| $q$, $q_{\rm ens}$, $q_c$, $q_p$ | NPE posterior, 3-seed mixture, template-corrected, trust mixture | T18, T21, T23 |
| $f_i$, cov$(c)$ | HPD credibility, coverage at level $c$ | T19 |
| $e$ | error in posterior-s.d. units; floor $\sqrt{2/\pi}$ | T20 |
| $\rho_g$, floor, excess | group residual bias norm, matched-A1 value, difference | T22 |
| $p$, $\pi$, $p^*$ | trust weight, evaluation mix, break-even trust | T23, T24 |
| harm$_{A1}$, gain$_{D1}$ | error change on A1 / D1 from correcting | T24 |
| $A$, $D$, $D_{\max}$, $D_{\rm path}$ | template sensitivity matrix, its spectral norm, max over $\theta_0$, path Lipschitz constant | T25, T26 |
| $\epsilon^{(t)}$, $T$ | reference error after $t$ corrections, number of corrections (5) | T26 |
| $P$, $\hat P$, $\hat b_g$ | gate, observable gate, observable bias | T27 |
| $B$, $Q_a$ | bootstrap replicates, percentile | T28 |
