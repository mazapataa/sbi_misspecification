# M7 protocol: DRAFT (28 Dec 2026; branch `m7-heldout`; nothing here has been run)

Status: a draft for the user's review. **No M7 experiment has been run, and `configs/heldout.yaml` and `configs/heldout_pixel.yaml` have not been opened.** The two user decisions it once left open are resolved (routing withdrawn 28 Dec 2026; the field remedy is template-corrected). Everything below reuses code and thresholds that already exist; where a piece is missing it is listed under "To build". Labels: SOURCED (a file or run), INFERRED (reasoning), SPECULATIVE.

## 0. What M7 is (PLAN.md)

Apply remedy comparison to the field testbeds (field summaries, M4/M5 influence maps); add always-on baselines; **load the sealed held-out family for the first time** and re-run the H1 and H2 evaluations and the remedy rows on it, unchanged (CLAUDE.md rule 6). Notebook `10_wp3_fields_and_heldout` (the name `07` in PLAN.md is taken by the M4c notebook; notebooks 06–09 exist).

The M7 work has two parts that must stay separate:
- **Part A (development fields; no sealed file).** WP3 on the testbeds with the development profiles S1–S5/T1/O1. Used to fix the field regimes, the classifiers and the remedies **before** the sealed family is touched.
- **Part B (held-out; one run).** The frozen pipeline of Part A, run once on the held-out family.

## 1. Field regimes (A1, D1–D3 analogues), how each is simulated

Testbeds: Gaussian and (normalized, CLAUDE.md §3f) lognormal 64² fields, pixel 0.4, k ∈ [2k_f, 5]; parameters θ = (ln A, n), θ0 = (0, 2); summaries PS and wavelet ℓ1 (and the CNN summary on lognormal 64² for H2 only). Posteriors: the 3-seed ensembles for PS/ℓ1 (M4 configuration), per-seed CNN posteriors (§3f D2).

Analogue of each location-model regime (INFERRED mapping; the first column is the class used for balanced accuracy):

| Class | Location-model regime | Field analogue | How it is simulated |
|---|---|---|---|
| A1 well specified | μ ~ prior, clean | observation from the training simulator at θ ~ prior | `simulate.prior_summaries` at θ drawn from the prior box (the M3 test-set recipe, fresh seed tag) |
| D2 prior-misspecified | μ = ±offset·τ | θ_true outside the training prior's bulk | θ_true at 4τ-analogue offsets from the prior centre but inside the widened box so the posterior is defined (detail, resolved by the Part A D2 truths at 1.25× and 1.5× the half-width: the box is ln A ∈ [−1, 1], n ∈ [1, 3]; "outside the bulk" means within ~5% of the edge). Needs a stated rule before running |
| D1 absorbed | contamination: shift absorbed by μ, variance excess detectable | an absorbed discrepancy: the T1 (pure tilt) and S1–S4 profiles at amplitudes giving 0.3–2σ bias | profile-multiplied P(k) on the generating Gaussian field (`discrepancy.get(name, m)`), as in WP1/M4 |
| D3 detectable but harmless | y shift, uninformative channel | a discrepancy in a direction the posterior ignores: O1 (orthogonal to the model at the given k_max) at amplitudes that raise GoF | O1 profile, same machinery |

Severity grid (to be fixed in Part A, by the user): profiles {S1–S4, T1} for D1, {O1} for D3, the prior-edge offsets for D2, amplitudes {0.25, 0.5, 1, 1.5, 2}, N ∈ {64, 128}, field ∈ {Gaussian, lognormal}. A scenario = one severity per class at one (field, N, summary), as in M6 (CLAUDE.md §3h). Inclusion rule for cases: θ† ± 3σ inside the prior primary, 4σ secondary (CLAUDE.md §3e).

**Checks on fields (INFERRED, to be built).**
- Prior-predictive check: the posterior-mean distance of the observation's summary from the prior-predictive summary distribution (Mahalanobis with the simulated Hartlap covariance at the prior mean, p-value from a Monte Carlo null at prior draws). Needs its own A1 null (the lesson of §3b: the χ² reference is not trusted; use a Monte Carlo null of 20,000 replicates per field type, N and summary).
- Model (posterior-predictive) check: the GoF rule `checks.null_statistics` (§3c), at the posterior mean, **requires a θ-dependent null (grid of nulls over the prior box, interpolated critical value); validity check: A1 rejection 0.05 ± 0.01 at 10 random θ. Not required under the M7 design (remedy comparison, no routing; user decision 28 Dec 2026): the grid is not built.**
- **GoF power caveat carried from §3e:** these checks can have power < α for suppression-type discrepancies (mean statistic 0.92–0.94 of the null); report each check's power per cell, as in M6 `m6_power_per_cell.csv`.

## 1b. Predicted field-D1 detectability (pre-registered, 28 Dec 2026, before any Part A run)

For each D1 profile and amplitude, the expected power of the field goodness-of-fit check (the linearised GLS statistic of `field_checks.GofCheck`, α = 0.05), from the committed WP1 geometry on the normalized simulator (`results/summary/wp1_geometry_all.csv`). First order in the amplitude m: λ(m) = m² λ(1) = γ² b(m)², b(m) = m b(1) (γ² does not depend on m). Power = P(noncentral χ²(d_eff − 2, f λ(m)) > χ²₀.₉₅(d_eff − 2)), where f = λ₀.₅(χ²)/λ₀.₅(MC) is the ratio of the power-0.5 requirements in the Monte Carlo λ_β table (`wp1_dp1_mc.csv`, `req130_chi2/req130_mc`, same cell), so the Monte Carlo null's departure from χ² enters, and power = α at λ = 0. **T1 is λ = 0 (pure tilt, absorbed by construction): power = α, never detectable.** INFERRED approximation: the change of covariance under the alternative is ignored (§3e: it can lower the true power below this). Script `scripts/m7_predicted_D1_power.py`; full table (200 rows: field × N × summary × profile × amplitude) in `results/summary/m7_predicted_D1_power.csv`.

Range over the 8 cells (Gaussian and lognormal × N ∈ {64, 128} × PS and ℓ1) of the expected power, by amplitude multiplier m:

| Profile | m = 0.25 | 0.5 | 1.0 | 1.5 | 2.0 | max\|b\| (σ) at m = 1 | best cell at m = 2 |
|---|---|---|---|---|---|---|---|
| S1 | 0.050–0.050 | 0.050–0.050 | 0.050–0.051 | 0.050–0.052 | 0.050–0.053 | 0.32–1.10 | Gaussian N = 128 PS: 0.053 |
| S2 | 0.050–0.050 | 0.050–0.051 | 0.050–0.053 | 0.050–0.056 | 0.050–0.061 | 0.68–2.37 | Gaussian N = 128 ℓ1: 0.061 |
| S3 | 0.050–0.050 | 0.050–0.050 | 0.050–0.050 | 0.050–0.051 | 0.050–0.051 | 0.14–0.47 | Gaussian N = 128 ℓ1: 0.051 |
| S4 | 0.050–0.052 | 0.050–0.056 | 0.051–0.077 | 0.053–0.120 | 0.055–0.193 | 0.46–2.67 | Gaussian N = 128 PS: 0.193 |
| T1 | 0.050 | 0.050 | 0.050 | 0.050 | 0.050 | 0.14–0.47 | λ = 0 by construction |

**Prediction (registered).** No D1 profile at any amplitude, field, N or summary reaches power 0.5; the largest expected power is 0.193 (S4, Gaussian, N = 128, PS, m = 2), and S1–S3 and T1 stay within 0.01 of α. The prediction is **falsified for a cell** if the measured power of the Part A check differs from the expected by more than 0.05 (2,000 maps per cell; the binomial s.e. at p = 0.05–0.2 is 0.005–0.009). For reference, the D3 analogue O1 reaches power 0.5 only at amplitude multipliers m ≈ 7.7–38 (`results/summary/m7_predicted_O1_amplitude.csv`; λ(1) = 0.01–0.13), far outside the development amplitude grid {0.25, …, 2}.

## 2. Influence feature on fields

**SUPERSEDED (user decision 29 Dec 2026; CLAUDE.md §3j): the influence feature is not tested on fields. It is redundant by construction (M6) and M7 does not route. The text below is kept for the record only; nothing in it is run.**

The location-model feature was untestable (b̂ was a function of s², CLAUDE.md §3i). On fields it is defined from paired templates, as the user decided:

b̂ = I(x_obs) · Δ̂_K,  with Δ̂_K = mean of K paired differences (alternative simulator minus training simulator, common seeds, at the reference θ), K ∈ {1, 5} (≤ 5 by the budget).

- **Data-independent template:** Δ̂_K does not use the observation. The class decision depends on x_obs only through the influence map I(x_obs) and the checks (INFERRED: this is what removes the s² redundancy; the test of that claim is part of Part A, see below).
- **Map:** estimator (b), the finite-difference Jacobian of the posterior mean (the better of the two for NPEs, §3e); estimator (a) as a cross-check only. Whitened map-difference reported as the headline (§3f D3).
- **Flag:** |b̂| ≥ 0.3 σ_post per parameter (any component), where 0.3 = `b_tol` in `configs/thresholds.yaml`. Used **only with paired templates** (flag v2 rule, §3e); no unpaired variant is run.
- **Part A test of non-redundancy (new, pre-registered here):** report Spearman ρ between |b̂| and each check statistic (prior-predictive statistic, GoF statistic) per cell, and the fraction of observations on which C2 and C1 give the same label. If C1 = C2 on ≥ 99% of observations, the feature is recorded as redundant again and C2 is not used for DP-level claims.
- Caveat (SOURCED, §3f F4): the CNN has no genuine first-order failures to test the flag on, so the CNN cannot test it.

## 3. Remedies and policies

~~Classifiers C1–C3 (CLAUDE.md §3h) and the routed policies are withdrawn: M7 does not route (28 Dec 2026). See CLAUDE.md §3j.~~

Remedies (the matching remedy per class: A1 none, D2 prior widening, D1 robust, D3 none):
- **none:** the unchanged amortized posterior.
- **widen:** retrain the NPE on the prior box widened by 3× about its centre (the field analogue of τ → 3τ; ln A ∈ [−3, 3], n ∈ [−1, 5]). Reweighting the unchanged posterior is not used: it is invalid outside the training box.
- **robust: RESOLVED: template-corrected (user, 28 Dec 2026).** The field analogue of the contamination posterior; candidates were:
  1. *Template-corrected posterior:* shift the summary by the paired-template estimate (x_obs − Δ̂_K) and use the unchanged NPE (a bias correction using the K paired runs).
  2. *Summary alignment (MMD):* the PLAN.md baseline, an MMD penalty between simulated and observed summary batches, trained in torch (CPU for flow, MPS for the CNN).
  3. *Scale-cut:* drop the scales the checks flag (known to fail in WP1, §3 pilot 82–90% residual bias; included only as a reference).
  4. *Robust NPE* (Ward et al. 2022, listed in `reference/proposal.md`): optional, only if time allows (PLAN.md).
  **RESOLVED: template-corrected (user, 28 Dec 2026): candidate 1 is the field robust remedy; 2 and 3 are not run.**
- ~~Always-on policies (always-none, always-widen, always-robust, oracle) and routed policies C1, C2, C3~~: withdrawn (CLAUDE.md §3j); remedies are compared one by one.

**RESOLVED: withdrawn, M7 does not route (user, 28 Dec 2026).** Original text kept for the record: cost-sensitive routing, yes or no. M6 found routing by C1/C2 loses to always-robust because true-D1 datasets routed away from robust cost +0.130 (133% of the 0.098 gap) while D2 widening saves only 0.026 (SOURCED: `scripts/diagnostics/m6_evidence.py`). Cost-sensitive routing would route to "robust" unless the evidence for another class exceeds a loss-weighted threshold (a decision-theoretic rule on the class probabilities). It changes C2's decision rule, not its features, and it would have to be fitted on development data only. **If "no": the policies are exactly those of M6 and the routing clause is tested as written. If "yes": the cost matrix and its fitting data must be fixed and registered in CLAUDE.md before Part A is run, and the H3 routing clause is judged against always-robust with the same costs.**

Metrics: mean |posterior-mean error| in posterior-s.d. units and coverage error (HPD68 − 0.68, HPD95 − 0.95), reported as per-class paired differences between remedies with cluster or case bootstrap intervals (§4.4 remedy rows). The M6 four-class comparison against the best always-on remedy is withdrawn.

## 4. Held-out protocol (Part B)

**Principle.** The held-out family is used once, with the pipeline, thresholds and decision rules frozen by the tag `m7-dev` (made at the end of Part A). Nothing is tuned on it. If a result looks wrong, say so and ask (rule 5); do not change a threshold.

**4.1 Seal verification (before anything else).** From the repository root:
```
shasum -a 256 configs/heldout.yaml configs/heldout_pixel.yaml
cat configs/heldout.sha256
pytest -q tests/test_config.py -k sealed
```
The two hashes must equal the recorded ones: `658f1e99a8a76e9dbf5598f2732dbd722fb416abd6efee5dcf24b4d37328db1f` (heldout.yaml) and `79def62f3322f4765c8e1fa6a1ea7e299673d24a93548bbc51aa3f0ef6cefe59` (heldout_pixel.yaml). If either differs, stop and report. The hashes are from `configs/heldout.sha256` (a file that is hash-only); the yaml files themselves are first opened at step 4.2.

**4.2 Loading.** Part B is the first place the yaml files are parsed. A loader is **to build** (`src/msbi/heldout.py`; none exists, `discrepancy.py` deliberately has no hook): it verifies the hashes, then returns the k-space profiles (PLAN.md M0 names H-osc, H-lowk, H-floor with P_osc = 2.0, φ = 0 and multipliers {0.25, 0.5, 1, 1.5, 2}) and the pixel-space specification (Gaussian window σ = 0.75 px; 0.5% artifacts at +5 s.d.). The pixel-space operators must be implemented exactly as written (the specification was sealed to be implemented, PLAN.md M0). The loader and its tests are written against a **synthetic stand-in file with the same schema**, so that no test reads the sealed values. **If the sealed file's schema or operator definitions differ from the stand-in, implement them exactly as written in the sealed file, disclose the change in the run record, change nothing else.**

**4.3 Commands (run unchanged; each writes `results/<exp>/<run_id>/`, long runs in the background with a log, rule 7).** Names of the held-out configs are placeholders to be created from the frozen development configs by changing only the profile list and the experiment name:
```
# H1 (WP1): gamma^2 on the held-out profiles, all summaries, N = 64..512, both fields
python scripts/run_wp1.py configs/wp1_heldout.yaml --workers 8
python scripts/run_gof_null.py configs/wp1_heldout.yaml --workers 8        # reuses the cached nulls where the geometry matches
python scripts/make_summary.py                                              # DP1/H1 tables for the held-out family
# H2 (WP2): paired and unpaired templates, K in {1, 5, 25}, 3-seed ensembles, same NPEs as M4
python scripts/run_wp2.py configs/wp2_influence_heldout.yaml --processes 4
python scripts/run_wp2_cnn.py configs/wp2_cnn_heldout.yaml                 # CNN summary, per-seed posteriors, MPS
# H3 (WP3): not run in M7 (no classification or routing; remedy comparison only, user decision 28 Dec 2026). The remedy rows of §4.4 are evaluated by the Part A scripts (run_m7_dev.py, run_m7_mixture.py) pointed at the held-out family.
```
No NPE is retrained for Part B. The frozen artifacts are the Part A ensembles, the CNN seeds, the widened NPEs and the Monte Carlo nulls.

**4.4 Decision thresholds, per hypothesis (all from `configs/thresholds.yaml` or earlier registrations; none changed after seeing results).**

| Hypothesis | Statistic | Pass / verdict rule | Source |
|---|---|---|---|
| H1, clause 1 (detectability) | γ² of each held-out profile × summary × area, upper 95% bootstrap limit | the profile reaches the 130 (β = 0.5) or 280 (β = 0.9) requirement ⇒ Branch A is contradicted for that profile; otherwise it stands. The λ_β Monte Carlo table (`evidence.dp1_mc_table`) is reported next to the χ²(18) values | CLAUDE.md §3 / §3b; `thresholds.yaml: gamma2_req` |
| H1, tenfold clause | ratio γ²(fixed higher-order summary) / γ²(PS) | ≥ 10 anywhere ⇒ clause not falsified for that profile (it was falsified in development, max 3.57) | §3b, §3f D1 |
| H1, area clause | ratio of the lognormal-PS γ² across N ∈ {64, 128, 256, 512} in the controlled scan (k ∈ [0.49, 5]) | factor > 2 for any profile ⇒ the area clause fails | §3b (M2c) |
| H2, accuracy | median relative error in the 0.1–1σ band, paired, K ∈ {1, 5, 25} | ≤ 0.25 pass, ≥ 0.5 fail, between = intermediate | `thresholds.yaml: h2_relative_error` |
| H2, comparative | map (b) against direct and Fisher | paired bootstrap difference (map (b) − baseline) of the per-case relative error, with its 95% interval **entirely below 0, against direct AND Fisher** (the M4 reading of §3d); otherwise the comparative clause is not met (as in M4/M5) | §3d |
| H2, unpaired | measured error / floor 1/(|b|√K) at K = 5, 0.1–1σ band | ratio ≈ 1 or above (no method meets 0.25 on the band) is the registered expectation; ratio well below 1 would contradict the floor | §3d, §3e |
| H2, flag | flag v2 hit rate and false-alarm rate (paired) | hit ≥ 0.8 at false alarms ≤ 10% | §3d; undefined if there are no genuine first-order failures |
| **Remedy: template-corrected bias removal** *(registered after Part A, 29 Dec 2026)* | residual bias = norm over (ln A, n) of the mean signed error in σ units over the realizations of a (cell, θ0, profile, m) group, after correction with K = 5 paired runs and θ_ref = the uncorrected posterior mean; the median over groups whose uncorrected bias norm is ≥ 0.5σ, against the same statistic on matched A1 groups (no discrepancy, no correction) with the same number of realizations (the floor) | pass: residual ≤ floor + 0.05σ. Development value: residual 0.184σ (≥ 0.5σ groups; 0.172 at ≥ 1σ, 0.170 at ≥ 2σ) against a floor of 0.160σ, so the margin 0.05σ is met (0.184 ≤ 0.210). Dev margin +0.024 [−0.045, +0.061]; point-estimate rule kept (user, 29 Dec) | CLAUDE.md §3k (post hoc diagnostic `m7_dev_posthoc_bias_removal.csv`) |
| **Remedy: harm/gain symmetry** *(registered after Part A, 29 Dec 2026)* | break-even trust p* = harm_A1 / (harm_A1 + gain_D1) per (cell, profile, m) at K = 5, θ_ref = posterior mean, for groups with gain ≥ 0.3σ | pass: p* ∈ [0.4, 0.6] for every such group (a larger p* signals template noise or a θ_ref error). Development: 44 of 44, median 0.498 | §3k, prediction 2 |
| **Remedy: widen** *(registered after Part A, 29 Dec 2026)* | (a) D2 error of widen minus none per truth × cell; (b) pooled paired difference widen − none of the mean error on A1, D1 and O1, 95% case-bootstrap interval | pass: (a) negative in **every** truth × cell, and (b) the interval inside [−0.05σ, +0.05σ] for each of the three classes. Development: (a) 64 of 64; (b) A1 +0.027 [0.013, 0.042], D1 −0.011 [−0.012, −0.010], O1 −0.012 [−0.014, −0.010] | §3k, prediction 3 (error part) |
| **Remedy: equal-weight mixture (p = 0.5)** *(confirmatory; registered 29 Dec 2026 before any Part B step)* | posterior = 0.5 q(θ \| x − Δ̂₅) + 0.5 q(θ \| x) on matched A1 and D1 pairs; (a) HPD68 and HPD95 coverage error (coverage − nominal) of the mixture at evaluation mix π ∈ {0, 0.25, 0.5, 0.75, 1} (weight π on D1, 1 − π on A1); (b) max over π of the expected loss (π·err_D1 + (1 − π)·err_A1, mean error in σ units) for mixture, none and corrected; cluster bootstrap over the (cell, θ0, realization) clusters, stratified by cell, B = 2000 | pass: every coverage error (10 values, absolute value) ≤ 0.03 **and** max-loss(mixture) < min(max-loss(none), max-loss(corrected)). Development: largest |coverage error| 0.0051 (HPD68 −0.0044 to −0.0023, HPD95 −0.0051 to −0.0013, intervals ±0.02 and ±0.01); max-loss none 1.042 [1.020, 1.067], corrected 1.039 [1.015, 1.064], mixture 0.880 [0.856, 0.907]; difference −0.160 [−0.163, −0.150]. Both conditions met | CLAUDE.md §3k addendum (M4); `m7_dev_mix50_row.csv`; user decision 29 Dec 2026 |

*Design note (user decision, 28 Dec 2026): M7 compares remedies and does not route, so the H3 classification and routing rows were removed from this table when the remedy rows were registered (after Part A, before any Part B step). The H1 and H2 rows are unchanged.*

Reporting: every table lists the development value next to the held-out value; verdicts are stated per hypothesis, with the interval, the threshold and the label (SOURCED / INFERRED / SPECULATIVE). Stop at M7's end for the user (decision points are the user's).

**4.5 "Run unchanged".** The Part B configs are copies of the Part A configs with only the profile source switched; `git diff m7-dev -- configs src scripts` before the run must show only the added loader, the held-out configs and the Part B driver. The run record (`meta.json`) stores the commit, and the tag `m7-dev` is the freeze point.

## 5. To build (not yet existing)

1. Field prior-predictive and posterior-predictive checks with Monte Carlo nulls (per field type, N, summary).
2. Field class simulators (A1 / D2 / D1 / D3 analogues) and the severity grid.
3. ~~Paired-template b̂ and the C2 features on fields; Part A redundancy test.~~ Withdrawn (CLAUDE.md §3j).
4. The field robust remedy (after decision (ii)); widened-prior remedy.
5. ~~`scripts/run_wp3_fields.py`~~ Withdrawn (no routing); replaced by `scripts/run_m7_dev.py` and `scripts/run_m7_mixture.py` (built).
6. Held-out loader `src/msbi/heldout.py` and the pixel-space operators; tests on a synthetic stand-in only.
7. Notebook `10_wp3_fields_and_heldout`.

## 6. Runtime estimates (from `results/bench/`, the M4–M5 logs and the m5-fix reruns on this machine; INFERRED scaling where marked)

| Step | Estimate | Basis |
|---|---|---|
| Seal verification | < 1 min | hashing and one pytest module |
| Part A: field class simulators + checks + Monte Carlo nulls (20,000 per field type, N, summary; 4 cells; PS/ℓ1) | 15–25 min | the M2 null took 6–98 s per cell at 8 workers (`gofnull` meta); the prior-predictive null adds one more per cell |
| ~~Part A: paired-template b̂, map (b), classifier fit and test on the grid~~ (withdrawn; Part A took 2,841 s and the mixture 931 s) | 20–40 min | M4 cell ≈ 4–5 min on 4 processes (`results/wp2inf` meta: 210–320 s per cell); one cell per (field, N, summary) = 8 cells ≈ 35 min; classifiers are seconds (M6 grid: 70 s) |
| Part A: remedies (widen: NPE retraining on the 3× box) | 8 cells × 3 seeds ≈ 30–40 min | M3: 24 NPEs in 18 min wall (4 jobs); 12 lognormal in 7.5 min |
| Part A: θ-dependent GoF null grid (§1) — **not required under the M7 design (remedy comparison, no routing; user decision 28 Dec)**; the numbers are kept for reference | one grid point (20,000 replicates, PS, 4 workers): 4.2 s (Gaussian N = 64), 8.6 s (Gaussian N = 128), 5.4 s (lognormal N = 64), 12.5 s (lognormal N = 128), measured by `scripts/diagnostics/gof_null_gridpoint_runtime.py`; total = points × these (grid size not yet fixed; e.g. 100 points ≈ 7, 14, 9 and 21 min for the four cells, 51 min in all, one summary) | measured, one point per cell |
| Part A: robust remedy | template-corrected: ~0 (reuses b̂); MMD alignment: 10–30 min per configuration on CPU (SPECULATIVE; no measurement exists) | depends on decision (ii) |
| Part A total | about 1.5–2.5 h wall (INFERRED), plus the MMD option | sums above |
| Part B, H1: held-out WP1 grid, both fields, 4 areas, 3 summaries, held-out profiles | 5–10 min + Monte Carlo nulls cached or ≈ 5 min | `wp1` run 2–83 s per cell; the lognormal grid reran in ≈ 4 min of simulation |
| Part B, H2: held-out M4/M4b cells (8 cells, paired and unpaired, 3 K) | 35–45 min on 4 processes | M4 + M4b cells measured at ≈ 4–5 min each |
| Part B, H2: CNN (3 MPS seeds, frozen) | 10–15 min inference and influence maps | M5 influence maps ≈ 0.7 h at the Linux scale; measured CNN-cell runs a few minutes each on MPS |
| Part B, remedy rows (none, widen, template-corrected, p = 0.5 mixture) on the held-out fields | 30–60 min (INFERRED) | Part A evaluation 2,841 s and the mixture 931 s on 8 cells; no training |
| Part B total | about 1.5–2 h wall (INFERRED) | sums above |
| Held-out loader and pixel operators, tests | development time, not compute | — |

All runs go in the background with logs under `results/<exp>/<run_id>/log.txt` (rule 7). Memory stays under 4 GB. These are estimates from measured per-cell times; they have not been checked against a dry run of the field WP3 code, which does not exist yet.

## 7. Questions for the user before M7 starts

1. ~~User decision (i): cost-sensitive routing~~ — resolved: withdrawn, no routing (28 Dec 2026).
2. ~~User decision (ii): the field "robust" remedy~~ — resolved: template-corrected (28 Dec 2026).
3. The D2 field analogue (how far outside the prior's bulk, inside the box) and the severity grid for Part A (section 1).
