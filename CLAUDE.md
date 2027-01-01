# CLAUDE.md: detectable and absorbed misspecification in amortized SBI (toy-model phase)

This file gives Claude Code the context and rules for this repository. Read it fully at the start of every session, then read `PLAN.md` and continue from the first milestone that is not yet checked off.

## 1. What this project is

This is a one-month methods project on **simulation-based inference (SBI) under simulator misspecification**, using cheap toy models that mimic the data structure of cosmological observables: pixelized fields, power spectra, higher-order statistics, catalogs and multi-channel (tomographic) data. Realistic physical simulations are **out of scope**. The full proposal is in `reference/proposal.md`. When this file and the proposal disagree, this file wins.

The core idea: to first order, a simulator discrepancy Δ (in summary space) splits into

- an **absorbed** part along the model tangent space. It biases the parameters while the fit stays acceptable, so the data cannot detect it.
- a **detectable** part orthogonal to the tangent space. It raises goodness-of-fit statistics but barely moves the parameters.

The project has three work packages:

- **WP1 (geometry, H1).** How detectable are realistic-looking discrepancies? This is measured by γ² = λ/b².
- **WP2 (budgeted influence, H2).** Can amortized influence maps predict the bias of the absorbed part from only K ≤ 5 paired runs of an alternative simulator, better than the information-matched baselines?
- **WP3 (diagnosis, H3).** Can a prior-predictive check, a posterior-predictive check and the influence-projected bias together classify regimes (well specified, prior-misspecified, absorbed, detectable-but-harmless), and does routing each regime to its remedy beat always-on remedies?

## 2. Notation and key formulas (implement exactly these)

- Data: x ∈ R^{N×N×C}. Simulators P_θ^{(j)}, j = 0..J, where j = 0 is the training simulator. The observation is drawn from P*, emulated by a held-out simulator. Parameters θ ∈ R^p, prior π. Summary s = T(x) ∈ R^d. Amortized posterior q_φ(θ | s), trained on simulator 0.
- Standardized bias for parameter k: b_k = (E_{x~P*}[E_q(θ_k | T(x))] − θ0_k) / σ_k, where σ_k is the posterior standard deviation.
- Mean model μ(θ) = E_{P_θ^{(0)}}[s]; covariance C; tangent J = ∂μ/∂θ; discrepancy Δ = E_{P*}[s] − μ(θ0).
- Projector Π = (Jᵀ C⁻¹ J)⁻¹ Jᵀ C⁻¹. Absorbed shift ≈ ΠΔ. Detectable residual Δ⊥ = (I − JΠ)Δ.
- Goodness-of-fit noncentrality λ = n · Δ⊥ᵀ C⁻¹ Δ⊥, where n is the number of independent modes or patches.
- Detectability ratio γ² = λ / b², which does not depend on area for Gaussian summaries. A detection rule protects a tolerance b_tol at power β only if γ² ≥ λ_β / b_tol². With 18 dof, α = 0.05, β = 0.5 and b_tol = 0.3, this means γ² ≥ 130.
  - **Definitions (decision D, 23 Dec 2026).** Primary: γ² = λ / max_k b_k², the pilot's definition, to which the 130/280 thresholds refer. Also report γ²_M = λ / (Δθᵀ F Δθ), the Fisher-norm, parameterization-invariant version. To first order it equals ‖δ⊥‖²/‖δ∥‖², and γ²_M ≤ γ² (Cauchy–Schwarz). Both are NaN when |b| < 1e-12.
- Influence map I = ∂E_q[θ | s] / ∂s. Template prediction b̂_j = I · Δ_j.
  - **Never use the fit residual as a bias estimate.** It is orthogonal to J at the fit to first order. Exactly, I·r = b_lin − (θ† − θ0) (see §3), so it measures the template's second-order error, not the bias. It may be used as a first-order-validity diagnostic (PLAN M4).
  - Estimator (a): the posterior covariance Cov_q(θ, C^{-1/2} s(θ)) from forward simulations at posterior samples. This is exact for a Gaussian likelihood (Yantovski-Barth et al. 2026, Sec. 2).
  - Estimator (b): a finite-difference Jacobian of the posterior mean.
- **Gaussian random field testbed.** Periodic 2-D field, P(k; θ) = A (k/k0)^(−n), θ = (ln A, n), θ0 = (0, 2).
  - Half-plane Fourier modes satisfy |δ_k|² ~ P(k) · Exp(1), so the binned P̂_b ~ P_b · Gamma(N_b, 1/N_b) exactly, with N_b = (k_hi² − k_lo²) L² / (8π).
  - Pseudo-true value θ† = argmin Σ_b N_b [ln P_θ,b + P*_b / P_θ,b].
  - Fisher matrix F = Σ_b N_b g_b g_bᵀ, with g = (1, −ln k).
  - First-order bias b_lin = F⁻¹ Σ_b N_b g_b ln(P*_b / P_θ0,b).
- Lognormal field: exponentiate a Gaussian field with shifted mean so that it has unit mean. Catalog: Poisson sampling of the lognormal intensity.
- WP3 location model: x_i ~ N(μ, 1) and y_i ~ N(0, 1) for i = 1..n, with μ ~ N(0, τ²).
  - Prior check: Q = x̄²/(τ² + 1/n) + n ȳ² ~ χ²₂.
  - Model check: (n − 1) s_x² ~ χ²_{n−1}.
  - Regimes: A1 (well specified); D1 (5% contamination at +5); D2 (μ = ±4τ); D3 (ȳ shifted by 3/√n).

## 3. Pilot facts already established (do not re-derive; reproduce in tests)

All of these come from `reference/toy_checks_rq1_rq2_rq3.py`.

- For five baryon-like suppression profiles, γ² = 0.02–0.97, against roughly 130 needed. A goodness-of-fit scale-cut rule leaves bias above 0.3σ in 82–90% of realizations at L = 250…2000. With no discrepancy (A1), the per-test rejection rate is 0.038–0.065. This comes from the original pilot run, not from the saved script (which does not print it). M2 tests it: the per-test rejection rate of the goodness-of-fit rule under A1 must lie within 0.05 ± 3 binomial standard errors at each area.
- For γ² of S1: 0.0285 at L = 250 and 0.0268 at L = 2000, so it does not depend on area.
- At L = 1000 for S1: the exact bias is (−23.3σ, 15.2σ); the template estimate b_lin is (−23.3σ, 15.2σ); propagating the residual gives (−0.013σ, −0.011σ).
- **Residual identity (exact, every profile).** With r = ln P* − ln P_θ†, the residual-propagated bias is b_res ≡ F⁻¹Σ N_b g_b r_b = b_lin − (θ† − θ0). This holds to machine precision (≤ 2×10⁻¹³σ) for all seven profiles at L = 250, 1000 and 2000. It follows by substituting r = δ − g·(θ† − θ0). This is an algebraic identity, so its test is a consistency guard on the code, not evidence.
  - So b_res is minus the second-order (nonlinearity) error of the template estimate. It is ≈ 0 only where first order is accurate.
  - S4 is the counter-example. b_res = (−0.21σ, −0.20σ) at L = 250 and (−0.90σ, −0.83σ) at L = 1000, which is about 1.5% of the exact 57σ. It grows as √area.
  - "Residual ≈ 0" is therefore a statement about first-order accuracy, not a universal fact. Test the identity, not "≈ 0".
- A1 (no discrepancy) gives b = 0 and λ = 0, so γ² = 0/0 is undefined. The pilot printed noise there (1.25, 4.86, 0, 0). Code must return NaN for γ² whenever |b| < 1e-12, and tests must assert b = 0 and λ = 0 for A1, never a value of γ².
- Two-check classifier with the model check on x only: balanced accuracy 0.70, with D3 labelled as D2 74% of the time. With the y channel added: 0.87.
- **Smoke test (M0, Apple M5).** NPE posterior mean (0.50, −0.49); s.d. 0.261 against an analytic ≈ 0.30, under-dispersed because of the 30-epoch cap. This is not a calibration result; M3 must check coverage.

## 3a. Geometry and naming (decisions of 23 Dec 2026)

- **Area at a fixed pixel size.** Pixel size Δ = 0.4, so k_Nyq = π/Δ ≈ 7.85. N ∈ {64, 128, 256, 512}, so L = NΔ = 25.6, 51.2, 102.4 and 204.8. The analysis range is k ∈ [2k_f, 5] (k_f = 2π/L) for every area, so k_max is the same at every area and lies below Nyquist.
- **Lattice mode counts.** Wherever a grid exists, use the lattice mode counts n_b, not the continuum N_b. The analytic reference on a grid (θ†, F, b_lin, λ) is a per-mode sum over the half-plane lattice modes. Binned summaries are only for the estimators. Merge bins with fewer than 8 modes.
- **Pilot geometry.** The continuum geometry (L = 250–2000, 20 log-spaced bins, continuum N_b, k up to 5) stays only to reproduce the pilot.
- **Naming.** The M1/M2 profiles are S1–S5, T1 (pure tilt), O1 (orthogonal to the model at a given k_max) and A1 (none). D1, D2 and D3 are reserved for the WP3 regimes.

## 3b. DP1 decisions and H1 status (24 Dec 2026)

- **DP1: Branch A**, with one conditional re-opening. All 24 S1–S5 cells are below 130 (largest upper 95% limit 4.59). O1 is a control with b ≈ 0 by construction; it is excluded from the DP1 condition and reported through λ only. Detection-based scale rule dropped (no M2b): WP1 is the geometry and negative-result note. **Conditional:** in M5, compute γ² for the learned CNN summary on lognormal fields with the same machinery; if any S1–S5 cell reaches γ² ≥ 280 there, re-open M2b with that summary and tell the user.
- **The 130/280 thresholds were derived for an 18-dof χ² test.** Summaries with larger effective dimension need a larger λ for the same power, so they make Branch A more conservative, not less.
- **H1 status (do not re-word):**
  - Clause 1 (Gaussian PS γ² < 130 at every area): met. Maximum 1.0.
  - Tenfold clause for fixed higher-order summaries: falsified. Maximum ratio 3.29 [2.76, 3.88]; 0 of 40 cases ≥ 10. The learned summary is pending in M5.
  - Area falsifier as originally written: fired, but confounded. The analysis range moved with the box (2k_f from 0.49 to 0.061), and the lognormal non-Gaussianity changed with area (pixel variance from 0.89 to 1.63).
- **Corrected area test (M2c, pre-registered before it was run):** fields generated with P(k) = 0 for k < 0.49 and analysed over k ∈ [0.49, 5] at every N ∈ {64, 128, 256, 512}. H1's area clause fails if the lognormal-PS γ² of any of S1–S5 varies by more than a factor of 2 across N in this scan. The area decomposition γ²(physical) / γ²(controlled) is SPECULATIVE.
- **GoF calibration:** the χ²(j − 2) reference is replaced by a Monte Carlo null (20,000 replicates per field type, N and j, same fitting procedure, cached in `results/`), because the χ² approximation is off for merged bins of 8–50 modes (rate drift from 0.046 to 0.061 at N = 512; −4.9 s.e. at N = 64, j = 5; record: `results/summary/a1_rejection.csv`).
- **Intervals:** the bootstrap intervals cover 86–88% instead of 95%. Before the WP1 note, use intervals from independent simulation batches (≥ 20 batches) and re-check coverage against the analytic Gaussian-PS values.
- **Peak counts** (M2c and later): thresholds are quantiles of the A1 peak-height distribution at the fiducial θ, fixed once per field type and N, not multiples of σ. The σ-binned M2 results are kept as they are.

## 3c. M2c/M3 decisions (25 Dec 2026)

- **Area decomposition (M2c).** γ² = λ/b² can rise because λ rises or because b falls, so a link to faster-than-√area bias growth must come from the bias itself. Notebook 03 reports b_k(N), b_k/√n_modes and λ/n_modes (normalized to N = 64) for both scans and field types. Only if the physical-scan b_k/√n_modes rises with N while the controlled scan stays flat may it be called a toy mechanism for super-√A bias growth. It stays SPECULATIVE.
- **Monte Carlo GoF null resolution:** about ±0.003 in rejection rate at 20,000 replicates. The documented A1 excursions stay as they are; the null is not rerun at 10⁵ replicates (an excess of 0.003 is far below anything that affects DP1 or WP3).
- **Which statistic is calibrated.** The A1/GoF *rule* (`checks.null_statistics`) is the diagonal Pearson statistic Σ n_b (P̂_b/μ_b(θ̂) − 1)² on the binned PS, with a Whittle fit at each scale cut. The DP1 λ_β table (`evidence.lambda_beta_mc`) calibrates a different statistic, the linearised Mahalanobis χ² with the simulated, Hartlap-corrected covariance, for each of the three summaries. The direct power check at the b = 0.3 tolerance (`scripts/run_power_check.py`) tests both.
- **Training prior (widened before M4):** ln A ∈ [−1, 1], n ∈ [1, 3] (the ±0.5 box was too small: the pseudo-true shifts at amplitude ×2 reach |Δ ln A| ≈ 0.29 and |Δn| ≈ 0.31). M4's five θ0 are drawn from ln A ∈ [−0.3, 0.3], n ∈ [1.7, 2.3]. **Pre-registered M4 rule:** a case enters M4 only if θ† ± 4 posterior s.d. lies inside the prior; excluded cases are counted and reported, never dropped silently.
- **Ensembles and calibration.** Downstream use is the 3-seed mixture ensemble per configuration. Calibration is judged on 5,000 fresh prior-drawn simulations per configuration (s.e. 0.0066 at 68%), not by the noisy per-NPE ±0.03 test at 1,000–2,000 simulations: each configuration within ±0.02 of nominal at 68% and 95%, and the pooled offset across configurations within ±0.01. If the pooled criterion fails, the offset is recorded and carried as a known baseline (WP3 reports coverage errors relative to the A1 baseline). **No post-hoc variance inflation** (it would change the estimator whose influence maps M4 measures). M4's influence-map covariance estimator inherits any residual overconfidence: a 2% s.d. underestimate shrinks b̂ by a few percent, inside the 25% tolerance; report it.
- The ℓ1 choice and the prior-drawn test-set fix are accepted.

## 3d. DP2 outcome and M4b pre-registrations (26 Dec 2026)

- **DP2:** the plan's branch does not fire (Gaussian-field error about 0.03; exact-likelihood control passes except the known S5 case at N = 64); the CNN stage goes ahead.
- **H2 (do not re-word):** *accuracy clause met* (map (b), direct and Fisher all ≤ 0.25 on the band and overall); *comparative clause, better than the information-matched baselines, not met against direct* (map (b) ties direct at K = 1 and 5 and direct is better at K = 25, 0.008 against 0.011; (b) beats Fisher by 0.004–0.011, clear but practically small against the 0.25 tolerance). Never describe the influence map as more accurate than direct.
- **Paired versus unpaired templates.** Common-seed (paired) templates are nearly noise-free, so `direct` is almost the truth estimator. M4b tests unpaired templates (1,000 base runs, K alternative runs with independent seeds). Pre-registered analytic reference: relative error ≈ 1/(|b|_σ √K) per component; the 0.25 bar needs |b|_σ ≳ 4/√K. Pre-registered prediction: no method meets 0.25 on 0.1–1σ at K ≤ 5 unpaired.
- **First-order flag.** v1 (I·r against max(0.25|b̂|, A1 floor)): hit rate 24%, false alarms 8%. v2: ‖b̂_direct − b̂_(b)‖ > 0.25‖b̂_(b)‖. If v2 does not reach hit rate ≥ 0.8 at ≤ 10% false alarms, the first-order flag fails as a diagnostic and is dropped from WP3.
- **Estimator (a) under non-Gaussianity.** Pre-registered: (a) − (b) → 0 at σ_G² = 0 and grows with σ_G² (lognormal Gaussian-field variance scan at N = 64).
- **Reproducibility.** Posterior sampling is seeded; reruns reproduce to all decimals.

## 3e. M4b outcome and M4c/M5 decisions (27 Dec 2026)

- **WP2 headline (do not re-word):**
  - *Paired (common-seed) templates.* Direct, Fisher and map (b) all reach about 1–4% median error at K = 1 and about 1% at K = 25. Map (b) ties direct. **SOURCED: M4.**
  - *Unpaired templates.* Every method follows the method-independent floor, relative error ≈ 1/(|b|_σ·√K). No method meets 0.25 at K ≤ 5 on the 0.1–1σ band. **SOURCED: M4b (a)**, which confirms the pre-registered analytic prediction.
  - *Consequence.* "Bias prediction from K ≤ 5 runs" is possible only with paired templates. Pairing, not the choice of method, is the operational condition. **INFERRED.**
  - The influence map's distinct value is attribution (the scale-band decomposition) and the paired first-order flag, not accuracy. **INFERRED.**
- **First-order flag.** Keep **flag v2** (‖b̂_direct − b̂_(b)‖ > 0.25‖b̂_(b)‖) as a **paired-only** diagnostic; drop v1 (unstable: hit rate 0.24, then 0.14 after seeding). In WP3 use the flag only where paired templates exist, and say so. *Why v2 fails unpaired* (INFERRED; it replaces an earlier, wrong claim that the noise would cancel): the direct-minus-linear gap is quadratic in the whole template, and an unpaired template's noise is about σ_post/√K, which is not small, so the noise's own curvature term dominates.
- **Estimator (a), assumption.** Estimator (a) is exact for a Gaussian likelihood (Yantovski-Barth et al. 2026, Sec. 2). **Unverified:** the statement that the covariance must be independent of θ could not be checked; the paper (arXiv:2611.33282) could not be retrieved on 27 Dec 2026 (fetches timed out). It is our own derivation: with ∂_x log p(x | θ) = −C(θ)⁻¹(x − μ(θ)) the estimator Cov(θ, C⁻¹μ(θ)) is exact only when C does not depend on θ and the likelihood is Gaussian. M4c tests the hypothesis that this assumption explains two anomalies.
- **M4c (pre-registered):** a ladder L0 (Gaussian, C₀ fixed at θ0, exact), L1 (Gaussian, diagonal gamma variance C(θ)), L2 (per-bin gamma likelihood), L2-merged (bins of ≥ 32 modes), on the 64² PS geometry, S1, S2, S4, S5 at ×1, estimator (a) with 80,000 forward simulations. The hypothesis holds if L0 shows (a) at Monte Carlo level (≤ 1%) for every profile, the error appears at L1 and/or L2, and L2-merged brings S5 under 5%. If L0 fails, the cause is numerical; report it and stop. Also report whether L1 or L2 carries most of the floor.
- **Inclusion rule.** From M5 on, θ† ± 3σ is primary and 4σ secondary (199 of 245 4σ exclusions had shifts under 0.1, and the method ranking is identical in every subset). Registered before any M5 result. M4 keeps 4σ as primary, as registered.
- **GoF power.** GoF-based regime checks can be biased (power < α) for suppression-type discrepancies: under the alternative the covariance changes, and mean T is 0.92–0.94 of the null. The DP1 verdict is unchanged. (WP3 note.)
- **Gaussian N = 128 PS:** the ensemble over-coverage is accepted as a documented conservative baseline; no further work.
- **M5 scope:** MPS-versus-CPU check first (plan criteria; CPU if it fails); 3 CNN seeds on lognormal 64², coverage on a fresh 5,000-simulation set with the M3 ensemble criteria; DP1 conditional (γ² of the CNN summary, S1–S5, all N); WP2 on the CNN summary (paired K ∈ {1, 5, 25}, all four methods, flag v2; unpaired K = 5; the map difference); Gaussianity measures of the whitened summaries (skewness, excess kurtosis, Mardia) for PS, ℓ1 and the CNN.

## 3f. m5-fix: the lognormal simulator artifact (28 Dec 2026; branch `m5-fix`, merged as tag `m5`)

- **Simulator decision (F2).** Every lognormal map is normalized by its own mean: x = exp(g) / mean(exp(g)), the empirical 1 + δ (`fields.lognormal_from_gaussian`). This applies to every summary (CNN input, PS, peaks, ℓ1), because it is applied at generation. **Why:** the old form exp(g − σ²(θ)/2) used the ensemble variance σ²(θ) and, since the k = 0 Gaussian mode is zero, gave mean(ln x) = −σ²(θ)/2 *exactly* for every map, a noise-free function of θ and of the discrepancy profile that real data do not have (F1 below). `lognormal_normalize: false` in a config reproduces the old simulator; it exists only for controls. Poisson catalogs are unchanged (they take a unit-mean intensity).
- **F1, SOURCED (`scripts/m5fix_f1.py`, `results/m5fix/f1.json`).** 1,000 maps at 64²: s.d. across maps of mean(ln x) = 3.1×10⁻⁸ at θ0 and 6.7×10⁻⁸ at (0.5, 1.6) in float32 (4×10⁻¹⁰ in float64), and the mean equals −σ²/2 (−0.3173, −0.6252) to float rounding. Pre-registered ≲ 1e-5: **artifact confirmed.** For comparison mean(x) itself has s.d. 0.044.
- **CNN (F4).** Retrained on normalized maps (`results/wp2cnn_norm/`): posterior s.d. rises from about 0.024 to (0.085–0.089, 0.050–0.051) for (ln A, n), against 0.095, 0.079 for the Gaussian-field PS NPE. Pre-registered expectation (≳ 0.05 for ln A) met. Standardized biases fall from 0.3–9σ to 0.1–2.3σ (S1–S5, ln A and n), and γ² rises from ≤ 0.25 to 0.12–2.2 (still ≪ 130). INFERRED, by arithmetic: most of the drop in |b|/σ is the 3.7× larger σ_post; in θ units the biases are similar (S1, ln A: about −0.10 before, −0.064 after). What the fix removed is the CNN's overconfidence, not the shift of its posterior mean.
- **Device criterion (post-hoc revision, set 28 Dec 2026 before the rerun).** MPS is acceptable if the CPU-versus-MPS difference for one seed is ≤ the seed-to-seed difference. MPS (3 seeds) is primary; one CPU seed is the cross-check. The old 0.1 σ_post criterion tested determinism, not device bias.
- **F3 outcome: M4/M4b lognormal N = 64 cells do not stand as committed.** Pre-registered rule (posterior s.d. changes < 5% and errors inside the bootstrap intervals) is not met: ln A posterior s.d. falls by 23% (PS) and 38% (ℓ1) on 5,000 fresh simulations (ln n unchanged within 1%), and several median errors leave the committed intervals (e.g. map (a), paired band, K = 1: 0.44 → 0.16 for PS, 0.74 → 0.19 for ℓ1). The rerun of the lognormal cells was then **decided and done (D1 below)**.
- **F4 outcome (rerun of M5 on normalized maps; tables in `results/summary/m5_norm_*.csv`, `m5fix_wp2_cnn_*.csv`).** 3 MPS seeds primary (≈ 6.5 min each), 1 CPU seed as the cross-check (49 min). Lognormal 64², 50 epochs.
  - *Coverage, 5,000 fresh simulations, per seed (HPD68 / HPD95).* MPS 0.700 / 0.953, 0.712 / 0.959, 0.670 / 0.946; CPU 0.683 / 0.951. Within ±0.02 of nominal: 3 of 4 on HPD68 (MPS seed 1 is +0.032), all on HPD95. Pooled offset of the 3 MPS seeds: HPD68 +0.014, HPD95 +0.002 (criterion ±0.01: **not met on HPD68**; recorded as the known baseline, no inflation). **3-seed mixture: 0.738 / 0.971 (over-covers; the between-seed spread adds width; ±0.02 not met).** WP2 uses single-seed posteriors, as in M5.
  - *Device criterion (revised).* CPU seed 0 against MPS seed 0: mean shift 0.294 σ_post. MPS seed-to-seed: 0.314, 0.362, 0.293 (seed-to-seed measured on MPS, because only one CPU seed was trained). So the CPU–MPS difference is within the seed-to-seed range, equal to its smallest member (0.294 against 0.293), and CPU seed 0 differs from MPS seeds 1 and 2 by 0.317 and 0.369: no device effect is visible beyond seed-to-seed variability. Before the fix these differences were 0.43–0.52 (device) and 0.52–0.66 (seeds).
  - *DP1 conditional (N = 64 only).* Largest S1–S5 γ²: 1.43 (seed 0), 2.18 (seed 1), 2.11 (seed 2), 1.70 (CPU); largest upper 95% limit 2.51. **Does not fire** (≪ 280; also ≪ 130). N > 64 was not run (extrapolation); the optional 128² training was not done.
  - *WP2, paired (3 MPS seeds pooled, 525 cases, all included by 3σ and 4σ; band 332 cases; median error [95% CI]).* K = 1 / 5 / 25. Direct 0.035 / 0.018 / 0.007. Map (b) 0.072 / 0.036 / 0.023. Fisher 0.098 / 0.052 / 0.038. Map (a) 0.302 / 0.218 / 0.215 (fails 0.25 at K = 1; ≈ 0.22 at K = 5, 25). Direct beats map (b) at every K here, with non-overlapping intervals; the CPU seed gives the same ordering (0.034 / 0.023 / 0.008; 0.068 / 0.038 / 0.025). Map (b) is no longer tied with direct for the CNN.
  - *Flag v2.* There are 0 genuine first-order failures among 525 cases (by the definition ‖I_b·d_true − b‖ > 0.25‖b‖), so the hit rate is undefined; false-alarm rate 0.2–0.6%. **The CNN cannot test the flag.**
  - *Unpaired K = 5.* Measured / floor [1/(|b|√K)] for direct, Fisher and map (b): 0.56–0.99 (median 0.75) on the MPS seeds, 0.38–1.33 (median 0.61) on the CPU seed. The CNN now sits on or below the floor, not at 1.4–2.0 times it.
  - *Map difference.* ‖I_a − I_b‖/‖I_b‖ = 7, 12, 28 (MPS seeds), 11 (CPU): (unweighted metric; **superseded by D3 below**: in the whitened norm the difference is 0.29–0.37) estimator (a) looked unlike the CNN's map (b) (before the fix: about 2). INFERRED, untested, and explained by D3: the 16-dim summary has many directions to which the posterior mean is insensitive, and C⁻¹ amplifies the Monte Carlo noise of Cov(θ, z) there with n = 512.
  - *Gaussianity of the whitened CNN summary (5,000 fiducial maps).* Mardia kurtosis ratio 1.19–1.21 (ℓ1 at σ_G² = 1: 1.03; PS: 1.04); mean |excess kurtosis| 0.51–0.81 (before the fix 1.10–1.15 and 0.29–0.43 in a different convention: not comparable row by row). The CNN summary is the least Gaussian of the three.
  - *Pre-registered expectation* (posterior s.d. ≳ 0.05 for ln A, not 4× tighter than PS): met. (0.085–0.089 against 0.095 for the Gaussian PS NPE at N = 64; ln n 0.050 against 0.079, so the CNN beats PS on n, not by 4×.)
- **F5 outcome (INFERRED hypothesis not supported).** Map (a) in the raw P̂ variable mapped back by the chain rule does **not** lower the (a)-versus-(b) floor on Gaussian-field PS NPEs: ‖I_a − I_b‖/‖I_b‖ = 0.168 (raw, mapped) against 0.155 (log) at N = 64, and 0.120 against 0.117 at N = 128. Not recorded as a WP2 finding. The M4c result (raw is accurate in the analytic ladder) stands for the exact likelihood; the floor against the *NPE's* map (b) has another cause (untested: the NPE's learned posterior is not the exact gamma posterior).

- **D1: rerun of every committed lognormal number on normalized maps (decided and run 28 Dec 2026).** All committed lognormal numbers now come from the normalized simulator (`lognormal_normalize` true by default). **The pre-fix numbers are in git history at tags `m4` (ab47d0a) and `m4b` (d4f29b5), not in duplicate CSVs.** Rerun: 12 lognormal NPEs (PS, ℓ1 × N = 64, 128 × 3 seeds; 7.5 min), the lognormal M4 cells with M4b unpaired tables, flag v2 and the non-Gaussianity scan (5 NPEs), the WP1 lognormal grid (physical `wp1`, controlled `wp1c`, physical-quantile `wp1pq`), the Monte Carlo null and the power check. Gaussian cells are unchanged (the Gaussian rows of every table reproduce to all decimals). Side-by-side: `results/summary/m5fix_rerun_compare.csv`, `m5fix_rerun_lognormal.csv` (scripts `m5fix_rerun_compare.py`, `m5fix_rerun_lognormal.py`; the pre-fix tables were kept locally in `results/prefix_backup/`, not committed).
  - *Ensemble calibration (5,000 fresh simulations, M3 criteria).* Lognormal HPD68 / HPD95: N = 64 PS 0.690 / 0.952, ℓ1 0.673 / 0.949; N = 128 PS 0.680 / 0.954, ℓ1 0.674 / 0.942; all within ±0.02 of nominal; pooled offset over the 8 configurations +0.003 / +0.001 (±0.01): **met**. The one configuration outside ±0.02 is the known Gaussian N = 128 PS. Posterior s.d. of ln A (old → new): PS N = 64 0.192 → 0.145, N = 128 0.154 → 0.100; ℓ1 0.185 → 0.118, 0.161 → 0.067. ln n changes by less than 0.02.
  - *WP2 headline, paired (lognormal cells only, 4σ primary; band 0.1–1σ, median error, K = 1 / 5 / 25).* Direct 0.047 / 0.018 / 0.011 (old 0.068 / 0.026 / 0.013); map (b) 0.047 / 0.023 / 0.017 (old 0.052 / 0.026 / 0.020); Fisher 0.053 / 0.025 / 0.022 (old 0.073 / 0.054 / 0.046); map (a) 0.167 / 0.151 / 0.145 (old 0.364 / 0.370 / 0.355). All four cells of the claim "map (b) ties direct" are **unchanged in kind**: a tie at K = 1, direct better at K = 5 and 25 (intervals do not overlap). Over all cells (Gaussian + lognormal) the committed statement is unchanged (K = 1 0.032 / 0.032; K = 5 0.013 / 0.015; K = 25 0.007 / 0.011). Map (a) on lognormal fields now passes the 0.25 bar (it failed at 0.36). Sign agreement (lognormal, paired): map (b) 1.00 (old 0.996–1.00), map (a) 0.99 (old 0.94–0.95). 4σ keeps 694 of 700 lognormal cases (old 444; the narrower posteriors), 3σ is secondary and gives the same ranking.
  - *WP2 headline, unpaired.* On the 0.1–1σ band at K = 5 every method sits at 0.79–0.93 of the floor 1/(|b|√K) (old 0.93–1.05), K = 25 at 0.60–0.66 (old 0.78–0.95); no method meets 0.25 at K ≤ 5. The A1 noise floor is unchanged (per-component s.d. 0.98–1.03, 0.44–0.47, 0.21–0.22 at K = 1, 5, 25). **The pre-registered claim holds: the paired/unpaired headline rests on pairing, not on the simulator** (INFERRED).
  - *Flag v2 (all cells).* Paired hit rate 0.89 / 0.96 / 0.85 at false alarms 5.5 / 2.7 / 0.7% (old 0.92 / 0.97 / 0.88 at 4.5 / 1.8 / 0.8%): rule met. Unpaired hit 0.22–0.28 at false alarms 7–9% (old 0.39–0.44): rule not met, flag stays paired-only. (Genuine first-order failures: 46, old 59, all in PS cells; ℓ1 has none.)
  - *Estimator (a) under non-Gaussianity (σ_G² = 0 → 1).* Map difference ‖I_a − I_b‖/‖I_b‖: PS 0.155 → 0.295 (old 0.155 → 0.681), ℓ1 0.113 → 0.144 (old 0.113 → 0.939). Predicted-bias difference: PS 0.16 → 0.19 (old 0.16 → 1.04), ℓ1 0.08 → 0.13 (old 0.08 → 1.36). **The curve shrinks by a factor of 2 (PS maps) to 10 (ℓ1 bias).** The pre-registered "grows with σ_G²" now holds weakly for PS and not clearly for ℓ1; the earlier large growth was mostly the artifact (INFERRED; the mechanism is untested).
  - *WP1 on normalized maps.* DP1 unchanged: largest S1–S5 lognormal γ² 3.43 → 3.35, largest upper limit 4.59 → 4.39 (≪ 130 and ≪ 280); largest upper limit over the Monte Carlo requirement 0.028 → 0.018. H1 ratio (HOS over PS): maximum 3.29 [2.76, 3.88] → **3.57 [3.08, 4.17]** (S3, ℓ1, N = 64), 0 of 40 cases ≥ 10: the tenfold clause stays falsified. M2c controlled area test: lognormal-PS γ² ratio across N is 1.19–1.38 (old 1.21–1.43), below the factor 2: the area clause does not fail. The area decomposition ratio (physical / controlled) shrinks: PS at N = 512 1.47–6.6 (old 1.75–10.6), ℓ1 1.38–5.8 (old 2.27–16.9). The b/√n_modes test (notebook 03) still does **not** show the super-√A pattern (lognormal PS at N = 512 relative to 64: physical 0.40, controlled 1.07; ℓ1 0.82 and 0.99): no super-√A claim. The Monte Carlo A1 null for the PS GoF rule is bit-identical to the committed one (the rule fits ln A, so it is invariant to a per-map amplitude scaling; INFERRED from the identical rates). Power check and DP1 Monte Carlo table regenerated.
  - Updates to the "do not re-word" blocks of §3b (H1) and §3e (WP2 headline) are the numbers above; their wording stands.
- **D2: M5 decisions (28 Dec 2026).**
  - *CNN coverage:* per-seed HPD68 0.670–0.712 (MPS seed 1 over-covers by +0.032; pooled offset +0.014 fails ±0.01) is accepted as a **documented conservative property**, like Gaussian N = 128 PS. WP2 uses per-seed posteriors, not the 3-seed mixture (0.738, which adds the between-seed spread).
  - *Device:* the revised criterion is met (CPU–MPS 0.294 σ_post against seed-to-seed 0.293–0.362). **Deviation recorded:** the seed-to-seed spread was measured on MPS because only one CPU seed was trained. **MPS is the primary CNN device from now on.**
  - *CNN WP2:* accuracy clause met (direct, map (b), Fisher ≤ 0.25); **comparative clause not met**: direct beats map (b) (0.035 against 0.072 at K = 1), so map (b) no longer ties direct (it still beats Fisher). Map (a) is intermediate (0.30 at K = 1, 0.22 at K = 25: between the 0.25 pass and 0.5 fail bars). Flag v2 cannot be tested on the CNN (0 genuine first-order failures). Unpaired, the CNN is consistent with the floor (0.56–0.99 of it).
  - *CNN biases, correction.* In θ units the CNN biases are about the same before and after the fix (S1, ln A: −0.10 → −0.064); only their σ units changed, because σ_post rose 3.7×. **This corrects the earlier claim that the artifact produced the 4–9σ biases.** The fix removed the CNN's overconfidence, not the shift of its posterior mean.
  - *F5 negative:* estimator (a) in the raw P̂ variable does not lower the NPE floor (0.168 against 0.155). The remaining floor is attributed to NPE approximation (INFERRED, untested); not pursued.
- **D3: whitened map-difference metric (headline from now on).** ‖(I_a − I_b) C^{1/2}‖_F / ‖I_b C^{1/2}‖_F (`influence.whitened_map_difference`, `scripts/m5fix_map_difference_whitened.py`, `results/summary/m5fix_map_difference_whitened.csv`), median over the 5 θ0, next to the old unweighted metric. **CNN: 0.29–0.37 (old 7–28)**, so the large unweighted number was dominated by summary directions of tiny variance that no template excites (INFERRED, confirmed by the metric: the whitened difference is of the order of map (a)'s bias error 0.15–0.3). PS: 0.23–0.27 (old 0.25–0.40); ℓ1: 0.10–0.12 (old 0.13–0.16) on lognormal; Gaussian PS 0.23, ℓ1 0.10–0.11 (old 0.25–0.27 and 0.14). Estimator (a) is therefore a comparable estimate of the CNN's map (b), about as good as it is for PS.

## 3h. M6 (WP3, analytic grid): design and pre-registration of the DP3 rule (28 Dec 2026; branch `m6-wp3`; registered before the full-grid result of `scripts/run_wp3.py` was looked at)

- **Regime map (INFERRED, our mapping of the pilot regimes to the H3 classes).** A1 = well specified; D2 = prior-misspecified; D1 (5% contamination at +5: the mean shift 5ε is absorbed by μ, the variance excess is detectable) = absorbed; D3 (y shifted by 3/√n) = detectable but harmless (y does not inform μ). The mixtures (D1+D2, D1+D3, D2+D3, all three; ε = 0.05, offset 4τ, y-shift 3/√n) have no single true class: they are reported (label distribution, policy outcomes) and excluded from balanced accuracy.
- **Classifiers.** C1 = the pilot two-check rule (prior-predictive Q, model check = x variance combined with the y-mean test by Fisher's rule; flags (P, M) → A1, D1, D2, D3 as in the pilot). C1x = the same with the model check on x only (reproduces 0.70). **C2** = a lookup table on three binary features: prior check, model check, and the influence feature |b̂| ≥ b_tol = 0.3 posterior s.d., where b̂ = I·Δ̂ with Δ̂ the contamination template scaled by the ε̂ fitted from the excess variance (the flag is used only because the template is known here, i.e. a paired-template setting, as CLAUDE.md §3e requires). Table fitted on independent training simulations pooled over the severity grid with equal class weights. **C3** = gradient boosting on (log p_prior, log p_var, log p_y, log p_model, b̂, ε̂), the upper reference.
- **Scenario.** One severity per regime at one n: (n, ε, offset, y-shift), 3 × 5 × 4 × 4 = 240 scenarios, 4,000 test datasets per class. **A scenario is detectable** if each regime's own check has power ≥ 0.5 at α = 0.05 in that scenario: D1 by the x-variance check, D2 by the prior check, D3 by the y-mean check. (The 50% power criterion is H3's own: "wherever the regimes are detectable at 50% power".)
- **DP3 rule (do not change after seeing results).** The statistic is C2's balanced accuracy (mean recall over A1, D1, D2, D3) averaged over the detectable scenarios, with a 95% interval from a bootstrap over scenarios. **If it is below 0.8, WP3 becomes a characterization note that recommends the best always-on remedy** (judged on the same grid by mean absolute error plus coverage error). The H3 falsifiers are reported next to it: any class recall whose Wilson 95% interval, pooled over detectable scenarios, includes 0.25; and routing by C2 not beating the best always-on remedy on both mean |error| and coverage error. The branch is **not chosen by Claude**: the tables are shown and the user decides.
- **Routing.** Remedies: none, prior widening τ → 3τ, a contamination-model posterior (ε0 = 0.05, shift +5, prior τ). Matching remedy: A1 → none, D1 → robust, D2 → widen, D3 → none. Policies: always-none, always-widen, always-robust, routed by C1, C2, C3, and oracle. Metrics per scenario and regime, averaged over the four regimes with equal weight: mean |posterior-mean error| in units of the unchanged posterior s.d., and coverage error = mean of |HPD68 − 0.68| and |HPD95 − 0.95| (central intervals).
- **C1 power per cell** (the GoF-power note of §3e): the power of every check is reported per cell; a power below α = 0.05 for a suppression-type discrepancy would show there. In this location model the discrepancies are shifts and contamination, not suppressions, so the expectation (INFERRED) is power ≥ α everywhere; this is stated so that it can fail.
- **Never loaded:** `configs/heldout.yaml` and `configs/heldout_pixel.yaml` (M7).
- **Outcome shown at DP3 (28 Dec 2026; branch not chosen).** Pilot matrices reproduced (0.696, 0.866). 108 of 240 scenarios are detectable. C2 pooled balanced accuracy 0.846 [0.832, 0.859] (C1 0.841, C3 0.886, C1x 0.680): the accuracy rule **does not fire**; 62% of detectable scenarios individually reach 0.8; class recalls A1 0.92, D1 0.81, D2 0.95, D3 0.70 (none near 0.25). The influence feature adds about 0.005. Routing: the best always-on remedy is the contamination-model posterior (mean |error| 0.854, coverage error 0.022); routing by C2 is worse on error by 0.098 [0.065, 0.135] and ties on coverage (+0.002 [−0.001, +0.004]), so the routing falsifier of H3 is met for C1/C2; C3 and oracle routing beat it. INFERRED reason: only D1 does large harm and the robust remedy is nearly free elsewhere. Check power: matched checks 0.13–1.00, unmatched at α within noise (0.042–0.058); no power clearly below α in this model. Tables `results/summary/m6_*.csv`, notebook 09.

**Disclosure.** A smoke run of `run_wp3.py` (69 s) was executed once before this section was written, to test the code; its results were deleted unread (`results/wp3` removed), and the rule above was written without having seen any of them.

## 3i. M6 outcome and DP3 (28 Dec 2026; branch `m6-wp3`)

- **DP3:** the rule does not fire (C2 balanced accuracy over the detectable scenarios 0.846 [0.832, 0.859] ≥ 0.8). **The user chose Continue to M7.**
- **H3 classification clause: met pooled; heterogeneous** (62% of detectable scenarios individually reach 0.8). Per-class recall intervals are the scenario bootstrap (`results/summary/m6_recall_bootstrap.csv`, B = 2000, seed 0); Wilson intervals are not used for inference.
- **Influence feature: UNTESTABLE in the location model.** b̂ is a deterministic function of the sample variance s² (Spearman ρ = 1.000 for s² > 1; the flag |b̂| ≥ 0.3 is exactly a threshold on s²; C1 and C2 give the same label on 99.2–99.4% of datasets). It is to be tested in M7 with templates from paired simulator runs (user decision). (`scripts/diagnostics/m6_evidence.py`.)
- **Routing clause: falsified for C1/C2.** Routing by C1/C2 is worse than always-robust in mean |error| by 0.098 [0.065, 0.135]; coverage error is a tie (+0.002 [−0.001, +0.004]). Decomposition: true-D1 datasets routed away from robust contribute +0.130 (133% of the gap); D2 widening saves 0.026. C3 beats always-robust but at an A1 recall of 0.803.

## 3j. Deviations from the original plan (list kept from 28 Dec 2026)

- **Lognormal simulator fix** (§3f, 28 Dec 2026): maps are normalized by their own mean (F2); every committed lognormal number was rerun (D1); pre-fix numbers live at tags `m4` and `m4b`.
- **MPS criterion revised post hoc** (§3f, 28 Dec 2026): the CPU-versus-MPS difference must be ≤ the seed-to-seed difference (set before the rerun, after the first check failed the plan's 0.1 σ_post criterion); seed-to-seed was measured on MPS only.
- **3σ inclusion rule from M5** (§3e, 27 Dec 2026): θ† ± 3σ primary and 4σ secondary from M5 on; M4/M4b keep 4σ as registered.
- **Whitened map-difference metric** (§3f D3, 28 Dec 2026): ‖(I_a − I_b)C^{1/2}‖_F / ‖I_b C^{1/2}‖_F replaces the unweighted norm as the headline.
- **Influence feature untestable in M6** (§3i, 28 Dec 2026): b̂ is a deterministic function of s² in the location model; the test moves to M7 with paired-template b̂.
- **Influence feature not tested on fields** (29 Dec 2026): redundant by construction (M6: ρ = 1 for s² > 1; flag = threshold on s²; C1 = C2 on 99.2–99.4%). DP3's 'test in M7' is superseded by the no-routing decision (28 Dec).
- **Part B analysis fixes before opening (29 Dec):** raw non-finite propagation, NaN means UNDEFINED, dedupe of amplitude-free copies, hook sentinel.
- **Part B decisions after opening the sealed files and before any held-out run (29 Dec):** (I-1) `map_index` of the sparse-artifact positions = tag·2³² + row (tag = the simulation's seed-set tag, row = the map's global row in it), so positions are independent across maps and seed sets; (I-2) the pixel families act on the final map the summary sees (for lognormal fields, after exponentiation and mean-normalisation; the CNN gets the transformed map); H-floor implemented as written, Δ ln P = ln(1 + c k²) relative to P_θ0 (an additive floor only at θ0); sampling failures (sbi rejection sampling accepts nothing: posterior outside the prior box) are isolated per (profile, case), counted per field × N × summary × profile and shown beside each H2 row; a row is UNDEFINED only if all its cases fail; failed cases are recomputed by box projection (as in M7 Part A) for a secondary, exploratory table that never enters a verdict. The pixel and k-space forms live in `scripts/heldout_pixel.py` and `scripts/heldout_kspace.py` (src/ frozen at m7-dev).
- **Part B acceptance rule (user decision 29 Dec 2026, after opening and before any held-out result was seen; only failure counts had been seen):** a posterior call counts as "outside the prior box" when the acceptance in the first 10⁶ proposals of a rejection call is below 1e-4 (fewer than 100 accepted) for at least one observation. Rationale: the posterior mass inside the box is then below 0.01%, and such a call can run for hours without ever meeting sbi's zero-acceptance stop. Handling as for the other failures (counted, excluded from the primary statistics, box-projected secondary table); the zero-acceptance case is unchanged; every call's acceptance is logged in meta.json (driver hook in `scripts/run_m7_partB.py`; src/ unchanged).

## 3k. M7 Part A design (decision of 28 Dec 2026: remedy comparison, no routing) and its pre-registration (28 Dec 2026, before the Part A run)

M7 CLOSED 29 Dec 2026: confirmatory verdicts in Part B record (251b5b6); diagnostics EXPLORATORY (4217953, b221ac7).

**Design decision (user, 28 Dec 2026).** M7 compares remedies; it does not route. No classifier, no routing policy and no θ-dependent GoF null grid are built for it (the grid stays in the draft as "not required"). The §3h/§3i M6 results are unchanged. Sealed files are not opened in Part A.

**Classes** (field testbeds, development simulator only):
- **A1**: the base simulator, no discrepancy. Two sets: (i) the five M4 θ0 (`theta0_seed` 20261226, ln A ∈ [−0.3, 0.3], n ∈ [1.7, 2.3]) with 40 realizations each, which are exactly the base-simulator versions of the D1/O1 realizations (same seeds), used for the break-even; (ii) 100 draws θ ~ uniform on the training box (ln A ∈ [−1, 1], n ∈ [1, 3]), one realization each.
- **D1**: profiles S1–S4 and T1 at m ∈ {0.25, 0.5, 1, 1.5, 2}, at the five θ0, 40 realizations per (θ0, profile, m). All amplitudes; no detectability filter (§1b predicts none is detectable).
- **O1**: the harmless control at the same m (5 θ0 × 5 m × 40).
- **D2**: truths outside the training box at 1.25× and 1.5× the half-width along each parameter (ln A ∈ {±1.25, ±1.5} at n = 2; n ∈ {0.75, 0.5, 3.25, 3.5} at ln A = 0), all inside the 3× widened box, base simulator, 100 realizations each. The uncorrected NPE's edge-pinned posterior is the harm. (Its HPD credibility for a truth outside the box is 1, so it counts as not covered.)

**Remedies.**
- **none**: the 3-seed ensemble of `wp2npe2` (ln A ∈ [−1, 1], n ∈ [1, 3]).
- **widen**: NPEs retrained on the 3× box (ln A ∈ [−3, 3], n ∈ [−1, 5]), 3 seeds per cell (24 NPEs, config `configs/m7_npe3x.yaml`, experiment `m7npe3x`, same architecture, 50,000 simulations, early stopping), used as a 3-seed mixture. Their calibration on 1,000 held-in 3×-prior simulations is reported, not gated.
- **template-corrected**: x_corr = x_obs − Δ̂_K, with Δ̂_K the mean of K paired runs (common seeds, independent of the observation's seeds) of (alternative − base simulator) in the NPE's input space (log summary) at θ_ref, K ∈ {1, 5} (nested, from 5 paired runs), then the unchanged `none` ensemble at x_corr. **Primary θ_ref = the uncorrected posterior mean (one step).** Secondary: θ_ref = the true generating θ (θ0 for D1/O1/A1, the truth for D2 is not applicable). The template is always built from the D1 profile at amplitude m.
- **Which template is applied to which data.** D1: its own profile and m. A1 and O1: each D1 profile's template at each m (A1: 25 templates; O1: the five D1 templates at its own m, plus O1's own template as a control). D2 gets only none and widen.

**Unit and metrics.** Error = mean over the two parameters of |posterior mean − θ_true| / σ, with σ = the unchanged (`none`) posterior s.d. at the mean base-simulator log summary at θ_true (100 maps), the same unit for every remedy. Posterior means, HPD credibilities (as in `npe.calibration`) from 1,000 posterior samples per evaluation, seeded. Per class × remedy × K × cell: mean error, HPD68 and HPD95 coverage error (coverage − nominal, reported signed and in absolute value), each with a 95% percentile interval from a case (observation) bootstrap, B = 2000, observations resampled jointly across remedies. Cells: Gaussian and lognormal × N ∈ {64, 128} × PS and ℓ1. **Inclusion**: a (class, θ0, profile, m) group enters when θ† ± 3σ lies inside the training box (θ† = the mean of the `none` posterior means over its realizations; A1 prior draws: θ_true ± 3σ); 4σ is secondary; D2 is exempt by construction. Excluded groups are counted and reported, never dropped silently. Non-finite values: counted; expected 0.

**Derived (EXPLORATORY).** Break-even trust p* = harm_A1 / (harm_A1 + gain_D1) per profile × m × cell × K, with harm_A1 = (corrected − none error) on the matched A1 set and gain_D1 = (none − corrected error) on the D1 set of that (profile, m); p* = 0 if harm ≤ 0, undefined (never worth correcting) if gain ≤ 0. Intervals from a bootstrap over realization indices (shared by the two sets).

**Predictions (INFERRED; written before the run; each can fail).**
1. Template-corrected removes most of the D1 bias at K = 5 with θ_ref = posterior mean: the median over D1 groups with none-error ≥ 0.5σ of (corrected error / none error) is ≤ 0.25 (paired M4: 1–2% relative error). K = 5 is no worse than K = 1 on pooled D1.
2. Harm on A1 ≈ the bias removed on D1. By the symmetry of the error distribution, if the correction is accurate then harm_A1 ≈ gain_D1, so p* ≈ 0.5: |harm − gain| ≤ 0.25 max(harm, gain) for groups with gain ≥ 0.3σ, and p* ∈ [0.4, 0.6]. For |b| ≳ 2σ both ≈ |b|. A p* well above 0.6 would indicate template noise or θ_ref error.
3. Widen helps only D2: it lowers the D2 error in every truth × cell and moves the pooled error and coverage error of A1, D1 and O1 by less than 0.1σ (and 0.02 in coverage), intervals included.
4. The O1 own-template correction changes the O1 error by less than 0.1σ.

**Compute.** Retraining 24 NPEs ≈ 45–60 min on the Mac (M3: 24 NPEs in 18 min at 4 jobs, wider box and heavier tails INFERRED to cost more); evaluation ≈ 94,000 posterior evaluations per cell at ≈ 8 ms ≈ 12.5 min per cell, 8 cells at 4 in parallel ≈ 25–30 min; simulation of the templates is minutes. Total ≈ 1.2–1.5 h.

**Outcome of Part A (run 29 Dec 2026; code commits 5304eae and 4e40f42 after the §3k commit a919666; tables `results/summary/m7_dev_*.csv`, `scripts/make_m7_summary.py`, `scripts/diagnostics/m7_posthoc.py`).** 705,600 rows (8 cells × 7,100 observations × remedy variants), 0 non-finite values; 24 widened NPEs in 867 s, evaluation 2,841 s.
- **Deviations from the registered procedure (disclosed).** (i) Rejection sampling of the flow stalled (acceptance 0.000%) for D2 truths far outside the box, so every posterior (none and widen) is sampled as the flow's raw samples **projected onto the box** (`m7.BoxEnsemble`; the registered "edge-pinned posterior", agreeing with rejection to the leaked mass, < 0.2%, in every included A1/D1/O1 group); σ is the s.d. of the *raw* flow samples at the mean summary (finite also when the mass is outside the box). (ii) The first launch was killed and its four orphaned workers were stopped by PID; the rerun reproduced from scratch. (iii) 3σ inclusion excludes 395 of 800 A1 prior-draw observations (near the box edge) and 0 of the D1/O1 groups; at 4σ, 489 A1 and 240 D1.
- **Erratum to the registered text.** "For |b| ≳ 2σ both ≈ |b|" is wrong for the error metric used: for a shift b ≫ 1σ the gain is |b| − E|e| = |b| − 0.80σ (analytic, tested in `tests/test_m7.py`). The registered p* and symmetry claims are unaffected.
- **P1 FAILED as registered** (median corrected/none error ratio over D1 groups with none-error ≥ 0.5σ: 0.94, 1.2% of groups ≤ 0.25; n = 1,000). The registered ratio contains the irreducible noise floor of a single posterior mean (0.80σ, the matched-A1 error), which no bias removal can lower. **POST HOC, not registered:** the corrected D1 error (0.801) equals the matched-A1 error (0.801); the residual bias norm after correction is 0.17–0.18σ against a no-discrepancy noise floor of 0.16σ (median over groups with initial bias ≥ 0.5σ: residual/initial 0.15; ≥ 2σ: 0.06). K = 5 is no worse than K = 1 (difference −0.0004 [−0.0008, 0.0000]); θ_ref = posterior mean and θ_ref = true θ agree to 3 decimals.
- **P2 met:** 44 groups with gain ≥ 0.3σ at K = 5: all within 25% of max(harm, gain) and all with p* in [0.4, 0.6] (median 0.498).
- **P3 partly met:** widen lowers the D2 error in 64 of 64 truth × cell cases (4.46 → 1.33σ pooled; 0.31 → 0.10 in θ units; HPD68/95 coverage 0 → +0.017/+0.003 above nominal, per-cell up to +0.049). Its effect on A1/D1/O1 is under 0.03σ in error (A1 +0.027 [0.013, 0.042]); coverage-error changes are within 0.02 for D1, O1 and A1 HPD95, but the A1 HPD68 interval (−0.0025 [−0.027, +0.025], n = 405) is wider than the registered ±0.02: **not confirmed at the registered precision**.
- **P4 met:** O1's own template changes the O1 error by +0.002 [0.001, 0.003].
- **Not predicted:** correcting A1 or O1 with a D1 template raises the error (A1 +0.285 [0.266, 0.304]; O1 +0.197 [0.191, 0.203]) and lowers HPD68/95 coverage by 0.25–0.35, i.e. the cost of a misapplied template is as large as the D1 bias it removes.

**Part A close-out (29 Dec 2026).** Checks 2 and 3 (read-only on the committed run; `m7_dev_noise_floor.csv`, `m7_dev_selection_check.csv`): matched-A1 `none` error per cell 0.775–0.857 with the interval containing sqrt(2/π) = 0.798 in all eight cells (pooled 0.801 [0.772, 0.828]); A1 prior-draw HPD68 coverage − nominal: all 800 +0.045 [+0.014, +0.074], the 405 included +0.043 [+0.001, +0.088], the 395 excluded +0.047, matched A1 −0.008 [−0.030, +0.016]; HPD95: −0.001, −0.009, +0.007, −0.001 (no selection effect; the prior-draw set over-covers at 68% against the matched set; cause under check). The §4.4 thresholds of `docs/M7_protocol_DRAFT.md` were re-registered for the remedy design after Part A and before any held-out step.

### §3k addendum: trust-weighted mixture remedy (EXPLORATORY; pre-registered 29 Dec 2026, before the run; user decision 29 Dec: run it)

**Remedy.** posterior = p·q(θ | x − Δ̂_5) + (1 − p)·q(θ | x), with q the unchanged `none` ensemble, Δ̂_5 the 5-run paired template at θ_ref = the uncorrected posterior mean (as in the registered K = 5 primary), p ∈ {0.25, 0.5, 0.75}. Implementation: 1,000 posterior samples from each posterior (the same seeds as Part A for the `none` evaluation), the mixture takes the first round(pS) of the corrected and the first round((1 − p)S) of the uncorrected samples; the mixture mean is p·mean_corrected + (1 − p)·mean_uncorrected; the HPD credibility of θ_true uses the mixture density p·q_c + (1 − p)·q_n (samples projected onto the box, as in Part A).

**Data and pairing.** The matched A1 set (5 M4 θ0 × 40 realizations, base simulator) and the D1 set (S1–S4, T1 at m ∈ {0.25, 0.5, 1, 1.5, 2}, the same seeds), 8 cells, 3σ inclusion (every group is included). Unit of analysis = a pair (cell, θ0, profile, m, realization): the A1 observation corrected with the template of (profile, m), and the D1 observation corrected with its own template; 5,000 pairs per cell, 40,000 in total. Error = mean over the two parameters of |mean − θ_true|/σ (σ as in Part A); coverage = HPD68/95. **Intervals (amended 29 Dec 2026, before the run): cluster bootstrap resampling the (cell, θ0, realization) clusters (1,600 clusters of 25 pairs each, the 25 (profile, m) pairs of one A1/D1 realization pair sharing their noise), stratified by cell (200 per cell), B = 2000**; this replaces the pair bootstrap.

**Expected loss under trust p.** E_p[remedy] = p·err_D1 + (1 − p)·err_A1 for none, corrected and mixture(p) (the mixture's own p equals the trust p), and the coverage at the evaluation mix p is p·cov_D1 + (1 − p)·cov_A1.

**Predictions (INFERRED; each can fail).**
- **M1 (user; primary = pooled over all pairs, cluster interval).** For p = 0.25 and p = 0.75, E_p[mixture] − min(E_p[none], E_p[corrected]) < 0 pooled over all 40,000 pairs, with the 95% cluster-bootstrap interval entirely below 0. The bias strata of M3 are a secondary table.
- **M2 (user; relabelled: implementation check, exact posterior when the evaluation mix = p).** At the evaluation mix equal to p, the mixture's coverage error |HPD68 − 0.68| and |HPD95 − 0.95| are each ≤ 0.03 (point estimates), for p = 0.25, 0.5 and 0.75.
- **M3 (analytic, mine; secondary table).** In a one-component model with posterior-mean noise N(0, 1) (the matched-A1 error 0.80 = sqrt(2/π) supports a noise s.d. of 1) and a perfect template, mixture(p) beats the better pure remedy for biases |b| < 3.5σ at p = 0.25 and 0.75, and for all |b| at p = 0.5, because the noise smooths |·|; the margins are small (−0.006 at |b| = 0.5σ, −0.02 at 1σ, −0.04 at 2σ for p = 0.25 and 0.75). Stratified by the pair's group bias norm (the norm of the mean signed `none` error over the 40 realizations: < 0.5, 0.5–1, 1–2, 2–3, ≥ 3σ), the point estimate of the difference is negative in every stratum below 3σ. **Risk, stated now:** this is a noise-smoothing effect of a few hundredths of σ; M1 would fail if the template error or the non-Gaussian posterior shape matter more than this idealisation allows, and for biases above about 3.5σ the pure remedy should win at p = 0.25 and 0.75.

- **M4 (exploratory; reweighting of the same pairs, no new runs).** Evaluation mix π ∈ {0, 0.25, 0.5, 0.75, 1} (weight π on D1, 1 − π on A1) × p ∈ {0.25, 0.5, 0.75}: loss π·err_D1 + (1 − π)·err_A1 and coverage π·cov_D1 + (1 − π)·cov_A1 with its error against the nominal level, for none, corrected and mixture(p), cluster intervals. Predictions (INFERRED): (i) the mixture loss is ≤ the worse pure remedy at every π (this one is guaranteed by the triangle inequality for the mixture mean; it is an implementation check); (ii) the mixture coverage error is ≤ 0.03 only where π = p (it will probably also hold at neighbouring π because coverage varies smoothly with π; reported as it comes).

**Reuse of Part A samples.** Part A did not cache posterior samples. The uncorrected (`none`) samples are regenerated with the same seeds and batching as Part A (the whole 7,100-observation array of each cell, batches of 200, seed 117 + batch offset); the check is that their posterior means equal the Part A table to float precision. The corrected samples are new draws (same base seed family, different array layout), so the pure-corrected remedy is compared with Part A within Monte Carlo error and that comparison is reported.

**Compute (projection, shown to the user before the run).** About 50 ms per pair (two posteriors sampled and four 1,000-sample density evaluations per side, from the Part A micro-benchmark of 8 ms per evaluation) × 5,000 pairs per cell = 4 min per cell in isolation; the Part A run was 1.7× slower than that benchmark under 4-process contention, so about 7 min per cell, 8 cells on 4 processes, plus observation and template simulation (about 1.5 min per cell): **15–20 min wall.**

**Outcome of the mixture run (29 Dec 2026; code 49a008d, tables `results/summary/m7_mix_*.csv`, `scripts/make_m7_mixture_summary.py`).** 931 s, 8 cells × 5,000 pairs, 0 non-finite values. The Part A `none` samples were regenerated bit-for-bit (max |mean difference| 2.4–7.2e-7); the corrected D1 error agrees with Part A to 0.0001–0.0012 per cell (new draws). Intervals are the amended cluster bootstrap.
- **M1 met (pooled, primary).** Mixture minus the best pure remedy in expected loss under trust p: p = 0.25 −0.0060 [−0.0079, −0.0041]; p = 0.75 −0.0043 [−0.0063, −0.0023]; p = 0.5 −0.0414 [−0.0424, −0.0385]. The margins are a few thousandths of σ at p = 0.25 and 0.75 (as the analytic model said), 0.04σ at p = 0.5.
- **M2 met (implementation check).** Mixture coverage at the evaluation mix p minus nominal: HPD68 −0.004, −0.003, −0.006 and HPD95 −0.001, −0.003, −0.002 for p = 0.25, 0.5, 0.75.
- **M3 (secondary) as predicted.** By group bias norm the difference is negative in every stratum below 3σ for every p, and for p = 0.5 in every stratum; at ≥ 3σ it is positive for p = 0.25 (+0.019 [0.004, 0.033]) and p = 0.75 (+0.027 [0.011, 0.042]): there the better pure remedy wins.
- **M4.** (i) met by construction: mixture loss ≤ the worse pure remedy in 15 of 15 (p, π) cells. (ii) **not as predicted:** the mixture coverage error is within 0.03 at π = p in 3 of 3 cells, but also in 4 of 12 cells with π ≠ p, all at p = 0.5 (mixture(0.5) HPD68 −0.002 to −0.004 at every π); p = 0.25 and 0.75 are off by 0.04–0.13 (HPD68) when π is far from p.
- **M4(ii) failed as worded** (4 of 12 off-diagonal cells within 0.03, all at p = 0.5). Post hoc explanation (INFERRED, not tested): under the paired template A1 and D1 are mirror images (the correction moves the posterior mean by about +b on A1 and by −b on D1), the same linear-response symmetry that puts p* at 0.5; at p = 0.5 the mixture is then equally wrong on both sides, so its error does not depend on which class is present.
- **p = 0.5 is flat.** Loss 0.877–0.880 at every evaluation mix π, and HPD68/95 error between −0.005 and −0.001 at every π. Under wrong trust the error is asymmetric: +0.04 (HPD68) when the right component is over-weighted (p = 0.75 at π = 1, p = 0.25 at π = 0) and −0.13 when the wrong one is (p = 0.75 at π = 0, p = 0.25 at π = 1).
- **A1 prior-draw over-coverage: unresolved.** HPD68 excess of about 0.03 ± 0.017 over the held-in value, concentrated in the N = 128 cells. It enters no held-out statistic (the §4.4 rows use the matched A1 set); no larger run is made.
- **Price.** On matched A1 the mixture error is 0.822 / 0.877 / 0.952 (p = 0.25 / 0.5 / 0.75) against 0.801 for none; on D1 0.955 / 0.880 / 0.824 against 0.800 (corrected) and 1.042 (none).
- **Cause under check (A1 prior-draw HPD68 over-coverage; `m7_dev_a1_coverage_by_seed.csv`).** All three seeds and the 3-seed ensemble over-cover on the 800 A1 prior draws (HPD68 0.710–0.730 against 0.665–0.671 on the 1,600 matched A1 and 0.684–0.692 for the same NPEs on their 1,000 held-in M3 simulations; HPD95 0.941–0.945, nominal); strongest in the N = 128 cells (Gaussian 0.74–0.79, lognormal ℓ1 0.72–0.76). Not resolved (s.e. 0.047 per cell, 0.016 on 800); the wording stays "cause under check".

**Part B: sealed files opened 2026-12-29T17:08:22Z, HEAD 2200aa636abf17ef2828e1b50b081e739c43d47c.** (Seal check first: configs/heldout.yaml 658f1e99a8a76e9dbf5598f2732dbd722fb416abd6efee5dcf24b4d37328db1f, configs/heldout_pixel.yaml 79def62f3322f4765c8e1fa6a1ea7e299673d24a93548bbc51aa3f0ef6cefe59, both match configs/heldout.sha256.)

**Part B, qualitative expectations (SPECULATIVE; no thresholds; written after opening and before any held-out run, 29 Dec 2026).** pixel_window: large and detectable, with leakage (posterior outside the prior box) likely on PS. sparse_artifacts: PS sees mostly a white floor (partly absorbed), while ℓ1 and the CNN detect it. H-osc: mostly orthogonal to the model, small bias. H-lowk: visible only at large N (kb = 0.3 against 2k_f). H-floor: a high-k excess, partly absorbed into n.

**Part B, first full run aborted (29 Dec 2026, 23:46:55Z; commit e86aa7f).** Reason: in the H2 NPE step, sbi rejection sampling needs about 7 min per call before it raises LowAcceptanceError (0% acceptance), and pixel_window failed at every m in the Gaussian PS cells; the amplitude-free copies repeat identical failing calls, so the projection grew to 9 h or more. Stopped by PID (51499 and its workers) after H1 and 6 of 8 H2 cells; 18 failures recorded (Gaussian PS, N = 64 and 128, pixel_window, theta0 #0, m = 0.25, 0.5, 1). Outputs kept unread in `results/m7partB_aborted_20261229T234655Z/`. Technical-lead decision: option C, an exact cache of failed calls (key: SHA-256 of input bytes, member parameters, seed, sample count, batch), no change to what counts as a failure; restart from scratch on the new commit.

**Part B, second full run aborted (30 Dec 2026, 01:53:21Z; commit bc366a9).** Reason: H1 and 7 of 8 H2 cells had finished (45 failures logged, all pixel_window in the Gaussian PS cells: θ0 #0 at N = 64 and 128, θ0 #1 at N = 128; 9 computed, 36 cache hits; no k-space failure), but the Gaussian N = 64 PS cell ran for over 80 min without a log line or a completed sampling call: a rejection call with acceptance too low to finish in reasonable time but above zero, so sbi's zero-acceptance stop never fired (INFERRED; the case was not identified). Stopped by PID (53500 and its workers). Outputs kept unread in `results/m7partB_aborted2_20261230T015321Z/`. User decision: the acceptance rule of §3j (< 1e-4 in the first 10⁶ proposals); restart from scratch.

**Part B outcome (confirmatory; run 29–30 Dec 2026, commit 82d7580, run `partB-6b886379`, 8,233 s; verdicts by `scripts/m7_partB_verdicts.py`; record `results/summary/m7_partB_*.csv` via `scripts/make_m7_partB_summary.py`).** Seal hashes matched; src/ identical to m7-dev; sentinels passed in all 7 steps (in-process and worker); raw non-finite inputs 0 in every step. Sampling failures (posterior outside the prior box): **4 of 880 cases** (after de-duplication of the amplitude-free copies; 60 calls in 20 raw cases), all Gaussian PS, pixel_window, θ0 #0 and #1, N = 64 and 128; acceptance 0 (sbi zero-acceptance stop) except Gaussian N = 64 θ0 #1 (1, 6 and 17 accepted in the first 10⁶ proposals: the §3j acceptance rule); 0 k-space failures; 48 of the 60 failed calls were exact-cache hits. Verdicts, dev | held-out (verbatim):
- **H1, clause 1 (detectability)**: dev *Branch A STANDS* | held-out *Branch A STANDS*. Held-out value: largest upper limit 22.4 (H-osc, lognormal, l1, N=64); non-finite upper limits: 0. (Dev value: largest upper limit 4.39 (S5, lognormal, ps, N=256); non-finite upper limits: 0.)
- **H1, tenfold clause**: dev *clause FALSIFIED* | held-out *clause FALSIFIED*. Held-out value: max ratio 7.79 [5.35, 11.4] (H-osc, l1, N=64); cases >= 10: 0 of 40; non-finite: 0. (Dev value: max ratio 3.57 [3.08, 4.17] (S3, l1, N=64); cases >= 10: 0 of 40; non-finite: 0.)
- **H1, area clause**: dev *area clause does NOT fail* | held-out *area clause does NOT fail*. Held-out value: ratio across N 1.16-1.37 (max upper limit 1.85). (Dev value: ratio across N 1.19-1.38 (max upper limit 1.63).)
- **H2, accuracy**: dev *map (b) PASS* | held-out *map (b) PASS* [sampling failures: 4 of 880 cases]. Held-out value: NPE band median, K = 1/5/25: infl_b 0.056/0.029/0.017, direct 0.063/0.032/0.013, fisher 0.059/0.043/0.035, infl_a 0.139/0.115/0.128. (Dev value: NPE band median, K = 1/5/25: infl_b 0.032/0.015/0.011, direct 0.032/0.013/0.007, fisher 0.034/0.021/0.018, infl_a 0.138/0.142/0.141.)
- **H2, accuracy**: dev *map (b) PASS* | held-out *map (b) PASS*. Held-out value: CNN (3 MPS seeds) band median, K = 1/5/25: infl_b 0.145/0.058/0.034, direct 0.139/0.056/0.035, fisher 0.182/0.074/0.049, infl_a 0.294/0.175/0.130. (Dev value: CNN (3 MPS seeds) band median, K = 1/5/25: infl_b 0.072/0.036/0.023, direct 0.035/0.018/0.007, fisher 0.098/0.052/0.038, infl_a 0.302/0.218/0.215.)
- **H2, comparative**: dev *NOT MET (K: 1 not met, 5 not met, 25 not met)* | held-out *NOT MET (K: 1 not met, 5 not met, 25 not met)* [sampling failures: 4 of 880 cases]. Held-out value: K=1 vs direct -0.0010 [-0.0032, +0.0006]; K=1 vs fisher -0.0100 [-0.0128, -0.0052]; K=5 vs direct +0.0001 [-0.0013, +0.0011]; K=5 vs fisher -0.0118 [-0.0151, -0.0096]; K=25 vs direct +0.0018 [+0.0011, +0.0028]; K=25 vs fisher -0.0169 [-0.0200, -0.0142]. (Dev value: K=1 vs direct +0.0002 [-0.0012, +0.0012]; K=1 vs fisher -0.0023 [-0.0033, -0.0009]; K=5 vs direct +0.0010 [+0.0003, +0.0018]; K=5 vs fisher -0.0042 [-0.0066, -0.0030]; K=25 vs direct +0.0027 [+0.0020, +0.0034]; K=25 vs fisher -0.0053 [-0.0071, -0.0042].)
- **H2, unpaired**: dev *expectation HOLDS (no method meets 0.25)* | held-out *expectation HOLDS (no method meets 0.25)* [sampling failures: 4 of 880 cases]. Held-out value: best K=5 band median 1.009 (fisher); the ratio to the floor is reported, not judged ('well below 1' is not a number). (Dev value: best K=5 band median 0.886 (fisher); the ratio to the floor is reported, not judged ('well below 1' is not a number).)
- **H2, flag**: dev *MET at every K* | held-out *MET at every K* [sampling failures: 4 of 880 cases]. Held-out value: K=1 hit 0.89 FA 0.088 (fails 46); K=5 hit 0.96 FA 0.043 (fails 46); K=25 hit 0.85 FA 0.011 (fails 46). (Dev value: K=1 hit 0.89 FA 0.055 (fails 46); K=5 hit 0.96 FA 0.027 (fails 46); K=25 hit 0.85 FA 0.007 (fails 46).)
- **H2, flag**: dev *UNDEFINED (no genuine first-order failures)* | held-out *NOT MET*. Held-out value: K=1 hit 0.29 FA 0.000 (fails 7); K=5 hit 0.29 FA 0.000 (fails 7); K=25 hit 0.29 FA 0.000 (fails 7). (Dev value: K=1 hit nan FA 0.006 (fails 0); K=5 hit nan FA 0.002 (fails 0); K=25 hit nan FA 0.004 (fails 0).)
- **Remedy: template-corrected bias removal**: dev *PASS* | held-out *FAIL*. Held-out value: residual 0.278 vs floor 0.160 + 0.05 (n = 546); margin +0.118 [+0.048, +0.164] (interval reported; point-estimate rule, user 29 Dec). (Dev value: residual 0.184 vs floor 0.160 + 0.05 (n = 537); margin +0.024 [-0.045, +0.061] (interval reported; point-estimate rule, user 29 Dec).)
- **Remedy: harm/gain symmetry**: dev *PASS* | held-out *FAIL*. Held-out value: 60 of 70 groups in [0.4, 0.6]; min 0.367, median 0.490, max 0.556. (Dev value: 44 of 44 groups in [0.4, 0.6]; min 0.447, median 0.498, max 0.547.)
- **Remedy: widen**: dev *PASS* | held-out *PASS*. Held-out value: (a) 64 of 64 negative (least negative -0.902); (b) A1 +0.027 [+0.013, +0.042], D1 -0.032 [-0.033, -0.030], O1 -0.012 [-0.014, -0.009]. (Dev value: (a) 64 of 64 negative (least negative -0.901); (b) A1 +0.027 [+0.013, +0.042], D1 -0.011 [-0.012, -0.010], O1 -0.012 [-0.014, -0.009].)
- **Remedy: equal-weight mixture (p = 0.5)**: dev *PASS* | held-out *FAIL*. Held-out value: max |coverage error| 0.0477; max-loss none 1.987, corr 1.876, mix 1.328; difference -0.549. (Dev value: max |coverage error| 0.0051; max-loss none 1.042, corr 1.039, mix 0.880; difference -0.160.)
- Secondary table (EXPLORATORY, box projection, not in any verdict): `results/summary/m7_partB_secondary_failed_cases.csv` (2 failed cases per cell; none included at 3σ or 4σ; median ‖b_true‖ 9.0σ at N = 64 and 19.8σ at N = 128).

**§3k Part B diagnostics: EXPLORATORY, post hoc, not verdicts (30 Dec 2026; `scripts/diagnostics/m7_partB_diagnostics.py`, tables `results/summary/m7_partB_diag_*.csv`, every row labelled EXPLORATORY).** Read from the saved outputs only; no re-run, no simulation, no rule or threshold change. The script first recomputes the full-data residual (0.2783, n = 546), p* (60 of 70) and mixture (0.0477) statistics and asserts that they equal the confirmatory values. None of the numbers below changes a verdict.
- *(a) Per held-out profile.*
  - Residual against the floor 0.160 (groups with uncorrected bias ≥ 0.5σ): H-osc 0.224 (n = 66), H-lowk 0.197 (32), H-floor 0.186 (152), pixel_window 0.665 (100), sparse_artifacts 0.272 (196).
  - p* (groups with gain ≥ 0.3σ, K = 5): H-osc 4 of 4 in [0.4, 0.6], H-lowk no group, H-floor 16 of 16, pixel_window 20 of 30 (min 0.367, median 0.470), sparse_artifacts 20 of 20. All 10 groups outside the band are pixel_window.
  - Mixture: the largest |coverage error| over π and level is H-osc 0.005, H-lowk 0.007, H-floor 0.006, pixel_window 0.129 and sparse_artifacts 0.122, both of the last two at π = 1. The k-space profiles stay within 0.01 at every π.
- *(b) By uncorrected bias norm* ([0, 1), [1, 2), [2, 5), ≥ 5σ).
  - Residual: 0.150, 0.235, 0.401, 0.853 (n = 562, 145, 119, 74 groups).
  - Fraction of p* in [0.4, 0.6]: no group, 1.00, 1.00, 0.52.
  - Worst mixture |coverage error|: 0.009, 0.014, 0.132, 0.140.
  - The residual and p* rows use the 900 D1 groups included at 3σ. The mixture row (as registered) uses all 1,000 D1 groups, so its pairs are stratified by the bias norms of all groups.
- *(c) Leakage per profile: not computable from the saved outputs.* `run_m7_dev.py` and `run_m7_mixture.py` (src/ frozen) do not save the leakage fraction of the box-projected samples. The only trace is sbi's warning, raised per sampling call only when more than 5% of the samples fall outside the box, and stored without profile or step: 2,222 such calls, mean 33% and median 24% outside, 152 calls at ≥ 99%. A per-profile figure needs a re-run, which was not done.
- *(d) The three failing rows without pixel_window (the output carries the EXPLORATORY label).*
  - Template-corrected: residual 0.225 against 0.160 + 0.05 (n = 446), margin +0.065 [−0.006, +0.102]; the rule would still give FAIL.
  - Harm/gain symmetry: 40 of 40 groups in [0.4, 0.6] (min 0.447, median 0.518, max 0.556); the rule would give PASS.
  - Mixture: max |coverage error| 0.0333; max-loss none 1.036, corrected 1.043, mixture 0.891 (difference −0.145); the rule would still give FAIL, because 0.0333 > 0.03 (sparse_artifacts remains).
- *(e) H1 γ² upper limit per profile × field × summary × N* (`m7_partB_diag_e_h1_gamma2.csv`): every cell is far below 130. The largest is H-osc ℓ1, 11.2–22.4. Next come H-osc lognormal PS (up to 4.86) and H-osc Gaussian PS (1.1–1.3), then sparse_artifacts lognormal peaks (0.77–1.56). Every other profile stays ≤ 0.75.
- *(f) CNN flag.* All 7 genuine first-order failures are H-floor (θ0 #2–#4, m = 1.5 and 2; 6 on MPS seed 0 and 1 on seed 1), with 2 of the 7 flagged at every K. Hit rate 2/7 = 0.29, Wilson 95% interval [0.08, 0.64]. There are 0 false alarms among 315 included cases. No pixel_window CNN case is included at 3σ (θ†_n ≈ 3.11, outside the box).
- *(g) Template-corrected residual (K = 5, θ_ref = posterior mean) and p\*, per profile × summary × field × bias-norm stratum* (`scripts/diagnostics/m7_partB_diagnostics_gh.py`, `m7_partB_diag_g_residual_pstar.csv`). Population as in the verdict row: 546 D1 groups included at 3σ with uncorrected bias ≥ 0.5σ, so the "< 1" stratum is [0.5, 1); pooled floor 0.160.
  - pixel_window: the residual is high in every cell where it has groups. PS (only ≥ 5σ): 0.45 Gaussian, 0.49 lognormal. ℓ1: 0.45–0.47 at 2–5σ and 0.85–0.93 at ≥ 5σ.
  - All 10 p* values outside [0.4, 0.6] are pixel_window PS at ≥ 5σ: 0.367–0.368 Gaussian, 0.396 lognormal. The ℓ1 values sit at 0.466–0.489.
  - sparse_artifacts: the residual is high in PS (Gaussian 0.39 / 0.59 / 2.21 at 1–2 / 2–5 / ≥ 5σ; lognormal 0.28–0.52) and near the floor in ℓ1 (0.14–0.22, except lognormal 2–5σ at 0.30).
  - k-space: H-osc lognormal PS has 0.35–0.44, and H-floor lognormal PS 0.27–0.37. Every other k-space cell is 0.13–0.22.
  - The lognormal PS cells also have a higher matched-A1 floor of their own (median 0.287 against 0.13–0.18 elsewhere).
- *(h) Oracle θ_ref ("true") next to θ_ref = posterior mean ("post"), per profile × stratum* (`m7_partB_diag_h_oracle_ref.csv`). Pooled residual: post 0.278, true 0.187.
  - pixel_window: 0.470 → 0.159 at 2–5σ and 0.846 → 0.131 at ≥ 5σ.
  - sparse_artifacts: 0.488 → 0.208 at 2–5σ, 2.207 → 0.220 at ≥ 5σ (n = 10), and 0.263 → 0.213 at 1–2σ.
  - k-space: |true − post| ≤ 0.033 in every stratum.
  - Prediction (INFERRED, stated before the check): with the oracle, pixel_window and sparse_artifacts at ≥ 2σ drop to ≤ floor + 0.05 = 0.210, and the k-space profiles have post ≈ true.
  - Outcome: met for pixel_window (both strata), for sparse_artifacts at 2–5σ (0.208) and for the k-space profiles. Not met for sparse_artifacts at ≥ 5σ (0.220 > 0.210, n = 10). The oracle reference point removes most of the excess residual of the two pixel families.
  - Hypothesis (user decision 29 Dec; INFERRED, post hoc; recorded, not tested): the excess comes from building the template at the wrong θ for operators whose effect on the summary depends on θ. Two conditions act together: (1) the summary-space effect depends on θ (the pixel operators act on the realised map; the sparse_artifacts amplitude is mean + 5 std of that map); (2) the bias is large, so θ_ref = posterior mean lies far from the true θ. Where (1) does not hold (k-space, additive in ln P), the choice of θ_ref does not matter (post ≈ true in h). The oracle changes only the template, not the NPE, so NPE extrapolation and box leakage are not the primary cause. The oracle uses θ_true and is a diagnosis, not a remedy. Untested also: the oracle's effect on p* and on mixture coverage. Lesson for future registrations: compare residuals with cell-matched floors (lognormal PS 0.287 against pooled 0.160). To be tested on new dev profiles and a fresh sealed set.

**Deviation found 30 Dec 2026 (M7b stage 4): the recorded verdicts stand as registered; the collapsed recomputation (EXPLORATORY) would reverse the mixture row from FAIL to PASS, while the residual and p* rows stay FAIL.** In the remedy rows (residual, p*, mixture) of the Part B record, the two amplitude-free pixel families (pixel_window, sparse_artifacts) were counted once per amplitude: 5 copies per condition (the same observations with independent templates), because `dedupe_amplitude_free` was applied only to the H1/H2/CNN tables (`m7_partB_verdicts.py` at 2200aa6). Recomputed with the copies collapsed to m = 1.0 (EXPLORATORY, `results/summary/m7b_s4_0_collapsed.csv`, `scripts/diagnostics/m7b_s4_collapse_copies.py`):
- Template-corrected residual: 0.221 (n = 310) instead of 0.278 (n = 546), against floor + 0.05 = 0.210: the rule still gives FAIL.
- Harm/gain symmetry: 28 of 30 groups in [0.4, 0.6] (min 0.368, median 0.496, max 0.553) instead of 60 of 70: the rule still gives FAIL.
- Equal-weight mixture: max |coverage error| 0.0168 (27,200 pairs) instead of 0.0477; max-over-π loss none 1.254, corrected 1.226, mixture 0.986, difference −0.239. **With the copies collapsed the rule would give PASS.**
- The recorded Part B verdicts stand as registered (template-corrected FAIL, harm/gain FAIL, mixture FAIL). "Does not change a verdict" means the record is not re-scored; for the mixture row the collapsed recomputation reverses the outcome, and it is reported here as EXPLORATORY.

## 3l. M7b (branch `m7b` from main 018eddc)

**User decision (29 Dec): run a short confirmatory extension M7b before the write-up. The profile design is still open; do not create new profiles yet.**

**Stage 1 (measure the mechanism; build the iterated template).** EXPLORATORY where it touches the opened held-out family; dev-only otherwise. No new held-out file, no seal, no change to the M7 rules, verdicts or §3k text.
- *Code:* `m7.template_sensitivity` (D) and `m7.iterate_template`, each with unit tests in `tests/test_m7.py`. Scripts `scripts/m7b_a_oracle_by_cell.py`, `m7b_b_D.py` and `m7b_c_iter_dev.py`.
- *(a) EXPLORATORY: oracle split by cell* (`results/summary/m7b_a_oracle_by_cell.csv`). This is table h of the §3k diagnostics split by profile × summary × field (same population and strata). The post − true gap sits in pixel_window ℓ1 (+0.59 to +0.69 pooled; up to +0.81 at ≥ 5σ) and sparse_artifacts Gaussian PS (+0.32 pooled; +1.99 at ≥ 5σ, n = 10). Smaller gaps: sparse_artifacts lognormal PS +0.06 and pixel_window PS +0.04 to +0.10. Every k-space cell lies in −0.016 to +0.022.
- *(b) Template sensitivity D at θ0 = (0, 2)* (`m7b_b_D.csv`; 80 rows, no NaN; 90% bootstrap over K = 100 paired runs).
  - D is the spectral norm of (Π ∂Δ/∂θ_k) σ_k/σ_j, with step 1σ_k and m = 1.
  - Dev profiles (dev): D ≤ 0.027 everywhere; Gaussian PS ≈ 0 (≤ 2e-4).
  - Held-out (EXPLORATORY): k-space ≤ 0.037. pixel_window ℓ1 0.13–0.14 but PS 0.003–0.005. sparse_artifacts PS 0.15–0.27, ℓ1 0.04–0.11.
  - Check (EXPLORATORY, post hoc). D (mean over N) × the median uncorrected bias against post − true, over 18 held-out profile × summary × field cells: **Spearman ρ = 0.87** (p = 2e-6). D alone gives 0.66. Figure `figures/m7b_D_vs_gap.png`; table `m7b_b_check_D_vs_gap.csv`.
  - INFERRED: D is a local (θ0) linear measure. pixel_window PS has small D but a huge bias (14–28σ), and D × bias (0.05–0.10) still matches its gap (0.04–0.10).
- *(c) Iterated template on the M7 dev cells (dev)* (`m7b_c_iter_dev.csv`; per observation in `results/m7b/`, not committed).
  - Setup: K = 5, stop at max |Δθ_ref|/σ < 0.1 or 5 corrections. Iteration 1 uses Part A's template seeds and matches Part A's one-step template to posterior Monte Carlo noise (per observation median 0.030σ, maximum 0.21σ).
  - Iteration counts: all 40,000 D1 observations converged (3,700 after 1 correction, 36,115 after 2, 185 after 3); none failed to converge.
  - Verdict population (537 groups): residual post 0.184, true 0.185, iterated 0.184; per profile × stratum |iter − post| ≤ 0.017. No NaN.
  - Expected (INFERRED, stated in the task): where D ≈ 0, iterated = post. Observed: on the dev profiles (D ≤ 0.027) iterated = post within 0.02.
- Commits: stage 1 93fb9c0.

**Stage 2 (dev candidate profiles for the 2x2; dev test of the iterated template; 30 Dec 2026).** Dev only, except (a) (read-only, EXPLORATORY). No held-out file, no seal, no registration; `configs/m7_dev.yaml` and `configs/heldout*.yaml` untouched.
- *User decision (29 Dec, logged): 2x2 design, domain × θ-dependence measured by D.* **Implementation note:** cells are classified at the profile × summary × field level (in practice profile × strength × summary × field × N), because D depends on the summary (pixel_window: 0.003 in PS, 0.13 in ℓ1).
- *Code:* `src/msbi/m7b.py` (profiles Kb, Ks, Pc, Pt; `summaries_all`, which reproduces `m7.summaries_at` bitwise for the base and the M7 profiles; `paired_template_all`), `tests/test_m7b.py` (14 tests), `configs/m7b_dev.yaml`, scripts `m7b_s2a_K_extreme.py`, `m7b_s2b_D_dev.py`, `m7b_s2c_iter_dev.py`. Pc is the continuous w-pixel box (transfer sinc(w f)), not the discrete w-pixel average; Pt's c = factor × the mean per-map pixel s.d. of base maps at (0, 2) (factor 4, 2, 1 = 0.5×, setting, 2× strength).
- *(a) EXPLORATORY: K = 1 against K = 5 at ≥ 5σ* (`m7b_s2a_K_extreme.csv`; 74 held-out groups). The residual does not shrink with K: quadrature-excess ratio K1/K5 = 0.97–1.01 for ref = post and 0.96–1.22 for ref = true (√5 = 2.24 for template noise). With ref = true, pixel_window ℓ1 sits at its cell floor (0.12–0.13 against 0.13–0.15); the remaining oracle excess is in pixel_window PS (0.345 against 0.187 Gaussian, 0.447 against 0.337 lognormal) and sparse_artifacts Gaussian PS (0.220 against 0.187). INFERRED: the extreme-bias leftover is not template noise (paired templates are nearly noise-free, M4), so it is K-independent: NPE extrapolation or box projection; the post − true gap itself is the θ_ref effect.
- *(b) D and bias of the dev candidates* (`m7b_s2b_D_dev.csv`, per-θ in `m7b_s2b_D_dev_by_theta.csv`; 112 cells, 0 NaN; 123 s). D at (0, 2):
  - Kb: PS ≤ 0.001 (Gaussian), 0.003–0.033 (lognormal); ℓ1 0.005–0.054 (grows with a: 0.4 is "middle" in ℓ1). θ-independent in PS as built.
  - Ks: 0.018–0.020 (a = 0.05), 0.036–0.042 (0.1), 0.079–0.091 (0.2), 0.189–0.213 (0.4), the same in PS and ℓ1.
  - Pc: PS ≤ 0.02 at every width (bias up to 24σ), ℓ1 0.023–0.025 (w = 1), 0.086–0.093 (2), 0.28–0.31 (4): the pixel_window pattern.
  - Pt: 0.09–0.10 (Gaussian, factor 4), 0.32–0.47 (lognormal, 4), 0.27–0.65 (2), 0.55–0.78 (1).
  - Locality: D's range over the five M7 θ0 is narrow for Kb, Ks and Pc (±15–25%), wide for Pt (e.g. 0.49–0.79 at factor 1, 0.21–0.56 lognormal at factor 4).
  - So the 2x2 can be filled on dev: k-space low (Kb, Ks a ≤ 0.05), k-space high (Ks a = 0.4), pixel low (Pc in PS; Pc w = 1 in ℓ1), pixel high (Pt; Pc w = 4 in ℓ1).
- *(c) Dev test of the remedy* (`m7b_s2c_iter_dev.csv`, `figures/m7b_s2c_contraction.png`; 34 high-D (D ≥ 0.1) and 51 low-D (≤ 0.03) units; 17,000 D1 observations plus matched A1 copies; 993 s on 4 processes + 286 s smoke job). 3σ exclusions: 97 of 425 groups (Pt 48, Pc 46, Ks 3). Population (inc3, bias ≥ 0.5σ): 268 groups.
  - High D (101 groups): residual one-step 0.949, iterated 0.184, oracle 0.149, cell floor 0.154 (≥ 5σ: 1.684 / 0.171 / 0.149, floor 0.136). Low D (167): 0.165 / 0.167 / 0.168, floor 0.186: iterated = one-step = oracle within 0.02 in every low-D cell × stratum.
  - Iterated against oracle in the high-D cells: within 0.04 for Ks and Pc ℓ1; Pt is worse (Pt lognormal PS 0.327 against oracle 0.182; Pt ℓ1 Gaussian ≥ 5σ 0.185 against 0.126).
  - Contraction: the measured median error follows D^t × bias for the first 1–3 corrections, then stops at about the cell floor (fig.). INFERRED: the template remedy's θ_ref error decays geometrically at rate ≈ D, as the linear picture predicts.
  - Non-convergence: 2,277 of 17,000 D1 observations (and 1,284 of 17,000 A1 copies), all Pt (D up to 0.79); every Kb, Ks and Pc observation converged. Iteration counts (D1): 67 / 9,858 / 1,788 / 1,827 / 3,460 after 1–5 corrections.
  - Equal-weight mixture with the iterated template, max |coverage error| over π and HPD68/95: low D 0.004, high D 0.113, pooled 0.033; per high-D cell Ks 0.014–0.039, Pt 0.165–0.251, Pc ℓ1 0.30–0.32 (n = 1 group each).
  - NaN: 0 in per-observation errors and in group residuals.
- Commits: stage 2 be19b57.

**Stage 3 (validity limits on dev; 30 Dec 2026).** Dev only, except (c) (EXPLORATORY, read-only). No held-out file, no seal, no registration text. Scripts `scripts/m7b_s3ac.py` (a, c; read-only on saved outputs) and `scripts/m7b_s3b_pt_T20.py` (b).
- *(a) Per-unit predictor P = D_max^5 × median bias (dev)* (`m7b_s3a_units.csv`, `figures/m7b_s3a_P.png`). 85 units, 67 with population groups (18 have every group excluded at 3σ or all biases < 0.5σ).
  - Spearman(P, iterated − oracle) = 0.000 (p = 1.0, n = 67): the 44 low-D units sit at P ≈ 0 with iterated − oracle within ±0.005 (noise), so the rank correlation over all units is void. Within the 23 high-D units: ρ = 0.61 (p = 0.002; secondary).
  - Separation of "iterated ≤ cell floor + 0.05" by P ≤ 0.1: P ≤ 0.1: 51 meet, 10 fail; P > 0.1: 2 meet, 4 fail. All 10 failures with P ≤ 0.1 also fail with the oracle (8 have 1–3 groups; INFERRED: floor noise or NPE, not θ_ref). Secondary, the θ_ref part only (iterated − oracle ≤ 0.05): P ≤ 0.1: 59 / 2; P > 0.1: 2 / 4.
- *(b) Pt, up to 20 corrections (dev)* (`m7b_s3b_pt_T20.csv`; 195 s). Same template tags, start = the saved stage-2 `none` means, saved oracle; posterior draws on a smaller array (same seed), so t = 5 differs from stage 2 by Monte Carlo only (per observation median 0.039σ, max 0.58σ).
  - Non-convergence: 79 of 4,400 at 20 (stage 2 at 5: 2,277); iteration counts spread over 2–20 (96 stopped at 20).
  - More iterations do not help: population residual iterated(5) 0.207 → iterated(20) 0.255 against oracle 0.154 (floor 0.154). The median group error falls to 0.201 at t = 5 and then rises to 0.255. Gaussian Pt cells stay within 0.05 of the oracle; lognormal Pt cells drift away (lognormal 128 PS: 0.69–0.79 against oracle 0.18–0.24).
  - D_max^20 × bias ≤ 0.1 in all 13 cells (it predicts success), but 7 of 13 cells fail floor + 0.05: **D_max^t × bias does not predict the outcome at large t.** INFERRED: the iteration converges to a fixed point that is not θ_true where the operator's summary effect is strongly nonlinear in θ (Pt lognormal); the linear contraction picture holds only for the first 2–4 corrections.
- *(c) EXPLORATORY: edge check* (`m7b_s3c_edge.csv`). Held-out pixel_window PS ≥ 5σ: 10 groups, all θ0 #4 at N = 128 (5 amplitudes × 2 fields). The true θ is 15.6σ (Gaussian) and 8.4σ (lognormal) from the nearest edge (ln A), the oracle-corrected mean 15.4σ and 8.0σ, the uncorrected mean 3.4σ and 4.2σ (n edge); oracle excess over the cell floor 0.15–0.18 and 0.10–0.13. Dev Pc PS ≥ 10σ: 23 groups (5 included at 3σ); every excluded group has its uncorrected mean on the n edge (0.000σ), but the oracle mean is 4.7–18σ from the edge and the oracle excess ranges −0.30 to +0.38 with no edge relation (Spearman of edge distance against excess 0.31, p = 0.15). Projected or leaked mass is not stored (M7 and stage 2). INFERRED: the leftover excess is not tied to the box edge for the oracle-corrected posterior; with box projection excluded as the main cause (to the extent the means show it), NPE error at the corrected input remains the candidate.
- NaN: 0 everywhere (units table, Pt per-observation errors and group residuals, edge distances).
- Commits: stage 3 fc2ba59.

## 3m. M7b registration

**User decisions (30 Dec, logged): 2x2 design by measured D; remedy claim limited by P = D_max^T x bias <= 0.1 and bias <= 10 sigma, units outside registered as predicted failures.** Technical-lead choice (engineering, dev-tuned): T = 5 (stage 3b: more iterations make Pt worse).

**Registration (verbatim, 30 Dec 2026, before any held-out operator was run):**

Units: operator x strength x summary (ps, l1) x field (gaussian, lognormal) x N (64, 128); the five M7 theta0; D1 groups and matched A1 copies with the same counts and seeds scheme as stage 2; the NPE ensembles of M7. Amplitude-free copies are collapsed to one group per distinct condition.
Population: D1 groups included at 3 sigma (M7 rule) with uncorrected bias in [0.5, 10] sigma. Groups above 10 sigma are reported descriptively.
Floor: cell-matched (matched-A1 residual of the same unit). Excess = residual - cell floor. Unit statistic = median over its groups; pooled statistic = median over groups in the stated set.
Remedies: one-step (theta_ref = posterior mean), iterated (K = 5, T = 5, stop at 0.1 sigma, one template seed per group across iterations, non-converged use the last iterate), oracle (diagnostic only).
Opening, two phases: (1) after the seal check, compute D_max (stage-1 D function, K = 100, step 1 sigma, max over the five theta0) for every unit and commit the classification (low <= 0.03, high >= 0.1, middle otherwise) and P = D_max^5 x unit median bias BEFORE any residual is computed; (2) evaluate.
Claims (point estimate decides; cluster-bootstrap 90% interval over (unit, theta0, realization) reported):
C1 low-D control: pooled one-step excess over low-D units <= 0.05.
C2 mechanism: pooled one-step excess over high-D units, groups with bias >= 2 sigma, > 0.05.
C3 remedy: pooled iterated excess over high-D units with P <= 0.1 <= 0.05.
C4 limit: pooled (iterated - oracle) over units with P > 0.1 > 0.05; UNDEFINED if there are none.
C5 domain: |k-space - pixel| difference of pooled iterated excess within high-D P <= 0.1 units <= 0.05, and of pooled one-step excess within low-D units <= 0.05; UNDEFINED where a corner is empty.
C6 mixture: equal-weight mixture with the iterated template, max |coverage error| over pi and both levels, low-D units <= 0.03. High-D reported, not judged.
Secondary (not a verdict): Spearman(one-step excess, D_max x bias) over units with D_max > 0.03; expected >= 0.5.
Middle-D units: reported, not judged. Sampling failures: M7 rules (exact cache, 1e-4 acceptance rule, isolate and count, secondary table). Verdicts are final; anything later is EXPLORATORY.

**M7b sealed file opened 2026-12-31T01:59:36Z, HEAD 2bde268693d722918b49970cd87ed18ff15af31d, seal check passed** (sha256 582ef0280fef165e762a2a130e3a58cc9b39d2bc3d3b1ff60021187247b2d17c; pytest 390 passed; user decision 30 Dec: registration and implementation notes accepted).

**Sealed operators:** `configs/m7b_heldout.yaml` (HKt, HKm k-space; HPb, HPm pixel, on the final map), SHA-256 `582ef0280fef165e762a2a130e3a58cc9b39d2bc3d3b1ff60021187247b2d17c` (`configs/m7b_heldout.sha256`). Template tag 9000. HPm's mu0 and sigma0 were computed from 200 base maps at (0, 2) only (pooled pixel mean and s.d., `msbi.m7b.final_maps`, tag 7600); no operator was run on any simulation.

**Implementation of the registration (driver `scripts/run_m7b_heldout.py`, 30 Dec 2026; for the user to accept before opening):**
- Seal: the driver parses the sealed file only if its hash matches AND this section contains a line beginning with `**M7b sealed file opened` (the opening line, to be written with the UTC time and HEAD at opening). Phase 2 refuses unless `results/summary/m7b_<set>_phase1.csv` is tracked and unchanged since its commit.
- Unit median bias (for P) = median over the unit's population groups; a unit without population groups gets no P and enters no claim (counted). Classification uses D_max.
- Floor of a unit = median over its five theta0 of the matched-A1 `none` group-mean bias norm (all five theta0). Group excess = group residual − unit floor; C4 uses per-group (iterated − oracle).
- Cluster bootstrap: B = 1000, 90% percentile; the 40 realizations of each (unit, theta0) group are resampled with replacement, the matched A1 copy with the same indices.
- C5 is reported as two parts (C5a high-D P <= 0.1 iterated; C5b low-D one-step), each with its own verdict; a part is UNDEFINED if a k-space or pixel corner is empty.
- C6: pairs (D1 observation, matched A1 copy) of the population groups of low-D units; pi in {0, 0.25, 0.5, 0.75, 1}; the mixture uses the template of the last correction.
- Secondary Spearman: per unit, one-step excess (median over its population groups) against D_max × unit median bias.
- Sampling: the posteriors are the M7 ensembles' raw samples projected onto the box (M7 Part A convention). No rejection sampling, so the exact failure cache and the 1e-4 acceptance rule cannot trigger; a unit with non-finite output is isolated, counted and listed (secondary), and left out of the claims. The projected (leaked) mass is recorded per observation for the uncorrected and the iterated posterior.
- Amplitude-free copies: none of the four operators is amplitude-free (every strength is a distinct condition), so no collapse is needed.
- Template seeds: group g of a (field, N, summary) job uses tag 9000 + g, g = 5 × (unit index in the job's full unit list) + theta0 index + 1.

**Dev dry run of the driver (code check, labelled dev; 30 Dec 2026; phase 1 committed at 04d6714 before phase 2).** Stage-2 DEV operators (Kb, Ks, Pc, Pt; 112 units). Phase 1: 147 s, 0 NaN in D, 22 units without population groups. Phase 2: 1,418 s; 560 groups, 98 excluded at 3σ, population 389, 8 above 10σ; 0 non-finite; phase-1/phase-2 unit median bias equal to 1.8e-15. Point estimates [90% cluster interval]:
- C1 0.0001 [−0.002, 0.011] PASS; C2 0.792 [0.648, 0.793] PASS; C3 −0.009 [−0.026, 0.006] PASS; C4 0.097 [0.045, 0.132] PASS; C5a 0.034 [0.013, 0.080] PASS; C5b 0.0005 [0.0005, 0.018] PASS; C6 0.006 [0.003, 0.015] PASS. High-D mixture 0.088 (reported); middle-D one-step 0.032, iterated −0.007 (reported). Secondary Spearman 0.91 (51 units).
- Not converged: 2,276 of 22,400 D1 observations (all Pt, as in stage 2). Projected mass: uncorrected mean 0.070 (max 1.0, the excluded edge groups), iterated mean 0.0001 (max 0.25).
- Tables `results/summary/m7b_dev_phase1.csv`, `m7b_dev_phase2_{claims,units,above10}.csv`. These are dev numbers on the operators the rules were tuned on; they check the code, not the claims.
- Commits: stage 4 registration, seal and driver 04d6714; dry run 0c817bb.

**M7b confirmatory record (held-out; 31 Dec 2026; written before any diagnostic).** Opened 2026-12-31T01:59:36Z at HEAD 2bde268 (opening commit a55080c); phase 1 committed at daf6ae5 before phase 2. Phase 1 137 s; phase 2 1,647 s. Tables `results/summary/m7b_heldout_phase1.csv`, `m7b_heldout_phase2_{claims,units,above10}.csv`.
- *Classes (phase 1, D_max; 112 units).* k-space: low 20, middle 18, high 26. Pixel: low 12, middle 0, high 36. Units without P (no population group: all groups outside 3σ or above 10σ, or all biases < 0.5σ): 30 (HPb 18: all 12 low-D PS units and 6 high-D ℓ1 units; HPm 7; HKm 4; HKt 1). Empty corners: pixel × middle (no unit) and pixel × low with P (no unit with a population group). High-D with P ≤ 0.1: k-space 18, pixel 14. P > 0.1: 13 units (HKm 4, HPm 9).
- *Claims, verbatim from `m7b_heldout_phase2_claims.csv` (point estimate decides; 90% cluster-bootstrap interval):*
  - C1 low-D control: pooled one-step excess, low-D units: rule <= 0.05; statistic 0.0003; 90% interval [0.0012, 0.0202]; verdict PASS
  - C2 mechanism: pooled one-step excess, high-D units, bias >= 2 sigma: rule > 0.05; statistic 0.4751; 90% interval [0.4377, 0.5650]; verdict PASS
  - C3 remedy: pooled iterated excess, high-D units with P <= 0.1: rule <= 0.05; statistic 0.0087; 90% interval [-0.0050, 0.0273]; verdict PASS
  - C4 limit: pooled (iterated - oracle), units with P > 0.1: rule > 0.05; statistic 0.0642; 90% interval [0.0485, 0.1149]; verdict PASS
  - C5a domain: |k - pixel| pooled iterated excess, high-D P <= 0.1: rule <= 0.05; statistic 0.0056; 90% interval [0.0039, 0.0732]; verdict PASS
  - C5b domain: |k - pixel| pooled one-step excess, low-D: rule <= 0.05; statistic nan; 90% interval [nan, nan]; verdict UNDEFINED
  - C6 mixture: max |coverage error|, low-D units: rule <= 0.03; statistic 0.0144; 90% interval [0.0072, 0.0339]; verdict PASS
  - C6 mixture, high-D units (reported, not judged): rule -; statistic 0.1046; 90% interval [0.0992, 0.1132]; verdict reported
  - C5 components: high-D P <= 0.1 iterated excess k 0.0064 [-0.0157, 0.0161], pixel 0.0120 [0.0018, 0.0675]; low-D one-step excess k 0.0003 [0.0012, 0.0202], pixel nan (empty corner).
  - Secondary: Spearman(one-step excess, D_max x bias), units with D_max > 0.03: rule expected >= 0.5 (not a verdict); statistic 0.8160; n = 63
- *Middle-D (reported, not judged):* pooled one-step excess 0.0221 [-0.0071, 0.0341]; pooled iterated excess 0.0063 [-0.0066, 0.0175].
- *Above 10σ (descriptive; 11 groups in 6 units; median bias / one-step / iterated / oracle / floor):* HPb Gaussian 128 ℓ1 s = 2 (3 groups) 13.68 / 2.750 / 0.129 / 0.123 / 0.139; HPb Gaussian 128 PS s = 1 (1) 28.64 / 0.507 / 0.381 / 0.379 / 0.195; HPb lognormal 128 ℓ1 s = 2 (3) 12.47 / 2.424 / 0.223 / 0.231 / 0.135; HPm lognormal 128 ℓ1 t = 2.5 (2) 12.44 / 8.572 / 3.211 / 0.108 / 0.141; HPm lognormal 128 ℓ1 t = 3 (1) 11.25 / 7.614 / 2.931 / 0.202 / 0.141; HPb lognormal 128 PS s = 1 (1) 14.40 / 0.505 / 0.461 / 0.460 / 0.341.
- *Counts.* Population 338 groups; 130 of 560 excluded at 3σ; 11 above 10σ. Non-finite values 0 (no unit isolated); NaN among the claim statistics: 1 (C5b, empty corner). Not converged: 2,421 of 22,400 D1 observations (HPm 2,156, HPb 172, HKm 93, HKt 0); iterations (D1) 299 / 11,418 / 5,668 / 1,688 / 3,327 after 1–5 corrections. Phase-1/phase-2 unit median bias equal to 4.4e-16. Projected mass (D1, mean): uncorrected 0.119 (HPb 0.527, HPm 0.030, k-space 0.0001), iterated 0.0002 (max 0.853). Sentinel (run after phase 2, not a rule): base simulator bitwise equal to M7's `m7.summaries_at` in all 8 cells. Warnings: 611 UserWarning lines (603 sbi "x% of samples drawn with reject_outside_prior=False lie outside the prior support", 8 "Capping max_sampling_batch_size"); none other.
- *Note on the intervals (no change to any verdict):* the percentile intervals of C1 and the C5 low-D k component do not contain their point estimates (0.0003 against [0.0012, 0.0202]); the resampled group-mean norms are biased upward under resampling (norm of a noisy mean), which shifts a near-zero median excess upward. The point estimate decides, as registered.
- Commits: opening a55080c; phase 1 daf6ae5; record 7a6530f.

**§3m diagnostics: EXPLORATORY (post hoc, on the opened M7b held-out outputs; 31 Dec 2026; read-only, no simulation, no re-scoring).** `scripts/diagnostics/m7b_diag.py` reuses the driver's group construction and statistics and asserts that C2–C4 equal the record. Tables `results/summary/m7b_diag_{a_operator,b_gate,b_units,c_fallback,c_above10_groups}.csv`. User decision (31 Dec): one EXPLORATORY diagnostics round on the M7b record, then close M7b (merge --no-ff into main and tag m7b after review), then the write-up (M8).
- *(a) Per operator (point [90% cluster interval], groups).*
  - C2 (one-step excess, high-D, bias ≥ 2σ): HKm 0.335 [0.198, 0.398] (24), HKt 0.118 [0.015, 0.216] (20), HPb 0.639 [0.460, 0.659] (22), HPm 1.435 [1.165, 1.577] (38). Every operator carries the mechanism claim.
  - C3 (iterated excess, high-D, P ≤ 0.1): HKm −0.006 [−0.021, 0.013] (63), HKt 0.036 [−0.021, 0.062] (20), HPb 0.003 [−0.006, 0.056] (22), HPm 0.040 [−0.012, 0.099] (28). All ≤ 0.05; HKt and HPm are close to the bar.
  - C4 (iterated − oracle, P > 0.1): HKm 0.035 [−0.021, 0.058] (20; would not exceed 0.05), HPm 0.066 [0.066, 0.145] (37); HKt and HPb have no unit with P > 0.1 (NaN). The pooled C4 pass is carried by HPm.
- *(b) Observable gate.* P_hat = D_max^5 × unit median b_hat, with b_hat = |θ_iter(final) − θ_none| (no truth needed). Units: P and P_hat agree in all 82 units with P (13 above 0.1, 69 below; Spearman 1.000). Groups: P_hat ≤ 0.1 → 169 meet iterated excess ≤ 0.05, 112 do not; P_hat > 0.1 → 21 meet, 36 do not. These counts are identical to the P gate. INFERRED: where the iterated correction reaches the truth, b_hat ≈ the uncorrected bias, so P_hat reproduces P. The group-level split is weak in both cases (most groups with P ≤ 0.1 that miss 0.05 are within noise; the registered claim is a pooled median).
- *(c) Fallback* (one-step instead of iterated where P_hat_g = D_max^5 × b_hat_g > 0.1 or more than half the observations did not converge). Excess, as none / one-step / iterated / fallback / oracle:
  - (i) units with P > 0.1, 57 groups (53 fall back): 3.075 / 0.860 / 0.127 / 0.860 / 0.003.
  - (ii) above 10σ, 11 groups (3 fall back): 13.29 / 2.503 / 0.120 / 0.120 / 0.019. HPm lognormal ℓ1 (3 groups, all fall back): 11.31 / 7.558 / 2.790 / 7.558 / −0.001. HPb (8, none fall back): 13.49 / 2.387 / 0.084 / 0.084 / 0.058.
  - C3 set (reference, 133 groups, none fall back): 1.568 / 0.117 / 0.009 / 0.009 / 0.001.
  - **The fallback rule makes things worse:** the iterated template is better than one-step even where P > 0.1 and where it does not converge (0.127 against 0.860; HPm lognormal ℓ1 2.79 against 7.56). INFERRED: P > 0.1 marks units where the iteration stops short of the oracle (C4), not units where it diverges; falling back to one-step throws away most of the correction. A useful rule for those units would have to improve on the iterated result (more iterations failed on dev in stage 3b), not revert it.
- NaN: (a) 2 statistics and 4 interval ends (C4 for HKt and HPb: no unit with P > 0.1); (b) and (c) none.
- Item 0 (M7 deviation note, appended at the end of §3k): collapsed p* 28 of 30 (FAIL either way); collapsed mixture 0.0168, which would pass (recorded verdict unchanged).
- Commits: diagnostics abb88c8.
- Interpretation (technical lead, 31 Dec; INFERRED): P_hat > 0.1 marks an incomplete correction, not a harmful one; the iterated template beat one-step in every set of table c, including HPm lognormal l1 above 10 sigma (2.79 vs 7.56). Falling back to one-step is not recommended. P_hat agrees with P mostly because D_max^5 spans orders of magnitude, and D_max is computable before seeing data. C4 rests on HPm alone (HKm 0.035).
- M7b CLOSED 31 Dec 2026: confirmatory record 7a6530f; diagnostics EXPLORATORY abb88c8.

## 4. How the repository works: notebooks first, heavy work in scripts

- **Notebooks are the narrative.** Each notebook explains the idea with text and equations, runs light computations inline, and **loads** heavy results from `results/`. It must run top to bottom in under about 2 minutes on the user's machine.
- **Rule for what goes in a script.** If a cell would take more than about 2 minutes, it becomes a script in `scripts/` with a YAML config in `configs/`. The script writes to `results/<experiment>/<run_id>/`, and the notebook calls `msbi.io.load_run(...)`.
- **All logic lives in `src/msbi/`.** Notebooks and scripts import from it, and neither defines core functions. Keep notebooks thin and readable.
- **Notebook format.** Notebooks are paired with jupytext (`.ipynb` plus `py:percent`). Edit the `.py` file, then run `jupytext --sync`. Execute headlessly with `papermill notebooks/X.ipynb /tmp/X.out.ipynb -k msbi` to check that a notebook runs.
- **Run directory contents.** Every run directory contains:
  - `config.yaml` (the resolved config)
  - `meta.json` (git commit, timestamp, seed, package versions, wall time, machine info)
  - `results.parquet` (tables) and/or `arrays.npz`
  - `model.pt` for trained networks
  - `run_id` = `<experiment>-<short config hash>-s<seed>`
  
  A script skips a run whose `meta.json` exists, unless `--force` is given.
- **Seeds.** Use `numpy.random.default_rng(seed)` everywhere, and `torch.manual_seed(seed)` for nets. Never use global numpy random state.
- **Precision.** Use float64 for analytic and geometry code, and float32 for network training.
- **Device.** Default to CPU everywhere, with an optional `--device` flag (`cpu`/`mps`/`cuda`).
  - Use **MPS for the CNN stage only (M5)**, and only after the MPS-versus-CPU calibration check in PLAN M5 passes.
  - Flow training on summaries stays on CPU.
  - Record the device in `meta.json`.

## 5. Rules for Claude in this repository

1. **Label claims.** In notebook markdown and reports, label each substantive statement SOURCED (paper and section or equation), INFERRED (show the reasoning or the computation) or SPECULATIVE.
2. **Cite only references in `READING_LIST.md`, or the proposal's reference list, each with its identifier.** Do not cite anything you cannot identify precisely. Mark anything unverified.
3. **Tests before experiments.** Every module gets pytest tests, starting with the analytic checks in Section 3. Run `pytest -q` before committing. After a failure, re-run only the failing tests while fixing them.
4. **Stop at decision points.** PLAN.md lists decision points (DP1–DP3). When you reach one, summarize the evidence against the stated threshold and **ask the user** before continuing down either branch.
5. **Thresholds are fixed in `configs/thresholds.yaml`.** Do not change a threshold after seeing results. If one seems wrong, say so and ask. Implementation-test tolerances in tests/ are not hypothesis thresholds. Pin them to analytic or pilot regression values, with the source in a comment.
6. **The held-out discrepancy family is sealed.** Its parameters live in `configs/heldout.yaml` (k-space) and `configs/heldout_pixel.yaml` (pixel-space specification), with SHA-256 in `configs/heldout.sha256`. Tests may hash these files but must not parse them. Do not load it in development code. It is used only at evaluation milestones marked "uses held-out".
7. **Be honest about compute.** Before launching any script, estimate its runtime from `results/bench/` and tell the user. Long runs go in the background with logs in `results/<exp>/<run_id>/log.txt`.
8. **When the user is missing material** (hardware details, a tolerance, a choice), ask instead of guessing.
9. **Commits.** Make small commits with clear messages. Do not commit `results/` (it is gitignored), apart from small summary CSVs in `results/summary/`.

## 6. Repository layout (create it in Milestone 0)

```
misspec-sbi-toy/
  CLAUDE.md  PLAN.md  READING_LIST.md  README.md  pyproject.toml  requirements.txt
  configs/      thresholds.yaml  heldout.yaml  heldout_pixel.yaml  heldout.sha256  testbed_*.yaml  wp1_*.yaml  wp2_*.yaml  wp3_*.yaml
  src/msbi/
    __init__.py
    spectra.py      # P(k) models, binning, exact gamma likelihood, Whittle fit, Fisher, b_lin
    fields.py       # Gaussian, lognormal, Poisson catalog, multi-channel fields (numpy FFT)
    discrepancy.py  # discrepancy families as k-space or pixel-space operators; registry
    summaries.py    # power spectrum, peak counts, multiscale wavelet l1, Minkowski (optional)
    nets.py         # CNN compressor; summary MLP
    npe.py          # sbi wrappers: train to convergence, sample, posterior mean/sd, SBC ranks, HPD and TARP coverage
    geometry.py     # analytic Pi, Delta_perp, lambda, gamma^2, gamma^2_M; simulated J (CRN differences), Hartlap C, bootstrap
    simulate.py     # common-random-number simulation of summaries at many settings (WP1)
    evidence.py     # DP1 / H1 evidence tables from the WP1 runs
    influence.py    # covariance estimator, finite-difference Jacobian, template propagation
    checks.py       # GoF statistic and its Monte Carlo null, A1 rejection rates, scale-cut study (later: prior/posterior-predictive, PQMass)
    regimes.py      # WP3 location model, classifiers, routing policies
    io.py           # save_run / load_run / list_runs, config hashing, meta
    plotting.py     # consistent figure style
  scripts/   bench.py  simulate_bank.py  train_npe.py  run_wp1.py  run_wp2.py  run_wp3.py  make_summary.py
  notebooks/ 00_overview … 08_decisions   (paired .ipynb + .py)
  tests/     test_spectra.py  test_fields.py  test_geometry.py  test_influence.py  test_npe_smoke.py  test_regimes.py
  reference/ proposal.md  toy_checks_rq1_rq2_rq3.py  smoke_test_sbi.py  bench_cnn.py
  results/   (gitignored)
```

## 7. Environment

Python 3.13. Pins in `requirements.txt`. All of these were installed together and passed a smoke test on Linux x86-64, CPU only, on 21–22 Dec 2026:

- numpy 2.5.5, scipy 1.18.1, pandas 3.0.5
- torch 2.16.0, sbi 0.28.1, zuko 1.6.0, nflows 0.14, pqm 0.6.3
- scikit-learn 1.10.0, matplotlib 3.11.2
- jupyterlab 4.7.0, ipykernel 7.4.0, jupytext 1.19.8, papermill 2.7.0, nbconvert 7.18.0
- pyyaml 6.0.5, pyarrow 27.0.0, pytest 9.2.0

**User's machine (M0, 22 Dec 2026).** Apple M5, 10 cores, 16 GB RAM, **Python 3.14.6**, torch 2.16.0. All imports, the reference scripts and papermill work.
- The Linux verification above used Python 3.13. Treat 3.14 as working, but do not add packages that cap Python below 3.14; for example, bayesflow 2.1.1 requires < 3.14.
- CUDA is not verified.
- MPS was verified only for CNN training steps on synthetic data.

**Environment (checked 1 Jan 2027; corrects the 28 Dec 2026 note that the conda env was empty).** Two working environments exist, with the same pins:
- The conda env `msbi` (miniforge, `~/miniforge3/envs/msbi`) has Python 3.14.11. All 138 pins of `requirements-lock-macos-arm64.txt` are installed at exactly those versions, and `msbi` is installed editable from this repository (`pip install -e .`).
- The Jupyter kernel `msbi` (`~/Library/Jupyter/kernels/msbi`) runs this env's Python. Notebooks are executed with it (M8 P0 and P3).
- The project `.venv` (Python 3.14.6, the same lock) still works; scripts and `pytest` have been run from it.
- To recreate the conda env: `conda env create -f environment.yml`, then `pip install -r requirements-lock-macos-arm64.txt` and `pip install -e .`.
- `requirements.txt` is the Linux/3.13 set.

**Measured throughput** (`results/bench/bench.json`):

| Quantity | Value |
|---|---|
| NPE sample-passes/s, CPU | ≈ 31,000. Derived as 5,000 sims × 30 epochs ÷ 4.8 s, including 2,000 posterior samples; confirmed to be the same definition as the 21,000/s Linux baseline: that figure came from the same `smoke_test_sbi.py`, whose timer runs from NPE construction through training and 2,000 posterior samples (5,000 × 30 / 7.0 s ≈ 21,400). |
| CNN maps/s at 64², CPU | 449 (run-to-run noise ≈ 5%) |
| CNN maps/s at 128², CPU | 134 |
| CNN maps/s at 64², MPS | 7,447 |
| CNN maps/s at 128², MPS | 1,759 |

CNN training on this machine's CPU is slower than on the Linux container (449 against 850 maps/s). Check `torch.get_num_threads()` once; do not tune it further, because MPS solves the problem.

## 8. Optional second machine: shared lab workstation (assessed 23 Dec 2026, NOT USED in the toy-model phase)

Decision of 23 Dec 2026: all toy-model work runs locally on the Mac (CPU, plus MPS for the CNN stage). Keep this section for a later, realistic-simulation phase only. Do not add `--n-jobs` plumbing beyond what local runs need.

**Hardware (from an inventory file).** Intel Xeon w7-3565X (32 cores, 64 threads, one socket, one NUMA node), 128 GB RAM, about 490 GB free disk, idle at the time (load 0.05).
- No GPU appears in the inventory; check with `nvidia-smi`.
- No working SLURM: there is no `slurm.conf` and `SLURM_CONF` is unset. Treat it as a shared workstation, not a cluster.

**Use it only from the user's own account.** Never use another person's login or password, even if one appears in a file.

**Rules if it is used:**
- Build a separate environment (conda or uv) with Python 3.13 and `requirements.txt`. Never modify existing environments: the `booster-mcmc` environment is Python 3.11 / numpy 1.26, which is incompatible with these pins.
- Run batches under `tmux` with `nice -n 10`, and cap threads per job (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `torch.set_num_threads`). Run several jobs in parallel rather than one job on 64 threads: small MLP flows do not scale across many cores.
- Leave at least 8 cores free for other users.
- Scripts accept `--n-jobs` and `--threads-per-job`. Results are synced back with `rsync` into `results/`. Every `meta.json` records the host.
- Before any batch: run `scripts/bench.py` there, then re-scale PLAN's compute table.

**Best use.** Wide, embarrassingly parallel sweeps: the M2 WP1 grid, M3 seeds, M4 influence cases, M7 held-out evaluation, and the optional 128²/256² extensions. The Mac with MPS remains the better place for CNN training.

## 9. Git workflow (decided 28 Dec 2026)

- One branch per milestone or fix, made from `main`.
- Push the branch when stopping for review.
- Merge with `--no-ff` only after the user accepts, then tag the merge (annotated tag, e.g. `m5`). Push tags with `git push origin --tags`.
- Never force-push `main`.
- Every report gives the branch and the commit hash.
- Existing tags: `dp1` = 2355d9a, `m4` = ab47d0a, `m4b` = d4f29b5, `dp2` = 4bec63f. M5 is not tagged until its review is accepted.
- No CI (decided 28 Dec 2026).
