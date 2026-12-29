# PLAN.md: four-week development plan

How to use this plan: work through the milestones in order. Each has deliverables, the notebook that explains it, any scripts it needs, acceptance tests and a compute note. Tick a box only when its acceptance test passes. At each **decision point (DP)**, stop and ask the user.

Compute notes use **your machine** (Apple M5, 10 cores, 16 GB; measured in M0, see `results/bench/bench.json`):

- NPE: ≈ 3.1×10⁴ sample-passes/s on CPU.
- CNN at 64²: 449 maps/s on CPU and 7,447 maps/s on MPS.
- CNN at 128²: 134 maps/s on CPU and 1,759 maps/s on MPS.

The Linux 4-vCPU baseline is in brackets where useful.

---

## Week 1

### M0: Setup, environment and benchmark (day 1). DONE 23 Dec 2026

Status: M0 complete 23 Dec 2026. The held-out files (`heldout.yaml`, `heldout_pixel.yaml`) are sealed and hashed in `configs/heldout.sha256`.

- [x] Create the layout from CLAUDE.md §6, plus `pyproject.toml` (package `msbi`, src layout) and `pip install -e .`
- [x] Create a virtual environment from `requirements.txt`, then register the kernel: `python -m ipykernel install --user --name msbi`
- [x] Run `reference/smoke_test_sbi.py` and `reference/bench_cnn.py`, and save their output to `results/bench/` (`bench.json`: NPE sample-passes/s, CNN maps/s at 64² and 128², CPU count, RAM, OS)
- [x] Write `configs/thresholds.yaml`:
  - b_tol = 0.3
  - γ²_req = 130 (β = 0.5) and 280 (β = 0.9)
  - H2 relative error: pass ≤ 0.25, fail > 0.5
  - H3 balanced accuracy ≥ 0.8; class-recall chance level 0.25
  - coverage tolerance ±0.03
- [x] Write `configs/heldout.yaml`, the sealed held-out family. Have the user choose its parameters, or generate them with a fixed seed, and do not look at results from it until M7.
- [x] `notebooks/00_overview`: the project in one page, the absorbed/detectable split with one diagram, a map of the notebooks, and how to load results.
- [x] Add `tests/test_config.py`, so that pytest collects at least one test (with no tests, `pytest -q` exits with code 5). It checks:
  - the values in `configs/thresholds.yaml`;
  - that `configs/heldout.yaml`, once sealed, matches its recorded SHA-256 in `configs/heldout.sha256`;
  - that `msbi` imports.
- [x] Seal `configs/heldout.yaml` (and `heldout_pixel.yaml`) after the user approves the profiles, then make the first commit.
- [x] Lab workstation: not used in the toy-model phase (decision of 23 Dec 2026). All runs are local.
  - Decisions of 23 Dec 2026: H-osc, H-lowk and H-floor approved (P_osc = 2.0, φ = 0; multipliers {0.25, 0.5, 1, 1.5, 2}); pixel-space families (Gaussian window σ = 0.75 px; 0.5% artifacts at +5 s.d.) sealed as a written specification in `configs/heldout_pixel.yaml`, to be implemented exactly in M2.
- **Acceptance:** `pytest -q` exits 0 with at least one collected test; `papermill` runs notebook 00; the bench file exists; heldout.yaml is sealed and hashed.

### M1: Analytic Gaussian-field testbed (days 1–2)

Status (23 Dec 2026): DONE. Decision A: the ≤ 1% / ≤ 3% template-error criterion was a design error (template error is a property of each profile, not a test of the code). It is replaced by regression pins at the continuum pilot geometry (±0.02 percentage points). M1 follow-ups (renames D1 → T1 and D3 → O1, γ²_M, pins) are in the commit "M1 follow-ups".

- [x] `spectra.py`: log-spaced bins, N_b, the binned gamma sampler, the Whittle fit (vectorized Newton, as in `reference/toy_checks_rq1_rq2_rq3.py`), Fisher matrix, b_lin, θ†, λ
- [x] `discrepancy.py`: S1–S5, T1 (pure tilt), O1 (orthogonal by construction at a given k_max), A1. Each is a function of k, kept in a registry keyed by name.
- [x] `fields.py`: the 2-D Gaussian field by FFT, matching spectra.py. Test: the mean binned P̂ over 2,000 maps agrees with P within 3 standard errors per bin.
- [x] `geometry.py`: Π, Δ⊥, γ² (analytic version)
- [x] Tests that reproduce CLAUDE.md §3:
  - S1's γ² = 0.0285 ± 0.002 at L = 250;
  - regression pins (decision A) on the norm-relative template error ‖b_lin − (θ† − θ0)‖ / ‖θ† − θ0‖, to ±0.02 percentage points at L = 250 / 1000 / 2000: S1 0.06 / 0.06 / 0.06%; S2 0.19 / 0.19 / 0.19%; S3 0.08 / 0.10 / 0.10%; S4 1.98 / 2.12 / 2.14%; S5 0.99 / 1.02 / 1.03%. The per-component errors are still reported (for S4 the ln A component alone is off by 22%);
  - **for every profile and area, b_res equals b_lin − (θ† − θ0) to within 1e-10σ** (the exact identity), with no blanket "residual ≈ 0" assertion;
  - for A1, b = 0 and λ = 0 to 1e-12, and γ² returns NaN;
  - γ² and γ²_M at L = 1000 (decision D): S1 0.0275 and 0.0018; S5 0.968 and 0.963; γ²_M ≤ γ² everywhere.
- [x] `notebooks/01_testbeds`: show fields, spectra, the discrepancy profiles and the gamma likelihood check. Light computation only.
- **Acceptance:** tests pass; notebook 01 runs in under 2 minutes.

### M2: WP1 analytic and simulated geometry (days 3–5)

Status (23 Dec 2026): built and run; stopped at **DP1** with the evidence table. Geometry per decisions C–F: fixed pixel size 0.4, N = 64…512, k ∈ [2k_f, 5], lattice mode counts, bins merged to ≥ 8 modes. The run (`scripts/run_wp1.py`) takes about 3 min on this machine (measured per-map cost at N = 512: 11.5 ms Gaussian, 14.0 ms lognormal, all three summaries), far below the 1.6×10⁶-map estimate below.

- [x] `notebooks/02_wp1_geometry_analytic`: the pilot table (γ², γ²_M, oracle k_max, the GoF rule's k_max, P(bias > 0.3σ)) for 4 areas × 8 profiles, inline (≈ 25 s), and the A1 rejection check (decision F: N = 512 is a strict xfail, see CLAUDE.md §3). Finding: γ² is **not** area-independent at a fixed pixel size, because the lower cutoff 2k_f moves with the box; over a common k_min it is.
- [x] Lognormal fields and Poisson catalogs in `fields.py`, with tests: unit mean; variance of the lognormal against the analytic formula. (Catalogs are tested but not part of the WP1 run, as written below.)
- [x] `summaries.py`: power spectrum, peak counts (fixed thresholds in units of the field's standard deviation), multiscale wavelet ℓ1 norm (difference of Gaussians at 4–5 scales). Test: all are deterministic for a fixed seed, and shapes are correct.
- [x] `geometry.py` simulated version: J by central finite differences with common random numbers (the same seeds at θ ± h), C from 2,000 simulations at θ0 with the Hartlap correction, then γ² per summary.
- [x] `scripts/run_wp1.py` with `configs/wp1_lognormal.yaml`: Gaussian and lognormal fields × {PS, peaks, ℓ1} × 4 areas (N = 64, 128, 256, 512 at pixel size 0.4) × the development profiles. About 2.2×10⁵ maps with common random numbers (12–16 settings × 2,000 seeds per cell); stores summaries and bootstrap replicates only.
- [x] `notebooks/03_wp1_geometry_simulated`: load the results, plot γ² by summary and area against the thresholds, and state H1 pass/fail with intervals (bootstrap over simulations).
- **DP1 (end of week 1). DECIDED 24 Dec 2026: Branch A** (see the next subsection).
  - If **every** γ² < γ²_req: drop the detection-based scale rule, and WP1 becomes the geometry/negative-result note. ← chosen
  - If some summary reaches γ² ≥ 280 on lognormal fields: add M2b, testing the label-free scale-selection rule against the oracle cut, using that summary. ← not triggered; conditionally re-opened in M5.

### DP1 outcome and M2 close-out (decided 24 Dec 2026)

- **Branch A, with one conditional re-opening.** All 24 S1–S5 cells are below 130; the largest upper 95% limit is 4.59, about 30× short. O1 is a control with b ≈ 0 by construction: it is excluded from the DP1 condition and reported through λ only. No M2b: WP1 becomes the geometry and negative-result note.
- **Conditional (M5):** compute γ² for the learned CNN summary on lognormal fields with the same machinery. If any S1–S5 cell reaches γ² ≥ 280, re-open M2b with that summary, and tell the user.
- **Thresholds:** 130 and 280 were derived for an 18-dof χ² test. Summaries with larger effective dimension need a larger λ for the same power, so they make Branch A more conservative, not less.
- **H1 status** (recorded verbatim in CLAUDE.md §3b; do not re-word).
- [x] **M2c, controlled area scan** (pre-registered 24 Dec 2026, before it was run): all Gaussian and lognormal fields generated with P(k) = 0 for k < 0.49, and the analysis range k ∈ [0.49, 5] at every N ∈ {64, 128, 256, 512}. Pixel variance and non-Gaussianity are then the same at every N; only the number of modes changes. **Corrected falsifier:** H1's area clause fails if the lognormal-PS γ² of any of S1–S5 varies by more than a factor of 2 across N in this scan. Then report the area decomposition per profile and summary, γ²(physical scan) / γ²(controlled scan) at each N (SPECULATIVE in notebook 03: a toy mechanism, possibly related to Tersenov et al. 2026).
- [x] **Monte Carlo GoF null** replacing χ²(j − 2): 20,000 replicates of the GoF statistic under A1 per (field type, N, j), same fitting procedure, cached in `results/`. A1 rejection re-tested on independent seeds, within ±3 s.e. of 0.05 at every N and j. The R = 16,000 χ² table (`results/summary/a1_rejection.csv`) stays as the record of why. The DP1 table is recomputed with the Monte Carlo λ_β.
- [x] **Peak thresholds** for M2c and everything later: quantiles of the A1 peak-height distribution at the fiducial θ, fixed once per field type and N. The σ-binned M2 results are kept as they are.
- [ ] **Intervals:** before the WP1 note, switch to intervals from independent simulation batches (≥ 20 batches), and re-check coverage against the analytic Gaussian-PS values (the bootstrap intervals cover 86–88%, not 95%).

---

## Week 2

### M3: NPE training and calibration (days 6–7)

Status (24 Dec 2026): built, trained and calibrated; stopped at the end of M3. All 24 NPEs ran in about 18 min wall (4 parallel jobs, 2 threads each; ≈ 1.0 CPU-h, against the 2.2 h estimated). On the 1,000 test simulations 23 of 24 pass the ±0.03 HPD tolerance; the failure (Gaussian, N = 64, PS, seed 1: HPD68 = 0.638) is within tolerance on 5,000 fresh simulations, and a fresh 2,000-simulation set flags three other N = 64 NPEs. The NPEs are slightly overconfident in common (mean HPD68 0.66–0.67, HPD95 0.94). The acceptance box stays open (see the end of this block).

Decisions made while implementing (24 Dec 2026; the plan did not specify them, change on request):
- **Prior:** uniform box θ₀ ± 0.5, i.e. ln A ∈ [−0.5, 0.5], n ∈ [1.5, 2.5]. The linearised posterior s.d. is 0.04–0.2 at N = 64 and 128, so the posterior stays inside the box.
- **Best fixed higher-order summary = wavelet ℓ1.** M2c does not change the M2 choice: ℓ1 beats peaks in the geometric-mean γ² on lognormal fields (0.091 against 0.050 in the physical scan, 0.027 against 0.016 in the controlled scan; 18 of 20 and 11 of 20 cells) and gives the tighter posterior on both parameters for Gaussian fields; on lognormal fields the (ln A, n) volume is about equal (peaks are tighter on n, looser on ln A). It also has 4 numbers and needs no quantile calibration.
- **Inputs** are log(summary), z-scored by the flow. **Seeds:** a seed fixes the network initialisation and the 5×10⁴ training simulations; the 1,000 test simulations are the same for every seed and summary.
- **Acceptance** uses HPD coverage at 68% and 95% (±0.03). The Monte Carlo s.e. with 1,000 tests is 0.0148 and 0.0069, so ±0.03 is 2.0 and 4.3 s.e.: a few 68% failures are expected by chance even for perfect NPEs. TARP and SBC are reported alongside.

- [x] `npe.py`: train an sbi NPE (MAF or NSF) on summaries; batch posterior sampling; posterior mean and standard deviation; SBC ranks and TARP-style coverage at 68% and 95% on 1,000 held-in test simulations.
- [x] `scripts/train_npe.py` with `configs/wp2_npe_*.yaml`: summaries {PS, best HOS} × fields {Gaussian, lognormal} × areas {64², 128²} × 3 seeds, with 5×10⁴ simulations and early stopping. That is about 24 trainings × ~8 min ≈ 3–4 CPU-h; run it in the background.
- [x] Test `test_npe_smoke.py`: on the M0 smoke-test toy (box prior [−3, 3]², x = θ + 0.3·noise), training runs to convergence with no 30-epoch cap. The posterior mean must be within 0.05 of the analytic value, and the s.d. within 10% of 0.30. The M0 smoke test, capped at 30 epochs, gave 0.261, which is 13% low. Also check 68% and 95% coverage within ±0.03 on 1,000 test simulations. This turns the M0 under-dispersion into a pass/fail check.
- [x] `notebooks/04_npe_calibration`: load the runs and show coverage curves and SBC histograms. Flag any run with coverage error above ±0.03.
- **Acceptance:** every NPE used downstream passes the coverage tolerance. Otherwise retrain, or use an ensemble of seeds. **Open:** per-NPE failures are not reproducible across test sets, but the common slight overconfidence is; the remedy not yet applied is the 3-seed ensemble (to be tested on a fresh test set before M4 relies on it).

### M3 close-out and M4 preconditions (decided 25 Dec 2026; CLAUDE.md §3c)

- [x] Notebook 03: b_k(N), b_k/√n_modes and λ/n_modes (normalized to N = 64) for both scans and field types, one table saying which component drives the γ² ratio; the super-√A wording only if the physical scan's b_k/√n_modes rises with N and the controlled one stays flat.
- [x] Direct power check for DP1: each S1–S5 profile scaled to exact max_k |b_k| = 0.3, 2,000 maps per field type and N, rejection rate of the Monte Carlo-calibrated test (the diagonal rule statistic, and the Mahalanobis statistic behind the λ_β table). Reported next to the λ-based table.
- [x] Prior widened to ln A ∈ [−1, 1], n ∈ [1, 3]; M4 θ0 drawn from ln A ∈ [−0.3, 0.3], n ∈ [1.7, 2.3]; rule: θ† ± 4 posterior s.d. inside the prior (excluded cases counted and reported). Shifts recomputed exactly on the lattice first. The 24 NPEs retrained.
- [x] 3-seed mixture ensembles; 5,000 fresh prior-drawn simulations per configuration; each within ±0.02 of nominal at 68% and 95%, pooled offset within ±0.01; otherwise the offset is a recorded baseline (no variance inflation).
- [x] Judge calibration from now on by the ensemble criterion, not the per-NPE ±0.03 test.

### M4: WP2 influence maps on summaries (days 8–10)

Status (25 Dec 2026): built and run on the 3-seed NPE ensembles (wide prior); **stopped at DP2** with the evidence in notebook 05 (the branch is not chosen). 1,400 cases (8 cells × 175), 1,171 included by the pre-registered prior rule, 229 excluded and kept in the table (lognormal N = 64: 108–111 of 175 per summary). The run takes about 7 min on 4 processes (dry run: 33 s per θ0 and cell). The negative control (A1 template) is trivially zero under common-seed pairing and was not run in an unpaired noise-floor version. Run-to-run variation: posterior sampling inside the run is not seeded, so repeated runs differ in the third decimal.

- [x] `influence.py`:
  - (a) the covariance estimator from 512 forward simulations at posterior samples (whitening by C^{-1/2});
  - (b) the finite-difference Jacobian of the posterior mean (2d evaluations × 2,000 samples);
  - template propagation b̂ = I·Δ̂_K, where Δ̂_K is the mean paired difference from K runs of the alternative simulator at θ_ref with common seeds.
- [x] Positive-control test: on the Gaussian testbed with the exact likelihood (no NPE), estimator (a) reproduces b_lin within 5%.
- [x] First-order-validity diagnostic (INFERRED from the identity in CLAUDE.md §3, tested on the Gaussian toy only):
  - Report |I·r_obs| next to each template prediction, where r_obs is the observed fit residual. It estimates the template's second-order error.
  - Flag predictions where |I·r_obs| > 0.25·|b̂|.
  - Check on S4 that the flag fires where b_lin is off by more than 3%.
  - On noisy data r_obs contains noise too: calibrate the flag on A1 (null) realizations.
- [ ] Negative-control test: the A1 template gives |b̂| ≤ 0.05. (Common-seed A1 template is identically zero; the unpaired version is not run.)
- [x] Baselines, all with the same K runs: (i) the direct posterior shift from passing the K runs through the NPE; (ii) the Fisher formula F⁻¹JᵀC⁻¹Δ̂_K; (iii) the influence map. Ground truth: the realized bias from 200 noise realizations per case, with unlimited simulation.
- [x] `scripts/run_wp2.py`: 7 profiles × 5 amplitudes × 5 θ0 × 2 areas × K ∈ {1, 5, 25}. Roughly 2 CPU-h.
- [x] `notebooks/05_wp2_influence`: the error of each method against K, broken down by summary type; the decomposition of predicted bias by scale band.
### DP2 outcome (decided 26 Dec 2026)

- **The plan's DP2 branch does not fire.** The Gaussian-field error is about 0.03, far below 0.5, and the exact-likelihood control passes (one known exception, S5 at N = 64, see M4b (d)). There is no amortization diagnosis; the CNN stage goes ahead.
- **H2, recorded as two clauses (do not re-word):**
  - *Accuracy clause: met.* Map (b), direct and Fisher are all ≤ 0.25 on the band and overall.
  - *Comparative clause, "better than the information-matched baselines": not met against direct.* Map (b) ties direct at K = 1 and 5, and direct is better at K = 25 (0.008 against 0.011). Map (b) beats Fisher by 0.004–0.011, a statistically clear but practically small margin against the 0.25 tolerance. The influence map is **not** described as more accurate than direct.
- **M4b: the information-matched setting that was not tested** (pre-registered below, before it is run):
  - [x] (a) *Unpaired templates:* M_base = 1,000 base-simulator runs and K ∈ {1, 5, 25} alternative runs with independent seeds, same cases and NPEs as M4, all four methods. **Analytic reference (pre-registered):** for any linear method the template noise reaches the posterior mean with s.d. ≈ σ_post/√K per component, so the relative error is about 1/(|b|_σ √K), and the 0.25 bar needs |b|_σ ≳ 4/√K (1.8σ at K = 5, 0.8σ at K = 25). The measured error is reported against this curve, binned by |b|_σ. **Prediction:** no method meets 0.25 on the 0.1–1σ band at K ≤ 5 unpaired. The run is also the real negative control: the A1 noise floor (the distribution of b̂ for the A1 template) is reported per method and K.
  - [x] (b) *Flag v2*, a reanalysis with no new simulations: first-order failure flagged when ‖b̂_direct − b̂_(b)‖ > 0.25 ‖b̂_(b)‖. Hit and false-alarm rates against the genuine failures, next to v1 (24% hit, 8% false alarms). **Decision rule:** if v2 does not reach a hit rate ≥ 0.8 at ≤ 10% false alarms, record that the first-order flag fails as a diagnostic and drop it from WP3.
  - [x] (c) *Estimator (a) under non-Gaussianity:* at N = 64, PS and ℓ1, lognormal Gaussian-field variance σ_G² ∈ {0 (Gaussian), 0.1, 0.3, 0.6, 1.0}, one NPE per value (one seed); (a) − (b) with 20,000 forward simulations on S1, S2 and S4 at ×1. **Pre-registered expectation:** (a) − (b) → 0 at σ_G² = 0 and grows with σ_G².
  - [x] (d) *Exact-likelihood control, S5 at N = 64* (6.3% against the 5% bar): rerun with 80,000 forward simulations. If the error falls to ≤ 5% the failure was Monte Carlo noise; if it stays, record it as the control's one known failure, explained (INFERRED) by S5's second-order template error near k_min (the bump at k = 1 sits close to 2k_f = 0.49).
  - [x] (e) Housekeeping: seeded posterior sampling (reruns reproduce to all decimals); name the DP1 Mahalanobis-PS power cells with rejection 0.028 and 0.072 and check whether the null critical value and the power run use the same C (report only; the DP1 verdict is unchanged); a **secondary** sensitivity analysis of the M4 tables with the inclusion rule at θ† ± 3σ (the 4σ rule stays primary), with included counts per cell and a check that the method ranking is the same among the lognormal N = 64 survivors.
- [x] **Gaussian N = 128 PS over-coverage:** one time-boxed diagnostic, retrain seed 0 with twice the early-stopping patience. If HPD68 moves into 0.66–0.70, retrain all 3 seeds and rerun M4 for that cell only; otherwise accept it as a documented conservative baseline. Map (b) matched direct in that cell, so the over-coverage does not affect H2 either way.
- **M5 starts only after the M4b tables have been shown.** (They were shown; M5 approved 27 Dec 2026.)
- **M4b outcome, decisions (27 Dec 2026; CLAUDE.md §3e).** Headline of WP2: paired templates reach about 1–4% at K = 1 (SOURCED M4); unpaired, every method follows 1/(|b|_σ√K) and none meets 0.25 at K ≤ 5 on the band (SOURCED M4b (a)); so K ≤ 5 prediction needs paired templates, pairing and not the method being the operational condition (INFERRED); the influence map's distinct value is attribution and the paired flag, not accuracy (INFERRED). Flag v2 kept as a paired-only diagnostic, v1 dropped; use it in WP3 only where paired templates exist. Inclusion rule for new experiments: θ† ± 3σ primary, 4σ secondary (M4 keeps 4σ). Gaussian N = 128 PS over-coverage: accepted baseline.
- [x] **M4c** (one ladder, CPU, 1 h, pre-registered in CLAUDE.md §3e; notebook 07): L0, L1, L2, L2-merged on the 64² PS geometry. **Outcome:** L0 passes at Monte Carlo level (≤ 1.1% against the exact derivative); the θ-dependent-covariance step (L1) is an artifact of a Gaussian-with-varying-variance model, while the real gamma likelihood is fine in the raw variable; in the log variable the NPEs use, the non-Gaussian shape of low-mode bins gives 4–5% (S1, S2) and 3.9% (S5), and merging to ≥ 32 modes returns it to 1.1–1.3%, bringing S5 under 5% against its own projection (against the per-mode b_lin the merged-bin S5 error is 15%: information loss, not estimator error). The ladder explains about 4–5% of the 11–16% (a)-versus-(b) floor. The hypothesis holds in part (shape yes, θ-independent covariance no).
- **M4b outcome (26 Dec 2026; notebook 06, `results/summary/m4b_*.csv`).**
  - (a) Prediction **confirmed**: unpaired, on the 0.1–1σ band no method gets below 0.93 at K = 5 (K = 1: 2.5–2.8; K = 25: 0.59–0.62), and all four methods follow 1/(|b|√K); the A1 noise floor has per-component s.d. 0.95–1.06, 0.44–0.49 and 0.20–0.22 at K = 1, 5, 25 (= 1/√K).
  - (b) Flag v2: paired, hit 0.88–0.97 at false alarms ≤ 4.5% (rule met); unpaired, hit 0.39–0.44 at false alarms 6–10% (rule **not** met): usable only with noise-free templates, so it fails as a diagnostic in the unpaired setting. v1 is unstable (hit rate 0.14 after seeding, 0.24 before).
  - (c) (a) − (b) rises monotonically with σ_G² (0.11–0.16 on Gaussian fields, a floor, to 0.7–0.9 at σ_G² = 1); the "→ 0 at σ_G² = 0" expectation holds only up to that floor.
  - (d) S5 at N = 64 stays at 6.6–6.9% (80,000 and 320,000 forward simulations; independent of the template amplitude), so it is the control's one known failure; the second-order-template explanation is not supported (INFERRED alternative in notebook 06). N = 128 passes (1.9–2.2%).
  - (e) Power-check cells: Gaussian N = 64, covariance change under the alternative, same C used. Inclusion at 3σ: 1,393 of 1,400 (4σ: 1,144); the method ranking is unchanged in every subset.
  - Gaussian N = 128 PS: over-coverage is real and reproducible for the ensemble (HPD68 0.705–0.717), patience-40 retraining does not change it; accepted as a documented conservative baseline.
- **DP2 (end of week 2).** DECIDED (above). Original rule: If the error on the Gaussian field exceeds 0.5 while the exact-likelihood control passes, the cause is amortization. Diagnose summary insufficiency (compare against the sufficient PS) and posterior approximation (compare seeds and an ensemble) before going to the CNN.

---

## Week 3

### M5: WP2 CNN stage (days 11–13)

Status (27 Dec 2026): done; stopped at the end of M5 with the tables in notebook 08. **MPS-versus-CPU check failed the plan criteria** (mean shift 0.30 σ_post, HPD68 differs by 0.044), so the three seeds were trained on CPU (≈ 86 min each, 3 in parallel); the same seeds on MPS (≈ 7.6 min each) are supplementary. The failure measures model-to-model variability: same seed on the two devices differs by 0.43–0.52 σ_post, different seeds on one device by 0.52–0.66 σ_post. The CNN posteriors are conservative (HPD68 0.72–0.76; 3-seed mixture 0.865), so the M3 ensemble criteria are **not met**. **DP1 conditional does not fire** (largest γ² 0.25 over S1–S5 and N = 64…512; extrapolation beyond the 64² training area for N > 64). WP2 on the CNN summary: paired errors 1–4% (direct, Fisher, map (b)), map (a) fails (0.5), no first-order failures to test flag v2 on, unpaired K = 5 sits 1.4–2.0× above the floor.

- [x] `nets.py`: a small CNN compressor (as in `reference/bench_cnn.py`, with a 16-dim output) feeding the NPE flow. The training script supports `--device`.
- [x] **MPS-versus-CPU calibration check first.** Train seed 0 at a reduced budget (5×10⁵ passes) on both CPU and MPS. Pass if:
  - the posterior means on 200 test maps agree within 0.1 posterior s.d.;
  - 68% and 95% coverage differ by ≤ 0.03.
  
  If it fails, run the CNN stage on CPU.
- [x] Train on lognormal 64² maps, 5×10⁴ maps × about 50 epochs ≈ 2.5×10⁶ passes, with 3 seeds.
  - Compute on your machine: ≈ 5.6 min per run on MPS (≈ 93 min on CPU), so 3 seeds take ≈ 0.3 h on MPS (≈ 4.6 h on CPU).
  - MPS was measured on the CNN step with synthetic data only. Data generation and flow training add time, so budget 2× until it has been measured.
  - Store the training maps as a float32 memmap (≈ 0.8 GB), or generate them on the fly.
- [ ] Optional, now affordable on MPS: repeat at 128² (≈ 24 min per run on MPS), to test area dependence with learned summaries.
- [x] Run influence maps and baselines as in M4 (about 1 CPU-h).
- [x] **DP1 conditional:** γ² for the CNN summary on lognormal fields, S1–S5, at all N. If any cell reaches ≥ 280, re-open M2b with that summary and tell the user.
- [x] Extend `notebooks/05_wp2_influence`, or add `05b_wp2_cnn`.
- **Acceptance:** CNN posteriors pass coverage; results tables are saved.

### m5-fix (28 Dec 2026; branch `m5-fix`, merged; tag `m5`; CLAUDE.md §3f)

- [x] F1 artifact confirmed (mean(ln x) = −σ²(θ)/2, s.d. 3e-8). [x] F2 per-map normalization of every lognormal map, with a test. [x] F3: pre-registered criterion **not met** (ln A posterior s.d. −23% PS, −38% ℓ1; several M4 median errors outside the committed intervals); the rerun of the lognormal cells of M4/M4b **waits for the user**. [x] F4: M5 rerun on normalized maps (3 MPS seeds + 1 CPU seed). [x] F5: raw-variable estimator (a) does not lower the (a)-(b) floor (0.168 against 0.155).
- [x] **D1 (decided 28 Dec 2026): rerun the lognormal cells on normalized maps; done** (12 NPEs, M4/M4b lognormal cells, non-Gaussianity scan, WP1 grids, Monte Carlo null, power check; about 40 min wall, 4 processes). Outcome and the old-versus-new numbers: CLAUDE.md §3f. The WP2 paired/unpaired headline holds; DP1 unchanged; H1 ratio maximum 3.57; the (a)-under-non-Gaussianity curve shrinks by 2–10×.
- [x] **D2/D3 recorded** (CLAUDE.md §3f): CNN coverage accepted as a conservative property (per-seed posteriors); MPS primary; the CNN comparative clause is not met; the whitened map difference (0.29–0.37 for the CNN) is the headline metric.
- [x] M5 closed: tests pass, merged into `main` with `--no-ff`, tagged `m5`.

### M6: WP3 regime diagnosis, analytic grid (days 13–15)

- [x] `regimes.py`: the location-model generator; the exact p-values; classifiers C1 (two checks), C2 (two checks plus influence feature) and C3 (gradient boosting on labelled simulations, as an upper reference); routing remedies (prior widening τ→3τ, a contamination-model posterior, no change).
- [x] Test: reproduce the pilot confusion matrices (balanced accuracy 0.70 and 0.87 ± 0.02 with seed 7).
- [x] `scripts/run_wp3.py`: severity grid ε ∈ {0.01, 0.02, 0.05, 0.1, 0.2} × μ offset {2, 3, 4, 6}τ × y-shift {1, 2, 3, 5}/√n × n ∈ {25, 100, 400}, plus mixtures; 4,000 datasets per cell. About 10–20 s of CPU, so it may run inline.
- [x] `notebooks/09_wp3_location_model` (06 is taken by the M4b notebook): confusion matrices across the grid, a detectability map, routing against always-on remedies.
- **M6 status (28 Dec 2026, branch `m6-wp3`): built and run; stopped at DP3** (evidence in notebook 09, tables `results/summary/m6_*.csv`; rule pre-registered in CLAUDE.md §3h). Pooled C2 balanced accuracy over the 108 detectable scenarios 0.846 [0.832, 0.859]: the accuracy rule does not fire; routing by C2 does not beat always-robust (mean |error| +0.098 [0.065, 0.135], coverage error tie). The branch is the user's decision.
- **DP3 outcome (28 Dec 2026; CLAUDE.md §3i).** The rule does not fire (C2 0.846 [0.832, 0.859] ≥ 0.8); the user chose Continue to M7. H3 classification clause met pooled but heterogeneous (62% of detectable scenarios ≥ 0.8; per-class intervals are the scenario bootstrap). The influence feature is untestable in the location model (b̂ is a function of s²) and is to be tested in M7 with paired-template b̂. Routing clause falsified for C1/C2 (worse than always-robust by 0.098 [0.065, 0.135]; coverage tie; D1 misroutes +0.130, D2 widening −0.026); C3 beats always-robust at an A1 recall of 0.803.
- **DP3 (end of week 3).** Ask the user. If C2's balanced accuracy is below 0.8 in the detectable cells, WP3 becomes a characterization note recommending the best always-on remedy.

---

## Week 4

### M7: WP3 on field testbeds, and held-out evaluation (days 16–18)

- [ ] Apply C1, C2 and routing to the field testbeds using the field summaries and the M4/M5 influence maps.
- [ ] Always-on baselines: domain alignment of summaries (an MMD penalty between simulated and observed summary batches, written in torch), prior widening, and oracle routing. A robust-NPE baseline is optional, only if time allows.
- [ ] **Uses held-out:** load `configs/heldout.yaml` for the first time and re-run the H1, H2 and H3 evaluations on it, unchanged.
- [ ] `notebooks/07_wp3_fields_and_heldout`.

### M8: Decisions and write-up (days 19–20)

- [ ] `scripts/make_summary.py` collects the pass/fail tables into `results/summary/*.csv` (these are committed).
- [ ] `notebooks/08_decisions`: one table per hypothesis (statistic, interval, threshold, verdict), what failed and why, and the recommended next step. Label each claim SOURCED, INFERRED or SPECULATIVE.
- [ ] Three short technical notes (Markdown, about 2 pages each) in `reports/`, one per work package, with figures exported from the notebooks.

---

## Total compute (your machine, re-scaled from the M0 benchmark)

| Item | Linux 4-vCPU plan | Apple M5 |
|---|---|---|
| NPE training, each | ≈ 8 min | ≈ 5.4 min |
| M3: 24 summary-NPE trainings | ≈ 3.2 h | ≈ 2.2 h estimated; measured ≈ 1.0 CPU-h (18 min wall, 4 parallel jobs) |
| CNN training, each (2.5×10⁶ passes) | ≈ 49 min | ≈ 93 min CPU, or ≈ 5.6 min MPS |
| M5: 3 CNN seeds | ≈ 2.5 h | ≈ 4.6 h CPU, or ≈ 0.3 h MPS |
| M4 influence maps | ≈ 2 h | ≈ 1.3 h |
| M5 influence maps | ≈ 1 h | ≈ 0.7 h |
| Everything, including slack | ≈ 16 h | ≈ 18 h CPU-only, or ≈ 7 h with the CNN on MPS |

**Local plan:** ≈ 7 h of compute in total, with the CNN on MPS. Long runs (M3, M4, M5) are launched as background scripts, for example overnight, with logs in each run directory.

**Optional lab workstation** (see CLAUDE.md §8; not used in this phase, kept for reference). These figures are SPECULATIVE until `scripts/bench.py` runs there. They assume about 8 parallel jobs × 4 threads, each running near the speed of the 4-vCPU baseline:
- M3 trainings: ≈ 25–30 min instead of ≈ 2.2 h.
- M4 + M5 influence maps: ≈ 15–20 min.
- The WP1 grid: minutes.
- CNN training: no faster than MPS on the Mac, so keep it on the Mac.

It is not needed for the one-month plan, but it makes seed and held-out sweeps cheap and enables the 128²/256² area tests.

Not re-scaled: field simulation, summaries and the WP3 grid (numpy work that M0 did not benchmark). Measure them during M2 and update this table. Memory stays under 4 GB, and storage under 5 GB.

## Risks to watch during development

- **NPE miscalibration.** Use ensembles and more training; on Gaussian testbeds, fall back to the exact likelihood.
- **Finite-difference noise in J.** Use common random numbers, and check the step size h by halving it.
- **Hartlap or covariance noise in γ².** Use at least 10× more simulations than the dimension d.
- **Scooping of the amortized influence-map idea.** Emphasize the K ≤ 5 budget, the scale decomposition and the links to WP1 and WP3.
