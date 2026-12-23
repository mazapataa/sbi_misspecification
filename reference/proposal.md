# Detectable and absorbed misspecification in amortized simulation-based inference

Dec 21, 2026 · @Miguel A · Draft proposal, one-month toy-model phase

## 1. Motivation

Simulation-based inference (SBI) with neural density estimators now underpins field-level and higher-order analyses of cosmological surveys \[Cranmer et al. 2020†; Thomsen et al. 2025\]. Its weak point is simulator fidelity. When the simulator that generated the training set differs from the process that generated the data, amortized posteriors can be confidently wrong. Two research lines address this, largely separately.

- **Detection** asks whether an observation lies outside the simulator’s predictive distribution \[Schmitt et al. 2024; Anau Montel et al. 2024; Akhmetzhanova et al. 2025; Diao et al. 2025\].
- **Correction** modifies the inference so that it tolerates the discrepancy \[Ward et al. 2022; Huang et al. 2023; Kelly et al. 2025, 2026; O’Callaghan et al. 2025; Ruhlmann et al. 2025\].

Cosmological studies show both concerns in practice. Models trained on one hydrodynamic code degrade on another \[Jo et al. 2025\]. Field-level comparisons of N-body codes need smoothing before posteriors agree \[Bayer et al. 2025\]. Biases from unmodeled baryonic feedback grow with survey area \[Tersenov et al. 2026\].

A pilot analysis in this project suggests why detection alone cannot carry the load. To first order, a simulator discrepancy splits into two parts.

- An **absorbed** part lies along directions the model parameters can mimic. It shifts the posterior while leaving the fit acceptable.
- A **detectable** part is orthogonal to those directions. It raises goodness-of-fit statistics but barely moves the parameters.

In a Gaussian-field toy model with baryon-like small-scale suppression, the detectability ratio fell two to four orders of magnitude short of what a goodness-of-fit test needs to flag a 0.3σ bias (Section 2), and this ratio does not depend on survey area. Protection against the absorbed part therefore needs information the data do not contain: templates of plausible discrepancies, and a fast way to propagate them through an amortized posterior.

This proposal makes the split between absorbed and detectable parts the organizing principle of a thesis on SBI methodology. It responds to a mock committee review that asked for a demonstrated advantage over existing tools, baselines matched on information, falsifiable criteria tied to an explicit requirement, and work packages that do not all depend on one another.

**Scope.** For the first month, all experiments use cheap toy models that reproduce the data structure of cosmological observables: pixelized fields, power spectra, higher-order statistics, catalogs and multi-channel data. Realistic physical simulations are deliberately out of scope.

## 2. Mathematical formulation

**Data and simulators.** Let x ∈ ℝ^{N×N×C} be a pixelized field with C channels, standing in for tomographic bins or tracers. A family of simulators P\_θ^{(j)}, j = 0, …, J, shares the parameters θ ∈ ℝ^p. Simulator j = 0 is used for training. The observation x\_obs is drawn from an unknown process P\*, which we emulate by a held-out simulator. A summary s = T(x) ∈ ℝ^d may be fixed (a binned power spectrum, peak counts, a wavelet ℓ₁ norm) or learned (a convolutional network). An amortized posterior q\_φ(θ | s) is trained on pairs from P\_θ^{(0)} and the prior π.

**Target quantity.** Under misspecification the posterior concentrates near a pseudo-true value θ† that depends on the divergence implied by the estimator \[Frazier et al. 2020†; Kelly et al. 2025\]. The quantity a survey needs is the standardized bias of the reported posterior mean, for each parameter k:

b\_k = (E\_{x∼P\*}\[ E\_q(θ\_k | T(x)) \] − θ\_{0,k}) / σ\_k.

Here θ₀ is the parameter value of the generating process, and σ\_k is the posterior standard deviation of parameter k.

**Decomposition.** Let μ(θ) = E\_{P\_θ^{(0)}}\[s\], C be the summary covariance, J = ∂μ/∂θ, and Δ = E\_{P\*}\[s\] − μ(θ₀) the mean discrepancy. Define the projector Π = (JᵀC⁻¹J)⁻¹JᵀC⁻¹. To first order:

- the absorbed shift is θ† − θ₀ ≈ ΠΔ;
- the detectable residual Δ\_⊥ = (I − JΠ)Δ sets the noncentrality λ = n·Δ\_⊥ᵀ C⁻¹ Δ\_⊥ of a goodness-of-fit test, where n counts independent modes or patches.

Both the squared bias and λ scale linearly with n, so the detectability ratio γ² = λ/b² does not depend on survey area for Gaussian summaries. A detection-based rule can keep |b| below a tolerance b\_tol at power β only if γ² ≥ λ\_β/b\_tol², where λ\_β is the noncentrality giving power β. For 18 degrees of freedom, α = 0.05, β = 0.5 and b\_tol = 0.3, this gives γ² ≥ 130.

In the pilot, five smooth suppression profiles gave γ² between 0.02 and 0.97. A goodness-of-fit scale-cut rule left bias above 0.3σ in 82% to 90% of realizations at every area tested.

**Influence maps.** For a template Δ\_j, for example the mean difference between simulators j and 0 at a reference parameter, the first-order bias is b̂\_j = I·Δ\_j. The influence map I = ∂E\_q\[θ | s\]/∂s can be estimated from forward simulations at posterior samples. Under a Gaussian likelihood it equals a posterior covariance between θ and the whitened simulator output \[Yantovski-Barth et al. 2026, Sec. 2\]. The pilot also showed that propagating the *fit residual* instead of a template returns zero to first order: the residual is orthogonal to J by construction. This rules out purely data-driven bias prediction for the absorbed part.

## 3. State of the art and the gap

**Detectors.** Detectors for amortized inference include summary-space maximum mean discrepancy scores \[Schmitt et al. 2024\], local and global model checks \[Anau Montel et al. 2024\], scale-conditioned normalizing flows \[Akhmetzhanova et al. 2025\], flow-based modeling-bias detectors on lensing maps \[Diao et al. 2025\] and probability-mass tests \[Lemos et al. 2024†\]. No out-of-distribution (OOD) detector can be universal \[Fang et al. 2022†\], and Akhmetzhanova et al. report only an overall positive association between detection scores and bias.

**Robust methods.** These include robust NPE with an explicit error model \[Ward et al. 2022\], learned robust summaries \[Huang et al. 2023\], preconditioned robust NPE \[Kelly et al. 2026\], learned error models \[O’Callaghan et al. 2025\], flow-matching calibration \[Ruhlmann et al. 2025\], generalized Bayesian updating \[Bissiri et al. 2016†\] and domain adaptation, which a systematic study found to help only under some shifts \[Elsemüller et al. 2025\].

**Analysis choices in cosmology.** Scale cuts and smoothing scales are still set by hand, either from simulated bias against labeled truth \[Tersenov et al. 2026\] or by heuristics \[Bayer et al. 2025; Pierre et al. 2026\]. Posterior-predictive internal-consistency tests are established practice \[Doux et al. 2021†\].

**Bias propagation.** First-order propagation of a known systematic is standard through the Fisher formalism \[Amara & Réfrégier 2008†\] and its inversion \[Sersante et al. 2026†\]. Empirical influence functions have been applied to amortized estimators under contamination \[Wu et al. 2024†\]. Sample-based influence maps for misspecified simulators were introduced for an explicit Gaussian likelihood \[Yantovski-Barth et al. 2026\]. Robust prior classes and prior–data conflict checks exist for amortized SBI \[Wang et al. 2025†; Evans & Moshonov 2006†\].

**The gap.** Missing is a quantitative account, for field-level amortized SBI, of which discrepancies can be detected at all and how large the undetectable remainder is. Also missing is a validated way to budget that remainder when the alternative simulator is too expensive to run across parameter space. Both are needed before detection or correction can be trusted in a survey.

## 4. Research question and hypotheses

**Research question.** For amortized SBI on field-like data, how much misspecification-induced bias is detectable from the data, and how accurately can the remainder be predicted from a small budget of paired runs of an alternative simulator through amortized influence maps?

**H1 (geometry).** For Gaussian fields with power-spectrum summaries, γ² for smooth baryon-like discrepancies stays below 130 at every area. For lognormal fields, at least one higher-order or learned summary raises γ² by a factor of ten or more over the power spectrum. *Falsified if* no summary achieves the tenfold increase, or if γ² for the power spectrum on lognormal fields changes by more than a factor of two across areas.

**H2 (budgeted influence).** With K ≤ 5 paired runs of the alternative simulator at a reference parameter, amortized influence maps predict the realized bias within 25% for 0.1 ≤ |b| ≤ 1. They do so more accurately than (a) passing the same K runs directly through the posterior and (b) the Fisher formula applied to the same template, whenever the summary is learned or non-Gaussian. *Falsified if* the median relative error exceeds 50%, or if either baseline matches it within bootstrap uncertainty.

The 25% tolerance follows from the requirement: certifying a 0.3σ bias tolerance \[Thomsen et al. 2025\] to within 0.1σ requires a relative error below one third.

**H3 (diagnosis).** Three features can classify an observation as well specified, prior-misspecified, absorbed-misspecified, or detectable but harmless, with balanced accuracy of at least 0.8 wherever the regimes are detectable at 50% power. The features are a prior-predictive check, a posterior-predictive check, and the influence-projected bias of the detected discrepancy direction. Routing each regime to its matching remedy reduces both bias and coverage error relative to the best single always-on remedy. *Falsified if* any class recall has a confidence interval that includes chance (1/4), or if routing does not beat the best single remedy.

## 5. Methods

**Toy testbeds.** Each mimics a data structure common across the references and is cheap enough to simulate millions of times.

1. **Gaussian random fields.** Periodic fields with a broken power-law spectrum. The binned power spectrum has an exact gamma likelihood, which provides analytic pseudo-true values, Fisher matrices and noncentralities.
2. **Lognormal fields.** Obtained by exponentiating the Gaussian fields \[Coles & Jones 1991†\]. They mimic the non-Gaussian convergence and density maps used in higher-order lensing statistics.
3. **Poisson catalogs.** Sampled from the lognormal fields, standing in for galaxy and halo catalogs.
4. **Multi-channel extension.** Two to four correlated channels, standing in for tomography.
5. **Gaussian location model with a nuisance channel.** Every check has an exact null distribution.

**Discrepancy families.** These are the surrogate simulators:

- smooth small-scale suppression (baryon-like feedback)
- a localized spectral bump
- a pixel or resolution window
- misspecified noise level
- sparse localized artifacts
- prior shifts

One family is pre-registered as held out and never used during development. This addresses the circularity of testing on related simulators.

**Summaries and estimators.** Summaries are the binned power spectrum, peak counts, a multiscale wavelet ℓ₁ norm, and a small convolutional network. The estimator is neural posterior estimation with masked autoregressive or spline flows, using three seeds per configuration.

**Matched-information baselines.**

- For H2, every method receives the same K paired runs: the direct posterior evaluation, the Fisher formula, and the influence map. Ground truth comes from unlimited simulation.
- For H3: always-on prior widening, always-on domain alignment of summaries \[Huang et al. 2023; Elsemüller et al. 2025\], always-on robust NPE \[Ward et al. 2022\], and oracle routing.

## 6. Validation

- Ground truth is analytic for the Gaussian testbeds, and from brute-force simulation (200 noise realizations per case) otherwise.
- Calibration of every trained posterior is checked by simulation-based calibration \[Talts et al. 2018†\] and TARP coverage \[Lemos et al. 2023†\] on 1,000 held-out simulations. The Monte Carlo standard error of coverage at the 68% level is then about 0.015.
- Positive control: the exact-likelihood influence map must reproduce the Fisher bias within 5%.
- Negative control: the well-specified case must give |b̂| ≤ 0.05.
- Expected-failure control: a pure parameter-degenerate tilt is reported separately, because it is undetectable by construction.
- All comparisons use paired bootstrap intervals over cases.

## 7. Compute estimates

Timings are measured on a 4-vCPU x86 machine with 15 GB RAM. NPE throughput was about 2.1×10⁴ sample-passes per second. A 66k-parameter CNN trained at 850 maps per second at 64², which corresponds to about 9×10¹⁰ FLOP/s given 1.05×10⁸ training FLOPs per map. The GPU figures assume an effective 10 TFLOP/s and are unverified.

| Item | Arithmetic | CPU time | GPU time | Storage |
| --- | --- | --- | --- | --- |
| Field simulation, 1.6×10⁶ maps at 64² | ≈ 6×10⁵ FLOPs per map | minutes | — | summaries only, < 1 GB |
| Higher-order summaries | ≈ 3×10⁶ FLOPs per map | ≈ 2 min | — | included above |
| 36 summary-NPE trainings | 5×10⁴ sims, early stopping, ≈ 8 min each | ≈ 5 h | — | MBs |
| 6 CNN trainings at 64² | 2.5×10⁶ passes × 1.05×10⁸ FLOPs | ≈ 5 h | ≈ 3 min | 1.6 GB of training maps |
| Influence maps, H2 | 70,000 observations × 512 forward runs | ≈ 2 h | ≈ 5 min | ≈ 10 MB |
| H3 grid and its NPEs | 7.7×10⁸ Gaussian draws; 12 trainings | ≈ 2 h | — | MBs |

The total is about 16 CPU-hours, under 4 GB of memory and under 5 GB of storage. A laptop run overnight is sufficient. A GPU shortens the CNN stage but is not required. The software (Python 3.13, numpy 2.5.5, scipy 1.18.1, torch 2.16.0, sbi 0.28.1, zuko 1.6.0, pqm 0.6.3, scikit-learn 1.10.0) was installed together and passed a smoke test on Linux. It has not yet been tested on macOS.

## 8. Work packages and decision points

**WP1, the geometry of misspecification in field-level SBI (paper 1; tests H1).** Compute γ² analytically for Gaussian fields, then by simulation for lognormal fields, catalogs and every summary type, across three areas. If H1’s second clause holds, test a label-free scale-selection rule that uses the best summary against an oracle cut. *Decision point (end of week 1).* If every γ² is below 130, drop detection-based analysis choice. Paper 1 then becomes the geometric account with the γ² criterion as a practical diagnostic, and WP3 concentrates on diagnosis rather than protection.

**WP2, budgeted bias propagation with amortized influence maps (paper 2; tests H2).** Train summary NPEs and the CNN NPE. Compare influence-map estimators (sample covariance, and finite-difference Jacobian) with the matched-information baselines at K ∈ {1, 5, 25}. Decompose predicted bias by scale band and by channel. *Decision point (end of week 2).* If the error on Gaussian fields exceeds 50% where the exact-likelihood control succeeds, the cause is amortization. Diagnose it, through summary insufficiency and posterior approximation, before moving to lognormal fields and CNNs.

**WP3, diagnosing and routing misspecification regimes (paper 3; tests H3).** Run the severity grid on the Gaussian location model, then on the field testbeds with the field summaries, and evaluate routing against the always-on remedies. *Decision point (end of week 3).* If balanced accuracy is below 0.8, report the confusion structure and recommend the best always-on remedy among those tested.

WP1 and WP3 do not depend on WP2 succeeding. WP3 can use the analytic influence of the Gaussian testbeds if amortized influence maps fail.

## 9. Risks and fallbacks

| Risk | Likelihood | Fallback |
| --- | --- | --- |
| The amortized extension of influence maps is published elsewhere first | Medium | Emphasize the budgeted regime (K ≤ 5), the scale and channel decomposition, and the link to WP1 and WP3, which no current paper covers |
| γ² is small for every summary | Medium | WP1 is published as a negative result, with the criterion as a diagnostic |
| Amortized posteriors are miscalibrated | Low to medium | Ensembles, longer training, and the exact likelihood on Gaussian testbeds |
| Toy results do not transfer to realistic simulations | Accepted for this phase | Transfer is the subject of the next phase, on public suites |
| Software instability | Low | Pinned, smoke-tested environment |

## 10. Timeline (four weeks)

- **Week 1.** Build the testbed library and discrepancy families, and pre-register the held-out family. Run WP1 analytically and by simulation. Decision point 1.
- **Week 2.** Train the WP2 summary NPEs, run influence estimators and baselines on Gaussian then lognormal fields. Decision point 2.
- **Week 3.** Run the WP2 CNN stage and the WP3 analytic grid. Decision point 3.
- **Week 4.** Run WP3 on the field testbeds, evaluate routing, and write three short technical notes, each with its figures and an outline of the corresponding paper.

One month gives pilot-level answers to all three hypotheses, not three finished papers. Its purpose is to decide which papers to write.

## References

† Read as abstract or record only; all identifiers were resolved against arXiv or Crossref.

- Akhmetzhanova, A., et al. 2025, Mach. Learn.: Sci. Technol., [doi:10.1088/2632-2153/ae107d](https://doi.org/10.1088/2632-2153/ae107d)
- Amara, A., & Réfrégier, A. 2008, MNRAS, [doi:10.1111/j.1365-2966.2008.13880.x](https://doi.org/10.1111/j.1365-2966.2008.13880.x) †
- Anau Montel, N., et al. 2024, [arXiv:2412.15100](https://arxiv.org/abs/2412.15100)
- Bayer, A. E., et al. 2025, ApJ, [doi:10.3847/1538-4357/adef4e](https://doi.org/10.3847/1538-4357/adef4e)
- Bissiri, P. G., Holmes, C. C., & Walker, S. G. 2016, JRSS-B, [doi:10.1111/rssb.12158](https://doi.org/10.1111/rssb.12158) †
- Coles, P., & Jones, B. 1991, MNRAS, [doi:10.1093/mnras/248.1.1](https://doi.org/10.1093/mnras/248.1.1) †
- Cranmer, K., Brehmer, J., & Louppe, G. 2020, PNAS, [doi:10.1073/pnas.1912789117](https://doi.org/10.1073/pnas.1912789117) †
- Diao, K., et al. 2025, JCAP, [doi:10.1088/1475-7516/2025/08/004](https://doi.org/10.1088/1475-7516/2025/08/004)
- Doux, C., et al. 2021, MNRAS, [doi:10.1093/mnras/stab526](https://doi.org/10.1093/mnras/stab526) †
- Elsemüller, L., et al. 2025, [arXiv:2502.04949](https://arxiv.org/abs/2502.04949)
- Evans, M., & Moshonov, H. 2006, Bayesian Analysis, [doi:10.1214/06-BA129](https://doi.org/10.1214/06-BA129) †
- Fang, Z., et al. 2022, [arXiv:2210.14707](https://arxiv.org/abs/2210.14707) †
- Frazier, D. T., Robert, C. P., & Rousseau, J. 2020, JRSS-B, [doi:10.1111/rssb.12356](https://doi.org/10.1111/rssb.12356) †
- Huang, D., et al. 2023, [arXiv:2305.15871](https://arxiv.org/abs/2305.15871)
- Jo, Y., et al. 2025, ApJ, [doi:10.3847/1538-4357/adec78](https://doi.org/10.3847/1538-4357/adec78)
- Kelly, R. P., et al. 2025, [arXiv:2503.12315](https://arxiv.org/abs/2503.12315)
- Kelly, R. P., et al. 2026, [arXiv:2602.18004](https://arxiv.org/abs/2602.18004)
- Lemos, P., et al. 2023, [arXiv:2302.03026](https://arxiv.org/abs/2302.03026) †
- Lemos, P., et al. 2024, [arXiv:2402.04355](https://arxiv.org/abs/2402.04355) †
- O’Callaghan, M., Mandel, K. S., & Gilmore, G. 2025, [arXiv:2509.05724](https://arxiv.org/abs/2509.05724)
- Pierre, S., et al. 2026, PRD, [doi:10.1103/gypc-sqnx](https://doi.org/10.1103/gypc-sqnx)
- Ruhlmann, P.-L., et al. 2025, [arXiv:2509.23385](https://arxiv.org/abs/2509.23385)
- Schmitt, M., Bürkner, P.-C., Köthe, U., & Radev, S. T. 2024, [arXiv:2406.03154](https://arxiv.org/abs/2406.03154)
- Sersante, B., Georgiou, C., & Chisari, N. E. 2026, [arXiv:2604.15797](https://arxiv.org/abs/2604.15797) †
- Talts, S., et al. 2018, [arXiv:1804.06788](https://arxiv.org/abs/1804.06788) †
- Tersenov, A., Guerrini, S., Starck, J.-L., & Kilbinger, M. 2026, [arXiv:2609.09131](https://arxiv.org/abs/2609.09131)
- Thomsen, A., et al. 2025, [arXiv:2511.04681](https://arxiv.org/abs/2511.04681)
- Wang, Y., Evans, M., & Nott, D. J. 2025, [arXiv:2504.09475](https://arxiv.org/abs/2504.09475) †
- Ward, D., et al. 2022, [arXiv:2210.06564](https://arxiv.org/abs/2210.06564)
- Wu, Y., Radev, S. T., & Tuerlinckx, F. 2024, [arXiv:2412.20586](https://arxiv.org/abs/2412.20586) †
- Yantovski-Barth, M. J., et al. 2026, [arXiv:2611.33282](https://arxiv.org/abs/2611.33282)

## Not cited: still unverified

- Gretton et al. 2012 (the MMD two-sample test). Not resolved to an identifier, so I avoided citing it.
- Gelman et al. 1996 (posterior predictive checks). Not resolved.
- The software stack has not been tested on macOS or with CUDA.
- The GPU throughput figure is assumed.

## Evidence status of key claims

| Claim | Status |
| --- | --- |
| γ² does not depend on area for Gaussian summaries | Inferred, and confirmed in the pilot (0.0285 at L = 250 against 0.0268 at L = 2000) |
| γ² = 0.02–0.97 for five baryon-like profiles; the goodness-of-fit rule fails in 82–90% of realizations | Pilot computation on a two-parameter toy model; not yet tested with nuisance parameters |
| Propagating the fit residual gives zero first-order bias | Inferred, and confirmed in the pilot |
| The influence map equals a posterior covariance under a Gaussian likelihood | Sourced: Yantovski-Barth et al. 2026, Sec. 2 |
| The 0.3σ tolerance | Sourced: Thomsen et al. 2025 (an analysis design paper, not a real-data result) |
| Thresholds of 0.8 balanced accuracy and a factor of ten in γ² | Design choices, not derived from a requirement |
| Compute times | Measured on CPU; GPU figures assumed |
