# Ten key readings, in suggested reading order

All ten were resolved against arXiv or Crossref in this project's reference check (Dec 2026). "Read in full" means I read the full text during the audit. "Abstract only" means I have not checked its contents beyond the abstract, so the "why read it" note for it is about its role, not about specific results.

| # | Reference | Why read it for this project | What to focus on | My read status |
|---|---|---|---|---|
| 1 | Cranmer, Brehmer & Louppe 2020, "The frontier of simulation-based inference", PNAS, [doi:10.1073/pnas.1912789117](https://doi.org/10.1073/pnas.1912789117) | A shared vocabulary for SBI: NPE, NLE, NRE, amortization, summaries | The taxonomy of methods and the discussion of where SBI can fail | Abstract only |
| 2 | Frazier, Robert & Rousseau 2020, "Model misspecification in approximate Bayesian computation: consequences and diagnostics", JRSS-B, [doi:10.1111/rssb.12356](https://doi.org/10.1111/rssb.12356) | The theory behind the pseudo-true value θ† and why misspecified posteriors concentrate on it | Definitions of the pseudo-true value; proposed diagnostics | Abstract only |
| 3 | Kelly, Warne, Frazier, Nott, Gutmann & Drovandi 2025, "Simulation-based Bayesian inference under model misspecification", [arXiv:2503.12315](https://arxiv.org/abs/2503.12315) | A review of the field, and a map of where WP1–WP3 sit | Its taxonomy of robust methods; the MA(1) example where the pseudo-true value differs from the generating value; its list of open theoretical and benchmark gaps | Read in full |
| 4 | Schmitt, Bürkner, Köthe & Radev 2024, "Detecting model misspecification in amortized Bayesian inference with neural networks: an extended investigation", [arXiv:2406.03154](https://arxiv.org/abs/2406.03154) | The reference detector for amortized inference; the detection baseline in WP1 and WP3 | Its taxonomy of misspecification types; the unsupervised summary-space MMD score and how it is calibrated | Read in full |
| 5 | Ward, Cannon, Beaumont, Fasiolo & Schmon 2022, "Robust neural posterior estimation and statistical model criticism", [arXiv:2210.06564](https://arxiv.org/abs/2210.06564) | The canonical correction method (RNPE) and its link to model criticism; a WP3 baseline | The spike-and-slab error model on summaries, and how its posterior flags misspecified summaries | Read in full |
| 6 | Amara & Réfrégier 2008, "Systematic bias in cosmic shear: extending the Fisher matrix", MNRAS, [doi:10.1111/j.1365-2966.2008.13880.x](https://doi.org/10.1111/j.1365-2966.2008.13880.x) | The classical first-order bias formula b_lin = F⁻¹JᵀC⁻¹Δ, which WP2 generalizes and uses as a baseline | The derivation of the bias formula and where it breaks down | Abstract only |
| 7 | Yantovski-Barth, Zhang, Smyth, Amvrosiadis et al. 2026, "When precision exceeds fidelity: systematic error quantification for inference with misspecified simulators", [arXiv:2611.33282](https://arxiv.org/abs/2611.33282) | The closest prior work to WP2, and the scooping risk | Sec. 2 (influence map = posterior covariance under a Gaussian likelihood; the variance-consistency diagnostic); the Discussion (first-order and modular limits; the "amortized posteriors" remark) | Read in full |
| 8 | Evans & Moshonov 2006, "Checking for prior-data conflict", Bayesian Analysis, [doi:10.1214/06-BA129](https://doi.org/10.1214/06-BA129) | The basis for separating prior misspecification from model misspecification in WP3 | How a prior-predictive check on a minimal sufficient statistic is built and calibrated | Abstract only |
| 9 | Tersenov, Guerrini, Starck & Kilbinger 2026, "Mitigating baryonic effects in weak lensing with higher-order statistics", [arXiv:2609.09131](https://arxiv.org/abs/2609.09131) | The cosmology case the toy models imitate: unmodelled baryons, higher-order statistics, bias that grows with area, scale cuts chosen from labelled bias | Bias against footprint area (0.4σ → 3.5σ → >6σ); how scale cuts are chosen; the comparison of power spectrum, peaks and ℓ1-norm | Read in full |
| 10 | Talts, Betancourt, Simpson, Vehtari & Gelman 2018, "Validating Bayesian inference algorithms with simulation-based calibration", [arXiv:1804.06788](https://arxiv.org/abs/1804.06788) | The validation tool used in M3 for every trained posterior | The rank statistic, and how to read SBC histograms | Abstract only |

## If you have time (also verified)

- Akhmetzhanova, Cuesta-Lazaro & Mishra-Sharma 2025, scale-dependent normalizing flows for detecting misspecification in cosmology, [doi:10.1088/2632-2153/ae107d](https://doi.org/10.1088/2632-2153/ae107d). Read in full.
- Elsemüller et al. 2025, whether unsupervised domain adaptation improves amortized inference, [arXiv:2502.04949](https://arxiv.org/abs/2502.04949). Read in full. It is the source of the domain-alignment baseline.
- Bayer et al. 2025, field-level comparison of N-body codes with PQMass against smoothing scale, [doi:10.3847/1538-4357/adef4e](https://doi.org/10.3847/1538-4357/adef4e). Read in full.
- Lemos et al. 2023, TARP coverage test, [arXiv:2302.03026](https://arxiv.org/abs/2302.03026). Abstract only.
- Coles & Jones 1991, the lognormal model for the cosmological mass distribution, [doi:10.1093/mnras/248.1.1](https://doi.org/10.1093/mnras/248.1.1). Abstract only. It is the basis for the lognormal testbed.
- Wang, Evans & Nott 2025, robust Bayesian methods with amortized SBI (prior classes), [arXiv:2504.09475](https://arxiv.org/abs/2504.09475). Abstract only. Read it before WP3, because it may already cover part of WP3.

## Still unverified (do not cite yet)

- Gretton et al. 2012 (the MMD two-sample test)
- Gelman, Meng & Stern 1996 (posterior predictive checks)

Neither was resolved to an identifier in the reference check.
