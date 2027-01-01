# 8. Viability and scale-up

This section is the brief's text (M8 P6), formatted, with citations and source pointers added. No claims were added beyond the brief.

**Labels.** The brief's labels are kept. Editorial notes in square brackets are not claims:
- **[NOTE: …]** points to a verified source that bears on a statement.
- **[UNVERIFIED: …]** marks a factual statement that no verified source supports.

**Citations.** Keys are those of `report/references_verified.csv`. External-dataset facts were checked on 31 Dec 2026 against:
- the Crossref abstract of `villaescusanavarro2021` (doi:10.3847/1538-4357/abf7ba);
- the arXiv abstract pages of `villaescusanavarro2022` (arXiv:2109.10915), `villaescusanavarro2021robust` (arXiv:2109.10360), `schneider2015` (arXiv:1510.06034) and the Crossref abstract of `pranjal2025`.

Only abstracts and metadata were read, not full texts. A fact beyond an abstract is marked UNVERIFIED.

## 8.1 What is publishable now (INFERRED)

The strongest result is a **validity condition for template-based bias correction in SBI**:
- The correction fails when the discrepancy's effect on the summaries changes with the parameters.
- The template sensitivity D measures this before any data are analysed.
- Iterating the template's reference point removes the failure inside a predictable limit, P = D_max⁵ b ≤ 0.1.

**How it was established.**
- Found on one held-out family: M7 Part B, template-corrected row FAIL (`results/summary/m7_partB_verdicts_dev_heldout.csv`).
- Diagnosed with an oracle (EXPLORATORY, `results/summary/m7_partB_diag_h_oracle_ref.csv`).
- Confirmed on a fresh sealed family under a two-phase registration: M7b C1, C2, C3, C4, C5a and C6 pass, C5b undefined (`results/summary/m7b_heldout_phase2_claims.csv`; section 6.8).

**The pitch.** Together with the WP1 result, this makes a coherent methods paper: "absorbed misspecification cannot be seen, so it must be corrected with a template, and template corrections have a measurable validity condition." The WP1 result is that most realistic discrepancies are absorbed and cannot be detected from the data, even with field-level statistics (section 6.1; `results/summary/wp1_dp1_evidence.csv`, `results/summary/wp1_hos_over_ps.csv`).

## 8.2 What a referee will ask (INFERRED)

a. Does it hold on realistic simulations, not a toy field? (Section 7.3, "Toy model".)

b. Is the iterated template new? See `report/novelty_search.csv`; any overlap must be discussed.

   [NOTE: the rows marked "possibly overlapping" for topic (b), iterated bias correction, are these: an iterative-bootstrap bias correction (Orso 2020); simulation-based small-sample bias calibration (Gourieroux 2000); an iterated bootstrap correction (Mishra 2026); and sequential calibration/bias-correction frameworks for model updating (Jiang 2020, 2021; Luo 2014). These are novelty-search hits, not verified references, and have not been read. The search was recorded, not concluded (commit 6851665).]

c. Why is calibration not restored at high D? (M7b C6 high-D 0.1046, reported, not judged; `results/summary/m7b_heldout_phase2_claims.csv`.)

d. The weak C4 and the empty pixel × low corner. (Section 7.3; `results/summary/m7b_diag_a_operator.csv`, `results/summary/m7b_heldout_phase1.csv`.)

e. How does D behave for the physical effect of interest?

## 8.3 Why baryons are the natural test (SPECULATIVE until measured)

**Premise.** Baryonic feedback changes the matter field in a way that depends on cosmology and on astrophysical parameters.

[NOTE: `pranjal2025` (abstract) states that several existing baryon-modelling methods treat feedback independently of cosmology, "an assumption which has been found to be inaccurate by hydrodynamical simulations". `villaescusanavarro2021` (abstract) reports that the IllustrisTNG and SIMBA suites differ significantly in their baryonic effects on the matter power spectrum.]

**The argument.** A template built at a fiducial cosmology, as in PCA-based baryon marginalisation (`eifler2015`, §2.2), is therefore exactly a θ-dependent template.

[UNVERIFIED: that the PCA templates of `eifler2015` §2.2 are built at a single fiducial cosmology. The reference's read status is "read §2.2", but its Crossref record has no abstract, and this statement was not checked in writing.]

**What our condition offers.** It predicts when such a template is safe: compute D for the baryonic effect, per summary.

[NOTE, must be discussed before this argument is used: `pranjal2025` (abstract; full text not read) tests exactly this coupling for the PCA method, with Magneticum simulations spanning a wide range of cosmologies at fixed subgrid parameters, at LSST Y1 precision for 3×2pt. It finds PCA "more robust than HMCode2020, with biases in Ωm–S8 up to 0.3σ", and no correlation of the PCA bias with the input cosmology. This is prior evidence on the θ-dependence of a baryonic template in one summary, and it bears on risk (i) of §8.5.]

## 8.4 Scale-up plan (SPECULATIVE)

### Stage A: D for baryons (cheap, no new training)

**Data.** Hydrodynamic simulations and their N-body counterparts from CAMELS (`villaescusanavarro2021`), using the 2D maps of the CAMELS Multifield Dataset (`villaescusanavarro2022`; arXiv:2109.10915, first version 2021).

**Method.**
- Define the discrepancy as hydro minus N-body in summary space: power spectrum, ℓ1 / peaks, and a CNN summary.
- Estimate D with respect to (Ωm, σ8) by finite differences across the simulation sets.
- Report D per summary and per suite.

**Verified** (abstracts):
- CAMELS has 4,233 simulations of (25 h⁻¹ Mpc)³ each: 2,184 (magneto)hydrodynamic simulations with IllustrisTNG and SIMBA subgrid physics, and 2,049 N-body simulations (`villaescusanavarro2021`).
- They vary Ωm, σ8 and four stellar and AGN feedback parameters (same source).
- CMD contains 2D maps and 3D grids of gas, dark-matter and stellar properties from about 2,000 simulated universes, generated from both hydrodynamic and gravity-only N-body CAMELS simulations (`villaescusanavarro2022`).

**To check before Stage A:**
- [UNVERIFIED: that each hydrodynamic simulation used has an N-body counterpart with matched initial conditions.]
- [UNVERIFIED: the map size in pixels and the list of fields available as 2D maps in CMD, including whether N-body (gravity-only) 2D maps are provided for the same sets as the hydrodynamic ones. The CMD abstract gives only the physical extent (about 100 million light years) and "many different properties".]
- [UNVERIFIED: which CAMELS parameter sets vary cosmology at fixed astrophysics (and with a common random seed), as needed for finite differences in (Ωm, σ8).]

[NOTE: "no new training" holds for the power spectrum and ℓ1 / peaks. A CNN summary needs a trained network, either new or the published weights of `villaescusanavarro2021robust`, whose abstract states that its maps, codes and network weights are public.]

### Stage B: the remedy on one suite

**Design.**
- Train an NPE on N-body maps (θ = Ωm, σ8).
- Treat hydro maps from one suite as the observed data.
- Compare uncorrected, one-step and iterated template correction, with the template from paired hydro-minus-N-body maps.

**Registration.** Predictions are registered first, as in M7b (section 4.4): the gate P̂, the residual against a cell-matched floor, and coverage.

[UNVERIFIED: "paired" hydro-minus-N-body maps require the matched initial conditions of Stage A.]

### Stage C: held-out across suites

**Design.** Build the template from one suite and evaluate on a sealed second suite. Here the template itself is misspecified, which tests the condition where it matters for real surveys.

**Baseline.** Cross-suite results without template correction exist in arXiv:2109.10360 (`villaescusanavarro2021robust`) and give a baseline.

[NOTE, from its abstract: neural networks trained on 2D total-mass maps from CAMELS hydrodynamic simulations infer Ωm (±4%) and σ8 (±2.5%) "from simulations completely different to the ones used to train it". That setting trains on hydrodynamic maps, not on N-body maps, so it is a baseline for cross-suite robustness, not for the N-body-trained NPE of Stages B–C.]

### Stage D (optional)

**Design.** A cheap θ-dependent baryon model, baryonification (`schneider2015`, Schneider & Teyssier), applied to N-body fields to scan D continuously.

[NOTE, from its abstract: the baryonic correction model modifies the density field of dark-matter-only N-body simulations through a displacement field, and it is parametrised mainly by the ejected-gas fraction and the ejection radius.]

[UNVERIFIED: how the model's effect depends on cosmology (Ωm, σ8). The abstract states only the dependence on the baryonic parameters, while D is defined with respect to the inferred (cosmological) parameters.]

## 8.5 Risks (INFERRED)

- **(i) D for baryons may be small.** Then the paper says one-step correction is safe, which is still useful. [NOTE: see `pranjal2025` in §8.3.]
- **(ii) D may be non-local.** Then the iteration needs care, as with Pt (section 7.3; `results/summary/m7b_s3b_pt_T20.csv`).
- **(iii) NPE quality on real maps.**
- **(iv) Compute and storage for CAMELS maps.** [NOTE: the CMD abstract gives its total size as more than 70 TB (`villaescusanavarro2022`). Stages A–C need only a subset, but that subset is not known yet.]
- **(v) Astrophysical parameters act as nuisances** that the template must also handle.

## 8.6 Feasibility estimate (INFERRED)

- Stage A: days.
- Stage B: one to two weeks.
- Stage C: two to three weeks.
- Writing: two weeks.

A first paper could cover the toy results plus Stages A and B. Stage C could be a second paper, or the main result if time allows.

## 8.7 Suggested venue type (SPECULATIVE)

A methods paper in a cosmology journal or a machine-learning-for-science venue. Decide after Stage A.
