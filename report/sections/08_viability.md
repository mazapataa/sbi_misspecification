# 8. Viability and scale-up

This section is the brief's text (M8 P6), formatted, with citations and source pointers added. It was revised after review (M8 P6b, technical-lead decision of 1 Jan 2027): §8.1, §8.3, §8.4 (new), the Stage A and C notes, referee question (f), risk (i) and the open questions (§8.9). No other claims were added.

**Labels.** The brief's labels are kept. Editorial notes in square brackets are not claims:
- **[NOTE: …]** points to a verified source that bears on a statement.
- **[UNVERIFIED: …]** marks a factual statement that no verified source supports.

**Citations.** Keys are those of `report/references_verified.csv`; the read status of each is recorded there. External facts were checked on 31 Dec 2026 and 1 Jan 2027 against:
- the Crossref abstracts of `villaescusanavarro2021` (doi:10.3847/1538-4357/abf7ba), `pranjal2025` and `kuk1995`;
- the arXiv abstract pages (abstract and comments field) of `villaescusanavarro2022` (published as doi:10.3847/1538-4365/ac5ab0, ApJS 2022; arXiv:2109.10915), `villaescusanavarro2021robust` (arXiv:2109.10360) and `schneider2015` (arXiv:1510.06034).

`guerrier2019` and `gourieroux2000` are verified by their Crossref metadata only: no abstract could be read (see their rows). Only abstracts and metadata were read, not full texts. A fact beyond an abstract is marked UNVERIFIED.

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

f. There is prior evidence of small D for two-point baryon templates (`pranjal2025`). How does the field-level case differ? (§8.3.)

## 8.3 Baryons: where D is expected to matter (INFERRED unless cited)

**Two-point statistics.** Here there is prior evidence that D is small. `pranjal2025` (abstract read; full text not yet read) reports PCA-template biases in Ωm–S8 of at most 0.3σ, with no correlation with the input cosmology. It uses Magneticum runs across cosmologies at fixed subgrid physics, at LSST Y1 precision.

**Agreement with the toy.** This agrees with the toy result that a multiplicative change of P(k) has D = 0 in the log power spectrum. In the Gaussian PS rows of the development profiles S1–S4 and T1, the measured D is at most 0.0003, which is Monte Carlo level (`results/summary/m7b_b_D.csv`, `set` = dev, `summary` = ps, `field` = gaussian). In lognormal PS the same profiles give D of 0.004–0.027 (same file), small but not zero.

**Field-level summaries.** In the toy, D became large for field-level summaries when the discrepancy was a θ-independent change:
- the same pixel window has D of about 0.003 in PS (0.0026–0.0045) and 0.13 in ℓ1 (0.127–0.137) (same file, held-out rows, EXPLORATORY: opened held-out family).
- This is not the only route to large D. An operator built to depend on θ, or one that acts on the realised map, can have large D in PS as well:
  - dev candidates Ks (up to 0.21) and Pt (up to 0.78) in PS (`results/summary/m7b_s2b_D_dev.csv`);
  - sparse_artifacts, 0.15–0.27 in PS (`results/summary/m7b_b_D.csv`, held-out rows, EXPLORATORY).

**The open question for real data.** It is therefore the size of D for baryonic effects in field-level and higher-order statistics (peaks, ℓ1, wavelet statistics, CNN summaries), where baryon templates are now used (`tersenov2026`). It is also the size of D for the part of the baryonic effect that depends on cosmology in the two-point case, which `pranjal2025` bounds for PCA at LSST Y1 precision.

**Templates at a fiducial cosmology.** A template built at a fiducial cosmology, as in PCA-based baryon marginalisation (`eifler2015`, §2.2), is the case our condition addresses.

[UNVERIFIED: that the PCA templates of `eifler2015` §2.2 are built at a single fiducial cosmology. The read status is "read §2.2", but this statement was not checked in writing.]

## 8.4 Relation to iterated bias correction

**Statistical precedents.** The fixed-point idea (evaluate the bias at the current estimate and iterate) has precedents in statistics: the iterative bootstrap and simulation-based bias correction.
- `kuk1995` (JRSS-B 1995; abstract read, Crossref; SOURCED) proposes "a general method of adjusting any conveniently defined initial estimates to result in estimates which are asymptotically unbiased and consistent". The method "is motivated by iterative bias correction", can be applied in principle to any parametric model, and is implemented by simulation.
- `guerrier2019` (JASA, vol. 114, 2019; online 2018) has the title "Simulation-based bias correction methods for complex models". [UNVERIFIED: its content. Crossref has no abstract and the publisher page refused the request, so the paper is cited by title only.]
- `gourieroux2000` (Gourieroux, Renault and Touzi, the chapter "Calibration by simulation for small sample bias correction" in *Simulation-based Inference in Econometrics*, 2000; found in `report/novelty_search.csv`, query 9) is in the same line. [UNVERIFIED: its content. No abstract is available from Crossref or Cambridge Core.]

**Our iterated template in that light (INFERRED).** It is the same fixed-point construction, applied to a simulator discrepancy: the template is re-evaluated at the current corrected estimate. The idea of iterating is therefore not new and should be credited to this line of work.

**What may be new** (INFERRED, to be argued in the paper rather than claimed; none of it has been checked against the full texts above):
- (a) D as a data-free validity check for template correction under simulator misspecification in SBI.
- (b) The contraction gate P = D_max⁵ b ≤ 0.1 and its observable version P̂ (the latter EXPLORATORY).
- (c) The link to absorbed misspecification: the correction is needed precisely because the absorbed part cannot be detected (WP1, section 6.1).
- (d) Confirmation under a sealed two-phase registration (section 4.4).

## 8.5 Scale-up plan (SPECULATIVE)

### Stage A: D for baryons (cheap, no new NPE training)

**Data.** Hydrodynamic simulations and their N-body counterparts from CAMELS (`villaescusanavarro2021`), using the 2D maps of the CAMELS Multifield Dataset (Villaescusa-Navarro et al. 2022, ApJS, doi:10.3847/1538-4365/ac5ab0; arXiv:2109.10915, first version 2021; key `villaescusanavarro2022`).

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

**Training.** "No new NPE training" holds for PS, ℓ1 and peaks. A CNN summary needs a trained network, either the public weights of arXiv:2109.10360 or a network trained here. The public-weights statement is in the arXiv comments field of `villaescusanavarro2021robust`: "The 2D maps, codes, and network weights used in this paper are publicly available at this https URL". [UNVERIFIED: that the paper itself says so, and that the weights are still available. Only the arXiv page was read; see §8.9.]

### Stage B: the remedy on one suite

**Design.**
- Train an NPE on N-body maps (θ = Ωm, σ8).
- Treat hydro maps from one suite as the observed data.
- Compare uncorrected, one-step and iterated template correction, with the template from paired hydro-minus-N-body maps.

**Registration.** Predictions are registered first, as in M7b (section 4.4): the gate P̂, the residual against a cell-matched floor, and coverage.

[UNVERIFIED: "paired" hydro-minus-N-body maps require the matched initial conditions of Stage A.]

### Stage C: held-out across suites

**Design.** Build the template from one suite and evaluate on a sealed second suite. Here the template itself is misspecified, which tests the condition where it matters for real surveys.

**Baseline.** arXiv:2109.10360 (`villaescusanavarro2021robust`) trains on hydrodynamic maps. It is therefore a cross-suite robustness baseline, not a baseline for the N-body-trained posterior of Stages B–C. From its abstract: networks trained on 2D total-mass maps from CAMELS hydrodynamic simulations infer Ωm (±4%) and σ8 (±2.5%) "from simulations completely different to the ones used to train it".

### Stage D (optional)

**Design.** A cheap θ-dependent baryon model, baryonification (`schneider2015`, Schneider & Teyssier), applied to N-body fields to scan D continuously.

[NOTE, from its abstract: the baryonic correction model modifies the density field of dark-matter-only N-body simulations through a displacement field, and it is parametrised mainly by the ejected-gas fraction and the ejection radius.]

[UNVERIFIED: how the model's effect depends on cosmology (Ωm, σ8). The abstract states only the dependence on the baryonic parameters, while D is defined with respect to the inferred (cosmological) parameters.]

## 8.6 Risks (INFERRED)

- **(i) D for two-point statistics is expected to be small.** `pranjal2025` and the toy's D ≈ 0 for multiplicative P(k) changes both point this way (§8.3). That outcome is not a failure: it says one-step correction is safe there. The informative case is D for field-level and higher-order statistics, which may be small as well (then one-step correction is safe for them too).
- **(ii) D may be non-local.** Then the iteration needs care, as with Pt (section 7.3; `results/summary/m7b_s3b_pt_T20.csv`).
- **(iii) NPE quality on real maps.**
- **(iv) Compute and storage for CAMELS maps.** [NOTE: the CMD abstract gives its total size as more than 70 TB (`villaescusanavarro2022`). Stages A–C need only a subset, but that subset is not known yet.]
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

- Read `pranjal2025` in full before any novelty or baryon statement is finalised. Only its abstract has been read, and the user may need to supply the PDF.
- Confirm the public-weights statement of arXiv:2109.10360 in the paper itself, and that the weights are still available. Only the arXiv comments field has been read.
- Read the abstracts or full texts of `guerrier2019` and `gourieroux2000`. Both are cited by title only.
- Resolve the [UNVERIFIED] marks of §8.3 and §8.5 on `eifler2015` §2.2 and on the CAMELS and CMD details: matched initial conditions, map size and fields, parameter sets at fixed astrophysics, and the cosmology dependence of baryonification.
