# 9. Open questions

This list gathers every [UNVERIFIED] mark in the report and every open item recorded in M8 P0–P6. The collection is INFERRED (ours); the source of each item is given.

## 9.1 Items the user can close by supplying a PDF

| # | Item | What to check | Where it is used |
|---|---|---|---|
| Q1 | `pranjal2025`, full text (only the abstract has been read) | The PCA-template bias (at most 0.3σ) and its lack of correlation with cosmology: setting, summaries, precision. Whether the paper already states a condition like ours. | §8.3, §8.6 (i), §1 |
| Q2 | `guerrier2019` (no abstract readable: Crossref has none, the publisher page gave HTTP 403) | What the simulation-based bias correction is and how it relates to the iterated template | §8.4 |
| Q3 | `gourieroux2000` (no abstract available) | The same, for the calibration-by-simulation chapter | §8.4 |
| Q4 | `eifler2015` §2.2 | Whether the PCA templates are built at a single fiducial cosmology | §8.3 [UNVERIFIED] |
| Q5 | `villaescusanavarro2021robust` (arXiv:2109.10360) | Whether the paper itself says its network weights are public, and whether they are still available. So far this comes only from the arXiv comments field. | §8.5 Stage A [UNVERIFIED] |

## 9.2 Other [UNVERIFIED] marks (all in section 8)

- Whether each CAMELS hydrodynamic simulation used has an N-body counterpart with matched initial conditions (§8.5 Stage A). Stage B's "paired" maps depend on this.
- The map size in pixels and the fields available as 2D maps in the CAMELS Multifield Dataset, including whether N-body maps exist for the same sets (§8.5 Stage A).
- Which CAMELS parameter sets vary cosmology at fixed astrophysics, with a common random seed (§8.5 Stage A).
- How the baryonification model of `schneider2015` depends on cosmology (§8.5 Stage D).

## 9.3 Open items from M8 P0–P6

**References and novelty.**
- The READING_LIST entries for Gretton et al. 2012 and Gelman et al. 1996 (rows gretton2012 and gelman1996) are **not found**: no identifier was supplied, so they are not cited (`report/references_verified.csv`).
- `hermans2022` is claimed as 2022 while its arXiv first version is 2021. It was accepted under the P1 rule (publication year within 1 year) and may be re-marked as a mismatch if preferred (same file, `check_note`).
- The pointer to §4.2 of `brynjarsdottir2014` comes from the brief and was not checked in writing (section 3, citation paragraph).
- Section 3.4 still says that the TARP and SBC papers were "unreachable in P1". Both (`lemos2023`, `talts2018`) are now verified, so the sentence is stale. It was left unchanged under the P3b "no other changes" instruction.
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
