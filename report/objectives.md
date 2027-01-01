# M8 P0: objectives and the claims that test them

The quotes below are verbatim, with line numbers, from `reference/proposal.md` (P) and `PLAN.md` (L) at 2b81d86. Claim ids refer to `report/claims_table.csv`.
The mapping from objectives to claims is INFERRED (ours). Verdicts are SOURCED from the claims table. Held-out verdicts are final; anything post hoc is EXPLORATORY.

## Research question

> P l.60: "**Research question.** For amortized SBI on field-like data, how much misspecification-induced bias is detectable from the data, and how accurately can the remainder be predicted from a small budget of paired runs of an alternative simulator through amortized influence maps?"

Tested by:
- **Part 1, detectable bias:** H1-detect, H1-tenfold, H1-area-M2c.
- **Part 2, predicting the remainder:** H2-accuracy-NPE, H2-accuracy-CNN, H2-comparative, H2-unpaired, H2-flag-v2.
- **Remedies (M7 and M7b).** These extend part 2 from predicting the bias to removing it: M7-remedy-\*, M7A-P1…P4, MIX-M1…M4, M7b-C1…C6.

## H1 (geometry, WP1)

> P l.62: "**H1 (geometry).** For Gaussian fields with power-spectrum summaries, γ² for smooth baryon-like discrepancies stays below 130 at every area. For lognormal fields, at least one higher-order or learned summary raises γ² by a factor of ten or more over the power spectrum. *Falsified if* no summary achieves the tenfold increase, or if γ² for the power spectrum on lognormal fields changes by more than a factor of two across areas."

> P l.124: "*Decision point (end of week 1).* If every γ² is below 130, drop detection-based analysis choice. Paper 1 then becomes the geometric account with the γ² criterion as a practical diagnostic, and WP3 concentrates on diagnosis rather than protection."

> L l.68–70: "**DP1 (end of week 1). DECIDED 24 Dec 2026: Branch A** … If **every** γ² < γ²_req: drop the detection-based scale rule, and WP1 becomes the geometry/negative-result note. ← chosen … If some summary reaches γ² ≥ 280 on lognormal fields: add M2b, testing the label-free scale-selection rule against the oracle cut, using that summary. ← not triggered; conditionally re-opened in M5."

> L l.78: "**Corrected falsifier:** H1's area clause fails if the lognormal-PS γ² of any of S1–S5 varies by more than a factor of 2 across N in this scan."

| Clause | Claims | Verdict (dev → held-out) |
|---|---|---|
| γ² < 130 at every area | H1-detect; DP1-cond-CNN; M1-pilot-gamma2 (pilot pin) | Branch A STANDS → STANDS; the CNN conditional does not fire |
| tenfold increase | H1-tenfold | FALSIFIED → FALSIFIED (dev max 3.57; held-out max 7.79) |
| area factor ≤ 2 | H1-area-original (confounded) → H1-area-M2c | does not fail → does not fail |
| (supporting) | M2-A1-GoF, M2c-super-sqrtA, M1-residual-identity, M1-A1-null | calibration and implementation checks; super-√A not shown |

## H2 (budgeted influence, WP2)

> P l.64: "**H2 (budgeted influence).** With K ≤ 5 paired runs of the alternative simulator at a reference parameter, amortized influence maps predict the realized bias within 25% for 0.1 ≤ |b| ≤ 1. They do so more accurately than (a) passing the same K runs directly through the posterior and (b) the Fisher formula applied to the same template, whenever the summary is learned or non-Gaussian. *Falsified if* the median relative error exceeds 50%, or if either baseline matches it within bootstrap uncertainty."

> P l.66: "The 25% tolerance follows from the requirement: certifying a 0.3σ bias tolerance \[Thomsen et al. 2025\] to within 0.1σ requires a relative error below one third."

> P l.126: "*Decision point (end of week 2).* If the error on Gaussian fields exceeds 50% where the exact-likelihood control succeeds, the cause is amortization. Diagnose it, through summary insufficiency and posterior approximation, before moving to lognormal fields and CNNs."

> L l.133–134: "*Accuracy clause: met.* Map (b), direct and Fisher are all ≤ 0.25 on the band and overall. *Comparative clause, "better than the information-matched baselines": not met against direct.* …"

| Clause | Claims | Verdict (dev → held-out) |
|---|---|---|
| within 25% (accuracy), summary NPEs | H2-accuracy-NPE | PASS → PASS |
| within 25%, learned summary | H2-accuracy-CNN | PASS → PASS |
| better than direct and Fisher | H2-comparative; H2-comparative-CNN | NOT MET → NOT MET; CNN not met (dev) |
| "median error > 50%" falsifier | H2-accuracy-NPE, H2-accuracy-CNN (pooled band medians of map (b) ≤ 0.145, dev and held-out) | not triggered |
| information-matched (unpaired) setting | H2-unpaired | expectation HOLDS → HOLDS (no method meets 0.25 at K ≤ 5) |
| DP2 | DP2 | does not fire |
| controls (proposal §6, P l.102–104) | M4-pos-control, M4-neg-control | positive: pass with one known failure (S5, N = 64); negative: not tested as written |
| first-order diagnostic | M4-flag-v1, H2-flag-v2, H2-flag-v2-CNN | v1 dropped; v2 MET → MET (paired); CNN UNDEFINED → NOT MET |
| estimator (a) assumptions | M4b-c-nonGauss, M4c-ladder, m5fix-F5 | partly supported / not supported |
| calibration preconditions | M3-smoke, M3-per-NPE, M3-ensemble, M4b-patience, M5-device, M5-CNN-coverage, m5fix-F1, m5fix-F3, m5fix-F4-sd | see table |

## H3 (diagnosis, WP3)

> P l.68: "**H3 (diagnosis).** Three features can classify an observation as well specified, prior-misspecified, absorbed-misspecified, or detectable but harmless, with balanced accuracy of at least 0.8 wherever the regimes are detectable at 50% power. The features are a prior-predictive check, a posterior-predictive check, and the influence-projected bias of the detected discrepancy direction. Routing each regime to its matching remedy reduces both bias and coverage error relative to the best single always-on remedy. *Falsified if* any class recall has a confidence interval that includes chance (1/4), or if routing does not beat the best single remedy."

> P l.128: "*Decision point (end of week 3).* If balanced accuracy is below 0.8, report the confusion structure and recommend the best always-on remedy among those tested."

> L l.193: "**DP3 (end of week 3).** Ask the user. If C2's balanced accuracy is below 0.8 in the detectable cells, WP3 becomes a characterization note recommending the best always-on remedy."

> L l.203: "**Uses held-out:** load `configs/heldout.yaml` for the first time and re-run the H1, H2 and H3 evaluations on it, unchanged."

| Clause | Claims | Verdict |
|---|---|---|
| balanced accuracy ≥ 0.8 (DP3) | H3-classify (DP3); M6-pilot | met pooled, heterogeneous (dev, analytic grid only) |
| recall CI excludes 0.25 | H3-recall | not falsified (dev) |
| routing beats the best always-on remedy | H3-routing | FALSIFIED for C1/C2 (dev) |
| influence-projected bias as the third feature | H3-influence-feature | UNTESTABLE in the location model; not tested on fields |
| supporting | M6-power | no check has power below α |
| H3 on fields and held-out (L l.201–203) | none | **not run**: the M7 design (user decision 28 Dec 2026) compares remedies and does not route; docs/M7_protocol_DRAFT.md §4.4 removed the H3 rows |
| remedy comparison (the replacement for routing) | M7A-P1…P4, M7-remedy-residual, M7-remedy-pstar, M7-remedy-widen, M7-remedy-mix50, MIX-M1…M4, M7b-C1…C6 | widen PASS → PASS. Template residual, p\* and mixture PASS → FAIL; the 30 Dec copy-weighting note makes the collapsed mixture PASS (EXPLORATORY). M7b C1–C4, C5a and C6 PASS; C5b UNDEFINED |

## Objectives in PLAN.md that no claim tests

INFERRED, from reading PLAN.md against the claims table:

1. **Independent-batch intervals for WP1** (L l.81, box unchecked): "before the WP1 note, switch to intervals from independent simulation batches (≥ 20 batches), and re-check coverage against the analytic Gaussian-PS values (the bootstrap intervals cover 86–88%, not 95%)". It is not done. Every H1 interval in the table is still the under-covering bootstrap.
2. **Negative control** (L l.125, unchecked; P l.103): "the A1 template gives |b̂| ≤ 0.05". The paired version is trivially zero, the unpaired version is a 1/√K noise floor, and the 0.05 rule was never judged (row M4-neg-control).
3. **Optional CNN at 128²** (L l.172, unchecked): this area test with learned summaries was not run. DP1-cond-CNN exists at N = 64 only.
4. **Original M7 plan** (L l.201–204, all unchecked):
   - C1, C2 and routing on the field testbeds;
   - always-on domain alignment (MMD) and the robust-NPE baseline;
   - oracle routing;
   - the H3 re-run on held-out data;
   - notebook `07_wp3_fields_and_heldout`.
   These were superseded by the remedy design (user decision 28 Dec 2026), so no claim covers H3 on fields or held-out data. The MMD "domain alignment" baseline of P l.96 was never built.
5. **Scale-band decomposition of predicted bias** (L l.128; P l.126 "by scale band and by channel"): it is shown in notebook 05, but there is no registered claim. §3e of CLAUDE.md calls attribution the influence map's "distinct value" (INFERRED there), which is untested as a claim. The channel decomposition needs multi-channel data, which was never built.
6. **Testbeds of the proposal not used in any claim** (P l.76–77): Poisson catalogs are implemented and tested (L l.63) but not part of any WP run. The multi-channel (tomographic) extension was not built.
7. **Label-free scale-selection rule (M2b)** (L l.70; P l.124): never triggered (Branch A). That is a decision outcome, not a gap.
8. **Flag v1 check on S4** (L l.123, "Check on S4 that the flag fires where b_lin is off by more than 3%"): no separate result. v1 was dropped as unstable (row M4-flag-v1).
9. **SBC and TARP** (L l.97; P l.101): both are computed and reported in notebook 04, but the acceptance criterion is HPD coverage only. There is no SBC or TARP claim.
10. **Expected-failure control** (P l.104, "a pure parameter-degenerate tilt is reported separately"): T1 is a profile in every M4/M7 grid, but no claim row reports it separately.
11. **M8 deliverables** (L l.208–210): `scripts/make_summary.py` as a pass/fail collector, `notebooks/08_decisions`, and three technical notes in `reports/`. These are the remaining M8 work, not claims. Note that PLAN says `reports/` while this task writes to `report/`.
