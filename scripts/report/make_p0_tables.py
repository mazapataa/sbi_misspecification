"""M8 P0: build report/claims_table.csv and report/claims_table.md.

Reads only committed files (CLAUDE.md, PLAN.md, results/summary/*.csv, git metadata). Every claim row names a source CSV (or test
file) that must exist; the script stops if one does not. Values are transcribed from the committed CSVs and the CLAUDE.md record;
nothing is recomputed except where a row says "computed here".

Usage: python scripts/report/make_p0_tables.py
"""
import csv
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "report"
S = "results/summary/"

COLS = ["milestone", "claim_id", "hypothesis", "rule", "dev_value", "dev_verdict", "heldout_value", "heldout_verdict",
        "interval", "label", "source_section", "source_csv", "source_commit", "deviation"]

NA = "n/a (no held-out evaluation)"

ROWS = [
    # ---------------- M1 ----------------
    dict(milestone="M1", claim_id="M1-pilot-gamma2", hypothesis="Analytic S1 γ² reproduces the pilot (area independence in the continuum geometry)",
         rule="S1 γ² = 0.0285 ± 0.002 at L = 250 (PLAN M1)", dev_value="test passes (pinned in tests/test_geometry.py); pilot 0.0285 (L=250), 0.0268 (L=2000)",
         dev_verdict="PASS (pytest)", heldout_value=NA, heldout_verdict="-", interval="-", label="dev (implementation test)",
         source_section="CLAUDE.md §3; PLAN.md l.49-54", source_csv="tests/test_geometry.py", source_commit="2863492", deviation="-"),
    dict(milestone="M1", claim_id="M1-residual-identity", hypothesis="b_res = b_lin − (θ† − θ0) exactly, every profile and area (consistency guard, not evidence)",
         rule="≤ 1e-10σ for every profile and area", dev_value="holds (≤ 2e-13σ in the pilot)", dev_verdict="PASS (pytest)",
         heldout_value=NA, heldout_verdict="-", interval="-", label="dev (implementation test)",
         source_section="CLAUDE.md §3; PLAN.md l.52", source_csv="tests/test_geometry.py", source_commit="2863492", deviation="-"),
    dict(milestone="M1", claim_id="M1-template-pins", hypothesis="Norm-relative template error of b_lin reproduces pilot regression pins",
         rule="±0.02 percentage points at L = 250/1000/2000 (decision A)", dev_value="pins pass (S4 1.98/2.12/2.14%, S5 0.99/1.02/1.03%)",
         dev_verdict="PASS (pytest)", heldout_value=NA, heldout_verdict="-", interval="-", label="dev (implementation test)",
         source_section="PLAN.md l.43, l.51", source_csv="tests/test_geometry.py", source_commit="1dacf43",
         deviation="Decision A (23 Dec): the original ≤1% / ≤3% template-error criterion was replaced by regression pins (PLAN l.43)"),
    dict(milestone="M1", claim_id="M1-A1-null", hypothesis="A1 gives b = 0 and λ = 0; γ² is NaN (undefined), never a number",
         rule="|b|, λ ≤ 1e-12; γ² NaN", dev_value="holds", dev_verdict="PASS (pytest)", heldout_value=NA, heldout_verdict="-", interval="-",
         label="dev (implementation test)", source_section="CLAUDE.md §3; PLAN.md l.53", source_csv="tests/test_geometry.py", source_commit="2863492", deviation="-"),
    # ---------------- M2 / DP1 / H1 ----------------
    dict(milestone="M2 (DP1) / M7", claim_id="H1-detect", hypothesis="H1 clause 1: γ² of smooth baryon-like discrepancies stays below the 130 requirement (Branch A of DP1)",
         rule="Branch A contradicted if any profile's upper 95% bootstrap limit reaches 130 (β=0.5) or 280 (β=0.9)",
         dev_value="largest S1-S5 upper limit 4.39 (S5, lognormal, PS, N=256); 0 of 24 DP1 cells reach 130",
         dev_verdict="Branch A STANDS", heldout_value="largest upper limit 22.4 (H-osc, lognormal, ℓ1, N=64); non-finite 0",
         heldout_verdict="Branch A STANDS", interval="95% bootstrap upper limit (in value)", label="confirmatory (held-out, M7 Part B)",
         source_section="CLAUDE.md §3b, §3f D1, §3k Part B", source_csv=S + "wp1_dp1_evidence.csv; " + S + "m7_partB_verdicts_dev_heldout.csv",
         source_commit="2355d9a (tag dp1); 82f7e4c (D1 rerun); 251b5b6 (Part B record)",
         deviation="§3f D1 lognormal simulator fix: dev value 4.59 → 4.39 after rerun; §3b bootstrap intervals cover 86-88% not 95% (PLAN l.81, open)"),
    dict(milestone="M2 / M7", claim_id="H1-tenfold", hypothesis="H1: on lognormal fields a higher-order or learned summary raises γ² ≥ 10× over the power spectrum",
         rule="ratio γ²(HOS)/γ²(PS) ≥ 10 anywhere ⇒ clause not falsified", dev_value="max 3.57 [3.08, 4.17] (S3, ℓ1, N=64); 0 of 40 cases ≥ 10",
         dev_verdict="clause FALSIFIED", heldout_value="max 7.79 [5.35, 11.4] (H-osc, ℓ1, N=64); 0 of 40 ≥ 10", heldout_verdict="clause FALSIFIED",
         interval="95% bootstrap (in value)", label="confirmatory (held-out, M7 Part B)", source_section="CLAUDE.md §3b, §3f D1, §3k Part B",
         source_csv=S + "wp1_hos_over_ps.csv; " + S + "m7_partB_verdicts_dev_heldout.csv", source_commit="2355d9a; 82f7e4c; 251b5b6",
         deviation="§3f D1: dev max 3.29 → 3.57 after the lognormal fix; learned (CNN) summary not in the 40-case ratio table (M5 gives γ² only at N=64)"),
    dict(milestone="M2", claim_id="H1-area-original", hypothesis="H1 falsifier: lognormal-PS γ² changes by > 2× across areas (as originally written)",
         rule="factor > 2 across N ⇒ falsified", dev_value="fired, but confounded (analysis range moved with the box; pixel variance 0.89 → 1.63)",
         dev_verdict="FIRED (confounded; superseded by M2c)", heldout_value=NA, heldout_verdict="-", interval="-", label="dev",
         source_section="CLAUDE.md §3b", source_csv=S + "wp1_area_dependence.csv", source_commit="f97d7e6; 2355d9a",
         deviation="Replaced by the pre-registered controlled scan M2c (§3b)"),
    dict(milestone="M2c / M7", claim_id="H1-area-M2c", hypothesis="H1 area clause (corrected): lognormal-PS γ² varies by ≤ 2× across N in the controlled scan k ∈ [0.49, 5]",
         rule="factor > 2 for any S1-S5 ⇒ the area clause fails", dev_value="ratio across N 1.19-1.38 (max upper limit 1.63)",
         dev_verdict="area clause does NOT fail", heldout_value="ratio across N 1.16-1.37 (max upper limit 1.85)", heldout_verdict="area clause does NOT fail",
         interval="95% bootstrap (upper limit in value)", label="confirmatory (held-out, M7 Part B)", source_section="CLAUDE.md §3b, §3f D1, §3k Part B",
         source_csv=S + "wp1c_corrected_falsifier.csv; " + S + "m7_partB_verdicts_dev_heldout.csv", source_commit="2355d9a; 82f7e4c; 251b5b6",
         deviation="§3f D1: 1.21-1.43 → 1.19-1.38 after the lognormal fix"),
    dict(milestone="M2c", claim_id="M2c-super-sqrtA", hypothesis="Toy mechanism for super-√A bias growth (SPECULATIVE)",
         rule="physical-scan b_k/√n_modes rises with N while controlled stays flat", dev_value="lognormal PS N=512/64: physical 0.40, controlled 1.07; ℓ1 0.82, 0.99",
         dev_verdict="NOT SHOWN (no super-√A claim)", heldout_value=NA, heldout_verdict="-", interval="-", label="dev",
         source_section="CLAUDE.md §3c, §3f D1", source_csv=S + "wp1_area_decomposition.csv", source_commit="01155d1; 82f7e4c", deviation="-"),
    dict(milestone="M2", claim_id="M2-A1-GoF", hypothesis="GoF scale-cut rule is calibrated under A1",
         rule="per-test rejection within 0.05 ± 3 binomial s.e. at each N and j",
         dev_value="χ²(j−2) reference: N=512 drift 0.046→0.061, N=64 j=5 −4.9 s.e. (fails); Monte Carlo null adopted. MC file: 7 of 324 rows with |z| > 3 (computed here)",
         dev_verdict="χ² version FAILED → replaced; MC excursions documented, not re-judged", heldout_value=NA, heldout_verdict="-", interval="-", label="dev",
         source_section="CLAUDE.md §3, §3b, §3c", source_csv=S + "a1_rejection.csv; " + S + "a1_rejection_mc.csv", source_commit="f97d7e6; 2355d9a",
         deviation="§3b: χ²(j−2) replaced by a 20,000-replicate Monte Carlo null; §3c: excursions kept, null not rerun at 1e5"),
    dict(milestone="M5 (DP1 conditional)", claim_id="DP1-cond-CNN", hypothesis="Learned CNN summary reaches γ² ≥ 280 on lognormal fields (would re-open M2b)",
         rule="any S1-S5 cell γ² ≥ 280 ⇒ re-open M2b", dev_value="largest γ² 1.43 / 2.18 / 2.11 (MPS seeds), 1.70 (CPU); largest upper limit 2.51; N=64 only",
         dev_verdict="does NOT fire", heldout_value=NA, heldout_verdict="-", interval="95% bootstrap upper limit", label="dev",
         source_section="CLAUDE.md §3b, §3f F4", source_csv=S + "m5_norm_cnn_gamma2_mps_seed1.csv; " + S + "m5_norm_cnn_gamma2_mps_seed2.csv",
         source_commit="20b3ad5", deviation="§3f: pre-fix value 0.25 (all N); post-fix run at N=64 only (N>64 not run)"),
    # ---------------- M3 ----------------
    dict(milestone="M3", claim_id="M3-smoke", hypothesis="NPE trained to convergence recovers the analytic posterior on the M0 toy",
         rule="mean within 0.05, s.d. within 10% of 0.30, coverage ±0.03", dev_value="passes", dev_verdict="PASS (pytest)", heldout_value=NA,
         heldout_verdict="-", interval="-", label="dev (implementation test)", source_section="PLAN.md l.99", source_csv="tests/test_npe_smoke.py",
         source_commit="12d09e3", deviation="-"),
    dict(milestone="M3", claim_id="M3-per-NPE", hypothesis="Every NPE used downstream passes HPD coverage ±0.03 (1,000 tests)",
         rule="|HPD68 − 0.68|, |HPD95 − 0.95| ≤ 0.03", dev_value="23 of 24 pass; failures not reproducible across test sets",
         dev_verdict="NOT MET as written → criterion replaced", heldout_value=NA, heldout_verdict="-", interval="-", label="dev",
         source_section="PLAN.md l.89, l.101; CLAUDE.md §3c", source_csv=S + "npe_retest.csv; " + S + "npe_retest_5000.csv", source_commit="12d09e3",
         deviation="§3c: replaced by the 3-seed ensemble criterion on 5,000 fresh simulations"),
    dict(milestone="M3 close-out", claim_id="M3-ensemble", hypothesis="3-seed ensembles are calibrated",
         rule="each configuration within ±0.02 at 68%/95%; pooled offset within ±0.01 (else recorded baseline, no inflation)",
         dev_value="pooled offset +0.003 / +0.001; all within ±0.02 except Gaussian N=128 PS (HPD68 0.708)", dev_verdict="pooled MET; Gaussian N=128 PS accepted conservative baseline",
         heldout_value=NA, heldout_verdict="-", interval="-", label="dev", source_section="CLAUDE.md §3c, §3e, §3f D1", source_csv=S + "npe_ensemble.csv",
         source_commit="01155d1; 82f7e4c", deviation="§3f D1: lognormal rows rerun on normalized maps; §3e Gaussian N=128 PS over-coverage accepted"),
    dict(milestone="M4b", claim_id="M4b-patience", hypothesis="Gaussian N=128 PS over-coverage is an early-stopping artifact",
         rule="patience-40 retrain moves HPD68 into 0.66-0.70 ⇒ retrain all; else accept", dev_value="over-coverage reproducible (ensemble HPD68 0.705-0.717); patience 40 does not change it",
         dev_verdict="not an artifact → accepted baseline", heldout_value=NA, heldout_verdict="-", interval="-", label="dev",
         source_section="PLAN.md l.141, l.151; CLAUDE.md §3e", source_csv=S + "npe_patience_old.csv; " + S + "npe_patience_new.csv; " + S + "npe_patience_ensemble_check.csv",
         source_commit="d4f29b5", deviation="-"),
    # ---------------- M4 / DP2 / H2 ----------------
    dict(milestone="M4 (DP2)", claim_id="DP2", hypothesis="Amortization diagnosis needed (Gaussian-field error > 0.5 while the exact-likelihood control passes)",
         rule="error > 0.5 on Gaussian fields with control passing ⇒ diagnose before CNN", dev_value="Gaussian-field error ≈ 0.03; control passes except S5 at N=64",
         dev_verdict="does NOT fire (CNN stage goes ahead)", heldout_value=NA, heldout_verdict="-", interval="-", label="dev",
         source_section="CLAUDE.md §3d; PLAN.md l.131", source_csv=S + "m4_median_error.csv", source_commit="4bec63f (tag dp2)", deviation="-"),
    dict(milestone="M4", claim_id="M4-pos-control", hypothesis="Exact-likelihood estimator (a) reproduces b_lin within 5% (positive control)",
         rule="relative error ≤ 5%", dev_value="passes except S5 at N=64: 6.6-6.9% at 80,000 and 320,000 forward sims, amplitude-independent; N=128 1.9-2.2%",
         dev_verdict="PASS with one known failure (S5, N=64)", heldout_value=NA, heldout_verdict="-", interval="-", label="dev",
         source_section="PLAN.md l.119, l.139, l.149; CLAUDE.md §3d", source_csv=S + "m4b_exact_control_S5.csv; " + S + "m4b_exact_control_S5_amplitude.csv",
         source_commit="ab47d0a; d4f29b5", deviation="M4b(d): second-order-template explanation not supported (PLAN l.149)"),
    dict(milestone="M4 / M7", claim_id="H2-accuracy-NPE", hypothesis="H2: influence maps predict realized bias within 25% for 0.1 ≤ |b| ≤ 1 with K ≤ 5 paired runs (summary NPEs)",
         rule="band median relative error ≤ 0.25 pass, ≥ 0.5 fail", dev_value="band median K=1/5/25: infl_b 0.032/0.015/0.011, direct 0.032/0.013/0.007, fisher 0.034/0.021/0.018, infl_a 0.138/0.142/0.141",
         dev_verdict="map (b) PASS", heldout_value="infl_b 0.056/0.029/0.017, direct 0.063/0.032/0.013, fisher 0.059/0.043/0.035, infl_a 0.139/0.115/0.128; sampling failures 4 of 880",
         heldout_verdict="map (b) PASS", interval="95% case bootstrap (in CSV)", label="confirmatory (held-out, M7 Part B)",
         source_section="CLAUDE.md §3d, §3e, §3f D1, §3k Part B", source_csv=S + "m4_median_error.csv; " + S + "m7_partB_verdicts_dev_heldout.csv",
         source_commit="ab47d0a (tag m4); 82f7e4c; 251b5b6", deviation="§3f D1 lognormal rerun (pre-fix at tag m4); §3j Part B acceptance rule for sampling failures (4 of 880 cases)"),
    dict(milestone="M5 / M7", claim_id="H2-accuracy-CNN", hypothesis="H2 accuracy on the learned CNN summary",
         rule="band median relative error ≤ 0.25 pass, ≥ 0.5 fail", dev_value="3 MPS seeds K=1/5/25: infl_b 0.072/0.036/0.023, direct 0.035/0.018/0.007, fisher 0.098/0.052/0.038, infl_a 0.302/0.218/0.215",
         dev_verdict="map (b) PASS (infl_a intermediate)", heldout_value="infl_b 0.145/0.058/0.034, direct 0.139/0.056/0.035, fisher 0.182/0.074/0.049, infl_a 0.294/0.175/0.130",
         heldout_verdict="map (b) PASS", interval="95% case bootstrap (in CSV)", label="confirmatory (held-out, M7 Part B)",
         source_section="CLAUDE.md §3f F4/D2, §3k Part B", source_csv=S + "m5fix_wp2_cnn_median_error.csv; " + S + "m7_partB_verdicts_dev_heldout.csv",
         source_commit="20b3ad5; 251b5b6", deviation="§3f: pre-fix CNN (32515d8) superseded by normalized-map CNN; §3f D2 MPS primary (post-hoc device criterion, §3j)"),
    dict(milestone="M4 / M7", claim_id="H2-comparative", hypothesis="H2: influence map is more accurate than direct and Fisher with the same K runs",
         rule="paired difference (map (b) − baseline) 95% interval entirely below 0 against direct AND Fisher, per K",
         dev_value="vs direct K=1 +0.0002 [−0.0012, +0.0012], K=5 +0.0010 [+0.0003, +0.0018], K=25 +0.0027 [+0.0020, +0.0034]; vs fisher −0.0023/−0.0042/−0.0053 (all below 0)",
         dev_verdict="NOT MET (K 1, 5, 25)", heldout_value="vs direct K=1 −0.0010 [−0.0032, +0.0006], K=5 +0.0001 [−0.0013, +0.0011], K=25 +0.0018 [+0.0011, +0.0028]; vs fisher −0.0100/−0.0118/−0.0169",
         heldout_verdict="NOT MET (K 1, 5, 25)", interval="95% paired bootstrap", label="confirmatory (held-out, M7 Part B)",
         source_section="CLAUDE.md §3d, §3k Part B", source_csv=S + "m4_paired_difference.csv; " + S + "m7_partB_verdicts_dev_heldout.csv",
         source_commit="ab47d0a; 82f7e4c; 251b5b6", deviation="§3j Part B sampling-failure handling (4 of 880 cases)"),
    dict(milestone="M5", claim_id="H2-comparative-CNN", hypothesis="H2 comparative clause on the CNN summary",
         rule="map (b) better than direct and Fisher", dev_value="direct beats map (b): 0.035 vs 0.072 at K=1 (non-overlapping intervals); (b) beats Fisher",
         dev_verdict="NOT MET", heldout_value="not a separate Part B row (CNN accuracy row only)", heldout_verdict="-", interval="95% case bootstrap",
         label="dev", source_section="CLAUDE.md §3f F4, D2", source_csv=S + "m5fix_wp2_cnn_median_error.csv", source_commit="20b3ad5", deviation="-"),
    dict(milestone="M4", claim_id="M4-neg-control", hypothesis="Negative control: the A1 (well-specified) template gives |b̂| ≤ 0.05",
         rule="|b̂| ≤ 0.05", dev_value="paired A1 template identically 0 (trivial); unpaired A1 floor per-component s.d. 0.98-1.03 / 0.44-0.47 / 0.21-0.22 at K=1/5/25 (= 1/√K)",
         dev_verdict="NOT TESTED AS WRITTEN (PLAN box open)", heldout_value=NA, heldout_verdict="-", interval="-", label="dev",
         source_section="PLAN.md l.125; CLAUDE.md §3f D1", source_csv=S + "m4b_a1_noise_floor.csv", source_commit="d4f29b5; 82f7e4c",
         deviation="Proposal §6 control replaced in practice by the M4b unpaired noise floor"),
    dict(milestone="M4", claim_id="M4-flag-v1", hypothesis="First-order flag v1 (|I·r_obs| > 0.25|b̂|) detects first-order failures",
         rule="(no numeric rule at M4; v2 rule hit ≥ 0.8 at FA ≤ 10% applied retrospectively)", dev_value="hit 0.24 (0.14 after seeding), FA 0.08",
         dev_verdict="DROPPED (unstable)", heldout_value=NA, heldout_verdict="-", interval="-", label="dev", source_section="CLAUDE.md §3d, §3e",
         source_csv=S + "m4_flag.csv", source_commit="ab47d0a; d4f29b5", deviation="-"),
    dict(milestone="M4b / M7", claim_id="H2-unpaired", hypothesis="M4b(a) prediction: unpaired templates follow 1/(|b|√K); no method meets 0.25 on 0.1-1σ at K ≤ 5",
         rule="no method ≤ 0.25 on the band at K ≤ 5 (ratio to floor reported, not judged)", dev_value="best K=5 band median 0.886 (fisher)",
         dev_verdict="expectation HOLDS", heldout_value="best K=5 band median 1.009 (fisher); sampling failures 4 of 880", heldout_verdict="expectation HOLDS",
         interval="95% case bootstrap (in CSV)", label="confirmatory (held-out, M7 Part B)", source_section="CLAUDE.md §3d, §3e, §3f D1, §3k Part B",
         source_csv=S + "m4b_median_error.csv; " + S + "m4b_error_by_b_bin_unpaired.csv; " + S + "m7_partB_verdicts_dev_heldout.csv",
         source_commit="d4f29b5 (tag m4b); 82f7e4c; 251b5b6", deviation="§3f D1 lognormal rerun (0.93 → 0.886 best band median at K=5)"),
    dict(milestone="M4b / M7", claim_id="H2-flag-v2", hypothesis="Flag v2 (‖b̂_direct − b̂_(b)‖ > 0.25‖b̂_(b)‖) detects first-order failures (paired templates)",
         rule="hit ≥ 0.8 at false alarms ≤ 10% (else dropped from WP3)", dev_value="K=1 hit 0.89 FA 0.055; K=5 0.96 / 0.027; K=25 0.85 / 0.007 (46 failures, all PS)",
         dev_verdict="MET at every K", heldout_value="K=1 0.89 / 0.088; K=5 0.96 / 0.043; K=25 0.85 / 0.011 (46 failures)", heldout_verdict="MET at every K",
         interval="95% bootstrap (in CSV)", label="confirmatory (held-out, M7 Part B)", source_section="CLAUDE.md §3d, §3e, §3f D1, §3k Part B",
         source_csv=S + "m4b_flag_v2.csv; " + S + "m7_partB_verdicts_dev_heldout.csv", source_commit="d4f29b5; 82f7e4c; 251b5b6",
         deviation="Unpaired: hit 0.22-0.28 at FA 7-9% (rule not met) → paired-only diagnostic (§3e)"),
    dict(milestone="M5 / M7", claim_id="H2-flag-v2-CNN", hypothesis="Flag v2 on the CNN summary",
         rule="hit ≥ 0.8 at FA ≤ 10%; undefined without genuine failures", dev_value="0 genuine first-order failures; FA 0.2-0.6%",
         dev_verdict="UNDEFINED", heldout_value="hit 0.29 (2 of 7, all H-floor), FA 0.000 at every K", heldout_verdict="NOT MET",
         interval="Wilson 95% [0.08, 0.64] (EXPLORATORY diag f)", label="confirmatory (held-out, M7 Part B)", source_section="CLAUDE.md §3f F4, §3k Part B and diag (f)",
         source_csv=S + "m5fix_wp2_cnn_flag_v2.csv; " + S + "m7_partB_verdicts_dev_heldout.csv; " + S + "m7_partB_diag_f_cnn_flag.csv",
         source_commit="20b3ad5; 251b5b6; 4217953", deviation="-"),
    dict(milestone="M4b", claim_id="M4b-c-nonGauss", hypothesis="Estimator (a) − (b) → 0 at σ_G² = 0 and grows with σ_G²",
         rule="qualitative (pre-registered expectation)", dev_value="map diff PS 0.155 → 0.295, ℓ1 0.113 → 0.144 (σ_G² 0 → 1); floor ≈ 0.11-0.16 at σ_G² = 0",
         dev_verdict="holds weakly for PS, not clearly for ℓ1; '→ 0' holds only to a floor", heldout_value=NA, heldout_verdict="-", interval="-", label="dev",
         source_section="CLAUDE.md §3d, §3f D1; PLAN.md l.148", source_csv=S + "m4b_nongaussian_scan.csv", source_commit="d4f29b5; 82f7e4c",
         deviation="§3f D1: pre-fix curve 0.155 → 0.681 (PS) was mostly the lognormal artifact"),
    dict(milestone="M4c", claim_id="M4c-ladder", hypothesis="The (a)-vs-(b) floor and the S5 anomaly come from estimator (a)'s Gaussian / θ-independent-covariance assumption",
         rule="holds if L0 ≤ 1% every profile, error appears at L1 and/or L2, and L2-merged brings S5 < 5%; if L0 fails: numerical, stop",
         dev_value="L0 seed-mean error vs exact derivative 0.4-1.1%; raw L1 18-22% (S1, S2, S5); log L2 3.9-4.9%; L2-merged 0.7-1.7% (computed here from the CSV)",
         dev_verdict="holds in part (shape yes, θ-independent covariance no)", heldout_value=NA, heldout_verdict="-", interval="-", label="dev",
         source_section="CLAUDE.md §3e; PLAN.md l.144", source_csv=S + "m4c_ladder.csv", source_commit="54861b2", deviation="-"),
    # ---------------- M5 / m5-fix ----------------
    dict(milestone="M5", claim_id="M5-device", hypothesis="MPS training is equivalent to CPU for the CNN",
         rule="plan: means within 0.1 σ_post and coverage within 0.03; revised (post hoc, §3j): CPU-MPS difference ≤ seed-to-seed difference",
         dev_value="plan criteria: 0.30 σ_post, ΔHPD68 0.044 (FAIL); revised: CPU-MPS 0.294 vs MPS seed-to-seed 0.293-0.362",
         dev_verdict="plan FAIL; revised criterion MET → MPS primary", heldout_value=NA, heldout_verdict="-", interval="-", label="dev",
         source_section="CLAUDE.md §3f, D2, §3j", source_csv=S + "m5_mps_check.csv; " + S + "m5_norm_pairs_device_pairs.csv; " + S + "m5_norm_pairs_seeds_mps.csv",
         source_commit="54861b2; 20b3ad5", deviation="§3j: MPS criterion revised post hoc; seed-to-seed measured on MPS only"),
    dict(milestone="M5", claim_id="M5-CNN-coverage", hypothesis="CNN posteriors pass the M3 ensemble calibration criteria",
         rule="each within ±0.02 at 68/95%; pooled offset ±0.01", dev_value="per seed HPD68 0.700/0.712/0.670 (CPU 0.683); pooled +0.014 / +0.002; mixture 0.738 / 0.971",
         dev_verdict="NOT MET on HPD68 → accepted conservative property (D2)", heldout_value=NA, heldout_verdict="-", interval="-", label="dev",
         source_section="CLAUDE.md §3f F4, D2", source_csv=S + "m5_norm_cnn_coverage_mps.csv; " + S + "m5_norm_cnn_coverage_cpu.csv", source_commit="20b3ad5",
         deviation="Pre-fix M5 (32515d8) also failed (HPD68 0.72-0.76)"),
    dict(milestone="m5-fix", claim_id="m5fix-F1", hypothesis="Old lognormal simulator has a noise-free mean(ln x) = −σ²(θ)/2 artifact",
         rule="s.d. across maps of mean(ln x) ≲ 1e-5 ⇒ artifact", dev_value="3.1e-8 (θ0), 6.7e-8 float32", dev_verdict="artifact CONFIRMED",
         heldout_value=NA, heldout_verdict="-", interval="-", label="dev", source_section="CLAUDE.md §3f F1", source_csv="CLAUDE.md (record: results/m5fix/f1.json is not committed); scripts/m5fix_f1.py",
         source_commit="ee9f446", deviation="Led to F2 (per-map normalization) and the D1 rerun"),
    dict(milestone="m5-fix", claim_id="m5fix-F3", hypothesis="Committed M4/M4b lognormal N=64 cells survive the simulator fix",
         rule="posterior s.d. changes < 5% and errors inside committed bootstrap intervals", dev_value="ln A s.d. −23% (PS), −38% (ℓ1); several medians outside intervals",
         dev_verdict="NOT MET → D1 rerun", heldout_value=NA, heldout_verdict="-", interval="-", label="dev", source_section="CLAUDE.md §3f F3",
         source_csv=S + "m5fix_f3_coverage.csv; " + S + "m5fix_f3_m4_median_error.csv", source_commit="ee9f446", deviation="-"),
    dict(milestone="m5-fix", claim_id="m5fix-F4-sd", hypothesis="Normalized-map CNN posterior s.d. ≳ 0.05 for ln A (not 4× tighter than PS)",
         rule="post_sd(ln A) ≳ 0.05", dev_value="0.085-0.089 (vs 0.095 Gaussian PS NPE)", dev_verdict="MET", heldout_value=NA, heldout_verdict="-",
         interval="-", label="dev", source_section="CLAUDE.md §3f F4", source_csv=S + "m5_norm_cnn_coverage_mps.csv", source_commit="20b3ad5", deviation="-"),
    dict(milestone="m5-fix", claim_id="m5fix-F5", hypothesis="Estimator (a) in the raw P̂ variable lowers the (a)-vs-(b) floor (INFERRED hypothesis)",
         rule="qualitative", dev_value="0.168 (raw) vs 0.155 (log) at N=64; 0.120 vs 0.117 at N=128", dev_verdict="NOT SUPPORTED", heldout_value=NA,
         heldout_verdict="-", interval="-", label="dev", source_section="CLAUDE.md §3f F5, D2", source_csv=S + "m5fix_f5_raw_variable.csv", source_commit="ee9f446", deviation="-"),
    # ---------------- M6 / DP3 / H3 ----------------
    dict(milestone="M6", claim_id="M6-pilot", hypothesis="Location-model classifiers reproduce the pilot confusion matrices",
         rule="balanced accuracy 0.70 and 0.87 ± 0.02 (seed 7)", dev_value="0.696 (x only), 0.866 (x and y)", dev_verdict="MET",
         heldout_value=NA, heldout_verdict="-", interval="-", label="dev", source_section="CLAUDE.md §3, §3h", source_csv=S + "m6_pilot_reproduction.csv",
         source_commit="b55de0c", deviation="-"),
    dict(milestone="M6 (DP3)", claim_id="H3-classify (DP3)", hypothesis="H3: three features classify the four regimes with balanced accuracy ≥ 0.8 where detectable at 50% power",
         rule="C2 balanced accuracy averaged over detectable scenarios < 0.8 ⇒ WP3 becomes a characterization note", dev_value="0.846 [0.832, 0.859] over 108 detectable scenarios; 62% of scenarios individually ≥ 0.8",
         dev_verdict="rule does NOT fire; clause met pooled, heterogeneous", heldout_value="not run (M7 design: remedy comparison, no classification; user decision 28 Dec)",
         heldout_verdict="-", interval="95% bootstrap over scenarios", label="dev (analytic grid; pre-registered §3h)", source_section="CLAUDE.md §3h, §3i",
         source_csv=S + "m6_classifier_summary.csv", source_commit="b55de0c; 2baff92 (tag m6)", deviation="§3j: DP3's 'test in M7' superseded by the no-routing decision"),
    dict(milestone="M6", claim_id="H3-recall", hypothesis="H3 falsifier: any class recall interval includes chance (0.25)",
         rule="interval includes 0.25 ⇒ falsified", dev_value="C2 recall A1 0.92, D1 0.81 [0.78, 0.84], D2 0.95, D3 0.70 [0.65, 0.75]",
         dev_verdict="not falsified (no interval near 0.25)", heldout_value=NA, heldout_verdict="-", interval="95% scenario bootstrap (B=2000)", label="dev",
         source_section="CLAUDE.md §3h, §3i", source_csv=S + "m6_recall_bootstrap.csv", source_commit="08af5bb",
         deviation="§3i: registered Wilson intervals replaced by the scenario bootstrap for inference (Wilson 20-70× too narrow)"),
    dict(milestone="M6", claim_id="H3-routing", hypothesis="H3: routing each regime to its remedy beats the best always-on remedy on both bias and coverage error",
         rule="routed C2 must beat the best always-on on mean |error| AND coverage error", dev_value="route_C2 − always_robust: error +0.098 [0.065, 0.135]; coverage +0.002 [−0.001, +0.004]; C3 and oracle beat it",
         dev_verdict="FALSIFIED for C1/C2", heldout_value=NA, heldout_verdict="-", interval="95% bootstrap over scenarios", label="dev",
         source_section="CLAUDE.md §3h, §3i", source_csv=S + "m6_routing.csv; " + S + "m6_routing_by_regime.csv", source_commit="b55de0c", deviation="-"),
    dict(milestone="M6", claim_id="H3-influence-feature", hypothesis="The influence-projected bias adds information to the two checks",
         rule="(C2 vs C1 comparison)", dev_value="b̂ is a deterministic function of s² (Spearman 1.000 for s² > 1); C1 = C2 on 99.2-99.4% of datasets",
         dev_verdict="UNTESTABLE in the location model", heldout_value="not tested on fields (redundant by construction)", heldout_verdict="-", interval="-",
         label="dev", source_section="CLAUDE.md §3i, §3j", source_csv=S + "m6_classifier_summary.csv; scripts/diagnostics/m6_evidence.py", source_commit="08af5bb",
         deviation="§3j 29 Dec: influence feature not tested on fields"),
    dict(milestone="M6", claim_id="M6-power", hypothesis="Every check has power ≥ α in the location model (GoF-power note)",
         rule="power ≥ 0.05 per cell (expectation, can fail)", dev_value="matched 0.13-1.00; unmatched 0.042-0.058 (at α within noise)",
         dev_verdict="no power clearly below α", heldout_value=NA, heldout_verdict="-", interval="-", label="dev", source_section="CLAUDE.md §3h",
         source_csv=S + "m6_power_per_cell.csv", source_commit="b55de0c", deviation="-"),
    # ---------------- M7 Part A predictions ----------------
    dict(milestone="M7 Part A", claim_id="M7A-P1", hypothesis="Template correction (K=5, θ_ref = posterior mean) removes most D1 bias",
         rule="median corrected/none error ≤ 0.25 over D1 groups with none-error ≥ 0.5σ; K=5 no worse than K=1",
         dev_value="median ratio 0.94 (1.2% of groups ≤ 0.25); post hoc: residual bias 0.17-0.18σ vs floor 0.16σ", dev_verdict="FAILED as registered",
         heldout_value="see M7-remedy-residual", heldout_verdict="-", interval="-", label="dev (pre-registered §3k)", source_section="CLAUDE.md §3k (value quoted from the record)",
         source_csv=S + "m7_dev_class_tables.csv; " + S + "m7_dev_posthoc_bias_removal.csv", source_commit="9bc1c72",
         deviation="Erratum to the registered text ('both ≈ |b|'); ratio contains the 0.80σ noise floor (§3k)"),
    dict(milestone="M7 Part A", claim_id="M7A-P2", hypothesis="Harm on A1 ≈ gain on D1 (p* ≈ 0.5)", rule="groups with gain ≥ 0.3σ: |harm − gain| ≤ 0.25 max, p* ∈ [0.4, 0.6]",
         dev_value="44 of 44 within; median p* 0.498", dev_verdict="MET", heldout_value="see M7-remedy-pstar", heldout_verdict="-", interval="-",
         label="dev (pre-registered §3k)", source_section="CLAUDE.md §3k", source_csv=S + "m7_dev_44_pstar_groups.csv; " + S + "m7_dev_pstar_per_cell.csv",
         source_commit="9bc1c72; c0af1c5", deviation="-"),
    dict(milestone="M7 Part A", claim_id="M7A-P3", hypothesis="Widen helps only D2", rule="lowers D2 error in every truth × cell; moves A1/D1/O1 error < 0.1σ and coverage error < 0.02 (intervals included)",
         dev_value="D2 64 of 64 (4.46 → 1.33σ); A1 error +0.027 [0.013, 0.042]; A1 HPD68 −0.0025 [−0.027, +0.025]", dev_verdict="PARTLY MET (A1 HPD68 not confirmed at registered precision)",
         heldout_value="see M7-remedy-widen", heldout_verdict="-", interval="95% case bootstrap", label="dev (pre-registered §3k)", source_section="CLAUDE.md §3k",
         source_csv=S + "m7_dev_d2_per_truth.csv; " + S + "m7_dev_paired_differences.csv", source_commit="9bc1c72",
         deviation="Box projection instead of rejection sampling (§3k deviation i)"),
    dict(milestone="M7 Part A", claim_id="M7A-P4", hypothesis="O1's own-template correction is harmless", rule="O1 error change < 0.1σ",
         dev_value="+0.002 [0.001, 0.003]", dev_verdict="MET", heldout_value=NA, heldout_verdict="-", interval="95% case bootstrap", label="dev (pre-registered §3k)",
         source_section="CLAUDE.md §3k", source_csv=S + "m7_dev_paired_differences.csv", source_commit="9bc1c72", deviation="-"),
    # ---------------- M7 §4.4 remedy rows (Part B) ----------------
    dict(milestone="M7 (§4.4)", claim_id="M7-remedy-residual", hypothesis="Template-corrected bias removal reaches the no-discrepancy floor",
         rule="median residual (groups with uncorrected bias ≥ 0.5σ) ≤ floor + 0.05σ (point estimate decides)",
         dev_value="residual 0.184 vs floor 0.160 + 0.05 (n=537); margin +0.024 [−0.045, +0.061]", dev_verdict="PASS",
         heldout_value="residual 0.278 vs 0.160 + 0.05 (n=546); margin +0.118 [+0.048, +0.164]", heldout_verdict="FAIL",
         interval="95% bootstrap (reported, not deciding)", label="confirmatory (held-out, M7 Part B)", source_section="CLAUDE.md §3k Part B; docs/M7_protocol_DRAFT.md §4.4",
         source_csv=S + "m7_dev_44_residual.csv; " + S + "m7_partB_verdicts_dev_heldout.csv", source_commit="251b5b6",
         deviation="30 Dec copy-weighting note (§3k end): amplitude-free pixel copies counted 5×; collapsed (EXPLORATORY) 0.221 (n=310) — still FAIL; m7b_s4_0_collapsed.csv"),
    dict(milestone="M7 (§4.4)", claim_id="M7-remedy-pstar", hypothesis="Harm/gain symmetry of the template correction (p* ∈ [0.4, 0.6])",
         rule="p* ∈ [0.4, 0.6] for every group with gain ≥ 0.3σ (K=5)", dev_value="44 of 44; min 0.447, median 0.498, max 0.547", dev_verdict="PASS",
         heldout_value="60 of 70; min 0.367, median 0.490, max 0.556 (all 10 outside are pixel_window)", heldout_verdict="FAIL", interval="-",
         label="confirmatory (held-out, M7 Part B)", source_section="CLAUDE.md §3k Part B; docs/M7_protocol_DRAFT.md §4.4",
         source_csv=S + "m7_dev_44_pstar_groups.csv; " + S + "m7_partB_verdicts_dev_heldout.csv", source_commit="251b5b6",
         deviation="30 Dec copy-weighting note: collapsed (EXPLORATORY) 28 of 30 — still FAIL"),
    dict(milestone="M7 (§4.4)", claim_id="M7-remedy-widen", hypothesis="Prior widening fixes D2 without harming A1/D1/O1",
         rule="(a) D2 widen − none < 0 in every truth × cell; (b) A1/D1/O1 pooled difference interval inside [−0.05, +0.05]σ",
         dev_value="(a) 64/64 (least −0.901); (b) A1 +0.027 [+0.013, +0.042], D1 −0.011, O1 −0.012", dev_verdict="PASS",
         heldout_value="(a) 64/64 (least −0.902); (b) A1 +0.027 [+0.013, +0.042], D1 −0.032 [−0.033, −0.030], O1 −0.012", heldout_verdict="PASS",
         interval="95% case bootstrap", label="confirmatory (held-out, M7 Part B)", source_section="CLAUDE.md §3k Part B; docs/M7_protocol_DRAFT.md §4.4",
         source_csv=S + "m7_dev_44_widen_cases.csv; " + S + "m7_dev_paired_differences.csv; " + S + "m7_partB_verdicts_dev_heldout.csv", source_commit="251b5b6", deviation="-"),
    dict(milestone="M7 (§4.4)", claim_id="M7-remedy-mix50", hypothesis="Equal-weight mixture (p=0.5) is calibrated at every mix and beats both pure remedies in worst-case loss",
         rule="all 10 |coverage errors| ≤ 0.03 AND max-loss(mix) < min(max-loss none, corrected)",
         dev_value="max |cov err| 0.0051; max-loss none 1.042, corr 1.039, mix 0.880 (diff −0.160 [−0.163, −0.150])", dev_verdict="PASS",
         heldout_value="max |cov err| 0.0477; max-loss none 1.987, corr 1.876, mix 1.328 (diff −0.549)", heldout_verdict="FAIL",
         interval="95% cluster bootstrap", label="confirmatory (held-out, M7 Part B)", source_section="CLAUDE.md §3k addendum and Part B; docs/M7_protocol_DRAFT.md §4.4",
         source_csv=S + "m7_dev_mix50_row.csv; " + S + "m7_partB_verdicts_dev_heldout.csv", source_commit="251b5b6",
         deviation="30 Dec copy-weighting note: collapsed (EXPLORATORY) max |cov err| 0.0168 — would PASS; recorded verdict stands (FAIL)"),
    # ---------------- M7 mixture addendum ----------------
    dict(milestone="M7 mixture addendum", claim_id="MIX-M1", hypothesis="Trust-weighted mixture beats the better pure remedy in expected loss under trust p",
         rule="p = 0.25 and 0.75: E_p[mix] − min(E_p[none], E_p[corr]) < 0 with 95% cluster interval entirely below 0 (pooled)",
         dev_value="p=0.25 −0.0060 [−0.0079, −0.0041]; p=0.75 −0.0043 [−0.0063, −0.0023]; p=0.5 −0.0414", dev_verdict="MET",
         heldout_value=NA, heldout_verdict="-", interval="95% cluster bootstrap", label="EXPLORATORY (pre-registered addendum, dev)",
         source_section="CLAUDE.md §3k addendum", source_csv=S + "m7_mix_M1_pooled.csv", source_commit="49a008d; c0af1c5", deviation="§3k: interval amended to cluster bootstrap before the run"),
    dict(milestone="M7 mixture addendum", claim_id="MIX-M2", hypothesis="Mixture is exactly calibrated when the evaluation mix equals p (implementation check)",
         rule="|HPD68 − 0.68| and |HPD95 − 0.95| ≤ 0.03 at π = p, p ∈ {0.25, 0.5, 0.75}", dev_value="HPD68 −0.004/−0.003/−0.006; HPD95 −0.001/−0.003/−0.002",
         dev_verdict="MET", heldout_value=NA, heldout_verdict="-", interval="95% cluster bootstrap", label="EXPLORATORY (pre-registered addendum, dev)",
         source_section="CLAUDE.md §3k addendum", source_csv=S + "m7_mix_M2_check.csv", source_commit="49a008d; c0af1c5", deviation="-"),
    dict(milestone="M7 mixture addendum", claim_id="MIX-M3", hypothesis="Mixture gain is a noise-smoothing effect below ≈ 3.5σ bias (analytic)",
         rule="difference negative in every bias stratum < 3σ (secondary)", dev_value="negative in every stratum < 3σ for every p; ≥ 3σ positive at p=0.25 (+0.019) and 0.75 (+0.027)",
         dev_verdict="as predicted", heldout_value=NA, heldout_verdict="-", interval="95% cluster bootstrap", label="EXPLORATORY (pre-registered addendum, dev)",
         source_section="CLAUDE.md §3k addendum", source_csv=S + "m7_mix_M3_strata.csv", source_commit="49a008d; c0af1c5", deviation="-"),
    dict(milestone="M7 mixture addendum", claim_id="MIX-M4", hypothesis="(i) mixture loss ≤ worse pure remedy at every π; (ii) coverage error ≤ 0.03 only where π = p",
         rule="qualitative grid", dev_value="(i) 15 of 15; (ii) within 0.03 at π = p (3/3) and also at 4 of 12 off-diagonal cells (all p = 0.5)",
         dev_verdict="(i) MET by construction; (ii) FAILED as worded", heldout_value=NA, heldout_verdict="-", interval="95% cluster bootstrap",
         label="EXPLORATORY (pre-registered addendum, dev)", source_section="CLAUDE.md §3k addendum", source_csv=S + "m7_mix_M4_grid.csv",
         source_commit="49a008d; c0af1c5", deviation="-"),
    # ---------------- M7b ----------------
]

M7B = [
    ("C1", "Low-D control: one-step template correction already reaches the cell floor where D ≤ 0.03", "pooled one-step excess, low-D units ≤ 0.05", 0, "-"),
    ("C2", "Mechanism: one-step correction leaves excess where D ≥ 0.1 and bias ≥ 2σ", "pooled one-step excess, high-D, bias ≥ 2σ > 0.05", 1, "-"),
    ("C3", "Remedy: iterated template reaches the floor in high-D units with P = D_max^5 × bias ≤ 0.1", "pooled iterated excess, high-D P ≤ 0.1 ≤ 0.05", 2,
     "EXPLORATORY diag (a): HKt 0.036 and HPm 0.040 close to the bar"),
    ("C4", "Limit: where P > 0.1 the iteration stops short of the oracle", "pooled (iterated − oracle), P > 0.1 > 0.05; UNDEFINED if none", 3,
     "EXPLORATORY diag (a): pooled pass carried by HPm alone (HKm 0.035)"),
    ("C5a", "Domain: k-space and pixel operators behave alike (high-D, P ≤ 0.1, iterated)", "|k − pixel| pooled iterated excess ≤ 0.05; UNDEFINED if a corner is empty", 4, "-"),
    ("C5b", "Domain: k-space and pixel operators behave alike (low-D, one-step)", "|k − pixel| pooled one-step excess ≤ 0.05; UNDEFINED if a corner is empty", 5,
     "Held-out pixel × low-D corner empty (no unit with a population group)"),
    ("C6", "Equal-weight mixture with the iterated template is calibrated in low-D units", "max |coverage error| over π and both levels, low-D ≤ 0.03", 6, "-"),
    ("C6-high", "Mixture coverage in high-D units (reported, not judged)", "-", 7, "-"),
    ("secondary", "Spearman(one-step excess, D_max × bias) over units with D_max > 0.03", "expected ≥ 0.5 (not a verdict)", 14, "-"),
]


def fmt(x):
    return "nan" if x != x else f"{x:.4f}"


def m7b_rows():
    import pandas as pd
    ho = pd.read_csv(ROOT / S / "m7b_heldout_phase2_claims.csv")
    dv = pd.read_csv(ROOT / S / "m7b_dev_phase2_claims.csv")
    out = []
    for cid, hyp, rule, i, dev_note in M7B:
        h, d = ho.iloc[i], dv.iloc[i]
        iv = "-" if h.ci90_lo != h.ci90_lo else f"90% cluster bootstrap: dev [{fmt(d.ci90_lo)}, {fmt(d.ci90_hi)}]; held-out [{fmt(h.ci90_lo)}, {fmt(h.ci90_hi)}]"
        extra = f" (n units {int(h.n)})" if h.n == h.n else ""
        dextra = f" (n units {int(d.n)})" if d.n == d.n else ""
        dev_note2 = dev_note
        if cid == "C1":
            dev_note2 = "Held-out 90% interval [0.0012, 0.0202] does not contain the point estimate (note in §3m; point estimate decides)"
        out.append(dict(milestone="M7b", claim_id=f"M7b-{cid}", hypothesis=hyp, rule=rule,
                        dev_value=f"{fmt(d.stat)}{dextra} (dry run on the DEV operators the rules were tuned on; code check)",
                        dev_verdict=str(d.verdict), heldout_value=f"{fmt(h.stat)}{extra}", heldout_verdict=str(h.verdict), interval=iv,
                        label="confirmatory (held-out, M7b)", source_section="CLAUDE.md §3m (registration and confirmatory record)",
                        source_csv=S + "m7b_dev_phase2_claims.csv; " + S + "m7b_heldout_phase2_claims.csv", source_commit="0c817bb (dev dry run); 7a6530f (record)",
                        deviation=dev_note2))
    return out


def check_sources(rows):
    missing = []
    for r in rows:
        for p in r["source_csv"].split(";"):
            p = p.strip().split(" (")[0]
            if p and not (ROOT / p).exists():
                missing.append((r["claim_id"], p))
    return missing


def md_escape(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def main():
    REP.mkdir(exist_ok=True)
    rows = ROWS + m7b_rows()
    miss = check_sources(rows)
    if miss:
        raise SystemExit(f"missing source paths: {miss}")
    with open(REP / "claims_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    lines = ["# Claims table (M8 P0)", "",
             f"Generated by `scripts/report/make_p0_tables.py` from committed files at base {head} (branch m8). Machine-readable copy: `report/claims_table.csv`.",
             "", "Labels: *confirmatory* = verdict on the sealed held-out family, final; *dev* = development data (pre-registered where the section says so);",
             "*EXPLORATORY* = post hoc or registered as exploratory. Every value is transcribed from the cited CSV or from the CLAUDE.md record (SOURCED);",
             "cells marked \"computed here\" were derived from the cited committed CSV by this script's author (INFERRED, arithmetic only).",
             "Intervals are 95% unless the column says 90% (only M7b registered 90% intervals).", "",
             f"Rows: {len(rows)}. Every `source_csv` path was checked to exist.", ""]
    lines.append("| " + " | ".join(COLS) + " |")
    lines.append("|" + "---|" * len(COLS))
    for r in rows:
        lines.append("| " + " | ".join(md_escape(r[c]) for c in COLS) + " |")
    (REP / "claims_table.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
