"""M8 P0: the results/summary CSV inventory (writer script, milestone, label, first commit) inserted into report/inventory.md
between the markers <!-- CSV-TABLE-START --> and <!-- CSV-TABLE-END -->.

Writer attribution: the script whose source writes that file name (found by reading scripts/; see the notes column where the name
is built from a pattern or no committed writer exists). First commit = the commit that added the file (git log --diff-filter=A).

Usage: python scripts/report/make_inventory_csv_table.py
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INV = ROOT / "report" / "inventory.md"

# (regex on the basename, writer, milestone, label, note)
RULES = [
    (r"a1_rejection$", "scripts/a1_calibration.py", "M2", "dev", "record of why the χ² reference was replaced"),
    (r"a1_rejection_mc$", "scripts/run_gof_null.py", "M2 close-out", "dev", ""),
    (r"m4_estimator_a_convergence$", "scripts/estimator_a_convergence.py", "M4", "dev", ""),
    (r"m4_prior_rule$", "scripts/check_prior_rule.py", "M3 close-out", "dev", ""),
    (r"m4_(flag|median_error|paired_difference|prior_rule_cases|sign_agreement)$", "scripts/make_summary.py", "M4 (lognormal rows rerun in m5-fix D1)", "dev", ""),
    (r"m4b_exact_control_S5(_amplitude)?$", "no committed writer found (computed with msbi.wp2.exact_control)", "M4b (d)", "dev", "added in d4f29b5 with no script writing it"),
    (r"m4b_nongaussian_scan$", "scripts/run_nongaussian_scan.py", "M4b (c)", "dev", ""),
    (r"m4b_.*", "scripts/make_summary.py", "M4b", "dev", ""),
    (r"m4c_ladder$", "scripts/run_ladder.py", "M4c", "dev", ""),
    (r"m5_gaussianity$|m5_norm_gaussianity$", "scripts/m5_gaussianity.py", "M5 / m5-fix", "dev", "name built as m5{SUF}_gaussianity"),
    (r"m5(_norm)?_cnn_gamma2_.*", "scripts/run_cnn_gamma2.py", "M5 (DP1 conditional) / m5-fix F4", "dev", "name built as m5{SUF}_cnn_gamma2_<name>; m5_* = pre-fix, m5_norm_* = normalized maps"),
    (r"m5(_norm)?_(mps_check|cnn_coverage_.*|pairs_.*)$", "scripts/train_cnn.py", "M5 / m5-fix F4", "dev", "name built as m5{SUF}_...; m5_* = pre-fix, m5_norm_* = normalized maps"),
    (r"m5fix_f3_coverage$", "scripts/m5fix_f3_coverage.py", "m5-fix F3", "dev", ""),
    (r"m5fix_f3_m4_median_error$", "scripts/m5fix_f3_m4.py", "m5-fix F3", "dev", ""),
    (r"m5fix_f5_raw_variable$", "scripts/m5fix_f5.py", "m5-fix F5", "dev", ""),
    (r"m5fix_map_difference_whitened$", "scripts/m5fix_map_difference_whitened.py", "m5-fix D3", "dev", ""),
    (r"m5fix_rerun_compare$", "scripts/m5fix_rerun_compare.py", "m5-fix D1", "dev", "old-versus-new comparison"),
    (r"m5fix_rerun_lognormal$", "scripts/m5fix_rerun_lognormal.py", "m5-fix D1", "dev", ""),
    (r"m5fix_wp2_cnn_.*", "scripts/m5fix_wp2_cnn_summary.py", "m5-fix F4 (M5 WP2 on CNN)", "dev", ""),
    (r"m6_recall_bootstrap$", "scripts/diagnostics/m6_evidence.py", "M6 (DP3)", "dev", "replaces Wilson intervals for inference (§3i)"),
    (r"m6_.*", "scripts/make_wp3_summary.py", "M6 (DP3)", "dev", "design pre-registered in CLAUDE.md §3h"),
    (r"m7_dev_44_.*", "scripts/diagnostics/m7_44_stats.py", "M7 Part A (§4.4 dev values)", "dev", "dev inputs to the Part B verdict script"),
    (r"m7_dev_a1_coverage_by_seed$", "scripts/diagnostics/m7_a1_coverage_by_seed.py", "M7 Part A", "EXPLORATORY", "cause-under-check diagnostic"),
    (r"m7_dev_mix50_row$", "scripts/diagnostics/m7_mix50_dev.py", "M7 Part A (§4.4 dev value)", "dev", ""),
    (r"m7_dev_(noise_floor|selection_check)$", "scripts/diagnostics/m7_closeout_checks.py", "M7 Part A close-out", "EXPLORATORY", "read-only checks 2 and 3"),
    (r"m7_dev_posthoc_bias_removal$", "scripts/diagnostics/m7_posthoc.py", "M7 Part A", "EXPLORATORY", "post hoc, labelled POST HOC in §3k"),
    (r"m7_dev_.*", "scripts/make_m7_summary.py", "M7 Part A", "dev", "pre-registered predictions P1-P4 (§3k)"),
    (r"m7_field_null_rates$", "scripts/build_field_nulls.py", "M7 Part A (prep)", "dev", ""),
    (r"m7_predicted_.*", "scripts/m7_predicted_D1_power.py", "M7 Part A (prep)", "dev", ""),
    (r"m7_mix_.*", "scripts/make_m7_mixture_summary.py", "M7 mixture addendum", "EXPLORATORY", "pre-registered, labelled EXPLORATORY in §3k"),
    (r"m7_partB_diag_(g|h)_.*", "scripts/diagnostics/m7_partB_diagnostics_gh.py", "M7 Part B diagnostics", "EXPLORATORY", ""),
    (r"m7_partB_diag_.*", "scripts/diagnostics/m7_partB_diagnostics.py", "M7 Part B diagnostics", "EXPLORATORY", ""),
    (r"m7_partB_verdicts_dev_heldout$|m7_partB_secondary_failed_cases$", "scripts/make_m7_partB_summary.py (copy of scripts/m7_partB_verdicts.py output)", "M7 Part B", "confirmatory", "secondary table is EXPLORATORY (box projection)"),
    (r"m7_partB_meta_.*", "scripts/make_m7_partB_summary.py", "M7 Part B", "confirmatory (run record)", ""),
    (r"m7b_a_oracle_by_cell$", "scripts/m7b_a_oracle_by_cell.py", "M7b stage 1", "EXPLORATORY", "touches the opened M7 held-out family"),
    (r"m7b_b_D$|m7b_b_check_D_vs_gap$", "scripts/m7b_b_D.py", "M7b stage 1", "dev + EXPLORATORY", "dev profiles dev; held-out profiles and the check EXPLORATORY"),
    (r"m7b_c_iter_dev$", "scripts/m7b_c_iter_dev.py", "M7b stage 1", "dev", ""),
    (r"m7b_s2a_K_extreme$", "scripts/m7b_s2a_K_extreme.py", "M7b stage 2", "EXPLORATORY", ""),
    (r"m7b_s2b_D_dev(_by_theta)?$", "scripts/m7b_s2b_D_dev.py", "M7b stage 2", "dev", ""),
    (r"m7b_s2c_iter_dev$", "scripts/m7b_s2c_iter_dev.py", "M7b stage 2", "dev", ""),
    (r"m7b_s3a_units$|m7b_s3c_edge$", "scripts/m7b_s3ac.py", "M7b stage 3", "dev (s3c: EXPLORATORY)", ""),
    (r"m7b_s3b_pt_T20$", "scripts/m7b_s3b_pt_T20.py", "M7b stage 3", "dev", ""),
    (r"m7b_s4_0_collapsed$", "scripts/diagnostics/m7b_s4_collapse_copies.py", "M7b stage 4 (M7 deviation note)", "EXPLORATORY", "30 Dec copy-weighting note on the M7 remedy rows"),
    (r"m7b_dev_phase1$", "scripts/run_m7b_heldout.py (phase 1, set dev)", "M7b stage 4 (dry run)", "dev", "code check of the driver"),
    (r"m7b_dev_phase2_.*", "scripts/run_m7b_heldout.py (phase 2, set dev)", "M7b stage 4 (dry run)", "dev", "code check of the driver"),
    (r"m7b_heldout_phase1$", "scripts/run_m7b_heldout.py (phase 1, set heldout)", "M7b", "confirmatory", "committed before phase 2"),
    (r"m7b_heldout_phase2_.*", "scripts/run_m7b_heldout.py (phase 2, set heldout)", "M7b", "confirmatory", "above10 table is descriptive"),
    (r"m7b_diag_.*", "scripts/diagnostics/m7b_diag.py", "M7b diagnostics", "EXPLORATORY", ""),
    (r"npe_ensemble$", "scripts/npe_ensemble.py", "M3 close-out (lognormal rerun m5-fix D1)", "dev", ""),
    (r"npe_retest(_5000)?$", "scripts/npe_retest.py", "M3", "dev", "npe_retest_5000 via --only --n 5000"),
    (r"npe_patience_.*", "scripts/npe_retest.py (--out, INFERRED)", "M4b (Gaussian N=128 PS)", "dev", "the --out flag was added in the same commit"),
    (r"wp1_power_at_tolerance$", "scripts/run_power_check.py", "M3 close-out (DP1 power check)", "dev", ""),
    (r"wp1_power_cells_diagnostic$", "scripts/power_cell_diagnostic.py", "M4b (e)", "dev", ""),
    (r"wp1c?_(dp1_evidence|hos_over_ps|area_dependence|geometry_all|dp1_mc|area_decomposition|corrected_falsifier)$", "scripts/make_summary.py", "M2 / M2c (lognormal rows rerun in m5-fix D1)", "dev", "dev inputs to the H1 verdict rows"),
]


def first_commit(p):
    return subprocess.run(["git", "log", "--diff-filter=A", "--format=%h", "-1", "--", str(p)], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main():
    rows = []
    for p in sorted((ROOT / "results" / "summary").glob("*.csv")):
        b = p.stem
        for rx, w, m, lab, note in RULES:
            if re.fullmatch(rx, b):
                break
        else:
            raise SystemExit(f"no rule for {b}")
        rows.append(f"| `{b}.csv` | {w} | {m} | {lab} | {first_commit(p.relative_to(ROOT))} | {note} |")
    table = ["| CSV | writer | milestone | label | first commit | notes |", "|---|---|---|---|---|---|", *rows]
    txt = INV.read_text()
    a, b = "<!-- CSV-TABLE-START -->", "<!-- CSV-TABLE-END -->"
    i, j = txt.index(a) + len(a), txt.index(b)
    INV.write_text(txt[:i] + "\n" + "\n".join(table) + "\n" + txt[j:])
    print(f"{len(rows)} CSVs")


if __name__ == "__main__":
    main()
