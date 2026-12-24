"""Collect pass/fail evidence tables into results/summary/*.csv (small; committed).

Usage: python scripts/make_summary.py
M2 provides the WP1 tables (DP1 evidence, H1 ratios, area dependence, the M2c controlled scan, the area decomposition and the
Monte Carlo-calibrated DP1 table); later milestones add the rest.
"""
from pathlib import Path

import pandas as pd

from msbi import evidence

ROOT = Path(__file__).resolve().parents[1]
GEO = ["field", "N", "summary", "profile", "d_eff", "b_lnA", "b_n", "lam", "lam_lo", "lam_hi", "gamma2", "gamma2_lo", "gamma2_hi",
       "gamma2_M", "gamma2_M_lo", "gamma2_M_hi", "gamma2_h2"]


def wp1(out, experiment):
    df, boots, profiles = evidence.load_wp1(ROOT / "results", experiment)
    evidence.dp1_table(df).round(5).to_csv(out / f"{experiment}_dp1_evidence.csv", index=False)
    evidence.hos_over_ps(df, boots, profiles).round(5).to_csv(out / f"{experiment}_hos_over_ps.csv", index=False)
    pd.concat([evidence.area_dependence(df, boots, profiles, f, s) for f in ("gaussian", "lognormal") for s in ("ps", "peaks", "l1")]
              ).round(5).to_csv(out / f"{experiment}_area_dependence.csv", index=False)
    df[GEO].round(6).to_csv(out / f"{experiment}_geometry_all.csv", index=False)
    return df, boots, profiles


def m4(out):
    from msbi import wp2
    t, _ = wp2.load_m4(ROOT / "results")
    cases = t[(t.K == 25) & (t.method == "infl_a")].drop_duplicates(wp2.CASE)
    cases.groupby(["field", "N", "summary"]).agg(cases=("included", "size"), included=("included", "sum")).assign(
        excluded=lambda d: d.cases - d.included).reset_index().to_csv(out / "m4_prior_rule_cases.csv", index=False)
    wp2.median_error_table(t).round(4).to_csv(out / "m4_median_error.csv", index=False)
    wp2.sign_table(t).round(4).to_csv(out / "m4_sign_agreement.csv", index=False)
    pd.concat([wp2.flag_table(t, which=w).assign(map=w) for w in ("a", "b")]).round(4).to_csv(out / "m4_flag.csv", index=False)
    pd.DataFrame([wp2.paired_difference(t, a, b, K) for K in (1, 5, 25) for a in ("infl_a", "infl_b") for b in ("direct", "fisher")]
                 ).round(4).to_csv(out / "m4_paired_difference.csv", index=False)


if __name__ == "__main__":
    out = ROOT / "results" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    phys = wp1(out, "wp1")
    ctrl = wp1(out, "wp1c")
    evidence.corrected_area_falsifier(ctrl[0], ctrl[1], ctrl[2]).round(5).to_csv(out / "wp1c_corrected_falsifier.csv", index=False)
    physq = evidence.load_wp1(ROOT / "results", "wp1pq")
    evidence.area_decomposition(physq[0], physq[1], ctrl[0], ctrl[1], ctrl[2]).round(5).to_csv(out / "wp1_area_decomposition.csv", index=False)
    for exp in ("wp1", "wp1c"):
        try:
            evidence.dp1_mc_table(ctrl[0] if exp == "wp1c" else phys[0], exp).round(4).to_csv(out / f"{exp}_dp1_mc.csv", index=False)
        except KeyError as e:
            print("MC null missing for", e)
    if list((ROOT / "results" / "wp2inf").glob("*/meta.json")):
        m4(out)
    print("wrote", sorted(p.name for p in out.glob("*.csv")))
