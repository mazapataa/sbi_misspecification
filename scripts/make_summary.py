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


def m4b(out):
    import yaml
    from msbi import wp2
    cfg = yaml.safe_load((ROOT / "configs" / "wp2_influence.yaml").read_text())
    tp, _ = wp2.load_m4(ROOT / "results", design="paired")
    tu, _ = wp2.load_m4(ROOT / "results", design="unpaired")
    pd.concat([wp2.median_error_table(t, B=500).assign(design=d) for d, t in (("paired", tp), ("unpaired", tu))]).round(4).to_csv(out / "m4b_median_error.csv", index=False)
    wp2.error_by_bin(tu).round(4).to_csv(out / "m4b_error_by_b_bin_unpaired.csv", index=False)
    wp2.a1_floor_table(wp2.load_a1(ROOT / "results")).round(4).to_csv(out / "m4b_a1_noise_floor.csv", index=False)
    pd.concat([wp2.flag_v2_table(t, K=K, design=d, B=500) for d, t in (("paired", tp), ("unpaired", tu)) for K in (1, 5, 25)]).round(4).to_csv(out / "m4b_flag_v2.csv", index=False)
    t = tp.copy()
    t["inc4"], t["inc3"] = wp2.included_at(t, 4, cfg["prior"]["lo"], cfg["prior"]["hi"]), wp2.included_at(t, 3, cfg["prior"]["lo"], cfg["prior"]["hi"])
    c = t[(t.K == 25) & (t.method == "infl_b")]
    c.groupby(["field", "N", "summary"]).agg(cases=("inc4", "size"), included_4sigma=("inc4", "sum"), included_3sigma=("inc3", "sum")).reset_index().to_csv(
        out / "m4b_inclusion_3sigma_vs_4sigma.csv", index=False)
    rows = []
    ln = (t.field == "lognormal") & (t.N == 64)
    for lab, m in (("all, 4 sigma (primary)", t.inc4), ("all, 3 sigma", t.inc3), ("lognormal N=64, 4 sigma", ln & t.inc4), ("lognormal N=64, 3 sigma", ln & t.inc3), ("lognormal N=64, excluded by 4 sigma", ln & ~t.inc4)):
        d = t[m & (t.btrue_norm >= 0.1) & (t.btrue_norm <= 1)]
        x = d.pivot_table(index="method", columns="K", values="rel_err", aggfunc="median")
        rows += [dict(subset=lab, method=meth, K=K, median=x.loc[meth, K], n_cases=int((d.method == "infl_b").sum() / 3)) for meth in x.index for K in x.columns]
    pd.DataFrame(rows).round(4).to_csv(out / "m4b_sensitivity_3sigma.csv", index=False)


if __name__ == "__main__" and list((ROOT / "results" / "wp2inf").glob("*/a1.parquet")):
    m4b(ROOT / "results" / "summary")
    print("wrote M4b tables")
