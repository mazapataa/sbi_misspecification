"""Collect pass/fail evidence tables into results/summary/*.csv (small; committed).

Usage: python scripts/make_summary.py [--wp1]
M2 provides the WP1 tables (DP1 evidence, H1 ratios, area dependence); later milestones add the rest.
"""
import argparse
from pathlib import Path

import pandas as pd

from msbi import evidence

ROOT = Path(__file__).resolve().parents[1]


def wp1(out):
    df, boots, profiles = evidence.load_wp1(ROOT / "results")
    evidence.dp1_table(df).round(5).to_csv(out / "wp1_dp1_evidence.csv", index=False)
    evidence.hos_over_ps(df, boots, profiles).round(5).to_csv(out / "wp1_hos_over_ps.csv", index=False)
    pd.concat([evidence.area_dependence(df, boots, profiles, f, s) for f in ("gaussian", "lognormal") for s in ("ps", "peaks", "l1")]
              ).round(5).to_csv(out / "wp1_area_dependence.csv", index=False)
    cols = ["field", "N", "summary", "profile", "d_eff", "b_lnA", "b_n", "lam", "lam_lo", "lam_hi", "gamma2", "gamma2_lo", "gamma2_hi",
            "gamma2_M", "gamma2_M_lo", "gamma2_M_hi", "gamma2_h2"]
    df[cols].round(6).to_csv(out / "wp1_geometry_all.csv", index=False)
    print("wrote", sorted(p.name for p in out.glob("wp1_*.csv")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wp1", action="store_true", default=True)
    ap.parse_args()
    out = ROOT / "results" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    wp1(out)
