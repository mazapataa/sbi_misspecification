"""m5-fix: gamma^2 of the fixed summaries on lognormal fields, committed (pre-fix) WP1 run against the same grid on per-map-normalized maps
(experiment m5fix_wp1probe, same seeds and config; the committed results are not replaced). Writes results/summary/m5fix_wp1_lognormal_compare.csv."""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msbi import io


def load(exp):
    return pd.concat([io.load_run(d).table for d in io.list_runs(ROOT / "results", exp)], ignore_index=True).query("field == 'lognormal'")


old, new = load("wp1"), load("m5fix_wp1probe")
k = ["N", "summary", "profile"]
m = old.merge(new, on=k, suffixes=("_old", "_new"))
m["ratio"] = m.gamma2_new / m.gamma2_old
m = m[k + ["b_lnA_old", "b_lnA_new", "b_n_old", "b_n_new", "lam_old", "lam_new", "gamma2_old", "gamma2_new", "gamma2_hi_old", "gamma2_hi_new", "ratio"]]
m.round(5).to_csv(ROOT / "results/summary/m5fix_wp1_lognormal_compare.csv", index=False)
s = m[m.profile.isin(["S1", "S2", "S3", "S4", "S5"])]
print(s.pivot_table(index=["summary", "profile"], columns="N", values=["gamma2_old", "gamma2_new"]).round(3).to_string())
print("\nmax gamma2 over S1-S5: old", s.gamma2_old.max().round(3), "new", s.gamma2_new.max().round(3), "| max upper limit old", s.gamma2_hi_old.max().round(3), "new", s.gamma2_hi_new.max().round(3))
print("ratio new/old: median", s.ratio.median().round(3), "range", s.ratio.min().round(3), "-", s.ratio.max().round(3))
for sm, g in s.groupby("summary"):
    print(sm, "max new", g.gamma2_new.max().round(3), "max old", g.gamma2_old.max().round(3), "| b (lnA, n) at N=64 S1 old/new:", g[(g.N == 64) & (g.profile == "S1")][["b_lnA_old", "b_lnA_new", "b_n_old", "b_n_new"]].round(3).to_numpy().tolist())
