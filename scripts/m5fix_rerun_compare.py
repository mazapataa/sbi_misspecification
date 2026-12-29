"""m5-fix D1: every changed headline number of the lognormal rerun on normalized maps, old (results/prefix_backup/summary = the tables at tags
m4 / m4b and the committed WP1 grid) against new (results/summary). Prints the tables and writes results/summary/m5fix_rerun_compare.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
OLD, NEW = ROOT / "results/prefix_backup/summary", ROOT / "results/summary"
rd = lambda d, f: pd.read_csv(d / f"{f}.csv")
pd.set_option("display.width", 220, "display.max_columns", 30)
out = []


def add(table, key, old, new):
    out.append(dict(table=table, key=key, old=old, new=new))
    print(f"  {key:60s} old {old:>10.4f}  new {new:>10.4f}")


print("== M4/M4b paired (lognormal cells are the changed ones; band 0.1-1 sigma, median error)")
for des, f in (("paired", "m4b_median_error"),):
    o, n = rd(OLD, f), rd(NEW, f)
    for d in ("paired", "unpaired"):
        for K in (1, 5, 25):
            for m in ("direct", "fisher", "infl_b", "infl_a"):
                g = lambda t: t[(t.design == d) & (t["subset"] == "band") & (t.K == K) & (t.method == m)].iloc[0]
                print(f"{d:8s} K={K:2d} {m:7s}  old {g(o)['median']:.3f} [{g(o).lo:.3f},{g(o).hi:.3f}] n={g(o).n_cases}   new {g(n)['median']:.3f} [{g(n).lo:.3f},{g(n).hi:.3f}] n={g(n).n_cases}")
                out.append(dict(table="m4b_median_error_band_all_cells", key=f"{d} K={K} {m}", old=g(o)["median"], new=g(n)["median"]))
print("\n== A1 noise floor (sd per component)"); print(rd(OLD, "m4b_a1_noise_floor").merge(rd(NEW, "m4b_a1_noise_floor"), on=["K", "method"], suffixes=("_old", "_new"))[["K", "method", "sd_lnA_old", "sd_lnA_new", "sd_n_old", "sd_n_new"]].round(3).to_string(index=False))
print("\n== flag v2"); print(rd(OLD, "m4b_flag_v2").merge(rd(NEW, "m4b_flag_v2"), on=["design", "K", "subset"], suffixes=("_old", "_new"))[["design", "K", "subset", "n_fail_old", "n_fail_new", "hit_rate_old", "hit_rate_new", "false_alarm_old", "false_alarm_new"]].round(3).to_string(index=False))
print("\n== non-Gaussianity scan: (a)-(b) bias_rel_diff, mean over profiles/reps")
o = rd(OLD, "m4b_nongaussian_scan").groupby(["summary", "sigma_G2"])[["map_rel_diff", "bias_rel_diff"]].mean()
n = rd(NEW, "m4b_nongaussian_scan").groupby(["summary", "sigma_G2"])[["map_rel_diff", "bias_rel_diff"]].mean()
t = o.join(n, lsuffix="_old", rsuffix="_new"); print(t.round(3).to_string())
for (s, g), r in t.iterrows():
    out.append(dict(table="nongaussian_bias_rel_diff", key=f"{s} sigma_G2={g}", old=r.bias_rel_diff_old, new=r.bias_rel_diff_new))
print("\n== WP1 lognormal: H1 ratio (HOS / PS), DP1 evidence")
for f, lab in (("wp1_hos_over_ps", "H1 ratio (all)"),):
    o, n = rd(OLD, f), rd(NEW, f)
    for fld in ("gaussian", "lognormal"):
        add(f, f"{lab} {fld} max ratio", o[o.field == fld].ratio.max(), n[n.field == fld].ratio.max())
        add(f, f"{lab} {fld} max upper", o[o.field == fld].ratio_hi.max(), n[n.field == fld].ratio_hi.max())
o, n = rd(OLD, "wp1_dp1_evidence"), rd(NEW, "wp1_dp1_evidence")
for fld in ("gaussian", "lognormal"):
    add("wp1_dp1_evidence", f"max gamma2 {fld}", o[o.field == fld].gamma2.max(), n[n.field == fld].gamma2.max())
    add("wp1_dp1_evidence", f"max gamma2 upper {fld}", o[o.field == fld].gamma2_hi.max(), n[n.field == fld].gamma2_hi.max())
print("\n== M2c controlled falsifier (ratio max/min over N of gamma2, lognormal; fails if > 2)")
o, n = rd(OLD, "wp1c_corrected_falsifier"), rd(NEW, "wp1c_corrected_falsifier")
m = o.merge(n, on=["field", "summary", "profile"], suffixes=("_old", "_new")).query("field == 'lognormal'")
print(m[["summary", "profile", "ratio_old", "ratio_new", "fails_old", "fails_new"]].round(3).to_string(index=False))
print("\n== area decomposition (physical/controlled), lognormal")
o, n = rd(OLD, "wp1_area_decomposition"), rd(NEW, "wp1_area_decomposition")
m = o.merge(n, on=["field", "summary", "N", "profile"], suffixes=("_old", "_new")).query("field == 'lognormal'")
print(m.groupby(["summary", "N"])[["ratio_old", "ratio_new"]].agg(["min", "max"]).round(2).to_string())
print("\n== DP1 MC table: max upper limit over requirement")
o, n = rd(OLD, "wp1_dp1_mc"), rd(NEW, "wp1_dp1_mc")
for fld in ("lognormal",):
    add("wp1_dp1_mc", "max hi_over_req130_mc lognormal", o[o.field == fld].hi_over_req130_mc.max(), n[n.field == fld].hi_over_req130_mc.max())
pd.DataFrame(out).round(5).to_csv(NEW / "m5fix_rerun_compare.csv", index=False)
