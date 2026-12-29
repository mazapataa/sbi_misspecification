"""POST-HOC diagnostics for M7 Part A (written after the pre-registered P1 was seen to fail as stated): the pre-registered ratio of mean |error|
includes the irreducible noise floor of a single posterior mean (~0.8 sigma), so it cannot reach 0.25. Here: (i) the residual BIAS (norm of the
mean signed error over the 40 realizations) before and after correction; (ii) D2 errors in theta units; (iii) per-cell compact tables.
Not part of the pre-registration; labelled as such wherever quoted."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_m7_summary as M

t, nf = M.load()
t = M.add_inclusion(t)
d1 = t[(t.cls == "D1") & t.inc3]
g = ["cell", "theta0_idx", "profile", "amp"]
def bias(v):
    x = d1[d1.variant == v].groupby(g)[["err_lnA", "err_n"]].mean()
    return x
bn, bc = bias("none"), bias("corr_K5_post")
nn, nc = np.linalg.norm(bn, axis=1), np.linalg.norm(bc.reindex(bn.index), axis=1)
a1 = t[(t.cls == "A1m") & (t.remedy == "none")].groupby(["cell", "theta0_idx"])[["err_lnA", "err_n"]].mean()
floor = np.linalg.norm(a1, axis=1)
rows = []
for lo_ in (0.5, 1.0, 2.0):
    s = nn >= lo_
    r = nc[s] / nn[s]
    rows.append(dict(min_bias_none=lo_, n_groups=int(s.sum()), median_residual_over_initial=float(np.median(r)), frac_ratio_le_0p25=float((r <= 0.25).mean()),
                     median_residual_bias_norm=float(np.median(nc[s])), median_initial_bias_norm=float(np.median(nn[s]))))
res = pd.DataFrame(rows)
print("POST HOC. Bias = norm over (ln A, n) of the mean signed error (sigma units) over 40 realizations of a (cell, theta0, profile, m) group; K=5, theta_ref = posterior mean")
print(res.round(3).to_string(index=False))
print(f"noise floor of that bias norm on matched A1 groups (no discrepancy, no correction): median {np.median(floor):.3f}, 90th pct {np.percentile(floor, 90):.3f}  (analytic: sqrt(2)/sqrt(40) = {np.sqrt(2/40):.3f})")
res.round(4).to_csv(ROOT := Path(__file__).resolve().parents[2] / "results/summary/m7_dev_posthoc_bias_removal.csv", index=False)
# D2 in theta units
d2 = t[t.cls == "D2"].copy()
d2["e_th"] = 0.5 * ((d2.mean_lnA - d2.theta_lnA).abs() + (d2.mean_n - d2.theta_n).abs())
tab = d2.groupby(["remedy"]).e_th.mean()
print("\nD2 pooled error in theta units (mean of |d ln A|, |d n|):", tab.round(3).to_dict())
per = d2.groupby(["theta_lnA", "theta_n", "remedy"]).agg(err_sigma=("err", "mean"), err_theta=("e_th", "mean"), cov68=("c68", "mean"), cov95=("c95", "mean")).unstack("remedy").round(3)
print(per.to_string())
# per-cell compact
ct = pd.read_csv(ROOT.parent / "m7_dev_class_tables.csv")
c = ct[ct.cell != "pooled"]
for cls in ("A1", "D1", "O1"):
    w = c[(c.cls == cls) & c.variant.isin(["none", "widen", "corr_K5_post"])].pivot(index="cell", columns="variant", values="err").round(3)
    print(f"\n{cls}: mean error / sigma per cell"); print(w.to_string())
for cls in ("D1",):
    w = c[(c.cls == cls) & c.variant.isin(["none", "corr_K5_post"])].pivot(index="cell", columns="variant", values="cov68_minus_nominal").round(3)
    w95 = c[(c.cls == cls) & c.variant.isin(["none", "corr_K5_post"])].pivot(index="cell", columns="variant", values="cov95_minus_nominal").round(3)
    print("\nD1 HPD68 - 0.68 / HPD95 - 0.95 per cell"); print(pd.concat([w, w95], axis=1, keys=["HPD68", "HPD95"]).to_string())
# 4 sigma secondary pooled
c4 = pd.read_csv(ROOT.parent / "m7_dev_class_tables_4sigma.csv")
p4 = c4[c4.cell == "pooled"]
print("\n4-sigma inclusion (secondary), pooled err:")
print(p4[p4.variant.isin(["none", "widen", "corr_K5_post"])].pivot(index="cls", columns="variant", values="err").round(3).to_string())
