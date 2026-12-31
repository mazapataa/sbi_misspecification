"""M7b stage 2 (a): K = 1 vs K = 5 at extreme bias. EXPLORATORY (opened held-out family; post hoc; read-only on the saved m7dev_ho runs).

Population: the held-out D1 groups of the verdict population (included at 3 sigma) with uncorrected bias norm >= 5 sigma. Per profile x
summary x field: residual (median over groups of the norm of the mean corrected error) for K = 1 and K = 5, with ref = post and ref = true,
the cell-matched floor (median matched-A1 bias norm of the cells concerned, as in table g), the leftover excess residual - floor and its
quadrature form sqrt(max(residual^2 - floor^2, 0)), and the ratios excess(K=1) / excess(K=5).

Reading (INFERRED, stated before looking): in Part A one template draw is shared by the 40 realizations of a group (one seed tag per group),
so template noise does not average out in the group mean; if the leftover excess is template noise, it scales as 1/sqrt(K) and the ratio is
sqrt(5) = 2.24 (quadrature form); a ratio near 1 means a K-independent cause (NPE extrapolation, box projection, or theta_ref).

    python scripts/m7b_s2a_K_extreme.py   ->  results/summary/m7b_s2a_K_extreme.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))
import m7_partB_diagnostics as D  # noqa: E402

LABEL = "EXPLORATORY (opened held-out family; post hoc)"
KEY = ["cell", "theta0_idx", "profile", "amp"]


def main():
    t = D.load_m7()
    d1 = t[(t.cls == "D1") & t.inc3]
    gm = {v: d1[d1.variant == v].groupby(KEY)[["err_lnA", "err_n"]].mean() for v in ("none", "corr_K1_post", "corr_K5_post", "corr_K1_true", "corr_K5_true")}
    idx = gm["none"].index
    G = pd.DataFrame({v: np.linalg.norm(gm[v].reindex(idx).to_numpy(), axis=1) for v in gm}, index=idx).reset_index()
    assert int((G.none >= 0.5).sum()) == 546 and np.isclose(G[G.none >= 0.5].corr_K5_post.median(), 0.2783, atol=5e-5)
    a1 = t[(t.cls == "A1m") & (t.remedy == "none")].groupby(["cell", "theta0_idx"])[["err_lnA", "err_n"]].mean()
    cell_floor = pd.Series(np.linalg.norm(a1, axis=1), index=a1.index).groupby(level="cell").median()
    G = G[G.none >= 5].copy()
    G["field"], G["N"], G["summary"] = zip(*G.cell.str.split(":"))
    G["floor"] = G.cell.map(cell_floor)
    rows = []
    for (p, s_, f), q in list(G.groupby(["profile", "summary", "field"])) + [(("all", "all", "all"), G)]:
        fl = float(q.floor.median())
        r = dict(label=LABEL, profile=p, summary=s_, field=f, n_groups=len(q), median_uncorrected_bias=float(q.none.median()), cell_floor=fl)
        for ref in ("post", "true"):
            for K in (1, 5):
                res = float(q[f"corr_K{K}_{ref}"].median())
                r[f"residual_K{K}_{ref}"] = res
                r[f"excess_K{K}_{ref}"] = res - fl
                r[f"excess_quad_K{K}_{ref}"] = float(np.sqrt(max(res**2 - fl**2, 0.0)))
            for form in ("excess", "excess_quad"):
                den = r[f"{form}_K5_{ref}"]
                r[f"ratio_{form}_K1_over_K5_{ref}"] = r[f"{form}_K1_{ref}"] / den if den > 0 else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    out["sqrt5"] = np.sqrt(5)
    out.to_csv(ROOT / "results" / "summary" / "m7b_s2a_K_extreme.csv", index=False)
    pd.set_option("display.width", 300, "display.max_columns", 40)
    cols = ["profile", "summary", "field", "n_groups", "median_uncorrected_bias", "cell_floor", "residual_K1_post", "residual_K5_post",
            "residual_K1_true", "residual_K5_true", "ratio_excess_quad_K1_over_K5_post", "ratio_excess_quad_K1_over_K5_true"]
    print(out[cols].round(3).to_string(index=False))
    print("NaN in residuals:", int(out.filter(like="residual_").isna().sum().sum()), "| NaN ratios (excess <= 0 at K = 5):", int(out.filter(like="ratio_").isna().sum().sum()))


if __name__ == "__main__":
    main()
