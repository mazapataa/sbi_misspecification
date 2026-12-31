"""M7b (a): table h of the Part B diagnostics split by profile x summary x field. EXPLORATORY (opened held-out family, post hoc;
read-only on the saved m7dev_ho runs). Population and strata as in table h (verdict population: 546 D1 groups included at 3 sigma with
uncorrected bias >= 0.5 sigma; strata [0.5, 1), 1-2, 2-5, >= 5 sigma). Also writes, per profile x summary x field, the median
uncorrected bias norm used by check (b).

    python scripts/m7b_a_oracle_by_cell.py   ->  results/summary/m7b_a_oracle_by_cell.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))
import m7_partB_diagnostics as D  # noqa: E402
import m7_partB_diagnostics_gh as GH  # noqa: E402
import m7_partB_verdicts as V  # noqa: E402

LABEL = "EXPLORATORY (opened held-out family; post hoc)"


def build():
    t = D.load_m7()
    _, fl = D.group_bias(t)
    floor = float(np.median(fl))
    post, true = GH.group_norms(t, "post"), GH.group_norms(t, "true")
    post = post[post.none_norm >= V.RESID_MIN_BIAS].copy()
    key = ["cell", "theta0_idx", "profile", "amp"]
    post["corr_true"] = true.set_index(key).reindex(pd.MultiIndex.from_frame(post[key])).corr_norm.to_numpy()
    assert len(post) == 546 and np.isclose(np.median(post.corr_norm), 0.2783, atol=5e-5)
    post["stratum"] = post.none_norm.map(GH.stratum)
    post["field"], post["N"], post["summary"] = zip(*post.cell.str.split(":"))
    rows = []
    for p in D.PROFILES:
        for s_ in ("ps", "l1"):
            for f in ("gaussian", "lognormal"):
                for st in [GH.SNAME[s] for s in GH.STRATA] + ["all"]:
                    r = post[(post.profile == p) & (post.summary == s_) & (post.field == f) & ((post.stratum == st) | (st == "all"))]
                    rp, rt = (float(r.corr_norm.median()), float(r.corr_true.median())) if len(r) else (np.nan, np.nan)
                    rows.append(dict(label=LABEL, profile=p, summary=s_, field=f, stratum=st, n=len(r), residual_post=rp, residual_true=rt,
                                     post_minus_true=rp - rt, floor=floor, median_uncorrected_bias=float(r.none_norm.median()) if len(r) else np.nan))
    return pd.DataFrame(rows)


def main():
    a = build()
    a.to_csv(ROOT / "results" / "summary" / "m7b_a_oracle_by_cell.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(a[a.n > 0].drop(columns="label").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
