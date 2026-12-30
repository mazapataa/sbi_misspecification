"""M7 Part B close-out checks g and h: EXPLORATORY, post hoc, not verdicts (CLAUDE.md sec. 3k "Part B diagnostics").

Reads only the saved m7dev_ho runs (no simulation, no sampling). Population as in the verdict row "template-corrected bias removal":
D1 groups (cell, theta0, profile, m) included at 3 sigma with uncorrected bias norm >= 0.5 sigma; residual = median norm of the mean
corrected error (K = 5), floor = median matched-A1 bias norm (pooled, 0.160). p*: groups (cell, profile, m) with gain >= 0.3 sigma at
K = 5 (theta_ref = posterior mean, as registered), stratified by the mean over theta0 of the group's uncorrected bias norm.

  g: residual (ref = post) and p* per profile x summary x field x bias-norm stratum.
  h: residual with ref = "true" (oracle theta_ref) next to ref = "post", per profile x stratum (cells pooled).

    python scripts/diagnostics/m7_partB_diagnostics_gh.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))
import m7_partB_diagnostics as D  # noqa: E402
import m7_partB_verdicts as V  # noqa: E402
import make_m7_summary as M  # noqa: E402

STRATA = [(0.5, 1), (1, 2), (2, 5), (5, np.inf)]          # the verdict population starts at 0.5 sigma: "< 1" is [0.5, 1)
SNAME = {(0.5, 1): "<1 (from 0.5)", (1, 2): "1-2", (2, 5): "2-5", (5, np.inf): ">=5"}


def group_norms(t, ref):
    d1 = t[(t.cls == "D1") & t.inc3]
    g = ["cell", "theta0_idx", "profile", "amp"]
    bn = d1[d1.variant == "none"].groupby(g)[["err_lnA", "err_n"]].mean()
    bc = d1[d1.variant == f"corr_K5_{ref}"].groupby(g)[["err_lnA", "err_n"]].mean().reindex(bn.index)
    assert np.isfinite(bc.to_numpy()).all(), f"missing corrected rows for ref={ref}"
    return pd.DataFrame(dict(none_norm=np.linalg.norm(bn, axis=1), corr_norm=np.linalg.norm(bc, axis=1)), index=bn.index).reset_index()


def stratum(x):
    for lo, hi in STRATA:
        if lo <= x < hi:
            return SNAME[(lo, hi)]
    return None


def main():
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 300)
    t = D.load_m7()
    _, fl = D.group_bias(t)
    floor = float(np.median(fl))
    a1 = t[(t.cls == "A1m") & (t.remedy == "none")].groupby(["cell", "theta0_idx"])[["err_lnA", "err_n"]].mean()
    cell_floor = pd.Series(np.linalg.norm(a1, axis=1), index=a1.index).groupby(level="cell").median()
    post, true = group_norms(t, "post"), group_norms(t, "true")
    post = post[post.none_norm >= V.RESID_MIN_BIAS].copy()
    true = true.set_index(["cell", "theta0_idx", "profile", "amp"]).reindex(pd.MultiIndex.from_frame(post[["cell", "theta0_idx", "profile", "amp"]])).reset_index()
    assert len(post) == 546 and np.isclose(np.median(post.corr_norm), 0.2783, atol=5e-5), "population differs from the verdict row"
    post["stratum"] = post.none_norm.map(stratum)
    post["corr_true"] = true.corr_norm.to_numpy()
    post["field"], post["N"], post["summary"] = zip(*post.cell.str.split(":"))
    ps = M.pstar_tables(t)
    ps = ps[(ps.K == 5) & (ps.gain >= V.PSTAR_MIN_GAIN)].copy()
    gn = D.group_bias(t)[0].groupby(["cell", "profile", "amp"]).none_norm.mean()
    ps["bnorm"] = gn.reindex(pd.MultiIndex.from_frame(ps[["cell", "profile", "amp"]])).to_numpy()
    ps["stratum"] = ps.bnorm.map(lambda x: stratum(x) if x >= 0.5 else "<0.5")
    ps["field"], ps["N"], ps["summary"] = zip(*ps.cell.str.split(":"))

    # ---- g: profile x summary x field x stratum ------------------------------------------------------------------------------
    rows = []
    order = [SNAME[s] for s in STRATA]
    for p in D.PROFILES:
        for s_ in ("ps", "l1"):
            for f in ("gaussian", "lognormal"):
                for st in order + ["all"]:
                    r = post[(post.profile == p) & (post.summary == s_) & (post.field == f) & ((post.stratum == st) | (st == "all"))]
                    q = ps[(ps.profile == p) & (ps.summary == s_) & (ps.field == f) & ((ps.stratum == st) | (st == "all"))]
                    ins = (q.pstar >= V.PSTAR_LO) & (q.pstar <= V.PSTAR_HI)
                    rows.append(dict(label=D.LABEL, profile=p, summary=s_, field=f, stratum=st, resid_n=len(r),
                                     residual=float(r.corr_norm.median()) if len(r) else np.nan, floor=floor,
                                     residual_minus_floor=float(r.corr_norm.median() - floor) if len(r) else np.nan,
                                     cell_floor_median=float(cell_floor[[c for c in cell_floor.index if c.startswith(f) and c.endswith(s_)]].median()),
                                     pstar_n=len(q), pstar_inside=int(ins.sum()), pstar_min=q.pstar.min() if len(q) else np.nan,
                                     pstar_median=q.pstar.median() if len(q) else np.nan, pstar_max=q.pstar.max() if len(q) else np.nan))
    g = pd.DataFrame(rows)
    # ---- h: ref = post vs ref = true, profile x stratum ------------------------------------------------------------------------
    rows = []
    for p in D.PROFILES:
        for st in order + ["all"]:
            r = post[(post.profile == p) & ((post.stratum == st) | (st == "all"))]
            rp, rt = (float(r.corr_norm.median()), float(r.corr_true.median())) if len(r) else (np.nan, np.nan)
            rows.append(dict(label=D.LABEL, profile=p, stratum=st, n=len(r), residual_post=rp, residual_true=rt, true_minus_post=rt - rp,
                             floor=floor, true_le_floor_plus_005=bool(rt <= floor + V.RESID_MARGIN) if len(r) else None))
    h = pd.DataFrame(rows)
    allp = post
    h = pd.concat([h, pd.DataFrame([dict(label=D.LABEL, profile="all", stratum="all", n=len(allp), residual_post=float(allp.corr_norm.median()),
                                         residual_true=float(allp.corr_true.median()), true_minus_post=float(allp.corr_true.median() - allp.corr_norm.median()),
                                         floor=floor, true_le_floor_plus_005=bool(allp.corr_true.median() <= floor + V.RESID_MARGIN))])], ignore_index=True)
    for name, df in (("g_residual_pstar", g), ("h_oracle_ref", h)):
        df.to_csv(D.OUT / f"m7_partB_diag_{name}.csv", index=False)
        print(f"\n== {name} ==\n{df.drop(columns='label').round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
