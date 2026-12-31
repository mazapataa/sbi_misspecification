"""M7b diagnostics: EXPLORATORY (post hoc, on the opened M7b held-out outputs; read-only; no simulation, no re-scoring).

Uses the confirmatory driver's own group construction and statistics (scripts/run_m7b_heldout.py: group_arrays, stats_from), on the saved
phase-2 outputs results/m7b_heldout/phase2_*.parquet and the committed phase-1 file.
  a. Per operator: C2, C3 and C4 restricted to that operator's units (point and 90% cluster interval, B = 1000, the registered scheme).
  b. Observable gate: per group b_hat = || mean over realizations of (theta_iter(final) - theta_none) / sigma ||, which needs no truth;
     unit P_hat = D_max^5 x unit median b_hat (over the unit's population groups, the same groups as P). 2x2 of P <= 0.1 against
     P_hat <= 0.1 (units); separation of iterated excess <= 0.05 by P_hat <= 0.1 (population groups); Spearman(P, P_hat) over units.
  c. Fallback: a group uses its one-step result instead of the iterated one if its group-level P_hat_g = D_max^5 x b_hat_g > 0.1 or more
     than half of its observations did not converge. Excess (group residual - unit floor) under none, one-step, iterated, fallback and
     oracle for (i) the population groups of units with P > 0.1 and (ii) every group above 10 sigma (included at 3 sigma), with HPm
     lognormal l1 separately.

    python scripts/diagnostics/m7b_diag.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_m7b_heldout as H  # noqa: E402

LABEL = "EXPLORATORY (post hoc; opened M7b held-out outputs)"
OUT = ROOT / "results" / "summary"
UK = H.UKEY


def load():
    """meta, E, C, extra exactly as run_m7b_heldout.summarize builds them (inclusion at 3 sigma from theta_dagger)."""
    c1, _, _, _ = H.configs("dev")                       # the base config only; the sealed file is not needed for read-only diagnostics
    lo, hi = np.array(c1["prior"]["lo"], float), np.array(c1["prior"]["hi"], float)
    ph1 = pd.read_csv(OUT / "m7b_heldout_phase1.csv")
    o = pd.concat([pd.read_parquet(p) for p in sorted((ROOT / "results" / "m7b_heldout").glob("phase2_*.parquet"))], ignore_index=True)
    meta, E, C, extra = H.group_arrays(o)
    srt = o[o.cls == "D1"].sort_values(UK + ["theta0_idx", "rep"])
    sg = srt.groupby(UK + ["theta0_idx"], sort=True)[["e_none_lnA", "e_none_n"]].mean().to_numpy()
    s1 = ph1.set_index(UK)
    sig = np.array([[s1.loc[tuple(r[k] for k in UK), f"sigma_lnA_t{r['theta0_idx']}"], s1.loc[tuple(r[k] for k in UK), f"sigma_n_t{r['theta0_idx']}"]]
                    for _, r in meta.iterrows()])
    th0 = np.random.default_rng(c1["theta0_seed"]).uniform(c1["theta0_box"]["lo"], c1["theta0_box"]["hi"], (c1["n_theta0"], 2))
    tdag = th0[meta.theta0_idx.to_numpy()] + sg * sig
    meta["inc3"] = np.all((tdag - 3 * sig >= lo) & (tdag + 3 * sig <= hi), axis=1)
    return ph1, meta, E, C, extra


def main(B=1000):
    ph1, meta, E, C, extra = load()
    point, m, pop = H.stats_from(meta, E, C, ph1)
    conf = pd.read_csv(OUT / "m7b_heldout_phase2_claims.csv").set_index("claim").stat
    assert np.isclose(point["C2"], conf.iloc[1]) and np.isclose(point["C3"], conf.iloc[2]) and np.isclose(point["C4"], conf.iloc[3]), "differs from the record"
    Gn, R = E["none"].shape[:2]

    # ---- a. per operator ----------------------------------------------------------------------------------------------------
    rows = []
    for op in sorted(meta.operator.unique()):
        sel = (meta.operator == op).to_numpy()
        mt, Et, Ct = meta[sel].reset_index(drop=True), {k: v[sel] for k, v in E.items()}, {k: v[sel] for k, v in C.items()}
        pt, mm, pp = H.stats_from(mt, Et, Ct, ph1)
        rng = np.random.default_rng(0)
        bs = [H.stats_from(mt, Et, Ct, ph1, rng.integers(0, R, (sel.sum(), R)))[0] for _ in range(B)]
        P_ = mm[pp]
        n = dict(C2=int(((P_.D_class == "high") & (P_.none >= 2)).sum()), C3=int(((P_.D_class == "high") & (P_.P <= H.P_MAX)).sum()), C4=int((P_.P > H.P_MAX).sum()))
        for k, rule in (("C2", "> 0.05"), ("C3", "<= 0.05"), ("C4", "> 0.05")):
            v = pt[k]
            lo_, hi_ = (np.nanpercentile([b[k] for b in bs], 5), np.nanpercentile([b[k] for b in bs], 95)) if np.isfinite(v) else (np.nan, np.nan)
            rows.append(dict(label=LABEL, operator=op, domain=mt.domain.iloc[0], claim=k, n_groups=n[k], stat=v, ci90_lo=lo_, ci90_hi=hi_,
                             would_meet_rule=(None if not np.isfinite(v) else bool(v > H.MARGIN if rule == "> 0.05" else v <= H.MARGIN)), rule=rule))
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "m7b_diag_a_operator.csv", index=False)

    # ---- b. observable gate -------------------------------------------------------------------------------------------------
    bhat = np.linalg.norm((E["iter"] - E["none"]).mean(1), axis=1)
    m["b_hat"] = bhat
    m["not_conv_share"] = 1 - extra["converged"].astype(float).mean(1)
    m["P_hat_g"] = m.D_max ** 5 * m.b_hat
    Pm = m[pop].copy()
    uh = Pm.groupby(UK).b_hat.median().rename("unit_b_hat")
    u = ph1[UK + ["domain", "D_class", "D_max", "P", "median_bias"]].merge(uh.reset_index(), on=UK, how="left")
    u["P_hat"] = u.D_max ** 5 * u.unit_b_hat
    u["label"] = LABEL
    uv = u[u.P.notna()]
    ct_units = pd.crosstab(uv.P <= H.P_MAX, uv.P_hat <= H.P_MAX, rownames=["P <= 0.1"], colnames=["P_hat <= 0.1"])
    rho, pv = stats.spearmanr(uv.P, uv.P_hat)
    Pm = Pm.merge(u[UK + ["P_hat"]], on=UK, how="left")
    Pm["iter_ok"] = (Pm["iter"] - Pm.floor) <= H.MARGIN
    ct_groups = pd.crosstab(Pm.P_hat <= H.P_MAX, Pm.iter_ok, rownames=["P_hat <= 0.1"], colnames=["iterated excess <= 0.05"])
    ct_groups_P = pd.crosstab(Pm.P <= H.P_MAX, Pm.iter_ok, rownames=["P <= 0.1"], colnames=["iterated excess <= 0.05"])
    brows = [dict(label=LABEL, table="units: P vs P_hat", row=f"P <= 0.1 = {i}", col=f"P_hat <= 0.1 = {j}", count=int(ct_units.loc[i, j]) if (i in ct_units.index and j in ct_units.columns) else 0)
             for i in (True, False) for j in (True, False)]
    brows += [dict(label=LABEL, table="groups: P_hat vs iterated excess <= 0.05", row=f"P_hat <= 0.1 = {i}", col=f"iter ok = {j}",
                   count=int(ct_groups.loc[i, j]) if (i in ct_groups.index and j in ct_groups.columns) else 0) for i in (True, False) for j in (True, False)]
    brows += [dict(label=LABEL, table="groups: P vs iterated excess <= 0.05 (reference)", row=f"P <= 0.1 = {i}", col=f"iter ok = {j}",
                   count=int(ct_groups_P.loc[i, j]) if (i in ct_groups_P.index and j in ct_groups_P.columns) else 0) for i in (True, False) for j in (True, False)]
    brows.append(dict(label=LABEL, table="Spearman(P, P_hat) over units with P", row=f"n = {len(uv)}", col=f"p = {pv:.1e}", count=np.nan, value=rho))
    Bt = pd.DataFrame(brows)
    Bt.to_csv(OUT / "m7b_diag_b_gate.csv", index=False)
    u.to_csv(OUT / "m7b_diag_b_units.csv", index=False)

    # ---- c. fallback ----------------------------------------------------------------------------------------------------------
    m["fallback"] = np.where((m.P_hat_g > H.P_MAX) | (m.not_conv_share > 0.5), m.onestep, m["iter"])
    m["fell_back"] = (m.P_hat_g > H.P_MAX) | (m.not_conv_share > 0.5)
    sets = {"(i) population groups of units with P > 0.1": m[pop & (m.P > H.P_MAX)],
            "(ii) all groups above 10 sigma (included at 3 sigma)": m[m.inc3 & (m.none > H.BIAS_HI)],
            "(ii) above 10 sigma, HPm lognormal l1": m[m.inc3 & (m.none > H.BIAS_HI) & (m.operator == "HPm") & (m.field == "lognormal") & (m.summary == "l1")],
            "(ii) above 10 sigma, HPb": m[m.inc3 & (m.none > H.BIAS_HI) & (m.operator == "HPb")],
            "reference: population groups of high-D units with P <= 0.1 (the C3 set)": m[pop & (m.D_class == "high") & (m.P <= H.P_MAX)]}
    crow = []
    for name, q in sets.items():
        r = dict(label=LABEL, set=name, n_groups=len(q), n_fell_back=int(q.fell_back.sum()))
        for k in ("none", "onestep", "iter", "fallback", "oracle"):
            r[f"excess_{k}"] = float((q[k] - q.floor).median()) if len(q) else np.nan
        crow.append(r)
    Ct_ = pd.DataFrame(crow)
    Ct_.to_csv(OUT / "m7b_diag_c_fallback.csv", index=False)
    g10 = m[m.inc3 & (m.none > H.BIAS_HI)][UK + ["theta0_idx", "none", "onestep", "iter", "fallback", "oracle", "floor", "b_hat", "P_hat_g", "not_conv_share", "fell_back"]]
    g10.insert(0, "label", LABEL)
    g10.to_csv(OUT / "m7b_diag_c_above10_groups.csv", index=False)

    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 80)
    print("== a ==\n" + A.drop(columns="label").round(4).to_string(index=False))
    print(f"\n== b ==\nunits (P vs P_hat):\n{ct_units}\nSpearman(P, P_hat) = {rho:.3f} (p = {pv:.1e}, n = {len(uv)})")
    print(f"groups (P_hat gate):\n{ct_groups}\ngroups (P gate, reference):\n{ct_groups_P}")
    print("\n== c ==\n" + Ct_.drop(columns="label").round(4).to_string(index=False))
    print(g10.drop(columns="label").round(3).to_string(index=False))
    nan = sum(int(d.select_dtypes("number").isna().sum().sum()) for d in (A.drop(columns="stat"), Ct_))
    print(f"\nNaN: a stat {int(A.stat.isna().sum())}, a intervals {int(A[['ci90_lo', 'ci90_hi']].isna().sum().sum())}, b P_hat (units with P) {int(uv.P_hat.isna().sum())}, "
          f"c excess {int(Ct_.filter(like='excess').isna().sum().sum())}, b_hat {int(np.isnan(bhat).sum())}")


if __name__ == "__main__":
    main()
