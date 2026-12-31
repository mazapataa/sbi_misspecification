"""M7b stage 3 (a) and (c). Read-only on saved outputs; no simulation, no sampling.

(a) dev: per stage-2 (c) unit (profile x strength x summary x field x N, classes high/low D): D at (0, 2), D_max over the five M7 theta0,
    median uncorrected bias (population groups: included at 3 sigma, bias >= 0.5 sigma), mean iterations, share not converged,
    iterated - oracle and iterated - cell floor (medians over the unit's population groups), predictor P = D_max^5 x bias.
    Spearman(P, iterated - oracle) and the 2x2 of P <= 0.1 against iterated <= cell floor + 0.05.
    -> results/summary/m7b_s3a_units.csv, figures/m7b_s3a_P.png
(c) EXPLORATORY (opened held-out family, post hoc) for the pixel_window PS held-out groups >= 5 sigma (verdict population, both fields)
    and dev for the stage-2 Pc PS groups with uncorrected bias >= 10 sigma (all, with their 3-sigma inclusion flag): theta0 index,
    distance from the nearest prior-box edge (signed, in sigma: min_j min(theta_j - lo_j, hi_j - theta_j) / sigma_j; negative = outside)
    of the true theta, of the uncorrected and of the oracle-corrected posterior means (group means over the 40 realizations); the
    nearest-edge parameter; the oracle residual and its excess over the cell floor. Leaked / projected mass: not stored (M7 did not save
    it, sec. 3k (c); stage 2 did not either) -> column 'projected_mass' = 'not stored'.
    -> results/summary/m7b_s3c_edge.csv

    python scripts/m7b_s3ac.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))
import m7b_s2b_D_dev as B  # noqa: E402
import m7b_s2c_iter_dev as C  # noqa: E402

SUMD = ROOT / "results" / "summary"
UKEY = ["profile", "strength", "summary", "field", "N"]


def load_s2():
    o = pd.concat([pd.read_parquet(p) for p in sorted(C.OUTD.glob("*.parquet"))], ignore_index=True)
    o["cell"] = o.field + ":" + o.N.astype(str) + ":" + o.summary
    return o


def groups_s2(o):
    c1, _ = B.configs()
    lo, hi = np.array(c1["prior"]["lo"], float), np.array(c1["prior"]["hi"], float)
    g = ["cell", "profile", "strength", "theta0_idx"]
    d1 = o[o.cls == "D1"]
    G = pd.DataFrame({n: C.gnorm(d1, n, g) for n in ("none", "iter", "oracle")})
    f = d1.groupby(g).first()
    for c in ("cls_D", "D_theta0", "field", "N", "summary", "sigma_lnA", "sigma_n", "theta_lnA", "theta_n"):
        G[c] = f[c]
    G["n_iter_mean"], G["n_obs"], G["not_conv"] = d1.groupby(g).n_iter.mean(), d1.groupby(g).size(), d1.groupby(g).converged.apply(lambda s: int((~s).sum()))
    for n in ("none", "oracle"):
        m = d1.groupby(g)[[f"e_{n}_lnA", f"e_{n}_n"]].mean().to_numpy()
        G[f"mean_{n}_lnA"] = f.theta_lnA + m[:, 0] * f.sigma_lnA
        G[f"mean_{n}_n"] = f.theta_n + m[:, 1] * f.sigma_n
    sig = G[["sigma_lnA", "sigma_n"]].to_numpy()
    tdag = G[["mean_none_lnA", "mean_none_n"]].to_numpy()
    G["inc3"] = np.all((tdag - 3 * sig >= lo) & (tdag + 3 * sig <= hi), axis=1)
    a1u = o[o.cls == "A1m"].drop_duplicates(["cell", "theta0_idx", "rep"])
    G = G.reset_index()
    G["floor"] = G.cell.map(C.gnorm(a1u, "none", ["cell", "theta0_idx"]).groupby(level="cell").median())
    return G, lo, hi


def edge(theta, sigma, lo, hi):
    d = np.minimum(theta - lo, hi - theta) / sigma
    return d.min(1), np.where(d.argmin(1) == 0, "lnA", "n")


def part_a(G):
    byth = pd.read_csv(SUMD / "m7b_s2b_D_dev_by_theta.csv")
    dmax = byth[byth.theta_idx >= 0].groupby(UKEY).D.max().rename("D_max")
    U = C.units()
    rows = []
    P = G[G.inc3 & (G.none >= 0.5)]
    for r in U.itertuples():
        q = P[(P.profile == r.profile) & (P.strength == r.strength) & (P.summary == r.summary) & (P.field == r.field) & (P.N == r.N)]
        allq = G[(G.profile == r.profile) & (G.strength == r.strength) & (G.summary == r.summary) & (G.field == r.field) & (G.N == r.N)]
        dm = float(dmax[(r.profile, r.strength, r.summary, r.field, r.N)])
        b = float(q.none.median()) if len(q) else np.nan
        rows.append(dict(label="dev", profile=r.profile, strength=r.strength, summary=r.summary, field=r.field, N=r.N, cls_D=r.cls_D,
                         D_theta0=r.D_theta0, D_max=dm, n_groups=len(q), n_groups_excluded_3sigma=int((~allq.inc3).sum()),
                         median_bias=b, mean_iterations=float((q.n_iter_mean * q.n_obs).sum() / q.n_obs.sum()) if len(q) else np.nan,
                         share_not_converged=float(q.not_conv.sum() / q.n_obs.sum()) if len(q) else np.nan,
                         residual_iter=float(q.iter.median()) if len(q) else np.nan, residual_oracle=float(q.oracle.median()) if len(q) else np.nan,
                         cell_floor=float(q.floor.median()) if len(q) else np.nan, P=dm ** 5 * b))
    A = pd.DataFrame(rows)
    A["iter_minus_oracle"] = A.residual_iter - A.residual_oracle
    A["iter_minus_floor"] = A.residual_iter - A.cell_floor
    A["iter_ok"] = A.iter_minus_floor <= 0.05
    A["P_le_01"] = A.P <= 0.1
    A["oracle_ok"] = (A.residual_oracle - A.cell_floor) <= 0.05          # secondary: does the oracle itself reach floor + 0.05?
    A["iter_close_to_oracle"] = A.iter_minus_oracle <= 0.05             # secondary: the theta_ref part only
    A.to_csv(SUMD / "m7b_s3a_units.csv", index=False)
    V = A[A.n_groups > 0]
    rho, p = stats.spearmanr(V.P, V.iter_minus_oracle)
    ct = pd.crosstab(V.P_le_01.map({True: "P <= 0.1", False: "P > 0.1"}), V.iter_ok.map({True: "iter <= floor + 0.05", False: "iter > floor + 0.05"}))
    print(f"(a) units: {len(A)}, with population groups: {len(V)}, without (all groups excluded or bias < 0.5): {int((A.n_groups == 0).sum())}")
    print(f"Spearman(P, iterated - oracle) = {rho:.3f} (p = {p:.1e}, n = {len(V)})")
    print(ct.to_string())
    hi_ = V[V.cls_D == "high"]
    rh, ph = stats.spearmanr(hi_.P, hi_.iter_minus_oracle)
    print(f"secondary: Spearman within high-D units = {rh:.3f} (p = {ph:.1e}, n = {len(hi_)})")
    f_ = V[V.P_le_01 & ~V.iter_ok]
    print(f"secondary: units with P <= 0.1 failing floor + 0.05: {len(f_)}, of which the oracle also fails: {int((~f_.oracle_ok).sum())}")
    print(pd.crosstab(V.P_le_01.map({True: "P <= 0.1", False: "P > 0.1"}), V.iter_close_to_oracle.map({True: "iter - oracle <= 0.05", False: "iter - oracle > 0.05"})).to_string())
    pd.set_option("display.width", 300, "display.max_rows", 200)
    print(V.drop(columns="label").sort_values("P", ascending=False).round(3).to_string(index=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    cols = {"Kb": "C0", "Ks": "C1", "Pc": "C2", "Pt": "C3"}
    for pr, q in V.groupby("profile"):
        mk = np.where(q.summary == "ps", "o", "^")
        for m_ in ("o", "^"):
            s = q[mk == m_]
            axs[0].scatter(np.maximum(s.P, 1e-8), s.iter_minus_oracle, c=cols[pr], marker=m_, s=22, label=f"{pr} {'ps' if m_ == 'o' else 'l1'}")
            axs[1].scatter(np.maximum(s.P, 1e-8), s.iter_minus_floor, c=cols[pr], marker=m_, s=22)
    for ax, yl in zip(axs, ("iterated - oracle (sigma)", "iterated - cell floor (sigma)")):
        ax.set_xscale("log"); ax.axvline(0.1, color="k", lw=0.7, ls="--"); ax.axhline(0, color="grey", lw=0.6)
        ax.set_xlabel("P = D_max^5 x median bias (sigma)"); ax.set_ylabel(yl)
    axs[1].axhline(0.05, color="k", lw=0.7, ls=":")
    axs[0].legend(fontsize=7, ncol=2)
    axs[0].set_title(f"dev units: Spearman rho = {rho:.2f} (n = {len(V)})")
    axs[1].set_title("separation: P <= 0.1 (dashed) vs floor + 0.05 (dotted)")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "m7b_s3a_P.png", dpi=150)
    return A


def part_c(G, lo, hi):
    import m7_partB_diagnostics as D
    t = D.load_m7()
    d1 = t[(t.cls == "D1") & t.inc3]
    key = ["cell", "theta0_idx", "profile", "amp"]
    rows = []
    gm = {v: d1[d1.variant == v].groupby(key)[["mean_lnA", "mean_n", "err_lnA", "err_n"]].mean() for v in ("none", "corr_K5_true", "corr_K5_post")}
    f = d1[d1.variant == "none"].groupby(key)[["theta_lnA", "theta_n", "sigma_lnA", "sigma_n"]].first()
    a1 = t[(t.cls == "A1m") & (t.remedy == "none")].groupby(["cell", "theta0_idx"])[["err_lnA", "err_n"]].mean()
    cfl = pd.Series(np.linalg.norm(a1, axis=1), index=a1.index).groupby(level="cell").median()
    none_norm = np.linalg.norm(gm["none"][["err_lnA", "err_n"]], axis=1)
    sel = (none_norm >= 5) & (gm["none"].index.get_level_values("profile") == "pixel_window") & gm["none"].index.get_level_values("cell").str.endswith(":ps")
    idx = gm["none"].index[sel]
    sig = f.loc[idx, ["sigma_lnA", "sigma_n"]].to_numpy()
    dt, et = edge(f.loc[idx, ["theta_lnA", "theta_n"]].to_numpy(), sig, lo, hi)
    dn, en = edge(gm["none"].loc[idx, ["mean_lnA", "mean_n"]].to_numpy(), sig, lo, hi)
    do, eo = edge(gm["corr_K5_true"].loc[idx, ["mean_lnA", "mean_n"]].to_numpy(), sig, lo, hi)
    for i, k in enumerate(idx):
        c = k[0]
        res_o = float(np.linalg.norm(gm["corr_K5_true"].loc[k, ["err_lnA", "err_n"]]))
        rows.append(dict(label="EXPLORATORY (opened held-out family; post hoc)", set="heldout", profile=k[2], strength=k[3], cell=c, theta0_idx=k[1],
                         included_3sigma=True, bias_none=float(none_norm[sel][i]), edge_true=dt[i], edge_true_param=et[i], edge_mean_none=dn[i], edge_none_param=en[i],
                         edge_mean_oracle=do[i], edge_oracle_param=eo[i], residual_oracle=res_o, residual_post=float(np.linalg.norm(gm["corr_K5_post"].loc[k, ["err_lnA", "err_n"]])),
                         cell_floor=float(cfl[c]), oracle_excess=res_o - float(cfl[c]), projected_mass="not stored"))
    # dev Pc PS groups with bias >= 10 sigma (all, with inclusion flag)
    q = G[(G.profile == "Pc") & (G.summary == "ps") & (G.none >= 10)]
    sig = q[["sigma_lnA", "sigma_n"]].to_numpy()
    dt, et = edge(q[["theta_lnA", "theta_n"]].to_numpy(), sig, lo, hi)
    dn, en = edge(q[["mean_none_lnA", "mean_none_n"]].to_numpy(), sig, lo, hi)
    do, eo = edge(q[["mean_oracle_lnA", "mean_oracle_n"]].to_numpy(), sig, lo, hi)
    for i, r in enumerate(q.itertuples()):
        rows.append(dict(label="dev", set="dev", profile="Pc", strength=r.strength, cell=r.cell, theta0_idx=r.theta0_idx, included_3sigma=bool(r.inc3), bias_none=r.none,
                         edge_true=dt[i], edge_true_param=et[i], edge_mean_none=dn[i], edge_none_param=en[i], edge_mean_oracle=do[i], edge_oracle_param=eo[i],
                         residual_oracle=r.oracle, residual_post=np.nan, cell_floor=r.floor, oracle_excess=r.oracle - r.floor, projected_mass="not stored"))
    E = pd.DataFrame(rows)
    E.to_csv(SUMD / "m7b_s3c_edge.csv", index=False)
    pd.set_option("display.width", 300, "display.max_rows", 200)
    print(f"\n(c) held-out pixel_window PS >= 5 sigma: {int((E.set == 'heldout').sum())} groups; dev Pc PS >= 10 sigma: {int((E.set == 'dev').sum())} groups "
          f"({int(E[(E.set == 'dev')].included_3sigma.sum())} included at 3 sigma)")
    print(E.drop(columns=["label", "projected_mass"]).round(3).to_string(index=False))
    for s_, q in E.groupby("set"):
        if len(q) > 2:
            rho, p = stats.spearmanr(q.edge_mean_oracle, q.oracle_excess)
            print(f"{s_}: Spearman(edge distance of the oracle mean, oracle excess) = {rho:.2f} (p = {p:.2g}, n = {len(q)})")
    print("NaN: edge distances", int(E[["edge_true", "edge_mean_none", "edge_mean_oracle"]].isna().sum().sum()), "| oracle residuals", int(E.residual_oracle.isna().sum()))
    return E


def main():
    o = load_s2()
    G, lo, hi = groups_s2(o)
    part_a(G)
    part_c(G, lo, hi)


if __name__ == "__main__":
    main()
