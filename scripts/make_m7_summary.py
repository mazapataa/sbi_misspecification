"""M7 Part A summary tables (CLAUDE.md sec. 3k) from results/m7dev: per class x remedy x K x cell, break-even p*, the pre-registered checks,
D2 widen vs none. Case (observation) bootstrap, B = 2000. Writes results/summary/m7_dev_*.csv. Reads no sealed file."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from msbi import io, m7

ROOT = Path(__file__).resolve().parents[1]
EXP = sys.argv[1] if len(sys.argv) > 1 else "m7dev"
B = 2000
CFG = yaml.safe_load((ROOT / "configs/m7_dev.yaml").read_text())
LO, HI = np.array(CFG["prior"]["lo"]), np.array(CFG["prior"]["hi"])


def load():
    tabs, nf = [], 0
    for d in io.list_runs(ROOT / "results", EXP):
        r = io.load_run(d)
        t = r.table.copy()
        for k in ("field", "N", "summary"):
            t[k] = r.config[k]
        tabs.append(t)
        nf += int(r.meta["non_finite"])
    t = pd.concat(tabs, ignore_index=True)
    for c in ("cls", "profile", "remedy", "ref", "tmpl_profile"):
        t[c] = t[c].astype(str)
    t["cell"] = t.field + ":" + t.N.astype(str) + ":" + t.summary
    t["err"] = 0.5 * (t.err_lnA.abs() + t.err_n.abs())
    t["c68"], t["c95"] = (t.f_hpd <= 0.68).astype(float), (t.f_hpd <= 0.95).astype(float)
    t["variant"] = np.where(t.remedy == "corrected", "corr_K" + t.K.astype(str) + "_" + t.ref, t.remedy)
    t["obs"] = t.cell + "|" + t.cls + "|" + t.theta0_idx.astype(str) + "|" + t.profile + "|" + t.amp.fillna(-1).astype(str) + "|" + t.rep.astype(str)
    return t, nf


def add_inclusion(t):
    n = t[t.remedy == "none"]
    key = ["cell", "cls", "theta0_idx", "profile", "amp"]
    g = n.groupby(key, dropna=False).agg(td_lnA=("mean_lnA", "mean"), td_n=("mean_n", "mean"), s_lnA=("sigma_lnA", "first"), s_n=("sigma_n", "first")).reset_index()
    is_obs = g.cls == "A1p"                                                           # A1 prior draws: per observation, theta_true +- k sigma
    per_obs = n[n.cls == "A1p"].groupby(["cell", "rep"]).agg(th_lnA=("theta_lnA", "first"), th_n=("theta_n", "first"), s_lnA=("sigma_lnA", "first"), s_n=("sigma_n", "first")).reset_index()
    for k in (3, 4):
        ok = lambda a, b, sa, sb: (a - k * sa >= LO[0]) & (a + k * sa <= HI[0]) & (b - k * sb >= LO[1]) & (b + k * sb <= HI[1])
        g[f"inc{k}"] = ok(g.td_lnA, g.td_n, g.s_lnA, g.s_n)
        g.loc[g.cls == "D2", f"inc{k}"] = True
        per_obs[f"inc{k}"] = ok(per_obs.th_lnA, per_obs.th_n, per_obs.s_lnA, per_obs.s_n)
    t = t.merge(g[key + ["inc3", "inc4"]], on=key, how="left")
    a = t.cls == "A1p"
    m = t[a][["cell", "rep"]].merge(per_obs[["cell", "rep", "inc3", "inc4"]], on=["cell", "rep"], how="left")
    t.loc[a, "inc3"], t.loc[a, "inc4"] = m.inc3.to_numpy(), m.inc4.to_numpy()
    return t


def obs_matrix(t, metric, variants):
    """(n_obs, n_variants): per-observation value (mean over templates), rows ordered by obs id; also the cell stratum of each row."""
    w = t[t.variant.isin(variants)].groupby(["obs", "variant"])[metric].mean().unstack("variant")[variants]
    return w


def boot(W, strata, B=B, seed=0):
    """Stratified (by cell) observation bootstrap of column means of W (n, v). Returns mean, lo, hi (v,). Complete rows only."""
    V = W.to_numpy(float)
    ok = ~np.isnan(V).any(1)
    V, strata = V[ok], np.asarray(strata)[ok]
    rng = np.random.default_rng(seed)
    parts = [np.where(strata == s)[0] for s in np.unique(strata)]
    out = np.empty((B, V.shape[1]))
    for b in range(B):
        idx = np.concatenate([p[rng.integers(0, len(p), len(p))] for p in parts])
        out[b] = V[idx].mean(0)
    return V.mean(0), np.percentile(out, 2.5, axis=0), np.percentile(out, 97.5, axis=0), len(V)


def class_tables(t, inc="inc3"):
    """Per class x variant x cell (and pooled over cells): mean error, HPD68 and HPD95 coverage - nominal, with intervals."""
    rows = []
    classes = {"A1": "A1p", "A1_matched": "A1m", "D1": "D1", "O1": "O1", "D2": "D2"}
    for name, c in classes.items():
        d = t[(t.cls == c) & t[inc]]
        d = d[d.remedy.isin(["none", "widen"]) | ((d.remedy == "corrected") & (d.cls != "D2"))]
        variants = sorted(d.variant.unique(), key=lambda v: (v.startswith("corr"), v))
        for cell in sorted(d.cell.unique()) + ["pooled"]:
            dd = d if cell == "pooled" else d[d.cell == cell]
            strata = dd.groupby("obs").cell.first()
            res = {}
            for metric, nominal in (("err", 0.0), ("c68", 0.68), ("c95", 0.95)):
                W = obs_matrix(dd, metric, variants)
                m, lo, hi, n = boot(W, strata.loc[W.index].to_numpy())
                res[metric] = (m - nominal, lo - nominal, hi - nominal, n)
            for j, v in enumerate(variants):
                rows.append(dict(cls=name, cell=cell, variant=v, n_obs=res["err"][3],
                                 err=res["err"][0][j], err_lo=res["err"][1][j], err_hi=res["err"][2][j],
                                 cov68_minus_nominal=res["c68"][0][j], cov68_lo=res["c68"][1][j], cov68_hi=res["c68"][2][j],
                                 cov95_minus_nominal=res["c95"][0][j], cov95_lo=res["c95"][1][j], cov95_hi=res["c95"][2][j]))
    return pd.DataFrame(rows)


def paired_diffs(t, inc="inc3"):
    """Pre-registered predictions 1, 3, 4 and K = 5 vs K = 1: paired differences a - b of the mean error and of the absolute coverage error
    |coverage - nominal| (HPD68, HPD95), pooled over cells, stratified case bootstrap."""
    rows = []
    specs = [("A1", "A1p", "widen", "none"), ("D1", "D1", "widen", "none"), ("O1", "O1", "widen", "none"), ("D2", "D2", "widen", "none"),
             ("D1", "D1", "corr_K5_post", "corr_K1_post"), ("D1", "D1", "corr_K5_post", "none"), ("D1", "D1", "corr_K1_post", "none"),
             ("A1", "A1p", "corr_K5_post", "none"), ("A1", "A1p", "corr_K1_post", "none"), ("O1", "O1", "corr_K5_post", "none"), ("O1", "O1", "corr_K1_post", "none")]
    nom = np.array([0.68, 0.95])
    for name, c, a, b in specs:
        d = t[(t.cls == c) & t[inc]]
        strata = d.groupby("obs").cell.first()
        M = {m: obs_matrix(d, m, [a, b]) for m in ("err", "c68", "c95")}
        idx_ok = M["err"].dropna().index
        Va = np.stack([M[m].loc[idx_ok, a] for m in ("err", "c68", "c95")], 1)
        Vb = np.stack([M[m].loc[idx_ok, b] for m in ("err", "c68", "c95")], 1)
        st = strata.loc[idx_ok].to_numpy()
        parts = [np.where(st == s_)[0] for s_ in np.unique(st)]
        rng = np.random.default_rng(0)

        def stat(ix):
            ma, mb = Va[ix].mean(0), Vb[ix].mean(0)
            return np.array([ma[0] - mb[0], abs(ma[1] - nom[0]) - abs(mb[1] - nom[0]), abs(ma[2] - nom[1]) - abs(mb[2] - nom[1])])
        pt = stat(np.arange(len(Va)))
        bt = np.stack([stat(np.concatenate([p[rng.integers(0, len(p), len(p))] for p in parts])) for _ in range(B)])
        for k, m in enumerate(("err", "abs_cov_err_68", "abs_cov_err_95")):
            rows.append(dict(cls=name, a=a, b=b, metric=m, diff=pt[k], lo=np.percentile(bt[:, k], 2.5), hi=np.percentile(bt[:, k], 97.5), n_obs=len(Va)))
    return pd.DataFrame(rows)


def o1_own(t, inc="inc3"):
    d = t[(t.cls == "O1") & t[inc] & (t.remedy == "corrected") & (t.K == 5) & (t.ref == "post")]
    n = t[(t.cls == "O1") & t[inc] & (t.remedy == "none")].set_index("obs").err
    own = d[d.tmpl_profile == "O1"].groupby("obs").err.mean()
    diff = (own - n.reindex(own.index)).to_numpy()
    strata = d[d.tmpl_profile == "O1"].groupby("obs").cell.first().loc[own.index].to_numpy()
    m, lo, hi, k = boot(pd.DataFrame({"d": diff}), strata)
    return dict(diff_err_own_template_minus_none=m[0], lo=lo[0], hi=hi[0], n_obs=k)


def pstar_tables(t, inc="inc3"):
    """harm (matched A1, corrected - none) and gain (D1, none - corrected) per cell x profile x m x K (theta_ref = posterior mean); p*."""
    a1 = t[(t.cls == "A1m") & t[inc]]
    d1 = t[(t.cls == "D1") & t[inc]]
    rows = []
    for K in CFG["K"]:
        v = f"corr_K{K}_post"
        a_none = a1[a1.remedy == "none"].set_index(["cell", "theta0_idx", "rep"]).err
        d_none = d1[d1.remedy == "none"].set_index(["cell", "theta0_idx", "profile", "amp", "rep"]).err
        d_cor = d1[d1.variant == v].set_index(["cell", "theta0_idx", "profile", "amp", "rep"]).err
        a_cor = a1[(a1.variant == v)].groupby(["cell", "theta0_idx", "tmpl_profile", "tmpl_amp", "rep"]).err.mean()
        for (cell, p, m), g in d_none.groupby(level=["cell", "profile", "amp"]):
            idx = g.index
            gain = (g - d_cor.reindex(idx)).droplevel(["profile", "amp"])                  # per (cell, theta0, rep)
            ac = a_cor.xs((p, m), level=("tmpl_profile", "tmpl_amp"))
            harm = (ac - a_none.reindex(ac.index)).dropna()
            common = gain.index.intersection(harm.index)
            gv, hv = gain.loc[common].to_numpy(), harm.loc[common].to_numpy()
            if len(common) < 10:
                continue
            rng = np.random.default_rng(0)
            bs = rng.integers(0, len(common), (B, len(common)))
            hb, gb_ = hv[bs].mean(1), gv[bs].mean(1)
            ps = m7.pstar(hb, gb_)
            rows.append(dict(cell=cell, profile=p, amp=m, K=K, n=len(common), harm=hv.mean(), harm_lo=np.percentile(hb, 2.5), harm_hi=np.percentile(hb, 97.5),
                             gain=gv.mean(), gain_lo=np.percentile(gb_, 2.5), gain_hi=np.percentile(gb_, 97.5), pstar=float(m7.pstar(hv.mean(), gv.mean())),
                             pstar_lo=np.nanpercentile(ps, 2.5) if np.isfinite(ps).any() else np.nan, pstar_hi=np.nanpercentile(ps, 97.5) if np.isfinite(ps).any() else np.nan,
                             frac_pstar_undefined=float(np.mean(np.isnan(ps)))))
    return pd.DataFrame(rows)


def pooled_pstar(ps):
    """p* by profile x m x K pooling the cells: mean harm and gain over cells, bootstrap over cells x draw is not available -> interval from the per-cell spread."""
    g = ps.groupby(["profile", "amp", "K"]).agg(harm=("harm", "mean"), gain=("gain", "mean"), pstar_median_over_cells=("pstar", "median"),
                                              pstar_q25=("pstar", lambda x: x.quantile(.25)), pstar_q75=("pstar", lambda x: x.quantile(.75)), n_cells=("pstar", "size")).reset_index()
    g["pstar_pooled"] = m7.pstar(g.harm.to_numpy(), g.gain.to_numpy())
    return g


def predictions(t, ps, inc="inc3"):
    out = {}
    d1 = t[(t.cls == "D1") & t[inc]]
    grp = ["cell", "theta0_idx", "profile", "amp"]
    en = d1[d1.remedy == "none"].groupby(grp).err.mean()
    for K in (1, 5):
        ec = d1[d1.variant == f"corr_K{K}_post"].groupby(grp).err.mean()
        big = en[en >= 0.5]
        r = (ec.reindex(big.index) / big)
        out[f"P1_K{K}_median_ratio_corrected_over_none_(groups with none err>=0.5; n={len(big)})"] = float(r.median())
        out[f"P1_K{K}_fraction_ratio<=0.25"] = float((r <= 0.25).mean())
    p5 = ps[(ps.K == 5)]
    sel = p5[p5.gain >= 0.3]
    out[f"P2_n_groups_gain>=0.3 (K=5)"] = int(len(sel))
    out["P2_fraction_|harm-gain|<=0.25*max"] = float((np.abs(sel.harm - sel.gain) <= 0.25 * np.maximum(sel.harm, sel.gain)).mean()) if len(sel) else np.nan
    out["P2_fraction_pstar_in_[0.4,0.6]"] = float(sel.pstar.between(0.4, 0.6).mean()) if len(sel) else np.nan
    out["P2_median_pstar_(gain>=0.3,K=5)"] = float(sel.pstar.median()) if len(sel) else np.nan
    d2 = t[(t.cls == "D2")]
    g = d2.groupby(["cell", "theta0_idx", "remedy"]).err.mean().unstack("remedy")
    out["P3_D2_truth_x_cell_with_widen_err<none_err"] = f"{int((g.widen < g.none).sum())} of {len(g)}"
    return out


def main():
    t, nf = load()
    t = add_inclusion(t)
    ob = t.drop_duplicates("obs")
    exc = ob.groupby("cls").agg(n_obs=("obs", "size"), excluded3=("inc3", lambda x: int((~x).sum())), excluded4=("inc4", lambda x: int((~x).sum())))
    print(f"rows {len(t)}, observations {len(ob)}, non-finite values {nf} (+ {int((~np.isfinite(t[['err_lnA','err_n','f_hpd','mean_lnA','mean_n']].to_numpy())).sum())} in the table)")
    print("\nInclusion (theta_dagger +- k sigma inside the training box; excluded observations by class):\n", exc.to_string())
    S = ROOT / "results/summary"
    exc.to_csv(S / "m7_dev_exclusions.csv")
    ct = class_tables(t)
    ct.round(4).to_csv(S / "m7_dev_class_tables.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    pooled = ct[ct.cell == "pooled"].drop(columns="cell")
    print("\nPOOLED over the 8 cells (3 sigma inclusion). err = mean |posterior-mean error| / sigma; cov = coverage - nominal; [95% case-bootstrap interval]")
    for _, r in pooled.iterrows():
        print(f"{r.cls:11s} {r.variant:16s} n={int(r.n_obs):6d} err {r.err:.3f} [{r.err_lo:.3f},{r.err_hi:.3f}]  HPD68 {r.cov68_minus_nominal:+.3f} [{r.cov68_lo:+.3f},{r.cov68_hi:+.3f}]  HPD95 {r.cov95_minus_nominal:+.3f} [{r.cov95_lo:+.3f},{r.cov95_hi:+.3f}]")
    ct4 = class_tables(t, "inc4")
    ct4.round(4).to_csv(S / "m7_dev_class_tables_4sigma.csv", index=False)
    pdiff = paired_diffs(t)
    pdiff.round(4).to_csv(S / "m7_dev_paired_differences.csv", index=False)
    print("\nPaired differences (a - b), pooled over cells [95% interval]:\n", pdiff.round(4).to_string(index=False))
    print("\nO1 own template (K=5, theta_ref = posterior mean) minus none:", {k: round(v, 4) for k, v in o1_own(t).items()})
    ps = pstar_tables(t)
    ps.round(4).to_csv(S / "m7_dev_pstar_per_cell.csv", index=False)
    pp = pooled_pstar(ps)
    pp.round(4).to_csv(S / "m7_dev_pstar_pooled.csv", index=False)
    print("\nBreak-even p* (EXPLORATORY), pooled over cells; spread = quartiles of the per-cell p*:\n", pp[pp.K == 5].round(3).to_string(index=False))
    pr = predictions(t, ps)
    print("\nPre-registered checks:", yaml.safe_dump({k: (round(v, 4) if isinstance(v, float) else v) for k, v in pr.items()}, sort_keys=False))
    # secondary: theta_ref = true theta
    sec = pooled[pooled.variant.str.endswith("true")]
    print("\nSECONDARY theta_ref = true theta (pooled):")
    for _, r in sec.iterrows():
        print(f"{r.cls:11s} {r.variant:16s} err {r.err:.3f} [{r.err_lo:.3f},{r.err_hi:.3f}]")
    # D2
    d2 = ct[(ct.cls == "D2")]
    print("\nD2 (none vs widen) per cell and pooled:\n", d2[["cell", "variant", "n_obs", "err", "err_lo", "err_hi", "cov68_minus_nominal", "cov95_minus_nominal"]].round(3).to_string(index=False))
    g = t[t.cls == "D2"].groupby(["cell", "theta_lnA", "theta_n", "remedy"]).agg(err=("err", "mean"), c68=("c68", "mean"), c95=("c95", "mean")).unstack("remedy")
    g.round(3).to_csv(S / "m7_dev_d2_per_truth.csv")
    # widened NPE calibration
    cal = pd.concat([io.load_run(d).table.assign(seed=io.load_run(d).config["seed"]) for d in io.list_runs(ROOT / "results", CFG["wide_npe_experiment"])])
    cal = cal[["field", "N", "summary", "seed", "epochs", "hpd68", "hpd95", "post_sd_lnA", "post_sd_n"]]
    cal.round(4).to_csv(S / "m7_dev_widen_npe_calibration.csv", index=False)
    print("\nWiden NPEs (1,000 held-in 3x-prior simulations): HPD68 mean %.3f (min %.3f, max %.3f), HPD95 mean %.3f (min %.3f, max %.3f); epochs median %d" %
          (cal.hpd68.mean(), cal.hpd68.min(), cal.hpd68.max(), cal.hpd95.mean(), cal.hpd95.min(), cal.hpd95.max(), cal.epochs.median()))


if __name__ == "__main__":
    main()
