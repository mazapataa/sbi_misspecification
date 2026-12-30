"""Mixture-remedy tables (CLAUDE.md sec. 3k addendum): M1 primary pooled, M2 implementation check, M3 bias strata (secondary), M4 evaluation-mix grid.
Cluster bootstrap over the 1,600 (cell, theta0, realization) clusters, stratified by cell, B = 2000. Writes results/summary/m7_mix_*.csv."""
from pathlib import Path
import numpy as np
import pandas as pd
from msbi import io

ROOT = Path(__file__).resolve().parents[1]
B = 2000
PS = (0.25, 0.5, 0.75)
V = ["none", "corr", "mix25", "mix50", "mix75"]
PV = {0.25: "mix25", 0.5: "mix50", 0.75: "mix75"}
EDGES = [0, 0.5, 1, 2, 3, np.inf]


def load():
    tabs, meta = [], []
    for d in io.list_runs(ROOT / "results", "m7mix"):
        r = io.load_run(d)
        tabs.append(r.table)
        meta.append(dict(cell=r.table.cell.iloc[0], **{k: r.meta[k] for k in ("none_reproduction_max_abs", "non_finite", "partA_corr_D1_err", "here_corr_D1_err")}, wall=r.meta["wall_time_s"]))
    return pd.concat(tabs, ignore_index=True), pd.DataFrame(meta)


def main():
    t, meta = load()
    print(meta.round(5).to_string(index=False))
    print(f"pairs {len(t)}; non-finite in table: {int((~np.isfinite(t.select_dtypes('number').to_numpy())).sum())}")
    g = t.groupby(["cell", "theta0_idx", "profile", "amp"])
    gb = g[["sD_lnA", "sD_n"]].transform("mean")
    t["gbias"] = np.hypot(gb.sD_lnA, gb.sD_n)
    t["stratum"] = pd.cut(t.gbias, EDGES, right=False, labels=["<0.5", "0.5-1", "1-2", "2-3", ">=3"]).astype(str)
    t["cluster"] = t.cell + "|" + t.theta0_idx.astype(str) + "|" + t.rep.astype(str)
    cl = t.groupby("cluster", sort=True)
    ids = cl.size().index
    assert (cl.size() == 25).all() and len(ids) == 1600
    cell_of = cl.cell.first().to_numpy()
    cols = [f"{m}{X}_{v}" for m in ("err", "c68", "c95") for X in "AD" for v in V]
    C = cl[cols].mean()                                                           # (1600, 30) cluster means
    # per-stratum sums and counts
    strata = ["<0.5", "0.5-1", "1-2", "2-3", ">=3"]
    SS, NN = {}, {}
    for s in strata:
        ts = t[t.stratum == s]
        SS[s] = ts.groupby("cluster")[cols].sum().reindex(ids).fillna(0.0)
        NN[s] = ts.groupby("cluster").size().reindex(ids).fillna(0).to_numpy()
    rng = np.random.default_rng(0)
    parts = [np.where(cell_of == c)[0] for c in np.unique(cell_of)]
    idx = np.stack([np.concatenate([p[rng.integers(0, len(p), len(p))] for p in parts]) for _ in range(B)])
    pt = C.mean()
    bt = pd.DataFrame({c: C[c].to_numpy()[idx].mean(1) for c in cols})

    def ci(point, boot):
        return float(point), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    def E(src, v, pi, metric="err", ):          # evaluation mix: pi on D1, 1 - pi on A1
        return pi * src[f"{metric}D_{v}"] + (1 - pi) * src[f"{metric}A_{v}"]
    S = Path(ROOT / "results/summary")
    # T1: class tables
    rows = []
    for X, cls in (("A", "A1 matched"), ("D", "D1")):
        for v in V:
            r = dict(cls=cls, remedy=v)
            for m, nom in (("err", 0), ("c68", .68), ("c95", .95)):
                p_, lo, hi = ci(pt[f"{m}{X}_{v}"] - nom, bt[f"{m}{X}_{v}"] - nom)
                r.update({m if m == "err" else f"{m}_minus_nominal": p_, f"{m}_lo": lo, f"{m}_hi": hi})
            rows.append(r)
    T1 = pd.DataFrame(rows)
    T1.round(4).to_csv(S / "m7_mix_class_table.csv", index=False)
    print("\nCLASS TABLE (pooled over 8 cells and 25 (profile, m); cluster 95% intervals; coverage minus nominal)")
    for _, r in T1.iterrows():
        print(f"{r.cls:11s} {r.remedy:6s} err {r.err:.3f} [{r.err_lo:.3f},{r.err_hi:.3f}]  HPD68 {r.c68_minus_nominal:+.3f} [{r.c68_lo:+.3f},{r.c68_hi:+.3f}]  HPD95 {r.c95_minus_nominal:+.3f} [{r.c95_lo:+.3f},{r.c95_hi:+.3f}]")
    # T2: M1 (primary, pooled)
    rows = []
    for p in PS:
        k = PV[p]
        eN, eC, eM = (E(pt, v, p) for v in ("none", "corr", k))
        bN, bC, bM = (E(bt, v, p) for v in ("none", "corr", k))
        diff_pt, diff_b = eM - min(eN, eC), bM - np.minimum(bN, bC)
        d, lo, hi = ci(diff_pt, diff_b)
        rows.append(dict(p=p, E_none=eN, E_corr=eC, E_mix=eM, diff_mix_minus_best_pure=d, lo=lo, hi=hi, M1_pass=bool(hi < 0), best_pure="none" if eN < eC else "corr"))
    T2 = pd.DataFrame(rows)
    T2.round(4).to_csv(S / "m7_mix_M1_pooled.csv", index=False)
    print("\nM1 (primary): expected loss under trust p = p err_D1 + (1-p) err_A1; mixture minus the best pure remedy\n", T2.round(4).to_string(index=False))
    # T3: M2 implementation check
    rows = []
    for p in PS:
        k = PV[p]
        r = dict(p=p)
        for m, nom in (("c68", .68), ("c95", .95)):
            pc = E(pt, k, p, m) - nom
            b = E(bt, k, p, m) - nom
            r.update({f"{m}_error": float(pc), f"{m}_lo": float(np.percentile(b, 2.5)), f"{m}_hi": float(np.percentile(b, 97.5)), f"{m}_within_0.03": bool(abs(pc) <= 0.03)})
        rows.append(r)
    T3 = pd.DataFrame(rows)
    T3.round(4).to_csv(S / "m7_mix_M2_check.csv", index=False)
    print("\nM2 (implementation check; coverage of the mixture at evaluation mix = p, minus nominal)\n", T3.round(4).to_string(index=False))
    # T4: M3 strata (secondary)
    rows = []
    for s in strata:
        n_s = pd.Series({c: 0 for c in cols})
        cnt = NN[s]
        tot = cnt.sum()
        if tot == 0:
            continue
        mean_s = SS[s].sum() / tot
        boot_s = {c: SS[s][c].to_numpy()[idx].sum(1) / np.maximum(cnt[idx].sum(1), 1) for c in cols}
        for p in PS:
            k = PV[p]
            Em = lambda src, v: p * src[f"errD_{v}"] + (1 - p) * src[f"errA_{v}"]
            diff = Em(mean_s, k) - min(Em(mean_s, "none"), Em(mean_s, "corr"))
            bdiff = Em(boot_s, k) - np.minimum(Em(boot_s, "none"), Em(boot_s, "corr"))
            d, lo, hi = ci(diff, bdiff)
            rows.append(dict(bias_stratum=s, p=p, pairs=int(tot), diff_mix_minus_best_pure=d, lo=lo, hi=hi, negative=bool(d < 0)))
    T4 = pd.DataFrame(rows)
    T4.round(4).to_csv(S / "m7_mix_M3_strata.csv", index=False)
    print("\nM3 (secondary): by group bias norm (sigma); cluster intervals\n", T4.round(4).to_string(index=False))
    # T5: M4 grid
    rows = []
    for p in PS:
        k = PV[p]
        for pi in (0, .25, .5, .75, 1):
            r = dict(p=p, pi=pi)
            for v, lab in (("none", "none"), ("corr", "corr"), (k, "mix")):
                d, lo, hi = ci(E(pt, v, pi), E(bt, v, pi))
                r.update({f"loss_{lab}": d, f"loss_{lab}_lo": lo, f"loss_{lab}_hi": hi})
                for m, nom in (("c68", .68), ("c95", .95)):
                    d, lo, hi = ci(E(pt, v, pi, m) - nom, E(bt, v, pi, m) - nom)
                    r.update({f"{m}_{lab}": d, f"{m}_{lab}_lo": lo, f"{m}_{lab}_hi": hi})
            r["mix_le_worse_pure"] = bool(r["loss_mix"] <= max(r["loss_none"], r["loss_corr"]))
            r["mix_cov_within_0.03"] = bool(abs(r["c68_mix"]) <= 0.03 and abs(r["c95_mix"]) <= 0.03)
            rows.append(r)
    T5 = pd.DataFrame(rows)
    T5.round(4).to_csv(S / "m7_mix_M4_grid.csv", index=False)
    print("\nM4: loss (err) at evaluation mix pi [cluster 95%], and coverage minus nominal of the mixture")
    for _, r in T5.iterrows():
        print(f"p={r.p:.2f} pi={r.pi:.2f}  loss none {r.loss_none:.3f} corr {r.loss_corr:.3f} mix {r.loss_mix:.3f} [{r.loss_mix_lo:.3f},{r.loss_mix_hi:.3f}] | mix HPD68 {r.c68_mix:+.3f} [{r.c68_mix_lo:+.3f},{r.c68_mix_hi:+.3f}] HPD95 {r.c95_mix:+.3f} [{r.c95_mix_lo:+.3f},{r.c95_mix_hi:+.3f}] | <=worse pure {r.mix_le_worse_pure} cov<=0.03 {r['mix_cov_within_0.03']}")
    off = T5[T5.pi != T5.p]
    print(f"\nM4 (ii): cells with pi != p whose mixture coverage error is within 0.03: {int(off['mix_cov_within_0.03'].sum())} of {len(off)}; cells with pi == p within 0.03: {int(T5[T5.pi == T5.p]['mix_cov_within_0.03'].sum())} of {len(T5[T5.pi == T5.p])}")
    print("M4 (i): mixture loss <= worse pure remedy in", int(T5.mix_le_worse_pure.sum()), "of", len(T5), "cells")


if __name__ == "__main__":
    main()
