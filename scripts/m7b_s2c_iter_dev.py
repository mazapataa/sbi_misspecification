"""M7b stage 2 (c): dev test of the template remedy on the stage-2 DEV candidate profiles (configs/m7b_dev.yaml). Dev only.

Units: profile x strength x summary x field x N from results/summary/m7b_s2b_D_dev.csv with D at (0, 2) >= 0.1 ("high") or <= 0.03 ("low");
the middle is not run. D1-style observations as in M7 Part A: the five M7 theta0, 40 realizations each (observation seeds tag 1000 + theta0
index, the same for every profile and strength), base NPE ensemble projected onto the box (`none`), sigma = the M7 unit at each theta0 (from
m7b_s2b_D_dev_by_theta.csv), inclusion at 3 sigma (theta_dagger = mean of the `none` means of the group), verdict-style population: groups
with uncorrected bias norm >= 0.5 sigma, strata [0.5, 1), 1-2, 2-5, >= 5 sigma.
Remedies (K = 5 paired runs; one template seed tag per D1 group, used at every iteration, for the oracle and for the matched A1 copy):
  one-step  theta_ref = the `none` posterior mean (iteration 1 of the iterated template);
  iterated  msbi.m7.iterate_template, stop at max_j |change_j| / sigma_j < 0.1 or 5 corrections;
  oracle    theta_ref = the true theta.
Residual = median over groups of the norm of the group-mean corrected error (sigma units), against the cell-matched floor (median over theta0
of the matched-A1 `none` bias norm of the same field x N x summary; row value = median over the cells in the row), as table g.
Equal-weight mixture: 0.5 q(theta | x - Delta_iter) + 0.5 q(theta | x), with Delta_iter the template of the last iteration, on the D1
observation and on the matched A1 observation (base simulator, same theta0 and realization) corrected with the same group's iterated template;
coverage at evaluation mix pi in {0, 0.25, 0.5, 0.75, 1} = pi cov_D1 + (1 - pi) cov_A1; max |coverage - nominal| over pi and HPD68/95.
Contraction: per iteration t, the median group-mean error norm next to the median of D^t x bias (D at the group's theta0).

    python scripts/m7b_s2c_iter_dev.py [--processes 4]       (--summary only rebuilds the CSV and the figure)
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "2"

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from msbi import m7, m7b, simulate  # noqa: E402
import m7b_s2b_D_dev as B  # noqa: E402

OUTD = ROOT / "results" / "m7b" / "s2c"
SUMD = ROOT / "results" / "summary"
STRATA = [(0.5, 1, "<1 (from 0.5)"), (1, 2, "1-2"), (2, 5, "2-5"), (5, np.inf, ">=5")]
PIS = (0.0, 0.25, 0.5, 0.75, 1.0)


def units():
    w = pd.read_csv(SUMD / "m7b_s2b_D_dev.csv")
    _, c2 = B.configs()
    w["cls_D"] = np.where(w.D_theta0 >= c2["selection"]["D_high"], "high", np.where(w.D_theta0 <= c2["selection"]["D_low"], "low", "middle"))
    return w[w.cls_D != "middle"].reset_index(drop=True)


def run(args):
    field, N, summary, force = args
    if (OUTD / f"{field}_{N}_{summary}.parquet").exists() and not force:
        return f"{field} N={N} {summary}: cached"
    torch.set_num_threads(2)
    import run_m7_dev as RD
    c1, c2 = B.configs()
    rc = c2["remedy"]
    t0 = time.time()
    U = units()
    U = U[(U.field == field) & (U.N == N) & (U.summary == summary)].reset_index(drop=True)
    if not len(U):
        return f"{field} N={N} {summary}: no unit"
    byth = pd.read_csv(SUMD / "m7b_s2b_D_dev_by_theta.csv")
    byth = byth[(byth.field == field) & (byth.N == N) & (byth.summary == summary) & (byth.theta_idx >= 0)]
    spec = simulate.make_spec(N, c1)
    cref = B.c_ref_for(c1, c2, field, N)
    lo, hi = np.array(c1["prior"]["lo"], float), np.array(c1["prior"]["hi"], float)
    proj = m7.BoxEnsemble(RD.load_ensemble(c1["base_npe_experiment"], field, N, summary, c1["prior"]["lo"], c1["prior"]["hi"]), lo, hi)
    ths = dict(B.thetas(c1, c2)[1:])
    R, S = c2["bias"]["n_real"], c1["S"]
    # observations: per theta0 the A1 block and one D1 block per unit; groups = (unit, theta0)
    blocks, gid = [], 0
    xa = {}
    for t, th in ths.items():
        thr = np.tile(th, (R, 1))
        xa[t] = m7b.summaries_all(field, N, c1, thr, c2["bias"]["tag_theta0"] + t, spec=spec, names=(summary,))[summary]
        sg = byth[byth.theta_idx == t][["sigma_lnA", "sigma_n"]].iloc[0].to_numpy(float)
        for u, r in U.iterrows():
            gid += 1
            xd = m7b.summaries_all(field, N, c1, thr, c2["bias"]["tag_theta0"] + t, r.profile, float(r.strength), spec=spec, c_ref=cref, names=(summary,))[summary]
            Dloc = float(byth[(byth.theta_idx == t) & (byth.profile == r.profile) & (byth.strength == r.strength)].D.iloc[0])
            blocks.append(dict(u=u, t=t, gid=gid, xd=xd, sig=sg, th=th, D_loc=Dloc))
    nb = len(blocks)
    # stacked arrays: all D1 blocks, then all A1 copies (in the same block order); row r of block b sits at b*R + r and (nb + b)*R + r
    X = np.concatenate([b["xd"] for b in blocks] + [xa[b["t"]] for b in blocks])
    SIG = np.concatenate([np.tile(b["sig"], (R, 1)) for b in blocks] * 2)
    TH = np.concatenate([np.tile(b["th"], (R, 1)) for b in blocks] * 2)

    def template_fn(th_ref):
        out = np.empty_like(X)
        for half in (0, 1):
            for j, b in enumerate(blocks):
                r = U.loc[b["u"]]
                sl = slice((half * nb + j) * R, (half * nb + j + 1) * R)
                out[sl] = m7b.paired_template_all(field, N, c1, th_ref[sl], rc["tag_template"] + b["gid"], r.profile, float(r.strength), rc["K"],
                                                  spec=spec, c_ref=cref, names=(summary,))[summary]
        return out

    def mean_fn(xc):
        return m7.draw(proj, xc, S, rc["seed_iter"]).mean(0).numpy().astype(float)

    s_n = m7.draw(proj, X, S, rc["seed_none"])
    mean_none = s_n.mean(0).numpy().astype(float)
    it = m7.iterate_template(X, mean_none, template_fn, mean_fn, SIG, tol=rc["tol"], max_iter=rc["max_iter"])
    mean_orc = mean_fn(X - template_fn(TH))
    # mixture with the template of the last iteration (theta_ref(n_iter - 1))
    th_prev = it["history"][it["n_iter"] - 1, np.arange(len(X))]
    xc = X - template_fn(th_prev)
    s_c = m7.draw(proj, xc, S, rc["seed_iter"] + 1)
    th_t = torch.as_tensor(TH, dtype=torch.float32)
    lp_cc, lp_nc, lp_cn, lp_nn = m7.logp(proj, s_c, xc), m7.logp(proj, s_c, X), m7.logp(proj, s_n, xc), m7.logp(proj, s_n, X)
    lp_c_t, lp_n_t = m7.logp(proj, th_t[None], xc)[0], m7.logp(proj, th_t[None], X)[0]
    _, f_mix = m7.mixture_remedy(0.5, s_c, s_n, lp_cc, lp_nc, lp_cn, lp_nn, lp_c_t, lp_n_t)
    f_mix = f_mix.numpy()
    rows = []
    for half, cls in ((0, "D1"), (1, "A1m")):
        for j, b in enumerate(blocks):
            r = U.loc[b["u"]]
            sl = slice((half * nb + j) * R, (half * nb + j + 1) * R)
            d = pd.DataFrame(dict(cls=cls, profile=r.profile, strength=float(r.strength), cls_D=r.cls_D, D_theta0=float(r.D_theta0), D_loc=b["D_loc"],
                                  field=field, N=N, summary=summary, theta0_idx=b["t"], rep=np.arange(R), n_iter=it["n_iter"][sl], converged=it["converged"][sl],
                                  c68_mix=(f_mix[sl] <= 0.68).astype(float), c95_mix=(f_mix[sl] <= 0.95).astype(float)))
            for name, m in [("none", mean_none), ("onestep", it["history"][1]), ("iter", it["theta"]), ("oracle", mean_orc)] + \
                           [(f"t{k}", it["history"][k]) for k in range(rc["max_iter"] + 1)]:
                e = (m[sl] - TH[sl]) / SIG[sl]
                d[f"e_{name}_lnA"], d[f"e_{name}_n"] = e[:, 0], e[:, 1]
            d["sigma_lnA"], d["sigma_n"], d["theta_lnA"], d["theta_n"] = SIG[sl, 0], SIG[sl, 1], TH[sl, 0], TH[sl, 1]
            rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    OUTD.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUTD / f"{field}_{N}_{summary}.parquet")
    nd = out[out.cls == "D1"]
    return (f"{field} N={N} {summary}: {len(U)} units, {len(nd)} D1 obs, iterations {np.bincount(nd.n_iter, minlength=6)[1:].tolist()}, "
            f"not converged D1 {int((~nd.converged).sum())} / A1 {int((~out[out.cls == 'A1m'].converged).sum())}, {time.time() - t0:.0f} s")


def gnorm(df, name, g):
    m = df.groupby(g)[[f"e_{name}_lnA", f"e_{name}_n"]].mean()
    return pd.Series(np.linalg.norm(m.to_numpy(), axis=1), index=m.index)


def summary():
    c1, c2 = B.configs()
    lo, hi = np.array(c1["prior"]["lo"], float), np.array(c1["prior"]["hi"], float)
    o = pd.concat([pd.read_parquet(p) for p in sorted(OUTD.glob("*.parquet"))], ignore_index=True)
    o["cell"] = o.field + ":" + o.N.astype(str) + ":" + o.summary
    g = ["cell", "profile", "strength", "theta0_idx"]
    d1, a1 = o[o.cls == "D1"], o[o.cls == "A1m"]
    G = pd.DataFrame({n: gnorm(d1, n, g) for n in ["none", "onestep", "iter", "oracle"] + [f"t{k}" for k in range(6)]})
    first = d1.groupby(g).first()
    for c in ("cls_D", "D_theta0", "D_loc", "field", "N", "summary", "sigma_lnA", "sigma_n"):
        G[c] = first[c]
    G["n_iter_mean"], G["not_conv"], G["n_obs"] = d1.groupby(g).n_iter.mean(), d1.groupby(g).converged.apply(lambda s: int((~s).sum())), d1.groupby(g).size()
    tdag = d1.groupby(g)[["e_none_lnA", "e_none_n"]].mean().to_numpy() * G[["sigma_lnA", "sigma_n"]].to_numpy() + d1.groupby(g)[["theta_lnA", "theta_n"]].mean().to_numpy()
    sig = G[["sigma_lnA", "sigma_n"]].to_numpy()
    G["inc3"] = np.all((tdag - 3 * sig >= lo) & (tdag + 3 * sig <= hi), axis=1)
    G = G.reset_index()
    # cell-matched floor: matched A1 (`none`) bias norm, median over theta0 per cell (A1 blocks are identical across units: take one)
    a1u = a1.drop_duplicates(["cell", "theta0_idx", "rep"])
    fl = gnorm(a1u, "none", ["cell", "theta0_idx"]).groupby(level="cell").median()
    G["floor"] = G.cell.map(fl)
    n_excl = int((~G.inc3).sum())
    P = G[G.inc3 & (G.none >= 0.5)].copy()
    P["stratum"] = [next(s for a, b, s in STRATA if a <= v < b) for v in P.none]
    # mixture coverage per pair (D1 group with its matched A1 copy), groups included at 3 sigma (all strata, as the registered mixture row)
    inc = G[G.inc3][g]
    mix = o.merge(inc, on=g)
    rows = []
    keys = [("all", "all", "all", "all")] + sorted({(r.cls_D, "all", "all", "all") for r in P.itertuples()}) + \
           sorted({(r.cls_D, r.profile, r.summary, r.field) for r in G[G.inc3].itertuples()})
    for cD, p, s_, f in keys:
        sel = lambda df: df[((df.cls_D == cD) | (cD == "all")) & ((df.profile == p) | (p == "all")) & ((df.summary == s_) | (s_ == "all")) & ((df.field == f) | (f == "all"))]
        q, mq = sel(P), sel(mix)
        mcov = np.nan
        if len(mq):
            cd, ca = mq[mq.cls == "D1"], mq[mq.cls == "A1m"]
            mcov = max(abs(pi * cd[f"c{lv}_mix"].mean() + (1 - pi) * ca[f"c{lv}_mix"].mean() - lv / 100) for pi in PIS for lv in (68, 95))
        for st in [s for _, _, s in STRATA] + ["all"]:
            qq = q[(q.stratum == st) | (st == "all")]
            if not len(qq) and st != "all":
                continue
            med = lambda c: float(qq[c].median()) if len(qq) else np.nan
            rows.append(dict(label="dev", table="residual", cls_D=cD, profile=p, summary=s_, field=f, stratum=st, n_groups=len(qq),
                             D_theta0_median=med("D_theta0"), D_loc_min=float(qq.D_loc.min()) if len(qq) else np.nan, D_loc_max=float(qq.D_loc.max()) if len(qq) else np.nan,
                             bias_none=med("none"), residual_onestep=med("onestep"), residual_iter=med("iter"), residual_oracle=med("oracle"), cell_floor=med("floor"),
                             onestep_minus_floor=med("onestep") - med("floor"), iter_minus_floor=med("iter") - med("floor"), oracle_minus_floor=med("oracle") - med("floor"),
                             n_obs=int(qq.n_obs.sum()), n_iter_mean=float((qq.n_iter_mean * qq.n_obs).sum() / qq.n_obs.sum()) if len(qq) else np.nan,
                             not_converged=int(qq.not_conv.sum()), mix_max_abs_cov_err=mcov if st == "all" else np.nan,
                             mix_n_pairs=int((mq.cls == "D1").sum()) if st == "all" else np.nan))
    res = pd.DataFrame(rows)
    # contraction: per t, median group-mean error norm and median D^t x bias (D at the group's theta0)
    crow = []
    for (cD, p, s_, f), q in P.groupby(["cls_D", "profile", "summary", "field"]):
        for k in range(6):
            crow.append(dict(label="dev", table="contraction", cls_D=cD, profile=p, summary=s_, field=f, stratum="all", t=k, n_groups=len(q),
                             median_error_t=float(q[f"t{k}"].median()), median_Dt_x_bias=float((q.D_loc ** k * q.none).median()), cell_floor=float(q.floor.median())))
    con = pd.DataFrame(crow)
    allrows = pd.concat([res, con], ignore_index=True)
    allrows.to_csv(SUMD / "m7b_s2c_iter_dev.csv", index=False)
    # figure: measured (solid) vs D^t x bias (dashed), per high-D cell; low-D cells pooled in a second panel
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, cD in zip(axs, ("high", "low")):
        cc = con[con.cls_D == cD]
        for i, ((p, s_, f), q) in enumerate(cc.groupby(["profile", "summary", "field"])):
            col = plt.cm.tab10(i % 10)
            ax.plot(q.t, q.median_error_t, "-o", color=col, ms=3, label=f"{p} {s_}/{f[0]}")
            ax.plot(q.t, np.maximum(q.median_Dt_x_bias, 1e-4), "--", color=col, lw=1)
            ax.axhline(q.cell_floor.iloc[0], color=col, lw=0.6, ls=":")
        ax.set_yscale("log"); ax.set_xlabel("iteration t (template corrections)"); ax.set_title(f"dev, D(0, 2) {'>= 0.1' if cD == 'high' else '<= 0.03'}")
        ax.legend(fontsize=6, ncol=2)
    axs[0].set_ylabel("median group-mean error norm (sigma)\nsolid: measured; dashed: D^t x bias; dotted: cell floor")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "m7b_s2c_contraction.png", dpi=150)
    # console report
    pd.set_option("display.width", 300, "display.max_rows", 400, "display.max_columns", 40)
    print(f"groups excluded at 3 sigma: {n_excl} of {len(G)}; population (inc3, bias >= 0.5): {len(P)} groups")
    print("iterations, D1 obs:", np.bincount(d1.n_iter, minlength=6)[1:].tolist(), "not converged D1:", int((~d1.converged).sum()), "of", len(d1),
          "| A1:", np.bincount(a1.n_iter, minlength=6)[1:].tolist(), "not converged A1:", int((~a1.converged).sum()), "of", len(a1))
    num = allrows.select_dtypes("number")
    print("NaN: per-observation errors", int(o.filter(like="e_").isna().sum().sum()), "| group residuals", int(G[["onestep", "iter", "oracle"]].isna().sum().sum()))
    cols = ["cls_D", "profile", "summary", "field", "stratum", "n_groups", "D_loc_min", "D_loc_max", "bias_none", "residual_onestep", "residual_iter", "residual_oracle",
            "cell_floor", "n_iter_mean", "not_converged", "mix_max_abs_cov_err"]
    print(res[cols].round(3).to_string(index=False))
    print(con.drop(columns=["label", "table", "stratum"]).round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not a.summary:
        c1, _ = B.configs()
        jobs = [(f, N, s, a.force) for N in sorted(c1["areas"], reverse=True) for f in c1["fields"] for s in B.SUMMARIES]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=a.processes) as ex:
            for msg in ex.map(run, jobs):
                print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)
        print(f"wall {time.time() - t0:.0f} s")
    summary()


if __name__ == "__main__":
    main()
