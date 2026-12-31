"""M7b stage 3 (b): Pt only (dev), iterated template with up to 20 corrections (stop rule 0.1 sigma as in stage 2).

Same units, observations, sigma, template seed tags and posterior seed as stage 2 (c) (scripts/m7b_s2c_iter_dev.py): the group ids are
counted over the full stage-2 unit list, so each Pt group keeps its stage-2 template tag (8000 + gid); the start theta_ref(0) is the saved
stage-2 `none` mean of each observation (not re-drawn), and the oracle is the saved stage-2 oracle. D1 observations only (no A1 copies,
no mixture). The posterior-mean draws use the same seed (617) on a smaller array, so their Monte Carlo draws differ from stage 2's
(sbi samples per batch): iterations 1-5 agree with stage 2 to posterior Monte Carlo noise, which is reported. Template blocks are only
recomputed when a row's theta_ref changed (a block with frozen rows gives the identical template: same tag, same rows).
Writes results/m7b/s3b/<cell>.parquet and results/summary/m7b_s3b_pt_T20.csv (label dev).

    python scripts/m7b_s3b_pt_T20.py [--processes 4]  (--summary only)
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
import m7b_s2c_iter_dev as C  # noqa: E402

OUTD = ROOT / "results" / "m7b" / "s3b"
T_MAX = 20


def run(args):
    field, N, summary = args
    torch.set_num_threads(2)
    import run_m7_dev as RD
    c1, c2 = B.configs()
    rc = c2["remedy"]
    t0 = time.time()
    U = C.units()
    U = U[(U.field == field) & (U.N == N) & (U.summary == summary)].reset_index(drop=True)
    s2 = pd.read_parquet(C.OUTD / f"{field}_{N}_{summary}.parquet")
    s2 = s2[s2.cls == "D1"]
    spec = simulate.make_spec(N, c1)
    cref = B.c_ref_for(c1, c2, field, N)
    proj = m7.BoxEnsemble(RD.load_ensemble(c1["base_npe_experiment"], field, N, summary, c1["prior"]["lo"], c1["prior"]["hi"]), c1["prior"]["lo"], c1["prior"]["hi"])
    ths = dict(B.thetas(c1, c2)[1:])
    R = c2["bias"]["n_real"]
    blocks, gid = [], 0
    for t, th in ths.items():                                  # gid counted exactly as in stage 2 (all units of the job)
        for u, r in U.iterrows():
            gid += 1
            if r.profile != "Pt":
                continue
            q = s2[(s2.profile == "Pt") & (s2.strength == r.strength) & (s2.theta0_idx == t)].sort_values("rep")
            assert len(q) == R
            xd = m7b.summaries_all(field, N, c1, np.tile(th, (R, 1)), c2["bias"]["tag_theta0"] + t, "Pt", float(r.strength), spec=spec, c_ref=cref, names=(summary,))[summary]
            blocks.append(dict(r=r, t=t, gid=gid, xd=xd, q=q))
    if not blocks:
        return f"{field} N={N} {summary}: no Pt unit"
    X = np.concatenate([b["xd"] for b in blocks])
    Q = pd.concat([b["q"] for b in blocks], ignore_index=True)
    SIG, TH = Q[["sigma_lnA", "sigma_n"]].to_numpy(), Q[["theta_lnA", "theta_n"]].to_numpy()
    start = TH + Q[["e_none_lnA", "e_none_n"]].to_numpy() * SIG
    cache = {}

    def template_fn(th_ref):
        out = np.empty_like(X)
        for j, b in enumerate(blocks):
            sl = slice(j * R, (j + 1) * R)
            key = j
            if key in cache and np.array_equal(cache[key][0], th_ref[sl]):
                out[sl] = cache[key][1]
                continue
            out[sl] = m7b.paired_template_all(field, N, c1, th_ref[sl], rc["tag_template"] + b["gid"], "Pt", float(b["r"].strength), rc["K"],
                                              spec=spec, c_ref=cref, names=(summary,))[summary]
            cache[key] = (th_ref[sl].copy(), out[sl].copy())
        return out

    def mean_fn(xc):
        return m7.draw(proj, xc, c1["S"], rc["seed_iter"]).mean(0).numpy().astype(float)

    it = m7.iterate_template(X, start, template_fn, mean_fn, SIG, tol=rc["tol"], max_iter=T_MAX)
    out = Q[["profile", "strength", "cls_D", "D_theta0", "D_loc", "field", "N", "summary", "theta0_idx", "rep", "sigma_lnA", "sigma_n", "theta_lnA", "theta_n",
             "e_none_lnA", "e_none_n", "e_oracle_lnA", "e_oracle_n", "e_iter_lnA", "e_iter_n", "n_iter", "converged"]].rename(
        columns={"e_iter_lnA": "e_iter5_lnA", "e_iter_n": "e_iter5_n", "n_iter": "n_iter5", "converged": "converged5"})
    e = (it["theta"] - TH) / SIG
    out["e_iter20_lnA"], out["e_iter20_n"], out["n_iter20"], out["converged20"] = e[:, 0], e[:, 1], it["n_iter"], it["converged"]
    for k in range(T_MAX + 1):
        ek = (it["history"][k] - TH) / SIG
        out[f"e_t{k}_lnA"], out[f"e_t{k}_n"] = ek[:, 0], ek[:, 1]
    OUTD.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUTD / f"{field}_{N}_{summary}.parquet")
    return f"{field} N={N} {summary}: {len(out)} Pt obs, not converged at 20: {int((~it['converged']).sum())}, {time.time() - t0:.0f} s"


def summary():
    o = pd.concat([pd.read_parquet(p) for p in sorted(OUTD.glob("*.parquet"))], ignore_index=True)
    o["cell"] = o.field + ":" + o.N.astype(str) + ":" + o.summary
    g = ["cell", "strength", "theta0_idx"]
    byth = pd.read_csv(C.SUMD / "m7b_s2b_D_dev_by_theta.csv")
    dmax = byth[byth.theta_idx >= 0].groupby(["profile", "strength", "summary", "field", "N"]).D.max()
    G = pd.DataFrame({n: C.gnorm(o, n, g) for n in ["none", "oracle", "iter5", "iter20"] + [f"t{k}" for k in range(T_MAX + 1)]})
    f = o.groupby(g).first()
    for c in ("field", "N", "summary", "D_loc", "sigma_lnA", "sigma_n"):
        G[c] = f[c]
    G["n_iter20_mean"], G["not_conv20"], G["not_conv5"] = o.groupby(g).n_iter20.mean(), o.groupby(g).converged20.apply(lambda s: int((~s).sum())), o.groupby(g).converged5.apply(lambda s: int((~s).sum()))
    G = G.reset_index()
    G["D_max"] = [dmax[("Pt", r.strength, r.summary, r.field, r.N)] for r in G.itertuples()]
    s2 = pd.read_csv(C.SUMD / "m7b_s3a_units.csv") if (C.SUMD / "m7b_s3a_units.csv").exists() else None
    # inclusion and cell floor as stage 2
    c1, _ = B.configs()
    lo, hi = np.array(c1["prior"]["lo"], float), np.array(c1["prior"]["hi"], float)
    tdag = o.groupby(g)[["e_none_lnA", "e_none_n"]].mean().to_numpy() * G[["sigma_lnA", "sigma_n"]].to_numpy() + o.groupby(g)[["theta_lnA", "theta_n"]].mean().to_numpy()
    sig = G[["sigma_lnA", "sigma_n"]].to_numpy()
    G["inc3"] = np.all((tdag - 3 * sig >= lo) & (tdag + 3 * sig <= hi), axis=1)
    s2o = pd.concat([pd.read_parquet(p) for p in sorted(C.OUTD.glob("*.parquet"))], ignore_index=True)
    s2o["cell"] = s2o.field + ":" + s2o.N.astype(str) + ":" + s2o.summary
    a1u = s2o[s2o.cls == "A1m"].drop_duplicates(["cell", "theta0_idx", "rep"])
    G["floor"] = G.cell.map(C.gnorm(a1u, "none", ["cell", "theta0_idx"]).groupby(level="cell").median())
    P = G[G.inc3 & (G.none >= 0.5)].copy()
    # agreement of t <= 5 with stage 2 (posterior Monte Carlo only): per observation, sigma units
    agree = np.abs(o[["e_t5_lnA", "e_t5_n"]].to_numpy() - o[["e_iter5_lnA", "e_iter5_n"]].to_numpy())
    rows = []
    for (cell, st), q in list(P.groupby(["cell", "strength"])) + [(("all", "all"), P)]:
        fl = float(q.floor.median())
        pred20 = float((q.D_max ** 20 * q.none).median())
        rows.append(dict(label="dev", profile="Pt", cell=cell, strength=st, n_groups=len(q), D_max=float(q.D_max.median()), bias_none=float(q.none.median()),
                         residual_iter5=float(q.iter5.median()), residual_iter20=float(q.iter20.median()), residual_oracle=float(q.oracle.median()), cell_floor=fl,
                         iter20_minus_oracle=float(q.iter20.median() - q.oracle.median()), iter20_minus_floor=float(q.iter20.median() - fl),
                         iter20_le_floor_plus_005=bool(q.iter20.median() <= fl + 0.05), P20_median=pred20, P20_le_01=bool(pred20 <= 0.1),
                         n_iter20_mean=float(q.n_iter20_mean.mean()), not_converged20=int(q.not_conv20.sum()), not_converged5=int(q.not_conv5.sum()), n_obs=int(len(q) * 40)))
    out = pd.DataFrame(rows)
    out.to_csv(C.SUMD / "m7b_s3b_pt_T20.csv", index=False)
    pd.set_option("display.width", 300, "display.max_rows", 100)
    print(f"Pt groups: {len(G)}, excluded at 3 sigma {int((~G.inc3).sum())}, population {len(P)}")
    print("iteration counts (all Pt obs, 1..20):", np.bincount(o.n_iter20, minlength=T_MAX + 1)[1:].tolist())
    print(f"not converged at 20: {int((~o.converged20).sum())} of {len(o)} (at 5 in stage 2: {int((~o.converged5).sum())})")
    print(f"t = 5 vs stage 2 iterated (per obs, sigma): median {np.median(agree):.3f}, 99th pct {np.percentile(agree, 99):.3f}, max {agree.max():.3f}")
    print("NaN: per-obs", int(o.filter(like="e_").isna().sum().sum()), "| group residuals", int(G[["iter20", "oracle"]].isna().sum().sum()))
    print(out.drop(columns=["label", "profile"]).round(3).to_string(index=False))
    # per-iteration median for the figure-free check
    print("median group error by t (population):", [round(float(P[f't{k}'].median()), 3) for k in range(T_MAX + 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if not a.summary:
        c1, _ = B.configs()
        jobs = [(f, N, s) for N in sorted(c1["areas"], reverse=True) for f in c1["fields"] for s in B.SUMMARIES]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=a.processes) as ex:
            for msg in ex.map(run, jobs):
                print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)
        print(f"wall {time.time() - t0:.0f} s")
    summary()


if __name__ == "__main__":
    main()
