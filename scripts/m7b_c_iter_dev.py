"""M7b (c): iterated template on the M7 DEVELOPMENT cells (dev only; existing profiles S1-S4, T1; CLAUDE.md sec. 3l).

theta_ref(0) = the uncorrected posterior mean (the saved Part A `none` mean of each D1 observation); theta_ref(t+1) = posterior mean of
q(theta | x - Delta_5(theta_ref(t))); stop when max_j |change_j| / sigma_j < 0.1 or after 5 corrections (msbi.m7.iterate_template).
sigma = the M7 unit (saved Part A sigma). The D1 observations are rebuilt exactly as run_m7_dev.build_observations does; the template
of every iteration uses the Part A seed tag of the observation's group (5000 + 10 gid, ref = post), so iteration 1 is the registered
one-step template and later iterations differ only through theta_ref (common random numbers); the posterior means use one fixed
layout and seed (seed 417 + batch start) at every iteration. Writes per-observation results to results/m7b/iter_<cell>.parquet and the
summary results/summary/m7b_c_iter_dev.csv (residual post / true from Part A, iterated from here; population as the verdict row:
D1 groups included at 3 sigma with uncorrected bias >= 0.5 sigma; strata [0.5, 1), 1-2, 2-5, >= 5 sigma).

    python scripts/m7b_c_iter_dev.py [--processes 4]       (then --summary only to rebuild the CSV)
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
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))
from msbi import io, m7, simulate  # noqa: E402

OUTD = ROOT / "results" / "m7b"
LABEL = "dev"
SEED_ITER = 417
STRATA = [(0.5, 1, "<1 (from 0.5)"), (1, 2, "1-2"), (2, 5, "2-5"), (5, np.inf, ">=5")]


def meta_only(RD, cfg, field, N, summary, th0):
    """run_m7_dev.build_observations' meta (row order and group keys) without simulating."""
    orig = m7.summaries_at
    m7.summaries_at = lambda f, n, c, thetas, *a, **k: np.zeros((len(thetas), 1))
    try:
        meta, theta, _ = RD.build_observations(cfg, field, N, summary, th0, np.random.default_rng([cfg["seed"], N, 1]))
    finally:
        m7.summaries_at = orig
    return meta, theta


def run_cell(args):
    cfg, field, N, summary = args
    torch.set_num_threads(2)
    import run_m7_dev as RD
    t0 = time.time()
    cc = {k: v for k, v in cfg.items() if k not in ("fields", "areas", "summary_names", "processes", "threads_per_process")} | {"field": field, "N": N, "summary": summary}
    part_a = io.load_run(ROOT / "results" / cfg["experiment"] / io.run_id(cfg["experiment"], cc, cfg["seed"])).table
    th0 = np.random.default_rng(cfg["theta0_seed"]).uniform(cfg["theta0_box"]["lo"], cfg["theta0_box"]["hi"], (cfg["n_theta0"], 2))
    meta, theta = meta_only(RD, cfg, field, N, summary, th0)
    none = part_a[part_a.remedy == "none"].reset_index(drop=True)
    for c in ("cls", "theta0_idx", "rep"):
        assert (none[c].astype(str).to_numpy() == meta[c].astype(str).to_numpy()).all(), c
    gid, gids = 0, {}
    for key, idx in meta.groupby(["cls", "theta0_idx", "profile", "amp"], dropna=False).indices.items():
        if key[0] == "D2":
            continue
        gid += 1
        gids[key] = (gid, idx)
    spec = simulate.make_spec(N, cfg)
    groups = [(k, g, idx) for k, (g, idx) in gids.items() if k[0] == "D1"]
    order = np.concatenate([idx for _, _, idx in groups])
    xs = []
    for (cls, t, p, m), g, idx in groups:                                          # D1 observations, as build_observations makes them
        xs.append(m7.summaries_at(field, N, cfg, np.tile(th0[t], (cfg["n_real"], 1)), 1000 + t, summary, p, m, spec=spec))
    x = np.concatenate(xs)
    sig = none[["sigma_lnA", "sigma_n"]].to_numpy()[order]
    start = none[["mean_lnA", "mean_n"]].to_numpy()[order]
    th_true = theta[order]
    base = RD.load_ensemble(cfg["base_npe_experiment"], field, N, summary, cfg["prior"]["lo"], cfg["prior"]["hi"])
    base = m7.BoxEnsemble(base, cfg["prior"]["lo"], cfg["prior"]["hi"])
    bounds = np.cumsum([0] + [len(idx) for _, _, idx in groups])

    def template_fn(th_ref):
        out = []
        for j, ((cls, t, p, m), g, idx) in enumerate(groups):
            cum, _ = m7.paired_template(field, N, cfg, th_ref[bounds[j]:bounds[j + 1]], 5000 + 10 * g, summary, p, m, 5, None)
            out.append(cum[:, 4, :])
        return np.concatenate(out)

    def mean_fn(xc):
        return m7.draw(base, xc, cfg["S"], SEED_ITER).mean(0).numpy().astype(float)

    r = m7.iterate_template(x, start, template_fn, mean_fn, sig, tol=0.1, max_iter=5)
    res = meta.iloc[order].reset_index(drop=True)[["cls", "theta0_idx", "profile", "amp", "rep"]].copy()
    res["field"], res["N"], res["summary"] = field, N, summary
    res["theta_lnA"], res["theta_n"], res["sigma_lnA"], res["sigma_n"] = th_true[:, 0], th_true[:, 1], sig[:, 0], sig[:, 1]
    err = (r["theta"] - th_true) / sig
    err1 = (r["history"][1] - th_true) / sig
    res["err_iter_lnA"], res["err_iter_n"], res["err_iter1_lnA"], res["err_iter1_n"] = err[:, 0], err[:, 1], err1[:, 0], err1[:, 1]
    res["n_iter"], res["converged"] = r["n_iter"], r["converged"]
    OUTD.mkdir(parents=True, exist_ok=True)
    res.to_parquet(OUTD / f"iter_{field}_{N}_{summary}.parquet")
    return f"{field} N={N} {summary}: {len(res)} D1 obs, iterations {np.bincount(r['n_iter'], minlength=6)[1:].tolist()}, not converged {int((~r['converged']).sum())}, {time.time() - t0:.0f} s"


def summary():
    import make_m7_summary as M
    M.EXP = "m7dev"
    t, _ = M.load()
    t = M.add_inclusion(t)
    it = pd.concat([pd.read_parquet(p) for p in sorted(OUTD.glob("iter_*.parquet"))], ignore_index=True)
    it["cell"] = it.field + ":" + it.N.astype(str) + ":" + it.summary
    d1 = t[(t.cls == "D1") & t.inc3]
    g = ["cell", "theta0_idx", "profile", "amp"]
    gb = d1[d1.variant == "none"].groupby(g)[["err_lnA", "err_n"]].mean()
    gp = d1[d1.variant == "corr_K5_post"].groupby(g)[["err_lnA", "err_n"]].mean().reindex(gb.index)
    gt = d1[d1.variant == "corr_K5_true"].groupby(g)[["err_lnA", "err_n"]].mean().reindex(gb.index)
    for c in ("profile",):
        it[c] = it[c].astype(str)
    gi = it.groupby(g)[["err_iter_lnA", "err_iter_n"]].mean().reindex(gb.index)
    g1 = it.groupby(g)[["err_iter1_lnA", "err_iter1_n"]].mean().reindex(gb.index)
    ni = it.groupby(g).agg(n_iter_mean=("n_iter", "mean"), n_iter_max=("n_iter", "max"), not_conv=("converged", lambda s: int((~s).sum())), n_obs=("n_iter", "size")).reindex(gb.index)
    G = pd.DataFrame(dict(none=np.linalg.norm(gb, axis=1), post=np.linalg.norm(gp, axis=1), true=np.linalg.norm(gt, axis=1),
                          iter=np.linalg.norm(gi.to_numpy(), axis=1), iter1=np.linalg.norm(g1.to_numpy(), axis=1)), index=gb.index).join(ni).reset_index()
    G = G[G.none >= 0.5].copy()
    G["stratum"] = [next(s for lo, hi, s in STRATA if lo <= v < hi) for v in G.none]
    G["field"], G["N"], G["summary"] = zip(*G.cell.str.split(":"))
    a1 = t[(t.cls == "A1m") & (t.remedy == "none")].groupby(["cell", "theta0_idx"])[["err_lnA", "err_n"]].mean()
    floor = float(np.median(np.linalg.norm(a1, axis=1)))
    # per-observation agreement of iteration 1 with Part A's one-step (post) template (posterior Monte Carlo noise only)
    pa = d1[d1.variant == "corr_K5_post"].set_index(["cell", "theta0_idx", "profile", "amp", "rep"])[["err_lnA", "err_n"]]
    i1 = it.set_index(["cell", "theta0_idx", "profile", "amp", "rep"])[["err_iter1_lnA", "err_iter1_n"]].reindex(pa.index)
    agree = np.abs(i1.to_numpy() - pa.to_numpy())
    rows = []
    keys = [("all", None, None, None)] + [(p, None, None, None) for p in m7.PROFILES_D1] + \
           [(p, s_, f, None) for p in m7.PROFILES_D1 for s_ in ("ps", "l1") for f in ("gaussian", "lognormal")]
    for p, s_, f, _ in keys:
        for st in [s for _, _, s in STRATA] + ["all"]:
            q = G[((G.profile == p) | (p == "all")) & ((G.summary == s_) | (s_ is None)) & ((G.field == f) | (f is None)) & ((G.stratum == st) | (st == "all"))]
            rows.append(dict(label=LABEL, profile=p, summary=s_ or "all", field=f or "all", stratum=st, n_groups=len(q),
                             residual_post=q.post.median() if len(q) else np.nan, residual_true=q.true.median() if len(q) else np.nan,
                             residual_iter=q["iter"].median() if len(q) else np.nan, residual_iter1=q.iter1.median() if len(q) else np.nan,
                             iter_minus_post=(q["iter"].median() - q.post.median()) if len(q) else np.nan, floor=floor,
                             n_obs=int(q.n_obs.sum()) if len(q) else 0, n_iter_mean=float((q.n_iter_mean * q.n_obs).sum() / q.n_obs.sum()) if len(q) else np.nan,
                             n_iter_max=int(q.n_iter_max.max()) if len(q) else 0, not_converged=int(q.not_conv.sum()) if len(q) else 0))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "summary" / "m7b_c_iter_dev.csv", index=False)
    inc_obs = it.merge(G[g], on=g)
    print(f"floor {floor:.3f}; population {len(G)} groups (dev verdict population: 537)")
    print(f"iteration 1 vs Part A post (per observation, sigma units): median |diff| {np.nanmedian(agree):.4f}, 99th pct {np.nanpercentile(agree, 99):.4f}, max {np.nanmax(agree):.4f}")
    print("iterations (all D1 obs):", np.bincount(it.n_iter, minlength=6)[1:].tolist(), "not converged:", int((~it.converged).sum()), "of", len(it))
    print("iterations (verdict population):", np.bincount(inc_obs.n_iter, minlength=6)[1:].tolist(), "not converged:", int((~inc_obs.converged).sum()), "of", len(inc_obs))
    print("NaN: iterated residual", int(G["iter"].isna().sum()), "| per-observation err_iter", int(it[["err_iter_lnA", "err_iter_n"]].isna().sum().sum()))
    pd.set_option("display.width", 250, "display.max_rows", 400)
    print(out[(out.n_groups > 0) & (out.field == "all")].drop(columns="label").round(3).to_string(index=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if not a.summary:
        cfg = yaml.safe_load((ROOT / "configs" / "m7_dev.yaml").read_text())
        jobs = [(cfg, f, N, s) for f in cfg["fields"] for N in cfg["areas"] for s in cfg["summary_names"]]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=a.processes) as ex:
            for msg in ex.map(run_cell, jobs):
                print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)
    summary()


if __name__ == "__main__":
    main()
