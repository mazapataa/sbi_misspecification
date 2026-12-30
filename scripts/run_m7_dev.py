"""M7 Part A: remedy comparison on the development fields (CLAUDE.md sec. 3k). One run per (field, N, summary) cell.

Usage: python scripts/run_m7_dev.py configs/m7_dev.yaml [--processes 4] [--only lognormal:64:ps] [--smoke] [--force]
Writes results/m7dev/<id>/results.parquet: one row per observation x remedy variant (none, widen, template-corrected with K, theta_ref, template).
--smoke: tiny sizes and the base ensemble standing in for the widened one (code check only; writes to results/m7dev_smoke).
Never reads the sealed held-out files.
"""
import os
import sys

_threads = "2"
for i, a in enumerate(sys.argv):
    if a == "--threads" and i + 1 < len(sys.argv):
        _threads = sys.argv[i + 1]
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = _threads

import argparse
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from msbi import io, m7, npe, simulate

ROOT = Path(__file__).resolve().parents[1]


def load_ensemble(experiment, field, N, summary, lo, hi, fallback=None):
    prior = npe.box_prior(lo, hi)
    mem = [d for d in io.list_runs(ROOT / "results", experiment) if (lambda c: (c["field"], c["N"], c["summary"]) == (field, N, summary))(io.load_run(d).config)]
    if len(mem) != 3 and fallback is not None:
        return fallback
    if not mem:
        if fallback is None:
            raise FileNotFoundError(f"no NPEs for {experiment} {field} {N} {summary}")
        return fallback
    assert len(mem) == 3, (experiment, field, N, summary, len(mem))
    return npe.EnsemblePosterior([npe.load_posterior(d, prior) for d in sorted(mem)])


def build_observations(cfg, field, N, summary, th0, rng):
    """Observation sets of CLAUDE.md sec. 3k. Returns meta DataFrame, theta (n, 2), x (n, d) (log summary)."""
    nr, spec = cfg["n_real"], simulate.make_spec(N, cfg)
    metas, ths, xs = [], [], []

    def add(cls, t0, prof, amp, rep, theta, x):
        metas.append(pd.DataFrame(dict(cls=cls, theta0_idx=t0, profile=prof, amp=amp, rep=rep)))
        ths.append(theta)
        xs.append(x)

    for t, th in enumerate(th0):
        theta = np.tile(th, (nr, 1))
        add("A1m", t, "", np.nan, np.arange(nr), theta, m7.summaries_at(field, N, cfg, theta, 1000 + t, summary, spec=spec))
        for p in cfg["profiles"] + ["O1"]:
            for m in cfg["amplitudes"]:
                add("O1" if p == "O1" else "D1", t, p, m, np.arange(nr), theta, m7.summaries_at(field, N, cfg, theta, 1000 + t, summary, p, m, spec=spec))
    lo, hi = np.array(cfg["prior"]["lo"]), np.array(cfg["prior"]["hi"])
    thp = rng.uniform(lo, hi, (cfg["n_a1_prior"], 2))
    add("A1p", -1, "", np.nan, np.arange(len(thp)), thp, m7.summaries_at(field, N, cfg, thp, 2000, summary, spec=spec))
    for j, tr in enumerate(cfg["d2_truths"]):
        theta = np.tile(tr, (cfg["n_d2_real"], 1))
        add("D2", j, "", np.nan, np.arange(cfg["n_d2_real"]), theta, m7.summaries_at(field, N, cfg, theta, 3000 + j, summary, spec=spec))
    return pd.concat(metas, ignore_index=True), np.concatenate(ths), np.concatenate(xs)


def run_one(args):
    cfg, field, N, summary, force, smoke = args
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    exp = cfg["experiment"] + ("_smoke" if smoke else "")
    cc = {k: v for k, v in cfg.items() if k not in ("fields", "areas", "summary_names", "processes", "threads_per_process")} | {"field": field, "N": N, "summary": summary}
    d = ROOT / "results" / exp / io.run_id(exp, cc, cfg["seed"])
    if io.is_done(d) and not force:
        return f"cached {field} N={N} {summary}"
    t0 = time.time()
    lines = []
    base = load_ensemble(cfg["base_npe_experiment"], field, N, summary, cfg["prior"]["lo"], cfg["prior"]["hi"])
    wide = load_ensemble(cfg["wide_npe_experiment"], field, N, summary, cfg["prior_wide"]["lo"], cfg["prior_wide"]["hi"], fallback=base if smoke else None)
    lo_b, hi_b, lo_w, hi_w = cfg["prior"]["lo"], cfg["prior"]["hi"], cfg["prior_wide"]["lo"], cfg["prior_wide"]["hi"]
    base_raw = m7.BoxEnsemble(base, lo_b, hi_b, project=False)           # sigma from the flow's raw samples (finite also when the mass is outside the box)
    base, wide = m7.BoxEnsemble(base, lo_b, hi_b), m7.BoxEnsemble(wide, lo_w, hi_w)
    th0 = np.random.default_rng(cfg["theta0_seed"]).uniform(cfg["theta0_box"]["lo"], cfg["theta0_box"]["hi"], (cfg["n_theta0"], 2))
    spec = simulate.make_spec(N, cfg)
    S, sd0 = cfg["S"], 17
    meta, theta, x = build_observations(cfg, field, N, summary, th0, np.random.default_rng([cfg["seed"], N, 1]))
    lines.append(f"observations {len(meta)} ({time.time() - t0:.0f} s)")
    # sigma: unchanged posterior s.d. at the mean base-simulator log summary at each distinct theta_true
    ut, inv = np.unique(np.round(theta, 9), axis=0, return_inverse=True)
    xm = m7.summaries_at(field, N, cfg, np.repeat(ut, cfg["n_sigma_maps"], axis=0), 4000, summary, spec=spec).reshape(len(ut), cfg["n_sigma_maps"], -1).mean(1)
    sig = m7.posterior_sd(base_raw, xm, 2000, sd0)[inv.ravel()]
    # none and widen on every observation
    e0, f0, mean0 = m7.evaluate(base, x, theta, sig, S, sd0 + 100)
    ew, fw, meanw = m7.evaluate(wide, x, theta, sig, S, sd0 + 200)
    lines.append(f"none, widen done ({time.time() - t0:.0f} s)")
    out = []

    def frame(idx, remedy, K, ref, tp, ta, e, f, mean):
        df = meta.iloc[idx].reset_index(drop=True).copy()
        df["remedy"], df["K"], df["ref"], df["tmpl_profile"], df["tmpl_amp"] = remedy, K, ref, tp, ta
        df["theta_lnA"], df["theta_n"] = theta[idx, 0], theta[idx, 1]
        df["sigma_lnA"], df["sigma_n"] = sig[idx, 0], sig[idx, 1]
        df["mean_lnA"], df["mean_n"] = mean[:, 0], mean[:, 1]
        df["err_lnA"], df["err_n"], df["f_hpd"] = e[:, 0], e[:, 1], f
        out.append(df)

    allidx = np.arange(len(meta))
    frame(allidx, "none", 0, "", "", np.nan, e0, f0, mean0)
    frame(allidx, "widen", 0, "", "", np.nan, ew, fw, meanw)
    # template-corrected: groups of observations that share a template set
    groups = meta.groupby(["cls", "theta0_idx", "profile", "amp"], dropna=False).indices
    corr_x, corr_i, corr_tag = [], [], []
    gid = 0
    for (cls, t, prof, amp), idx in groups.items():
        if cls == "D2" or cls == "A1m" and False:
            continue
        if cls in ("A1m", "A1p"):
            templates = [(p, m) for p in cfg["profiles"] for m in cfg["amplitudes"]]
        elif cls == "D1":
            templates = [(prof, amp)]
        else:                                                                # O1: the five D1 templates and its own, at its amplitude
            templates = [(p, amp) for p in cfg["profiles"]] + [("O1", amp)]
        if cls == "D2":
            continue
        gid += 1
        for ref in ("post", "true"):
            th_ref = mean0[idx] if ref == "post" else theta[idx]
            base_t = None
            for (p, m) in templates:
                cum, base_t = m7.paired_template(field, N, cfg, th_ref, 5000 + 10 * gid + (ref == "true"), summary, p, m, 5, base_t)
                for K in cfg["K"]:
                    corr_x.append(x[idx] - cum[:, K - 1, :])
                    corr_i.append(pd.DataFrame(dict(i=idx, K=K, ref=ref, tp=p, ta=m)))
    lines.append(f"templates built ({time.time() - t0:.0f} s)")
    ci = pd.concat(corr_i, ignore_index=True)
    xc = np.concatenate(corr_x)
    ec, fc, meanc = m7.evaluate(base, xc, theta[ci.i.to_numpy()], sig[ci.i.to_numpy()], S, sd0 + 300)
    for (K, ref), g in ci.groupby(["K", "ref"]):
        sel = g.index.to_numpy()
        frame(g.i.to_numpy(), "corrected", K, ref, g.tp.to_numpy(), g.ta.to_numpy(), ec[sel], fc[sel], meanc[sel])
    tab = pd.concat(out, ignore_index=True)
    for c in ("cls", "profile", "remedy", "ref", "tmpl_profile"):
        tab[c] = tab[c].astype("category")
    nonfinite = int((~np.isfinite(tab[["err_lnA", "err_n", "f_hpd", "mean_lnA", "mean_n"]].to_numpy())).sum())
    lines.append(f"rows {len(tab)}, non-finite {nonfinite}, {time.time() - t0:.0f} s")
    d.mkdir(parents=True, exist_ok=True)
    (d / "log.txt").write_text("\n".join(lines) + "\n")
    io.save_run(ROOT / "results", exp, cc, cfg["seed"], table=tab, wall_time=time.time() - t0, extra_meta={"non_finite": nonfinite, "n_rows": len(tab)})
    return f"{field} N={N} {summary}: {len(tab)} rows, non-finite {nonfinite}, {time.time() - t0:.0f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--processes", type=int)
    ap.add_argument("--threads")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.smoke:
        cfg = dict(cfg, n_real=2, n_a1_prior=4, n_d2_real=3, S=200, n_sigma_maps=10, amplitudes=[0.5, 2.0], profiles=["S1", "T1"], d2_truths=cfg["d2_truths"][-2:])
    jobs = [(cfg, f, N, s, a.force, a.smoke) for f in cfg["fields"] for N in cfg["areas"] for s in cfg["summary_names"]]
    if a.only:
        jobs = [j for j in jobs if f"{j[1]}:{j[2]}:{j[3]}" in a.only]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.processes or cfg["processes"]) as ex:
        futs = {ex.submit(run_one, j): j for j in jobs}
        for fut in list(futs):
            try:
                print(f"[{time.time() - t0:6.0f} s] {fut.result()}", flush=True)
            except Exception:
                print("FAILED", futs[fut][1:4], traceback.format_exc(), flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
