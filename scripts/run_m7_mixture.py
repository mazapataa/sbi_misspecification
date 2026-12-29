"""M7 Part A close-out: trust-weighted mixture remedy on matched A1 and D1 (CLAUDE.md sec. 3k addendum, amended 29 Dec 2026 before this run).

Usage: python scripts/run_m7_mixture.py configs/m7_dev.yaml [--processes 4] [--only gaussian:64:ps] [--force]
Per cell: rebuilds the 7,100 Part A observations, regenerates the Part A `none` samples (same seed and batching; checked against the Part A table),
builds the K = 5 templates at theta_ref = the uncorrected posterior mean (same tags as Part A), samples the corrected posterior, and evaluates
none, corrected and mixture(p), p in {0.25, 0.5, 0.75}, on the 5,000 pairs (A1 observation with template (profile, m); D1 observation with its own).
Writes results/m7mix/<id>/results.parquet. Never reads the sealed held-out files.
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

from msbi import io, m7
from run_m7_dev import build_observations, load_ensemble

ROOT = Path(__file__).resolve().parents[1]
PS = (0.25, 0.5, 0.75)
VARIANTS = ["none", "corr"] + [f"mix{int(100 * p)}" for p in PS]


def part_a_table(cfg, field, N, summary):
    exp = cfg["experiment"]
    for d in io.list_runs(ROOT / "results", exp):
        r = io.load_run(d)
        if (r.config["field"], r.config["N"], r.config["summary"]) == (field, N, summary):
            return r.table
    raise FileNotFoundError((field, N, summary))


def run_one(args):
    cfg, field, N, summary, force = args
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    exp = "m7mix"
    cc = {k: v for k, v in cfg.items() if k not in ("fields", "areas", "summary_names", "processes", "threads_per_process")} | {"field": field, "N": N, "summary": summary, "p": list(PS)}
    d = ROOT / "results" / exp / io.run_id(exp, cc, cfg["seed"])
    if io.is_done(d) and not force:
        return f"cached {field} N={N} {summary}"
    t0 = time.time()
    S, sd0 = cfg["S"], 17
    base = m7.BoxEnsemble(load_ensemble(cfg["base_npe_experiment"], field, N, summary, cfg["prior"]["lo"], cfg["prior"]["hi"]), cfg["prior"]["lo"], cfg["prior"]["hi"])
    th0 = np.random.default_rng(cfg["theta0_seed"]).uniform(cfg["theta0_box"]["lo"], cfg["theta0_box"]["hi"], (cfg["n_theta0"], 2))
    meta, theta, x = build_observations(cfg, field, N, summary, th0, np.random.default_rng([cfg["seed"], N, 1]))
    pa = part_a_table(cfg, field, N, summary)
    n_obs = len(meta)
    sig = pa[["sigma_lnA", "sigma_n"]].to_numpy()[:n_obs]                 # Part A rows 0..n_obs-1 are the `none` rows in observation order
    assert np.allclose(pa[["theta_lnA", "theta_n"]].to_numpy()[:n_obs], theta, atol=1e-6)
    # none: same seed and batching as Part A
    s_n = m7.draw(base, x, S, sd0 + 100)
    mean_n = s_n.mean(0).numpy()
    check = float(np.abs(mean_n - pa[["mean_lnA", "mean_n"]].to_numpy()[:n_obs]).max())
    th_t = torch.as_tensor(theta, dtype=torch.float32)
    lp_nn = m7.logp(base, s_n, x)
    lp_n_t = m7.logp(base, th_t[None], x)[0]
    # templates (K = 5, theta_ref = posterior mean), same tags as Part A
    groups = meta.groupby(["cls", "theta0_idx", "profile", "amp"], dropna=False).indices
    xc_A, xc_D, gid = {}, {}, 0
    for (cls, t, prof, amp), idx in groups.items():
        if cls == "D2":
            continue
        gid += 1
        if cls not in ("A1m", "D1"):
            continue
        templates = [(p, m) for p in cfg["profiles"] for m in cfg["amplitudes"]] if cls == "A1m" else [(prof, amp)]
        base_t = None
        for (p, m) in templates:
            cum, base_t = m7.paired_template(field, N, cfg, mean_n[idx], 5000 + 10 * gid, summary, p, m, 5, base_t)
            (xc_A if cls == "A1m" else xc_D)[(t, p, m)] = (idx, x[idx] - cum[:, 4, :])
    idx_of = {(c, t, p, a): i for (c, t, p, a), i in groups.items()}
    rows = []
    gi = 0
    for (t, p, m), (idx_d, xcd) in sorted(xc_D.items()):
        idx_a, xca = xc_A[(t, p, m)]
        idx = np.concatenate([idx_a, idx_d])                                # 40 A1 rows then 40 D1 rows
        xo, xcorr = x[idx], np.concatenate([xca, xcd])
        gi += 1
        s_c = m7.draw(base, xcorr, S, sd0 + 300 + 1000 * gi)
        lp_cc, lp_nc = m7.logp(base, s_c, xcorr), m7.logp(base, s_c, xo)
        sn, lpnn = s_n[:, idx], lp_nn[:, idx]
        lp_cn = m7.logp(base, sn, xcorr)
        tt = th_t[idx]
        lp_c_t = m7.logp(base, tt[None], xcorr)[0]
        lp_n_t_ = lp_n_t[idx]
        sg = torch.as_tensor(sig[idx], dtype=torch.float32)
        means, fs = {}, {}
        means["none"], fs["none"] = sn.mean(0), (lpnn > lp_n_t_[None]).float().mean(0)
        means["corr"], fs["corr"] = s_c.mean(0), (lp_cc > lp_c_t[None]).float().mean(0)
        for pp in PS:
            k = f"mix{int(100 * pp)}"
            means[k], fs[k] = m7.mixture_remedy(pp, s_c, sn, lp_cc, lp_nc, lp_cn, lpnn, lp_c_t, lp_n_t_)
        nA = len(idx_a)
        rec = pd.DataFrame(dict(cell=f"{field}:{N}:{summary}", theta0_idx=t, profile=p, amp=m, rep=meta.rep.to_numpy()[idx_d]))
        for v in VARIANTS:
            e = ((means[v] - tt).abs() / sg).mean(1).numpy()
            f = fs[v].numpy()
            rec[f"errA_{v}"], rec[f"errD_{v}"] = e[:nA], e[nA:]
            rec[f"c68A_{v}"], rec[f"c68D_{v}"] = (f[:nA] <= 0.68).astype(float), (f[nA:] <= 0.68).astype(float)
            rec[f"c95A_{v}"], rec[f"c95D_{v}"] = (f[:nA] <= 0.95).astype(float), (f[nA:] <= 0.95).astype(float)
        sgn = ((sn.mean(0) - tt) / sg).numpy()[nA:]
        rec["sD_lnA"], rec["sD_n"] = sgn[:, 0], sgn[:, 1]
        rows.append(rec)
    tab = pd.concat(rows, ignore_index=True)
    # check of the corrected remedy against Part A (same templates, new samples): mean error per D1 group
    pa_c = pa[(pa.cls == "D1") & (pa.variant == "corr_K5_post") if "variant" in pa else (pa.cls.astype(str) == "D1") & (pa.remedy.astype(str) == "corrected") & (pa.K == 5) & (pa.ref.astype(str) == "post")]
    pa_err = 0.5 * (pa_c.err_lnA.abs() + pa_c.err_n.abs())
    nonfinite = int((~np.isfinite(tab.select_dtypes("number").to_numpy())).sum())
    d.mkdir(parents=True, exist_ok=True)
    (d / "log.txt").write_text(f"none-sample reproduction: max |mean - Part A| = {check:.3e}\nD1 corrected mean error: Part A {pa_err.mean():.4f}, here {tab.errD_corr.mean():.4f}\n"
                               f"pairs {len(tab)}, non-finite {nonfinite}, {time.time() - t0:.0f} s\n")
    io.save_run(ROOT / "results", exp, cc, cfg["seed"], table=tab, wall_time=time.time() - t0, extra_meta={"none_reproduction_max_abs": check, "non_finite": nonfinite,
                                                                                                      "partA_corr_D1_err": float(pa_err.mean()), "here_corr_D1_err": float(tab.errD_corr.mean())})
    return f"{field} N={N} {summary}: {len(tab)} pairs, none reproduction {check:.1e}, D1 corr err {tab.errD_corr.mean():.4f} (Part A {pa_err.mean():.4f}), non-finite {nonfinite}, {time.time() - t0:.0f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--processes", type=int)
    ap.add_argument("--threads")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    jobs = [(cfg, f, N, s, a.force) for f in cfg["fields"] for N in cfg["areas"] for s in cfg["summary_names"]]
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
