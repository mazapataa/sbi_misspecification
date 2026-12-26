"""M3: train summary NPEs to convergence and measure their calibration.

Usage (repo root): python scripts/train_npe.py configs/wp2_npe.yaml [--jobs 4] [--only lognormal:128:0] [--force]

One job = (field, N, seed): simulate n_train maps at prior draws (and n_test held-in test maps, the same for every seed),
then train one NPE per summary on log(summary) and compute SBC ranks, HPD and TARP coverage on the test set. Each NPE is a run
in results/wp2npe/<run_id>/ (config.yaml, meta.json, model.pt, arrays.npz, results.parquet, log.txt). Skips finished runs.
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
from scipy import stats

from msbi import io, npe, simulate

ROOT = Path(__file__).resolve().parents[1]
TRANSFORM = np.log  # PS and l1 are positive and heavy-tailed; the flow z-scores the log


def cell_config(cfg, field, N, summary, seed):
    base = {k: v for k, v in cfg.items() if k not in ("fields", "areas", "summary_names", "seeds", "jobs", "threads_per_job")}
    return base | {"field": field, "N": N, "summary": summary, "seed": seed}


def run_dir(cfg, field, N, summary, seed):
    return ROOT / "results" / cfg["experiment"] / io.run_id(cfg["experiment"], cell_config(cfg, field, N, summary, seed), cfg["seed"])


def draw_theta(cfg, N, tag, n):
    rng = np.random.default_rng([cfg["seed"], N, tag, 7])
    return rng.uniform(cfg["prior"]["lo"], cfg["prior"]["hi"], (n, 2))


def run_job(args):
    cfg, field, N, seed, force = args
    spec_field = field                       # "lognormal:0.3" = lognormal field with Gaussian-field variance 0.3 at the fiducial (M4b c)
    field, _, sig2 = spec_field.partition(":")
    sim_cfg = dict(cfg, lognormal_sigma2=float(sig2)) if sig2 else cfg
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    todo = [s for s in cfg["summary_names"] if force or not io.is_done(run_dir(cfg, spec_field, N, s, seed))]
    if not todo:
        return [(spec_field, N, s, seed, "cached") for s in cfg["summary_names"]]
    t0 = time.time()
    th_tr = draw_theta(cfg, N, 10 + seed, cfg["n_train"])
    tr = simulate.prior_summaries(field, N, sim_cfg, th_tr, tag=10 + seed)
    th_te = draw_theta(cfg, N, 100, cfg["n_test"])
    te = simulate.prior_summaries(field, N, sim_cfg, th_te, tag=100)
    t_sim = time.time() - t0
    prior = npe.box_prior(cfg["prior"]["lo"], cfg["prior"]["hi"])
    lo, hi = np.array(cfg["prior"]["lo"]), np.array(cfg["prior"]["hi"])
    out = []
    for summ in todo:
        d = run_dir(cfg, spec_field, N, summ, seed)
        t1 = time.time()
        post, info = npe.train_npe(th_tr, TRANSFORM(tr[summ]), prior, seed=seed, **cfg["npe"])
        cal = npe.calibration(post, th_te, TRANSFORM(te[summ]), n_post=cfg["n_post"], lo=lo, hi=hi, seed=seed)
        rep = npe.coverage_report(cal["f_hpd"], cal["f_tarp"], cfg["n_test"], tol=cfg["tolerance"])
        ks = [stats.kstest(cal["ranks"][:, k] / cfg["n_post"], "uniform").pvalue for k in range(2)]
        row = dict(field=spec_field, N=N, summary=summ, seed=seed, epochs=info["epochs"], best_val_loss=info["best_val_loss"],
                   train_time_s=info["train_time_s"], sim_time_s=t_sim, **rep, sbc_ks_p_lnA=ks[0], sbc_ks_p_n=ks[1],
                   z_std_lnA=cal["z_std"][0], z_std_n=cal["z_std"][1], post_sd_lnA=cal["sd"][:, 0].mean(), post_sd_n=cal["sd"][:, 1].mean())
        d.mkdir(parents=True, exist_ok=True)
        torch.save(info["density_estimator"], d / "model.pt")
        arrays = dict(theta_test=th_te, x_test=TRANSFORM(te[summ]), mean=cal["mean"], sd=cal["sd"], ranks=cal["ranks"],
                      f_hpd=cal["f_hpd"], f_tarp=cal["f_tarp"])
        io.save_run(ROOT / "results", cfg["experiment"], cell_config(cfg, spec_field, N, summ, seed), cfg["seed"], arrays=arrays,
                    table=pd.DataFrame([row]), wall_time=time.time() - t1 + t_sim, device="cpu",
                    extra_meta={"epochs": info["epochs"], "threads": os.environ["OMP_NUM_THREADS"]})
        (d / "log.txt").write_text(f"{spec_field} N={N} {summ} seed={seed}: sim {t_sim:.0f} s, train {info['train_time_s']:.0f} s "
                                   f"({info['epochs']} epochs), HPD68 {rep['hpd68']:.3f} HPD95 {rep['hpd95']:.3f} fail={rep['fail']}\n")
        out.append((spec_field, N, summ, seed, f"{time.time() - t1:.0f} s, {info['epochs']} ep, HPD {rep['hpd68']:.3f}/{rep['hpd95']:.3f}, fail={rep['fail']}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--threads")
    ap.add_argument("--only", nargs="*", help="field:N:seed")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    jobs = [(cfg, f, N, s, a.force) for f in cfg["fields"] for N in cfg["areas"] for s in cfg["seeds"]]
    if a.only:
        want = set(a.only)
        jobs = [j for j in jobs if f"{j[1]}:{j[2]}:{j[3]}" in want]
    n_par = a.jobs or cfg["jobs"]
    print(f"{len(jobs)} jobs x {len(cfg['summary_names'])} summaries, {n_par} in parallel, {os.environ['OMP_NUM_THREADS']} threads each", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_par) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for fut in list(futs):
            try:
                for line in fut.result():
                    print(f"[{time.time() - t0:6.0f} s] {line}", flush=True)
            except Exception:
                print("FAILED", futs[fut][1:4], traceback.format_exc(), flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
