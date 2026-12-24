"""Ensemble calibration (decision of 25 Dec 2026): the 3-seed mixture per configuration on 5,000 fresh prior-drawn simulations.

Acceptance: each configuration's HPD coverage within +-0.02 of nominal at 68% and 95%, and the pooled offset (mean over
configurations of coverage - nominal) within +-0.01. If the pooled criterion fails, the offset is recorded as a known baseline;
no variance inflation is applied. Usage: python scripts/npe_ensemble.py configs/wp2_npe.yaml [--n 5000]
Writes results/summary/npe_ensemble.csv.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "4"

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from msbi import io, npe, simulate

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--tag", type=int, default=103)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    torch.set_num_threads(4)
    lo, hi = np.array(cfg["prior"]["lo"]), np.array(cfg["prior"]["hi"])
    prior = npe.box_prior(lo, hi)
    theta = np.random.default_rng([cfg["seed"], 103, a.tag]).uniform(lo, hi, (a.n, 2))
    runs = {}
    for d in io.list_runs(ROOT / "results", cfg["experiment"]):
        c = io.load_run(d).config
        runs.setdefault((c["field"], c["N"], c["summary"]), {})[c["seed"]] = d
    rows = []
    for field, N in sorted({(f, n) for f, n, _ in runs}):
        sims = simulate.prior_summaries(field, N, cfg, theta, tag=a.tag)
        for summ in cfg["summary_names"]:
            ens = npe.EnsemblePosterior([npe.load_posterior(runs[(field, N, summ)][s], prior) for s in sorted(runs[(field, N, summ)])])
            cal = npe.calibration(ens, theta, np.log(sims[summ]), n_post=cfg["n_post"], lo=lo, hi=hi, seed=0)
            rep = npe.coverage_report(cal["f_hpd"], cal["f_tarp"], a.n, tol=0.02)
            rows.append(dict(field=field, N=N, summary=summ, members=len(runs[(field, N, summ)]), n_test=a.n, **rep,
                             post_sd_lnA=cal["sd"][:, 0].mean(), post_sd_n=cal["sd"][:, 1].mean(), z_std_lnA=cal["z_std"][0], z_std_n=cal["z_std"][1]))
            print(f"{field} N={N} {summ}: HPD {rep['hpd68']:.3f}/{rep['hpd95']:.3f} TARP {rep['tarp68']:.3f}/{rep['tarp95']:.3f} fail(+-0.02)={rep['fail']}", flush=True)
    df = pd.DataFrame(rows)
    off68, off95 = (df.hpd68 - 0.68).mean(), (df.hpd95 - 0.95).mean()
    df["pooled_offset_hpd68"], df["pooled_offset_hpd95"] = off68, off95
    df["pooled_ok"] = bool(abs(off68) <= 0.01 and abs(off95) <= 0.01)
    out = ROOT / "results" / "summary" / "npe_ensemble.csv"
    df.round(5).to_csv(out, index=False)
    print(f"configurations failing +-0.02: {int(df.fail.sum())} of {len(df)}; pooled offset HPD68 {off68:+.4f}, HPD95 {off95:+.4f} (criterion +-0.01) -> "
          f"{'accepted' if df.pooled_ok.iloc[0] else 'NOT met: recorded as the known baseline'}; wrote {out}")


if __name__ == "__main__":
    main()
