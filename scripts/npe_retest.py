"""Re-test the trained NPEs on a fresh, independent test set (seed tag 101) to separate a real calibration failure from the
sampling noise of one 1,000-simulation test set shared by all 24 NPEs.

Usage: python scripts/npe_retest.py configs/wp2_npe.yaml [--n 2000] [--only gaussian:64:ps:1]
Writes results/summary/npe_retest.csv (small; committed).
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
from sbi.inference.posteriors import DirectPosterior

from msbi import io, npe, simulate

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--tag", type=int, default=101)
    ap.add_argument("--only", nargs="*", help="field:N:summary:seed")
    ap.add_argument("--out", help="output CSV name in results/summary (default depends on --only)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    torch.set_num_threads(4)
    lo, hi = np.array(cfg["prior"]["lo"]), np.array(cfg["prior"]["hi"])
    prior = npe.box_prior(lo, hi)
    rng = np.random.default_rng([cfg["seed"], 101, a.tag])
    theta = rng.uniform(lo, hi, (a.n, 2))
    sims, rows = {}, []
    for d in io.list_runs(ROOT / "results", cfg["experiment"]):
        r = io.load_run(d)
        c = r.config
        key = f"{c['field']}:{c['N']}:{c['summary']}:{c['seed']}"
        if a.only and key not in a.only:
            continue
        if (c["field"], c["N"]) not in sims:
            sims[(c["field"], c["N"])] = simulate.prior_summaries(c["field"], c["N"], cfg, theta, tag=a.tag)
        x = np.log(sims[(c["field"], c["N"])][c["summary"]])
        de = torch.load(d / "model.pt", weights_only=False)
        post = DirectPosterior(posterior_estimator=de, prior=prior)
        cal = npe.calibration(post, theta, x, n_post=cfg["n_post"], lo=lo, hi=hi, seed=c["seed"])
        rep = npe.coverage_report(cal["f_hpd"], cal["f_tarp"], a.n, tol=cfg["tolerance"])
        rows.append(dict(field=c["field"], N=c["N"], summary=c["summary"], seed=c["seed"], n_test=a.n, test_tag=a.tag,
                         hpd68=rep["hpd68"], hpd95=rep["hpd95"], tarp68=rep["tarp68"], tarp95=rep["tarp95"], se68=rep["se68"], se95=rep["se95"],
                         fail=rep["fail"], fail_tarp=rep["fail_tarp"]))
        print(f"{key}: HPD {rep['hpd68']:.3f}/{rep['hpd95']:.3f}  TARP {rep['tarp68']:.3f}/{rep['tarp95']:.3f}  fail={rep['fail']}", flush=True)
    out = ROOT / "results" / "summary" / (a.out or ("npe_retest.csv" if not a.only else f"npe_retest_{a.n}.csv"))
    pd.DataFrame(rows).round(4).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
