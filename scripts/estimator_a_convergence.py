"""Is the disagreement between influence-map estimators (a) and (b) Monte Carlo noise or a bias?

For chosen (field, N, summary) cells and theta0 #0 of the M4 runs: estimator (a) with 512, 4,000 and 20,000 forward simulations
at posterior samples, against estimator (b) (finite differences of the posterior mean) of the stored run.
Usage: python scripts/estimator_a_convergence.py configs/wp2_influence.yaml gaussian:128:ps lognormal:128:ps lognormal:128:l1
Writes results/summary/m4_estimator_a_convergence.csv.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "4"

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from msbi import influence, io, npe, simulate

ROOT = Path(__file__).resolve().parents[1]


def main():
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    torch.set_num_threads(4)
    prior = npe.box_prior(cfg["prior"]["lo"], cfg["prior"]["hi"])
    c = dict(cfg, batch=25)
    runs = {(r.config["field"], r.config["N"], r.config["summary"]): r for r in (io.load_run(d) for d in io.list_runs(ROOT / "results", cfg["experiment"]))}
    mem = {}
    for d in io.list_runs(ROOT / "results", cfg["npe_experiment"]):
        k = io.load_run(d).config
        mem.setdefault((k["field"], k["N"], k["summary"]), {})[k["seed"]] = d
    rows = []
    for cell in sys.argv[2:]:
        f, N, s = cell.split(":")
        N = int(N)
        r = runs[(f, N, s)]
        Ib, Ci, mu = r.arrays["Ib_0"], r.arrays["Cinv_0"], r.arrays["mu_ref_0"]
        ens = npe.EnsemblePosterior([npe.load_posterior(mem[(f, N, s)][k], prior) for k in sorted(mem[(f, N, s)])])
        x0 = torch.as_tensor(mu[None], dtype=torch.float32)
        for n in (512, 4000, 20000):
            for rep in range(3 if n < 20000 else 1):
                torch.manual_seed(100 + rep)
                th = ens.sample_batched((n,), x=x0, show_progress_bars=False)[:, 0].numpy()
                x = np.log(simulate.prior_summaries(f, N, c, th, tag=300 + rep)[s])
                Ia = influence.influence_covariance(th, x, Ci)
                rows.append(dict(field=f, N=N, summary=s, n_forward=n, rep=rep, rel_diff=np.linalg.norm(Ia - Ib) / np.linalg.norm(Ib)))
        print(cell, pd.DataFrame(rows).query("field == @f and N == @N and summary == @s").groupby("n_forward").rel_diff.mean().round(3).to_dict(), flush=True)
    out = ROOT / "results" / "summary" / "m4_estimator_a_convergence.csv"
    df = pd.DataFrame(rows).groupby(["field", "N", "summary", "n_forward"]).rel_diff.mean().reset_index()
    df.round(4).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
