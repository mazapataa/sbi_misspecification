"""M4b (c): estimator (a) under non-Gaussianity. For N = 64, PS and l1, lognormal fields with Gaussian-field variance sigma_G^2 in
{0.1, 0.3, 0.6, 1.0} (one NPE each, configs/wp2_npe_ng.yaml) and the Gaussian field (sigma_G^2 = 0: seed-0 NPE of the wide-prior set):
at theta0 = (0, 2), the influence map (a) with 20,000 forward simulations (2 independent repetitions) against map (b), and the predicted
bias (a) - (b) for the paired template of S1, S2 and S4 at x1 (200 paired realizations). Pre-registered expectation: (a) - (b) -> 0 at
sigma_G^2 = 0 and grows with sigma_G^2. Writes results/summary/m4b_nongaussian_scan.csv.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "4"

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from msbi import geometry, influence, io, npe, simulate, spectra, wp2

ROOT = Path(__file__).resolve().parents[1]
N, N_FWD, REPS, PROFILES = 64, 20000, 2, ("S1", "S2", "S4")


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "wp2_influence.yaml").read_text())
    torch.set_num_threads(4)
    prior = npe.box_prior(cfg["prior"]["lo"], cfg["prior"]["hi"])
    h = np.asarray(cfg["h"], float)
    members = {}
    for exp in ("wp2npe_ng", "wp2npe2"):
        for d in io.list_runs(ROOT / "results", exp):
            c = io.load_run(d).config
            if c["N"] == N and c["seed"] == 0:
                members[(c["field"], c["summary"])] = d
    rows = []
    for field_spec in ("gaussian", "lognormal:0.1", "lognormal:0.3", "lognormal:0.6", "lognormal:1.0"):
        base, _, sig = field_spec.partition(":")
        c = dict(cfg, batch=25, **({"lognormal_sigma2": float(sig)} if sig else {}))
        for summary in ("ps", "l1"):
            post = npe.load_posterior(members[(field_spec, summary)], prior)
            th0 = np.array(spectra.TH0)
            S1 = [("fid", tuple(th0), None)] + [(f"p{i}{nm}", tuple(th0 + sg * h[i] * np.eye(2)[i]), None) for i in range(2) for sg, nm in ((-1, "-"), (1, "+"))]
            r1 = simulate.run_cell(base, N, c, 1, S1, n_sims=1000, seed_tag=500)["arrays"][summary]
            fid, x1 = np.log(r1[0]), np.log(r1)
            J = np.stack([(x1[2 + 2 * i].mean(0) - x1[1 + 2 * i].mean(0)) / (2 * h[i]) for i in range(2)], axis=1)
            Cinv = geometry.hartlap_inverse(np.cov(fid, rowvar=False), len(fid))
            mu = fid.mean(0)
            xr = torch.as_tensor(mu[None], dtype=torch.float32)
            torch.manual_seed(1)
            sigma = post.sample_batched((2000,), x=xr, show_progress_bars=False)[:, 0].numpy().std(0)
            f_b = wp2.posterior_mean_fn(post, 2000, 77)
            Ib = influence.influence_jacobian(lambda x: f_b(x[None])[0], mu, 0.5 * fid.std(0))
            alts = {p: np.log(simulate.run_cell(base, N, c, 1, [(p, tuple(th0), p, 1.0)], n_sims=200, seed_tag=500)["arrays"][summary][0]) for p in PROFILES}
            for rep in range(REPS):
                torch.manual_seed(10 + rep)
                th = post.sample_batched((N_FWD,), x=xr, show_progress_bars=False)[:, 0].numpy()
                xf = np.log(simulate.prior_summaries(base, N, c, th, tag=510 + rep)[summary])
                Ia = influence.influence_covariance(th, xf, Cinv)
                for p in PROFILES:
                    D = (alts[p] - fid[:200]).mean(0)
                    ba, bb = Ia @ D / sigma, Ib @ D / sigma
                    rows.append(dict(sigma_G2=float(sig) if sig else 0.0, summary=summary, profile=p, rep=rep, map_rel_diff=np.linalg.norm(Ia - Ib) / np.linalg.norm(Ib),
                                     b_a_lnA=ba[0], b_a_n=ba[1], b_b_lnA=bb[0], b_b_n=bb[1], bias_rel_diff=np.linalg.norm(ba - bb) / np.linalg.norm(bb)))
            print(field_spec, summary, "done", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "summary" / "m4b_nongaussian_scan.csv"
    df.round(5).to_csv(out, index=False)
    print(df.groupby(["summary", "sigma_G2"])[["map_rel_diff", "bias_rel_diff"]].mean().round(3).unstack("summary").to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
