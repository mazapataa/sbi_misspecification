"""F5 (m5-fix): estimator (a) in the likelihood's natural (raw P-hat) variable, mapped back to ln P-hat by the chain rule.

INFERRED (M4c): for a gamma likelihood with known shape the score is linear in P-hat, so Cov_q(theta, s) C^-1 is exact for s = P-hat (raw),
not for s = ln P-hat. Raw map I_raw = Cov(theta, Phat) C_raw^-1 (Hartlap); chain rule dE/dlnP = dE/dP * P, so I_ln = I_raw diag(P_ref) with
P_ref = exp(mu_ref) (the reference point of map (b), mu_ref = mean of ln Phat over the fiducial maps). Same posterior samples and same
20,000 forward simulations as the log-variable map (a), so the comparison isolates the variable. Gaussian-field PS, seed-0 NPE of the
wide-prior set (as scripts/run_nongaussian_scan.py), theta0 = (0, 2), N = 64 (the recorded floor 0.155) and N = 128; two repetitions.
Metric: map_rel_diff = ||I_a - I_b|| / ||I_b||; bias_rel_diff for the paired S1, S2, S4 templates at x1.
Writes results/summary/m5fix_f5_raw_variable.csv."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "4"
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msbi import geometry, influence, io, npe, simulate, spectra, wp2

N_FWD, REPS, PROFILES = 20000, 2, ("S1", "S2", "S4")


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "wp2_influence.yaml").read_text())
    torch.set_num_threads(4)
    prior = npe.box_prior(cfg["prior"]["lo"], cfg["prior"]["hi"])
    h = np.asarray(cfg["h"], float)
    rows = []
    for N in (64, 128):
        d = next(d for d in io.list_runs(ROOT / "results", "wp2npe2")
                 if (lambda c: c["field"] == "gaussian" and c["N"] == N and c["summary"] == "ps" and c["seed"] == 0)(io.load_run(d).config))
        post = npe.load_posterior(d, prior)
        c = dict(cfg, batch=25)
        th0 = np.array(spectra.TH0)
        S1 = [("fid", tuple(th0), None)] + [(f"p{i}{nm}", tuple(th0 + sg * h[i] * np.eye(2)[i]), None) for i in range(2) for sg, nm in ((-1, "-"), (1, "+"))]
        r1 = simulate.run_cell("gaussian", N, c, 1, S1, n_sims=1000, seed_tag=500)["arrays"]["ps"]
        fid_raw, fid = r1[0], np.log(r1[0])
        x1 = np.log(r1)
        J = np.stack([(x1[2 + 2 * i].mean(0) - x1[1 + 2 * i].mean(0)) / (2 * h[i]) for i in range(2)], axis=1)
        Cinv = geometry.hartlap_inverse(np.cov(fid, rowvar=False), len(fid))
        Cinv_raw = geometry.hartlap_inverse(np.cov(fid_raw, rowvar=False), len(fid_raw))
        mu = fid.mean(0)
        xr = torch.as_tensor(mu[None], dtype=torch.float32)
        torch.manual_seed(1)
        sigma = post.sample_batched((2000,), x=xr, show_progress_bars=False)[:, 0].numpy().std(0)
        f_b = wp2.posterior_mean_fn(post, 2000, 77)
        Ib = influence.influence_jacobian(lambda x: f_b(x[None])[0], mu, 0.5 * fid.std(0))
        alts = {p: np.log(simulate.run_cell("gaussian", N, c, 1, [(p, tuple(th0), p, 1.0)], n_sims=200, seed_tag=500)["arrays"]["ps"][0]) for p in PROFILES}
        for rep in range(REPS):
            torch.manual_seed(10 + rep)
            th = post.sample_batched((N_FWD,), x=xr, show_progress_bars=False)[:, 0].numpy()
            xf_raw = simulate.prior_summaries("gaussian", N, c, th, tag=510 + rep)["ps"]
            maps = {"log": influence.influence_covariance(th, np.log(xf_raw), Cinv),
                    "raw_chain": influence.influence_covariance(th, xf_raw, Cinv_raw) * np.exp(mu)[None, :],
                    "raw_chain_meanP": influence.influence_covariance(th, xf_raw, Cinv_raw) * fid_raw.mean(0)[None, :]}
            for var, Ia in maps.items():
                for p in PROFILES:
                    D = (alts[p] - fid[:200]).mean(0)
                    ba, bb = Ia @ D / sigma, Ib @ D / sigma
                    rows.append(dict(N=N, variable=var, profile=p, rep=rep, map_rel_diff=np.linalg.norm(Ia - Ib) / np.linalg.norm(Ib),
                                     bias_rel_diff=np.linalg.norm(ba - bb) / np.linalg.norm(bb), b_a_lnA=ba[0], b_a_n=ba[1], b_b_lnA=bb[0], b_b_n=bb[1]))
        print("N", N, "done", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "summary" / "m5fix_f5_raw_variable.csv"
    df.round(5).to_csv(out, index=False)
    print(df.groupby(["N", "variable"])[["map_rel_diff", "bias_rel_diff"]].mean().round(3).to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
