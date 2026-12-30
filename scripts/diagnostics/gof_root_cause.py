"""GoF root-cause check (read-only diagnostic): rejection rate of the Pearson-Whittle PS GoF rule (checks.null_statistics, full range) on 2,000 A1 maps
at each theta, with (a) the cached 20,000-replicate fiducial null (theta0) and (b) a null recomputed at the true theta from 2,000 replicates (independent seed tag)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import time
from pathlib import Path
import numpy as np, pandas as pd, yaml
from msbi import checks, io, simulate, spectra

ROOT = Path(__file__).resolve().parents[2]
cfg = yaml.safe_load((ROOT / "configs/wp2_npe.yaml").read_text())
TH = [(0.0, 2.0), (0.5, 2.0), (-0.5, 2.0), (0.0, 1.6), (0.5, 2.5)]
R = 2000
def main():
    rows = []
    global_ = None
    for field in ("gaussian", "lognormal"):
        N = 64
        gb = spectra.lattice(N, N * cfg["pixel"], cfg["kmax"]).bins(20, 8)
        nul = next(r for r in (io.load_run(d) for d in io.list_runs(ROOT / "results", "gofnull")) if r.config["base_experiment"] == "wp1" and (r.config["field"], r.config["N"]) == (field, N))
        crit0 = checks.critical_values(checks.null_statistics(nul.arrays["null_ps"], gb))[-1]
        for j, th in enumerate(TH):
            t0 = time.time()
            test = simulate.prior_summaries(field, N, cfg, np.tile(th, (R, 1)), tag=400 + j, workers=4)["ps"]
            null = simulate.prior_summaries(field, N, cfg, np.tile(th, (R, 1)), tag=420 + j, workers=4)["ps"]
            t_test = checks.null_statistics(test, gb)[:, -1]
            crit_th = checks.critical_values(checks.null_statistics(null, gb))[-1]
            rows.append(dict(field=field, N=N, ln_A=th[0], n=th[1], rate_fiducial_null=float(np.mean(t_test > crit0)), rate_theta_null=float(np.mean(t_test > crit_th)),
                             crit_fiducial=crit0, crit_theta=crit_th, secs=time.time() - t0))
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    print("binomial s.e. of a rate at 0.05 with 2,000 maps: %.4f; s.e. of the critical value (2,000 null replicates) ~ %.4f in rate" % (np.sqrt(.0475 / R), np.sqrt(.0475 / R)))


if __name__ == "__main__":
    main()
