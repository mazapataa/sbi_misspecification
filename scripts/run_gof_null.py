"""Monte Carlo null of the goodness-of-fit statistic (replaces chi^2(j - 2)), and the A1 rejection check on independent seeds.

Usage: python scripts/run_gof_null.py configs/wp1_lognormal.yaml [configs/wp1_controlled.yaml ...] [--R 20000] [--Rtest 2000]
                                       [--workers 8] [--cells lognormal:512] [--force]

For each (field type, N) cell of a WP1 config: R fiducial replicates (seed tag 2) -> the Whittle-Pearson GoF statistic at every
scale cut j, same fitting procedure as the analysis -> the 95% critical value per j. Then Rtest independent replicates (tag 3)
test that the A1 rejection rate is 0.05 +- 3 binomial s.e. at every j. The replicates of all three summaries are cached in
results/gofnull/ (they also calibrate lambda_beta for the DP1 table). Writes results/summary/a1_rejection_mc.csv.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from msbi import checks, io, simulate, spectra

ROOT = Path(__file__).resolve().parents[1]
ONE = lambda: [("fid", tuple(spectra.TH0), None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--R", type=int, default=20000)
    ap.add_argument("--Rtest", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cells", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--followup-tag", type=int, help="replicate the A1 check of cached cells on fresh test seeds (tag), size --Rtest")
    a = ap.parse_args()
    rows = []
    for path in a.configs:
        cfg = yaml.safe_load(Path(path).read_text())
        cells = [(f, N) for f in cfg["fields"] for N in cfg["areas"]]
        if a.cells:
            cells = [(f, N) for f, N in cells if f"{f}:{N}" in a.cells]
        for field, N in cells:
            ccfg = {k: v for k, v in cfg.items() if k not in ("workers", "areas", "fields")} | {
                "field": field, "N": N, "base_experiment": cfg["experiment"], "R": a.R,
                "Rtest": 2000 if a.followup_tag is not None else a.Rtest}  # a follow-up reuses the cached cell (original Rtest)
            d = ROOT / "results" / "gofnull" / io.run_id("gofnull", ccfg, cfg["seed"])
            t0 = time.time()
            gb = spectra.lattice(N, N * cfg["pixel"], cfg["kmax"], cfg.get("analysis_kmin")).bins(
                cfg["summaries"]["ps"]["n_bins"], cfg["summaries"]["ps"]["min_modes"])
            if a.followup_tag is not None:  # fresh independent test replicates against the cached critical values
                run = io.load_run(d)
                test = simulate.run_cell(field, N, cfg, workers=a.workers, settings=ONE(), n_sims=a.Rtest, seed_tag=a.followup_tag)
                rates = checks.rejection_rates(checks.null_statistics(test["arrays"]["ps"][0], gb), run.arrays["crit"])
                se, se_null = np.sqrt(0.05 * 0.95 / a.Rtest), np.sqrt(0.05 * 0.95 / a.R)
                js = np.arange(3, gb.B + 1)
                rows.append(pd.DataFrame(dict(experiment=cfg["experiment"], field=field, N=N, j=js, R=a.R, Rtest=a.Rtest, rate=rates,
                                              z_vs_0p05=(rates - 0.05) / se, z_incl_null_error=(rates - 0.05) / np.hypot(se, se_null),
                                              crit_mc=run.arrays["crit"], crit_chi2=stats.chi2.ppf(0.95, js - 2), test_tag=a.followup_tag)))
                print(f"followup tag {a.followup_tag}: {cfg['experiment']} {field} N={N}: Rtest={a.Rtest}, rates {rates.min():.4f}..{rates.max():.4f}, "
                      f"max |z| = {np.abs((rates - 0.05) / se).max():.2f}", flush=True)
                continue
            if io.is_done(d) and not a.force:
                run = io.load_run(d)
                null_ps, new_ps = run.arrays["null_ps"], run.arrays["test_ps"]
                print(f"cached {cfg['experiment']} {field} N={N}", flush=True)
            else:
                null = simulate.run_cell(field, N, cfg, workers=a.workers, settings=ONE(), n_sims=a.R, seed_tag=2)
                test = simulate.run_cell(field, N, cfg, workers=a.workers, settings=ONE(), n_sims=a.Rtest, seed_tag=3)
                null_ps, new_ps = null["arrays"]["ps"][0], test["arrays"]["ps"][0]
            crit = checks.critical_values(checks.null_statistics(null_ps, gb))
            rates = checks.rejection_rates(checks.null_statistics(new_ps, gb), crit)
            se = np.sqrt(0.05 * 0.95 / len(new_ps))
            se_null = np.sqrt(0.05 * 0.95 / len(null_ps))   # the critical value itself carries a 20,000-replicate error
            js = np.arange(3, gb.B + 1)
            chi2 = stats.chi2.ppf(0.95, js - 2)
            df = pd.DataFrame(dict(experiment=cfg["experiment"], field=field, N=N, j=js, R=a.R, Rtest=len(new_ps), rate=rates,
                                   z_vs_0p05=(rates - 0.05) / se,
                                   z_incl_null_error=(rates - 0.05) / np.hypot(se, se_null), crit_mc=crit, crit_chi2=chi2, test_tag=3))
            rows.append(df)
            if not (io.is_done(d) and not a.force):
                arrays = {"null_ps": null_ps, "test_ps": new_ps, "crit": crit,
                          **{f"null_{k}": null["arrays"][k][0] for k in ("peaks", "l1")}}
                io.save_run(ROOT / "results", "gofnull", ccfg, cfg["seed"], arrays=arrays, table=df, wall_time=time.time() - t0,
                            extra_meta={"base_experiment": cfg["experiment"], "field": field, "N": N})
            print(f"{cfg['experiment']:5s} {field:9s} N={N:3d}: B={gb.B}, rates {rates.min():.4f}..{rates.max():.4f}, "
                  f"max |z| = {np.abs((rates - 0.05) / se).max():.2f}, crit/chi2 in [{(crit / chi2).min():.3f}, {(crit / chi2).max():.3f}] "
                  f"({time.time() - t0:.0f} s)", flush=True)
    out = ROOT / "results" / "summary" / "a1_rejection_mc.csv"
    new = pd.concat(rows, ignore_index=True)
    if out.exists():
        old = pd.read_csv(out)
        if "test_tag" not in old:
            old["test_tag"] = 3
        key = ["experiment", "field", "N", "j", "test_tag"]
        new = pd.concat([old[~old.set_index(key).index.isin(new.set_index(key).index)], new], ignore_index=True)
    new.sort_values(["experiment", "field", "N", "test_tag", "j"]).round(6).to_csv(out, index=False)
    print("wrote", out, f"({len(new)} rows; max |z| = {new.z_vs_0p05.abs().max():.2f})")


if __name__ == "__main__":
    main()
