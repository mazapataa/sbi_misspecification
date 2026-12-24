"""Direct power check for DP1: the power of the Monte Carlo-calibrated GoF tests at the bias tolerance.

For each S1-S5 profile, field type and N, scale the profile's amplitude so that the exact (per-mode lattice, pseudo-true)
max_k |b_k| = 0.3, simulate 2,000 maps (seed tag 6, independent of the null and of the WP1 runs) and record the rejection rate of
 (a) the GoF rule: the diagonal Pearson statistic on the binned PS at the full range, with the Monte Carlo critical value;
 (b) the linearised Mahalanobis test with the simulated Hartlap-corrected C (the statistic behind the lambda_beta table), for
     each summary, with its Monte Carlo critical value.
Under 'no detectable misspecification at the tolerance' both rates are expected to be close to alpha = 0.05.
Usage: python scripts/run_power_check.py configs/wp1_lognormal.yaml [--workers 8]
Writes results/summary/wp1_power_at_tolerance.csv.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from msbi import checks, evidence, geometry, io, simulate, spectra

ROOT = Path(__file__).resolve().parents[1]
B_TOL, N_SIMS, TAG = 0.3, 2000, 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    runs = {(r.config["field"], r.config["N"]): r for r in (io.load_run(d) for d in io.list_runs(ROOT / "results", cfg["experiment"]))}
    nulls = {(r.config["field"], r.config["N"]): r for r in (io.load_run(d) for d in io.list_runs(ROOT / "results", "gofnull"))
             if r.config["base_experiment"] == cfg["experiment"]}
    rows = []
    for field in cfg["fields"]:
        for N in cfg["areas"]:
            L = N * cfg["pixel"]
            modes = spectra.lattice(N, L, cfg["kmax"]).modes()
            gb = spectra.lattice(N, L, cfg["kmax"]).bins(cfg["summaries"]["ps"]["n_bins"], cfg["summaries"]["ps"]["min_modes"])
            run, null = runs[(field, N)], nulls[(field, N)]
            at = {n: i for i, n in enumerate(run.meta["settings"])}
            h = np.asarray(cfg["h"], float)
            prep = {}
            for s in ("ps", "peaks", "l1"):
                arr = run.arrays[s]
                pm = np.stack([np.stack([arr[at[f"p{i}-"]], arr[at[f"p{i}+"]]]) for i in range(2)])
                keep, J, Ci = geometry._prepare(arr[at["fid"]], pm, h, np.arange(arr.shape[1]))
                Q = evidence.gls_quadratic_form(J, Ci)
                T0 = evidence.gls_statistic(null.arrays[f"null_{s}"][:, keep], arr[at["fid"]].mean(0)[keep], Q)
                prep[s] = (keep, arr[at["fid"]].mean(0)[keep], Q, np.quantile(T0, 0.95))
            for p in ("S1", "S2", "S3", "S4", "S5"):
                m = evidence.amplitude_for_bias(p, modes, B_TOL, L=L, kmax=cfg["kmax"])
                c = dict(cfg, amplitude=m)
                sim = simulate.run_cell(field, N, c, workers=a.workers, settings=[("alt", tuple(spectra.TH0), p)], n_sims=N_SIMS, seed_tag=TAG)
                alt = {s: sim["arrays"][s][0] for s in ("ps", "peaks", "l1")}
                rule = checks.null_statistics(alt["ps"], gb)[:, -1]
                row = dict(field=field, N=N, profile=p, amplitude=m, b_exact_max=B_TOL, n_sims=N_SIMS,
                           power_rule_ps=float(np.mean(rule > null.arrays["crit"][-1])))
                for s, (keep, mu0, Q, crit) in prep.items():
                    row[f"power_mahal_{s}"] = float(np.mean(evidence.gls_statistic(alt[s][:, keep], mu0, Q) > crit))
                rows.append(row)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "summary" / "wp1_power_at_tolerance.csv"
    df.round(5).to_csv(out, index=False)
    se = np.sqrt(0.05 * 0.95 / N_SIMS)
    pc = [c for c in df if c.startswith("power_")]
    print(f"wrote {out}; alpha = 0.05 (s.e. of a rate {se:.4f}); range over all cells: " + ", ".join(f"{c} {df[c].min():.3f}-{df[c].max():.3f}" for c in pc))


if __name__ == "__main__":
    main()
