"""M7 Part A preparation: Monte Carlo nulls of the field checks (src/msbi/field_checks.py), 20,000 replicates per field type, N and summary,
cached in results/fieldnull/. No Part A experiment is run here.

 * prior-predictive null: 20,000 prior-drawn simulations (box prior of configs/wp2_npe.yaml; tag 201); fresh test: 5,000 (tag 202).
 * GoF: the cached 20,000-replicate fiducial null of results/gofnull (experiment wp1) is reused; test: 5,000 fresh fiducial simulations
   (tag 203), and 2,000 at theta = (0.5, 2.5) (tag 204) to measure the theta-dependence of the null (rejection rate at a different theta).
Usage: python scripts/build_field_nulls.py [--workers 4] [--force]. Writes results/summary/m7_field_null_rates.csv and prints the runtime.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from msbi import field_checks, io, simulate, spectra

ROOT = Path(__file__).resolve().parents[1]
R_NULL, R_TEST = 20000, 5000
FIELDS, AREAS, SUMMARIES = ("gaussian", "lognormal"), (64, 128), ("ps", "l1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/wp2_npe.yaml").read_text())
    lo, hi = np.array(cfg["prior"]["lo"]), np.array(cfg["prior"]["hi"])
    rows, T0 = [], time.time()
    for field in FIELDS:
        for N in AREAS:
            cc = dict(experiment="fieldnull", field=field, N=N, R=R_NULL, R_test=R_TEST, prior=cfg["prior"], summaries=cfg["summaries"], pixel=cfg["pixel"], kmax=cfg["kmax"])
            d = ROOT / "results" / "fieldnull" / io.run_id("fieldnull", cc, cfg["seed"])
            t0 = time.time()
            if io.is_done(d) and not a.force:
                print(f"cached {field} N={N} (null built in {io.load_run(d).meta['wall_time_s']:.0f} s)", flush=True)
                rows += io.load_run(d).table.to_dict("records")
                continue
            th = np.random.default_rng([cfg["seed"], N, 201]).uniform(lo, hi, (R_NULL, 2))
            th_t = np.random.default_rng([cfg["seed"], N, 202]).uniform(lo, hi, (R_TEST, 2))
            nul = simulate.prior_summaries(field, N, cfg, th, tag=201, workers=a.workers)
            tst = simulate.prior_summaries(field, N, cfg, th_t, tag=202, workers=a.workers)
            t_pp = time.time() - t0
            fid = simulate.prior_summaries(field, N, cfg, np.tile([0.0, 2.0], (R_TEST, 1)), tag=203, workers=a.workers)
            off = simulate.prior_summaries(field, N, cfg, np.tile([0.5, 2.5], (2000, 1)), tag=204, workers=a.workers)
            arrays, rec = {}, []
            gofnull = next(r for r in (io.load_run(dd) for dd in io.list_runs(ROOT / "results", "gofnull")) if r.config["base_experiment"] == "wp1" and (r.config["field"], r.config["N"]) == (field, N))
            pear = field_checks.PearsonGofCheck(spectra.lattice(N, N * cfg["pixel"], cfg["kmax"]).bins(20, 8), gofnull.arrays["null_ps"])
            pear_rates = {}
            for j, th_ in enumerate(((0.0, 2.0), (0.5, 2.5), (-0.7, 1.4), (0.9, 2.9))):
                x_ = fid if j == 0 else simulate.prior_summaries(field, N, cfg, np.tile(th_, (1500, 1)), tag=210 + j, workers=a.workers)
                pear_rates[th_] = float(np.mean(pear.pvalue(x_["ps"][:1500]) < 0.05))
            for s in SUMMARIES:
                pp = field_checks.PriorPredictiveCheck(np.log(nul[s]))
                p_t = pp.pvalue(np.log(tst[s]))
                gof = field_checks.gof_check_from_runs(ROOT / "results", "wp1", field, N, s)
                p_f, p_o = gof.pvalue(fid[s]), gof.pvalue(off[s])
                arrays[f"pp_null_{s}"] = pp.null
                arrays[f"gof_null_{s}"] = gof.null
                rec.append(dict(field=field, N=N, summary=s, R_null=R_NULL, pp_rate_A1=float(np.mean(p_t < 0.05)), pp_rate_se=float(np.sqrt(.0475 / R_TEST)),
                                gof_rate_fiducial=float(np.mean(p_f < 0.05)), gof_rate_theta_0p5_2p5=float(np.mean(p_o < 0.05)), gof_rate_se_fid=float(np.sqrt(.0475 / R_TEST)), **({f"pearson_rate_{k[0]}_{k[1]}": v for k, v in pear_rates.items()} if s == "ps" else {}),
                                pp_sim_s=t_pp, wall_s=time.time() - t0))
            io.save_run(ROOT / "results", "fieldnull", cc, cfg["seed"], arrays=arrays, table=pd.DataFrame(rec), wall_time=time.time() - t0)
            rows += rec
            print(f"{field} N={N}: {time.time() - t0:.0f} s total ({t_pp:.0f} s for the {R_NULL}+{R_TEST} prior-predictive simulations)", flush=True)
    df = pd.DataFrame(rows)
    df.drop(columns=[c for c in ("pp_sim_s", "wall_s") if c in df]).round(4).to_csv(ROOT / "results/summary/m7_field_null_rates.csv", index=False)
    print(df[[c for c in df.columns if c not in ("R_null", "pp_rate_se", "gof_rate_se_fid")]].round(4).to_string(index=False))
    print(f"total {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
