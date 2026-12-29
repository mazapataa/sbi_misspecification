"""M4: influence maps vs the information-matched baselines on the NPE ensembles (one run per field x N x summary).

Usage: python scripts/run_wp2.py configs/wp2_influence.yaml [--processes 4] [--only lognormal:64:ps] [--force]
Per run (results/wp2inf/<id>/): results.parquet (one row per case x K x method), bands.parquet (scale-band decomposition),
arrays.npz (influence maps, J, C^-1, sigma, A1 flag floors per theta0). Cases whose theta_dagger +- 4 s.d. leaves the prior stay in
the table with included = False (counted and reported, never dropped). Never reads the sealed held-out files.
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
import torch
import yaml

from msbi import io, npe, wp2

ROOT = Path(__file__).resolve().parents[1]


def cell_config(cfg, field, N, summary):
    base = {k: v for k, v in cfg.items() if k not in ("fields", "areas", "summary_names", "processes", "threads_per_process")}
    return base | {"field": field, "N": N, "summary": summary}


def run_one(args):
    cfg, field, N, summary, force = args
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    cc = cell_config(cfg, field, N, summary)
    d = ROOT / "results" / cfg["experiment"] / io.run_id(cfg["experiment"], cc, cfg["seed"])
    if io.is_done(d) and not force:
        return f"cached {field} N={N} {summary}"
    t0 = time.time()
    prior = npe.box_prior(cfg["prior"]["lo"], cfg["prior"]["hi"])
    members = {}
    for dd in io.list_runs(ROOT / "results", cfg["npe_experiment"]):
        r = io.load_run(dd)
        c = r.config
        if (c["field"], c["N"], c["summary"]) == (field, N, summary) and c["seed"] in cfg.get("npe_members", [c["seed"]]):
            members[c["seed"]] = dd
    ens = npe.EnsemblePosterior([npe.load_posterior(members[s], prior) for s in sorted(members)])
    th0 = np.random.default_rng(cfg["theta0_seed"]).uniform(cfg["theta0_box"]["lo"], cfg["theta0_box"]["hi"], (cfg["n_theta0"], 2))
    d.mkdir(parents=True, exist_ok=True)
    lines = []
    tab, bands, maps, a1 = wp2.run_cell_m4(field, N, summary, th0, ens, cfg, cfg["profiles"], cfg["amplitudes"], tuple(cfg["K"]),
                                       cfg["S_truth"], cfg["S_direct"], cfg["n_forward"], cfg["n_fid"], cfg["n_alt"], 10, 200,
                                       cfg["n_truth"], 1, log=lines.append)
    bands.to_parquet(d / "bands.parquet")
    a1.to_parquet(d / "a1.parquet")
    (d / "log.txt").write_text("\n".join(lines) + f"\nmembers {sorted(members)}; {time.time() - t0:.0f} s\n")
    arrays = {f"{k}_{t}": v for t, m in maps.items() for k, v in m.items()}
    io.save_run(ROOT / "results", cfg["experiment"], cc, cfg["seed"], arrays=arrays, table=tab, wall_time=time.time() - t0,
                extra_meta={"members": sorted(members), "n_excluded": int((~tab[tab.design == 'paired'].drop_duplicates(["theta0_idx", "profile", "amp"]).included).sum())})
    return f"{field} N={N} {summary}: {len(tab) // (len(cfg['K']) * 8)} cases, {int((~tab.drop_duplicates(['theta0_idx', 'profile', 'amp']).included).sum())} excluded, {time.time() - t0:.0f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--processes", type=int)
    ap.add_argument("--threads")
    ap.add_argument("--only", nargs="*", help="field:N:summary")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    jobs = [(cfg, f, N, s, a.force) for f in cfg["fields"] for N in cfg["areas"] for s in cfg["summary_names"]]
    if a.only:
        jobs = [j for j in jobs if f"{j[1]}:{j[2]}:{j[3]}" in a.only]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.processes or cfg["processes"]) as ex:
        futs = {ex.submit(run_one, j): j for j in jobs}
        for fut in list(futs):
            try:
                print(f"[{time.time() - t0:6.0f} s] {fut.result()}", flush=True)
            except Exception:
                print("FAILED", futs[fut][1:4], traceback.format_exc(), flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
