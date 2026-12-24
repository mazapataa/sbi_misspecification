"""WP1: simulated geometry of Gaussian and lognormal fields (M2). One run per (field, N) cell.

Usage (from the repo root):
    python scripts/run_wp1.py configs/wp1_lognormal.yaml [--force] [--workers 8] [--cells lognormal:512 gaussian:64]

Each run writes results/wp1/wp1-<hash>-s<seed>/ with config.yaml, meta.json, arrays.npz (summaries only, shape
(settings, n_sims, d)) and results.parquet (geometry per summary x profile, with bootstrap intervals). A cell whose
meta.json exists is skipped unless --force. Never reads the sealed held-out files.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"  # one thread per worker; parallelism is across batches

import argparse
import time
from pathlib import Path

import numpy as np
import yaml

from msbi import io, simulate

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--cells", nargs="*", help="restrict to field:N cells, e.g. lognormal:512")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    workers = a.workers or cfg.get("workers", 1)
    root = ROOT / "results"
    cells = [(f, N) for f in cfg["fields"] for N in cfg["areas"]]
    if a.cells:
        want = {tuple(c.split(":")) for c in a.cells}
        cells = [(f, N) for f, N in cells if (f, str(N)) in want]
    for field, N in cells:
        cell_cfg = {k: v for k, v in cfg.items() if k not in ("workers", "areas", "fields")} | {"field": field, "N": N}
        d = root / cfg["experiment"] / io.run_id(cfg["experiment"], cell_cfg, cfg["seed"])
        if io.is_done(d) and not a.force:
            print(f"skip {field} N={N}: {d.name} exists", flush=True)
            continue
        t0 = time.time()
        print(f"run  {field} N={N} ({len(simulate.build_settings(cfg, N))} settings x {cfg['n_sims']} maps, {workers} workers)", flush=True)
        run = simulate.run_cell(field, N, cfg, workers=workers)
        t1 = time.time()
        df, boots = simulate.analyze_cell(field, N, run, cfg, B=cfg["bootstrap"]["B"], seed=cfg["bootstrap"]["seed"])
        arrays = dict(run["arrays"], edges=run["edges"], **{f"boot_{k}": v for k, v in boots.items()})
        out = io.save_run(root, cfg["experiment"], cell_cfg, cfg["seed"], arrays=arrays, table=df, wall_time=time.time() - t0,
                          extra_meta={"settings": run["settings"], "peak_reference": run["ref"], "nu_edges": run["nu_edges"], "sim_time_s": run["wall_time_s"],
                                      "workers": workers})
        (out / "log.txt").write_text(f"{field} N={N}: simulate {t1 - t0 - (time.time() - t1):.1f} s, analyse {time.time() - t1:.1f} s\n")
        print(f"done {field} N={N}: sim {run['wall_time_s']:.0f} s, analysis {time.time() - t1:.0f} s -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
