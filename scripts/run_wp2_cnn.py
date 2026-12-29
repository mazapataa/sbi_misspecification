"""M5: WP2 on the CNN summary (lognormal, N = 64): influence maps and baselines for one trained CNN seed.

Usage: python scripts/run_wp2_cnn.py cpu_seed0 [--only-theta0 0]
The summary is z = CNN(map) (16 numbers); the posterior is the flow q(theta | z) (CnnPosterior, input='z'); the template, J, C and the
influence maps live in z space. Paired and unpaired templates, K in {1, 5, 25}, flag fields, scale bands (one band per
1/4 of the 16 components is NOT meaningful for a learned summary: band decomposition is one band per component, not scale-ordered). 3-sigma inclusion is primary.
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "2"
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from msbi import io, nets, wp2

ROOT = Path(__file__).resolve().parents[1]
M5_DIR = os.environ.get("M5_DIR", "wp2cnn")   # m5-fix: "wp2cnn_norm" holds the normalized-map data and models; "wp2cnn" is the pre-fix record
SUF = "" if M5_DIR == "wp2cnn" else "_norm"
CFG = yaml.safe_load((ROOT / "configs" / "wp2_influence.yaml").read_text())


def main():
    name = sys.argv[1]
    torch.set_num_threads(2)
    sd = torch.load(ROOT / "results" / M5_DIR / name / "model.pt")
    cnn, flow = nets.make_cnn(), nets.make_flow()
    cnn.load_state_dict(sd["cnn"]); flow.load_state_dict(sd["flow"])
    post = nets.CnnPosterior(cnn, flow, CFG["prior"]["lo"], CFG["prior"]["hi"], input="z")
    cfg = dict(CFG, experiment="wp2cnninf")
    if "--n-theta0" in sys.argv:
        cfg["n_theta0"] = int(sys.argv[sys.argv.index("--n-theta0") + 1])
    if "--experiment" in sys.argv:
        cfg["experiment"] = sys.argv[sys.argv.index("--experiment") + 1]
    th0 = np.random.default_rng(cfg["theta0_seed"]).uniform(cfg["theta0_box"]["lo"], cfg["theta0_box"]["hi"], (cfg["n_theta0"], 2))
    t0 = time.time()
    prov = wp2.CnnProvider("lognormal", 64, dict(cfg, batch=25), ROOT / "results" / M5_DIR / name / "model.pt")
    lines = []
    tab, bands, maps, a1 = wp2.run_cell_m4("lognormal", 64, "cnn", th0, post, cfg, cfg["profiles"], cfg["amplitudes"], tuple(cfg["K"]), cfg["S_truth"], cfg["S_direct"],
                                           cfg["n_forward"], cfg["n_fid"], cfg["n_alt"], 10, 200, cfg["n_truth"], 1, log=lambda m: (lines.append(m), print(m, flush=True)), provider=prov)
    cc = dict({k: v for k, v in cfg.items() if k not in ("fields", "areas", "summary_names", "processes", "threads_per_process")}, field="lognormal", N=64, summary="cnn", cnn=name)
    d = ROOT / "results" / cfg["experiment"] / io.run_id(cfg["experiment"], cc, cfg["seed"])
    d.mkdir(parents=True, exist_ok=True)
    bands.to_parquet(d / "bands.parquet"); a1.to_parquet(d / "a1.parquet")
    io.save_run(ROOT / "results", cfg["experiment"], cc, cfg["seed"], arrays={f"{k}_{t}": v for t, m in maps.items() for k, v in m.items()}, table=tab,
                wall_time=time.time() - t0, extra_meta={"cnn": name})
    print(f"done {name}: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
