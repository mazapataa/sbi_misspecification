"""M5: the CNN compressor + flow on lognormal 64^2 maps.

  python scripts/train_cnn.py data                              # cache the training / test maps (results/wp2cnn/*.npy)
  python scripts/train_cnn.py train --device mps --epochs 10 --seed 0 --name check_mps     # reduced-budget check run
  python scripts/train_cnn.py check-eval                        # MPS-versus-CPU criteria -> results/summary/m5_mps_check.csv
  python scripts/train_cnn.py train --device mps --epochs 50 --seed {0,1,2} --name seed{s}  # the full runs
  python scripts/train_cnn.py evaluate --names seed0 seed1 seed2                          # coverage on 5,000 fresh simulations

Wide prior (ln A in [-1, 1], n in [1, 3]), 5e4 training maps (45k train / 5k validation), ~2.5e6 passes at 50 epochs.
"""
import os
import sys

if "--threads" in sys.argv:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = sys.argv[sys.argv.index("--threads") + 1]

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from msbi import nets, npe, simulate

ROOT = Path(__file__).resolve().parents[1]
M5_DIR = os.environ.get("M5_DIR", "wp2cnn")   # m5-fix: "wp2cnn_norm" holds the normalized-map data and models; "wp2cnn" is the pre-fix record
SUF = "" if M5_DIR == "wp2cnn" else "_norm"
OUT = ROOT / "results" / M5_DIR
CFG = yaml.safe_load((ROOT / "configs" / "wp2_influence.yaml").read_text())
CFG = dict(CFG, batch=100)
LO, HI = CFG["prior"]["lo"], CFG["prior"]["hi"]
N = 64
SETS = {"train": (50000, 10), "check": (2000, 121), "test5000": (5000, 103)}   # n, seed tag


def theta_for(tag, n):
    return np.random.default_rng([CFG["seed"], 777, tag]).uniform(LO, HI, (n, 2))


def load(name):
    return np.load(OUT / f"{name}_maps.npy"), np.load(OUT / f"{name}_theta.npy")


def make_data(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (n, tag) in SETS.items():
        if (OUT / f"{name}_maps.npy").exists():
            continue
        th = theta_for(tag, n)
        np.save(OUT / f"{name}_maps.npy", simulate.prior_maps("lognormal", N, CFG, th, tag=tag, workers=workers))
        np.save(OUT / f"{name}_theta.npy", th)
        print("wrote", name, n, flush=True)


def train(a):
    maps, th = load("train")
    cnn, flow, info = nets.train_cnn(maps, th, LO, HI, seed=a.seed, device=a.device, epochs=a.epochs, patience=a.patience, log=lambda m: print(m, flush=True))
    d = OUT / a.name
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"cnn": cnn.state_dict(), "flow": flow.state_dict()}, d / "model.pt")
    info.pop("history", None)
    (d / "info.json").write_text(json.dumps(dict(info, seed=a.seed, epochs_budget=a.epochs, device=a.device)))
    print(json.dumps(info), flush=True)


def posterior(name, input="maps"):
    sd = torch.load(OUT / name / "model.pt")
    cnn, flow = nets.make_cnn(), nets.make_flow()
    cnn.load_state_dict(sd["cnn"]); flow.load_state_dict(sd["flow"])
    return nets.CnnPosterior(cnn, flow, LO, HI, input)


def check_eval():
    maps, th = load("check")
    lo, hi = np.array(LO), np.array(HI)
    res = {}
    for dev in ("cpu", "mps"):
        post = posterior(f"check_{dev}")
        torch.manual_seed(0)
        s = npe.sample_posterior(post, maps[:200], 1000)
        cal = npe.calibration(post, th, maps, n_post=1000, lo=lo, hi=hi, seed=0)
        res[dev] = dict(mean=s.mean(0), sd=s.std(0), rep=npe.coverage_report(cal["f_hpd"], cal["f_tarp"], len(th)), info=json.loads((OUT / f"check_{dev}" / "info.json").read_text()))
    d = np.abs(res["cpu"]["mean"] - res["mps"]["mean"]) / (0.5 * (res["cpu"]["sd"] + res["mps"]["sd"]))
    row = dict(mean_shift_over_sd_mean=d.mean(), mean_shift_over_sd_p95=np.percentile(d, 95), mean_shift_over_sd_max=d.max(),
               hpd68_cpu=res["cpu"]["rep"]["hpd68"], hpd68_mps=res["mps"]["rep"]["hpd68"], hpd95_cpu=res["cpu"]["rep"]["hpd95"], hpd95_mps=res["mps"]["rep"]["hpd95"],
               train_s_cpu=res["cpu"]["info"]["train_time_s"], train_s_mps=res["mps"]["info"]["train_time_s"],
               val_cpu=res["cpu"]["info"]["best_val"], val_mps=res["mps"]["info"]["best_val"])
    row["cov68_diff"], row["cov95_diff"] = abs(row["hpd68_cpu"] - row["hpd68_mps"]), abs(row["hpd95_cpu"] - row["hpd95_mps"])
    row["pass_means"] = bool(row["mean_shift_over_sd_mean"] <= 0.1)
    row["pass_coverage"] = bool(row["cov68_diff"] <= 0.03 and row["cov95_diff"] <= 0.03)
    row["pass"] = row["pass_means"] and row["pass_coverage"]
    pd.DataFrame([row]).round(4).to_csv(ROOT / "results" / "summary" / f"m5{SUF}_mps_check.csv", index=False)
    print({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})


def compare(pairs, tag="mps_vs_cpu_converged"):
    """Converged runs: the same seed trained on two devices, compared on the 2,000 check simulations (means within 0.1 posterior s.d.,
    coverage within 0.03: the plan's MPS-versus-CPU criteria at the full budget). pairs: ['cpu_seed0:mps_seed0', ...]."""
    maps, th = load("check")
    lo, hi = np.array(LO), np.array(HI)
    rows = []
    for pr in pairs:
        a, b = pr.split(":")
        r = {}
        for nm in (a, b):
            post = posterior(nm)
            torch.manual_seed(0)
            s = npe.sample_posterior(post, maps[:200], 1000)
            cal = npe.calibration(post, th, maps, n_post=1000, lo=lo, hi=hi, seed=0)
            r[nm] = (s.mean(0), s.std(0), npe.coverage_report(cal["f_hpd"], cal["f_tarp"], len(th)))
        d = np.abs(r[a][0] - r[b][0]) / (0.5 * (r[a][1] + r[b][1]))
        rows.append(dict(a=a, b=b, mean_shift_over_sd_mean=d.mean(), mean_shift_over_sd_p95=np.percentile(d, 95), hpd68_a=r[a][2]["hpd68"], hpd68_b=r[b][2]["hpd68"],
                         hpd95_a=r[a][2]["hpd95"], hpd95_b=r[b][2]["hpd95"], sd_ratio=float(np.mean(r[b][1] / r[a][1]))))
        rows[-1]["pass"] = bool(rows[-1]["mean_shift_over_sd_mean"] <= 0.1 and abs(rows[-1]["hpd68_a"] - rows[-1]["hpd68_b"]) <= 0.03 and abs(rows[-1]["hpd95_a"] - rows[-1]["hpd95_b"]) <= 0.03)
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(ROOT / "results" / "summary" / f"m5{SUF}_pairs_{tag}.csv", index=False)


def evaluate(names, tag="cnn"):
    maps, th = load("test5000")
    lo, hi = np.array(LO), np.array(HI)
    members = [posterior(n) for n in names]
    rows = []
    for lab, p in [(n, m) for n, m in zip(names, members)] + [("ensemble", npe.EnsemblePosterior(members))]:
        cal = npe.calibration(p, th, maps, n_post=1000, lo=lo, hi=hi, seed=0)
        rep = npe.coverage_report(cal["f_hpd"], cal["f_tarp"], len(th), tol=0.02)
        rows.append(dict(posterior=lab, hpd68=rep["hpd68"], hpd95=rep["hpd95"], tarp68=rep["tarp68"], tarp95=rep["tarp95"], z_std_lnA=cal["z_std"][0], z_std_n=cal["z_std"][1],
                         post_sd_lnA=cal["sd"][:, 0].mean(), post_sd_n=cal["sd"][:, 1].mean(), within_0p02=not rep["fail"]))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(ROOT / "results" / "summary" / f"m5{SUF}_cnn_coverage_{tag}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train", "check-eval", "evaluate", "compare"])
    ap.add_argument("--device", default="cpu"); ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="run"); ap.add_argument("--patience", type=int); ap.add_argument("--threads"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--names", nargs="*"); ap.add_argument("--tag", default="cnn")
    a = ap.parse_args()
    {"data": lambda: make_data(a.workers), "train": lambda: train(a), "check-eval": check_eval, "evaluate": lambda: evaluate(a.names, a.tag), "compare": lambda: compare(a.names, a.tag if a.tag != "cnn" else "mps_vs_cpu_converged")}[a.cmd]()
