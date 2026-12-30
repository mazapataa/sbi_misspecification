"""M7b stage 2 (b): D and the uncorrected NPE bias of the four DEV candidate profiles (Kb, Ks, Pc, Pt; configs/m7b_dev.yaml). Dev only.

Per profile x strength x summary x field x N, at theta = (0, 2) and at the five M7 theta0:
  * sigma = the `none` posterior s.d. at the mean base log summary at theta (100 maps; raw flow samples, 2000 samples, seed 17), as in M7;
  * D = msbi.m7.template_sensitivity: central differences with step 1 sigma_k, K = 100 paired runs (one tag for every point, the base
    and every profile), Fisher projector at theta (C from 1,000 base maps); 90% bootstrap interval (B = 1000) at (0, 2) only;
  * uncorrected bias = norm of the mean over 40 realizations of (posterior mean - theta) / sigma, base NPE ensemble projected onto the
    box (as M7's `none`), 1000 samples; realizations use the M7 observation seeds (tag 1000 + theta0 index; tag 1100 at (0, 2)).
Writes results/summary/m7b_s2b_D_dev_by_theta.csv (one row per theta) and results/summary/m7b_s2b_D_dev.csv (per cell: D at (0, 2) with
its interval, D range over the five theta0, bias at (0, 2) and median over the five theta0).

    python scripts/m7b_s2b_D_dev.py [--processes 4]
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "2"

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from msbi import m7, m7b, simulate  # noqa: E402

SUMMARIES = ("ps", "l1")


def configs():
    c2 = yaml.safe_load((ROOT / "configs" / "m7b_dev.yaml").read_text())
    c1 = yaml.safe_load((ROOT / c2["base_config"]).read_text())
    return c1, c2


def thetas(c1, c2):
    th0 = np.random.default_rng(c1["theta0_seed"]).uniform(c1["theta0_box"]["lo"], c1["theta0_box"]["hi"], (c1["n_theta0"], 2))
    return [(-1, np.array(c2["theta_D"], float))] + [(t, th0[t]) for t in range(len(th0))]


def profile_settings(c2):
    return [(p, float(a)) for p, v in c2["profiles"].items() for a in v["strengths"]]


def c_ref_for(c1, c2, field, N):
    pc = c2["pt_cref"]
    return float(m7b.final_maps(field, N, c1, np.tile(pc["theta"], (pc["n_maps"], 1)), pc["tag"]).std(axis=(-2, -1)).mean())


def run(args):
    field, N = args
    torch.set_num_threads(2)
    import run_m7_dev as RD
    c1, c2 = configs()
    t0 = time.time()
    spec = simulate.make_spec(N, c1)
    cref = c_ref_for(c1, c2, field, N)
    D_cfg, bcfg = c2["D"], c2["bias"]
    ens = {s: RD.load_ensemble(c1["base_npe_experiment"], field, N, s, c1["prior"]["lo"], c1["prior"]["hi"]) for s in SUMMARIES}
    raw = {s: m7.BoxEnsemble(e, c1["prior"]["lo"], c1["prior"]["hi"], project=False) for s, e in ens.items()}
    proj = {s: m7.BoxEnsemble(e, c1["prior"]["lo"], c1["prior"]["hi"]) for s, e in ens.items()}
    settings = profile_settings(c2)
    rows = []
    for t, th in thetas(c1, c2):
        xm = m7b.summaries_all(field, N, c1, np.tile(th, (D_cfg["n_sigma"], 1)), D_cfg["tags"]["sigma"], spec=spec)
        sig = {s: m7.posterior_sd(raw[s], xm[s].mean(0, keepdims=True), 2000, 17)[0].astype(float) for s in SUMMARIES}
        s_fid = m7b.summaries_all(field, N, c1, np.tile(th, (D_cfg["n_fid"], 1)), D_cfg["tags"]["fid"], spec=spec)
        # uncorrected bias: 40 realizations per setting, both summaries from the same maps
        tag_obs = bcfg["tag_center"] if t < 0 else bcfg["tag_theta0"] + t
        thr = np.tile(th, (bcfg["n_real"], 1))
        bias = {}
        for p, a in settings:
            x = m7b.summaries_all(field, N, c1, thr, tag_obs, p, a, spec=spec, c_ref=cref)
            for s in SUMMARIES:
                mean = m7.draw(proj[s], x[s], c1["S"], c2["remedy"]["seed_none"]).mean(0).numpy()
                bias[(p, a, s)] = float(np.linalg.norm(((mean - th) / sig[s]).mean(0)))
        K = D_cfg["K"]
        base_pm = {s: np.zeros((2, 2, K, s_fid[s].shape[1])) for s in SUMMARIES}
        alt = {(pa, s): np.zeros_like(base_pm[s]) for pa in settings for s in SUMMARIES}
        for s in SUMMARIES:                      # step 1 sigma_k of each summary's NPE; one map set per point serves both summaries when sigmas match
            for k in range(2):
                for j, sgn in enumerate((-1, 1)):
                    thp = np.tile(th + sgn * sig[s][k] * np.eye(2)[k], (K, 1))
                    base_pm[s][k, j] = m7b.summaries_all(field, N, c1, thp, D_cfg["tags"]["points"], spec=spec, names=(s,))[s]
                    for p, a in settings:
                        alt[((p, a), s)][k, j] = m7b.summaries_all(field, N, c1, thp, D_cfg["tags"]["points"], p, a, spec=spec, c_ref=cref, names=(s,))[s]
        for s in SUMMARIES:
            for p, a in settings:
                r = m7.template_sensitivity(alt[((p, a), s)] - base_pm[s], base_pm[s], s_fid[s], sig[s], B=D_cfg["B"] if t < 0 else 0, rng=np.random.default_rng(0))
                rows.append(dict(label="dev", profile=p, strength=a, summary=s, field=field, N=N, theta_idx=t, theta_lnA=th[0], theta_n=th[1],
                                 sigma_lnA=sig[s][0], sigma_n=sig[s][1], D=r["D"], D_lo90=r["D_lo"], D_hi90=r["D_hi"], bias=bias[(p, a, s)],
                                 pt_c_ref=cref if p == "Pt" else np.nan))
    return pd.DataFrame(rows), f"{field} N={N}: {len(rows)} rows, {time.time() - t0:.0f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args()
    c1, _ = configs()
    t0 = time.time()
    jobs = [(f, N) for f in c1["fields"] for N in c1["areas"]]
    out = []
    with ProcessPoolExecutor(max_workers=a.processes) as ex:
        for df, msg in ex.map(run, jobs):
            out.append(df)
            print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)
    long = pd.concat(out, ignore_index=True)
    long.to_csv(ROOT / "results" / "summary" / "m7b_s2b_D_dev_by_theta.csv", index=False)
    key = ["profile", "strength", "summary", "field", "N"]
    c = long[long.theta_idx < 0].set_index(key)
    f5 = long[long.theta_idx >= 0].groupby(key)
    wide = pd.DataFrame(dict(label="dev", D_theta0=c.D, D_lo90=c.D_lo90, D_hi90=c.D_hi90, D_min_5theta0=f5.D.min(), D_max_5theta0=f5.D.max(),
                             bias_theta0=c.bias, bias_median_5theta0=f5.bias.median(), bias_max_5theta0=f5.bias.max())).reset_index()
    wide["D_class"] = np.where(wide.D_theta0 >= 0.1, "high (>= 0.1)", np.where(wide.D_theta0 <= 0.03, "low (<= 0.03)", "middle"))
    wide.to_csv(ROOT / "results" / "summary" / "m7b_s2b_D_dev.csv", index=False)
    print(f"NaN: D {int(long.D.isna().sum())}, D interval {int(c[['D_lo90', 'D_hi90']].isna().sum().sum())}, bias {int(long.bias.isna().sum())}; wall {time.time() - t0:.0f} s")
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(wide.drop(columns="label").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
