"""DP1 conditional (M5): gamma^2 of the CNN summary on lognormal fields, S1-S5 (+ T1, O1), N = 64, 128, 256, 512, with the WP1 machinery
(2,000 fiducial maps, central differences with common random numbers, Hartlap-corrected C, bootstrap). The CNN trained at 64^2 is applied to larger
maps (global pooling): areas > 64^2 are an extrapolation. Usage: python scripts/run_cnn_gamma2.py cpu_seed0 [--workers 6]
Writes results/summary/m5_cnn_gamma2_<name>.csv. Re-open M2b if any S1-S5 cell reaches gamma^2 >= 280."""
import os
import sys

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from msbi import geometry, simulate

ROOT = Path(__file__).resolve().parents[1]
M5_DIR = os.environ.get("M5_DIR", "wp2cnn")   # m5-fix: "wp2cnn_norm" holds the normalized-map data and models; "wp2cnn" is the pre-fix record
SUF = "" if M5_DIR == "wp2cnn" else "_norm"


def main():
    name = sys.argv[1]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6  # (N = 64 only for the m5-fix rerun: the CNN is trained at 64^2)
    cfg = yaml.safe_load((ROOT / "configs" / "wp1_lognormal.yaml").read_text())
    rows = []
    areas = [int(a) for a in sys.argv[sys.argv.index("--areas") + 1:] if a.isdigit()] if "--areas" in sys.argv else cfg["areas"]   # m5-fix: --areas 64
    for N in areas:
        c = dict(cfg, batch=8)
        spec = simulate.CnnSpec(ROOT / "results" / M5_DIR / name / "model.pt")
        settings = [s for s in simulate.build_settings(dict(c, half_step_check_max_N=0), N)]
        run = simulate.run_cell("lognormal", N, c, workers, settings, n_sims=cfg["n_sims"], seed_tag=0, spec=spec)
        a, names = run["arrays"]["cnn"], run["settings"]
        at = {n: i for i, n in enumerate(names)}
        h = np.asarray(cfg["h"], float)
        s_fid = a[at["fid"]]
        s_pm = np.stack([np.stack([a[at[f"p{i}-"]], a[at[f"p{i}+"]]]) for i in range(2)])
        s_alt = {p: a[at[p]] for p in cfg["profiles"]}
        est = geometry.estimate_geometry(s_fid, s_pm, h, s_alt)
        boot = geometry.bootstrap_geometry(s_fid, s_pm, h, s_alt, 200, np.random.default_rng([7, N]))
        for p, g in est.items():
            lo, hi = np.nanpercentile(boot[p][:, geometry.METRICS.index("gamma2")], [2.5, 97.5])
            rows.append(dict(cnn=name, N=N, profile=p, d_eff=g.d_eff, b_lnA=g.b[0], b_n=g.b[1], lam=g.lam, gamma2=g.gamma2, gamma2_lo=lo, gamma2_hi=hi, gamma2_M=g.gamma2_M))
        print(N, "done", flush=True)
    df = pd.DataFrame(rows)
    df.round(5).to_csv(ROOT / "results" / "summary" / f"m5{SUF}_cnn_gamma2_{name}.csv", index=False)
    s15 = df[df.profile.isin(["S1", "S2", "S3", "S4", "S5"])]
    print(s15.pivot(index="profile", columns="N", values="gamma2").round(4).to_string())
    print("max gamma2 over S1-S5:", round(s15.gamma2.max(), 4), "| max upper limit:", round(s15.gamma2_hi.max(), 4), "| reaches 280:", bool((s15.gamma2 >= 280).any()))


if __name__ == "__main__":
    main()
