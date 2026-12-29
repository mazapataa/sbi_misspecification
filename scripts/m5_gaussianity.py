"""Gaussianity of the whitened summaries at the fiducial (M5): per-component skewness and excess kurtosis and Mardia's multivariate
statistics, for the log PS and log l1 along the sigma_G^2 scan (the M4b (c) curve) and for the CNN summary on the standard lognormal field.
Usage: python scripts/m5_gaussianity.py [cnn model names ...]   -> results/summary/m5_gaussianity.csv (rows are merged by (field, sigma_G2, summary))."""
import os
import sys

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from msbi import fields, simulate, spectra

ROOT = Path(__file__).resolve().parents[1]
M5_DIR = os.environ.get("M5_DIR", "wp2cnn")   # m5-fix: "wp2cnn_norm" holds the normalized-map data and models; "wp2cnn" is the pre-fix record
SUF = "" if M5_DIR == "wp2cnn" else "_norm"
CFG = dict(yaml.safe_load((ROOT / "configs" / "wp2_influence.yaml").read_text()), batch=8)
N, NS = 64, 5000


def measures(X):
    n, p = X.shape
    Z = np.linalg.solve(np.linalg.cholesky(np.cov(X, rowvar=False)), (X - X.mean(0)).T).T
    sk, ku = stats.skew(Z, axis=0), stats.kurtosis(Z, axis=0)
    b1 = ((Z @ Z.T) ** 3).mean()                      # Mardia skewness
    b2 = ((Z * Z).sum(1) ** 2).mean()                 # Mardia kurtosis
    df = p * (p + 1) * (p + 2) / 6
    zk = (b2 - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)
    return dict(p=p, mean_abs_skew=np.abs(sk).mean(), max_abs_skew=np.abs(sk).max(), mean_abs_exkurt=np.abs(ku).mean(), max_abs_exkurt=np.abs(ku).max(),
                mardia_skew=b1, mardia_skew_p=stats.chi2.sf(n * b1 / 6, df), mardia_kurt_ratio=b2 / (p * (p + 2)), mardia_kurt_z=zk, mardia_kurt_p=2 * stats.norm.sf(abs(zk)))


def main(cnn_names):
    out = ROOT / "results" / "summary" / f"m5{SUF}_gaussianity.csv"
    rows = []
    fid = [("fid", tuple(spectra.TH0), None)]
    P0 = lambda k: np.where(k > 0, np.abs(k) ** -2.0, 0.0)
    sg_std = fields.gaussian_variance(P0, fields.Grid(N, N * CFG["pixel"]))
    for field, sig in (("gaussian", 0.0), ("lognormal", 0.1), ("lognormal", 0.3), ("lognormal", None), ("lognormal", 0.6), ("lognormal", 1.0)):
        c = dict(CFG, lognormal_sigma2=sig) if sig else CFG
        if field == "lognormal" and sig is None:
            sig = float(sg_std)
        arr = simulate.run_cell(field, N, c, 8, fid, n_sims=NS, seed_tag=600)["arrays"]
        for s in ("ps", "l1"):
            rows.append(dict(field=field, sigma_G2=sig, summary=s, **measures(np.log(arr[s][0]))))
        print(field, sig, flush=True)
    for nm in cnn_names:
        arr = simulate.run_cell("lognormal", N, CFG, 8, fid, n_sims=NS, seed_tag=600, spec=simulate.CnnSpec(ROOT / "results" / M5_DIR / nm / "model.pt"))["arrays"]["cnn"]
        rows.append(dict(field="lognormal", sigma_G2=float(sg_std), summary=f"cnn:{nm}", **measures(arr[0])))
        print("cnn", nm, flush=True)
    new = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        key = ["field", "sigma_G2", "summary"]
        new = pd.concat([old[~old.set_index(key).index.isin(new.set_index(key).index)], new], ignore_index=True)
    new.round(4).to_csv(out, index=False)
    print(new.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
