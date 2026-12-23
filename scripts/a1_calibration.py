"""A1 rejection rate of the chi^2(j-2) goodness-of-fit rule with many draws (decision F follow-up).

Writes results/summary/a1_rejection.csv (small; committed). Usage: python scripts/a1_calibration.py [--R 16000]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from msbi import checks, spectra

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=16000)
    ap.add_argument("--chunk", type=int, default=2000)
    R, chunk = ap.parse_args().R, ap.parse_args().chunk
    rows = []
    for N in (64, 128, 256, 512):
        gb = spectra.lattice(N, N * spectra.PIXEL).bins()
        rates = np.mean([checks.gof_rejection_rates(gb, None, chunk, np.random.default_rng([2026, N, c])) for c in range(R // chunk)], axis=0)
        se = np.sqrt(0.05 * 0.95 / R)
        for j, r in zip(range(3, gb.B + 1), rates):
            rows.append(dict(N=N, j=j, R=R, rate=r, z_vs_0p05=(r - 0.05) / se))
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "summary" / "a1_rejection.csv"
    df.round(5).to_csv(out, index=False)
    print(df.groupby("N").rate.agg(["min", "max"]).round(4))
    print("wrote", out)


if __name__ == "__main__":
    main()
