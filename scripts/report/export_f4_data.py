"""M8 P3b: export the per-seed HPD coverage curves drawn in report figure F4 to a committed CSV.

Reads the local run arrays results/wp2npe2/<run>/arrays.npz (gitignored; read-only) and writes
report/data/F4_coverage_curves.csv: one row per (configuration, seed, nominal level) with the empirical coverage
mean(f_hpd <= level) on that NPE's held-in test set. The header comment gives the SHA-256 of every source arrays.npz.
Row order follows msbi.io.list_runs (the order in which F4 draws the curves, so colours are unchanged).

Usage: python scripts/report/export_f4_data.py
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from msbi import io

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "data" / "F4_coverage_curves.csv"
LEVELS = np.linspace(0, 1, 101)


def main():
    rows, head = [], []
    for d in io.list_runs(ROOT / "results", "wp2npe2"):
        r = io.load_run(d)
        c = r.config
        npz = Path(d) / "arrays.npz"
        head.append(f"# sha256 {hashlib.sha256(npz.read_bytes()).hexdigest()}  {npz.relative_to(ROOT)}  ({c['field']}, N={c['N']}, {c['summary']}, seed {c['seed']})")
        fh = r.arrays["f_hpd"]
        for lv in LEVELS:
            rows.append(dict(field=c["field"], N=c["N"], summary=c["summary"], seed=c["seed"], level=round(float(lv), 2),
                             coverage=float((fh <= lv).mean()), n_test=len(fh)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        f.write("# F4 per-seed HPD coverage curves: coverage = mean(f_hpd <= level) on each NPE's held-in test set (npe.calibration).\n")
        f.write("# Written by scripts/report/export_f4_data.py from the local run arrays (gitignored); sources and SHA-256:\n")
        f.write("\n".join(head) + "\n")
        pd.DataFrame(rows).to_csv(f, index=False, float_format="%.6g")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} rows from {len(head)} runs")


if __name__ == "__main__":
    main()
