"""Runtime of ONE theta-dependent GoF null grid point (20,000 replicates + Pearson-Whittle statistics), per field type and N (PS), at theta = (0.5, 2.5).
Diagnostic only: the grid itself is not built."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import time
from pathlib import Path
import numpy as np, yaml
from msbi import checks, simulate, spectra

def main():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/wp2_npe.yaml").read_text())
    for field in ("gaussian", "lognormal"):
        for N in (64, 128):
            gb = spectra.lattice(N, N * cfg["pixel"], cfg["kmax"]).bins(20, 8)
            t0 = time.time()
            s = simulate.prior_summaries(field, N, cfg, np.tile((0.5, 2.5), (20000, 1)), tag=500, workers=4)["ps"]
            t1 = time.time()
            checks.critical_values(checks.null_statistics(s, gb))
            print(f"{field} N={N}: simulate {t1 - t0:.1f} s + statistic {time.time() - t1:.1f} s = {time.time() - t0:.1f} s per grid point (4 workers)", flush=True)

if __name__ == "__main__":
    main()
