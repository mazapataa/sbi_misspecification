"""M4c ladder (pre-registered in CLAUDE.md 3e): estimator (a) against references, per rung, S1/S2/S4/S5 at x1, 80,000 forward simulations, 3 seeds.
Writes results/summary/m4c_ladder.csv."""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "2"
from pathlib import Path

import pandas as pd

from msbi import ladder

ROOT = Path(__file__).resolve().parents[1]
rows = []
for variable in ("raw", "log"):
    for rung in ("L0", "L1", "L2", "L2m"):
        if rung == "L1" and variable == "log":
            continue          # in log variables the gamma variance is theta-independent: L1 is L0
        for seed in (1, 2, 3):
            rows += ladder.run_rung(64, variable, rung, n_fwd=80000, seed=seed)
        print(variable, rung, "done", flush=True)
df = pd.DataFrame(rows)
df.round(5).to_csv(ROOT / "results" / "summary" / "m4c_ladder.csv", index=False)
g = df.groupby(["variable", "rung", "profile"])[["err_vs_linear_projection", "err_vs_exact_derivative", "err_vs_per_mode_blin"]].agg(["mean", "std"])
print(g.round(4).to_string())
