"""m5-fix D3: ||I_a - I_b|| / ||I_b|| (old metric) next to the whitened ||(I_a - I_b) C^{1/2}||_F / ||I_b C^{1/2}||_F, for every summary
(PS, l1 on both field types, CNN). The whitened version is the headline metric from now on. Writes results/summary/m5fix_map_difference_whitened.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msbi import influence, io

rows = []
for exp in ("wp2inf", "m5fix_cnninf"):
    for d in io.list_runs(ROOT / "results", exp):
        r = io.load_run(d)
        c = r.config
        lab = c["cnn"] if exp == "m5fix_cnninf" else c["summary"]
        for k in range(c["n_theta0"]):
            Ia, Ib, Ci = r.arrays[f"Ia_{k}"], r.arrays[f"Ib_{k}"], r.arrays[f"Cinv_{k}"]
            rows.append(dict(experiment=exp, field=c["field"], N=c["N"], summary=lab, theta0=k, dim=Ib.shape[1],
                             old_unweighted=np.linalg.norm(Ia - Ib) / np.linalg.norm(Ib), whitened=influence.whitened_map_difference(Ia, Ib, Ci)))
df = pd.DataFrame(rows)
df.round(4).to_csv(ROOT / "results/summary/m5fix_map_difference_whitened.csv", index=False)
print(df.groupby(["experiment", "field", "N", "summary"])[["old_unweighted", "whitened"]].agg(["median", "min", "max"]).round(3).to_string())
