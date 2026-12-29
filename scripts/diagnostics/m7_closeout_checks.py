"""Part A close-out checks (read-only on results/m7dev): (2) A1-matched 'none' error per cell vs sqrt(2/pi); (3) selection effect on the A1 prior-draw
coverage (all 800 vs the 405 included at 3 sigma vs matched A1). Case bootstrap B = 2000."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import make_m7_summary as M

t, nf = M.load()
t = M.add_inclusion(t)
n = t[t.remedy == "none"]
ref = np.sqrt(2 / np.pi)
rows = []
for cell, g in n[n.cls == "A1m"].groupby("cell"):
    m, lo, hi, k = M.boot(g.set_index("obs")[["err"]], np.zeros(len(g)))
    rows.append(dict(cell=cell, n_obs=k, err=m[0], lo=lo[0], hi=hi[0], minus_ref=m[0] - ref, ref_in_interval=bool(lo[0] <= ref <= hi[0])))
g = n[n.cls == "A1m"]
m, lo, hi, k = M.boot(g.set_index("obs")[["err"]], g.cell.to_numpy())
rows.append(dict(cell="pooled", n_obs=k, err=m[0], lo=lo[0], hi=hi[0], minus_ref=m[0] - ref, ref_in_interval=bool(lo[0] <= ref <= hi[0])))
f2 = pd.DataFrame(rows)
print(f"(2) A1 matched, none: mean |error|/sigma per cell vs sqrt(2/pi) = {ref:.4f}")
print(f2.round(4).to_string(index=False))
f2.round(4).to_csv(ROOT / "results/summary/m7_dev_noise_floor.csv", index=False)
rows = []
for label, d in (("A1 prior draws, all 800", n[n.cls == "A1p"]), ("A1 prior draws, included at 3 sigma", n[(n.cls == "A1p") & n.inc3]),
                 ("A1 prior draws, excluded at 3 sigma", n[(n.cls == "A1p") & ~n.inc3]), ("A1 matched (1,600)", n[n.cls == "A1m"])):
    W = d.set_index("obs")[["err", "c68", "c95"]]
    m, lo, hi, k = M.boot(W, d.cell.to_numpy())
    rows.append(dict(set=label, n=k, err=m[0], err_lo=lo[0], err_hi=hi[0], cov68_minus=m[1] - .68, c68_lo=lo[1] - .68, c68_hi=hi[1] - .68, cov95_minus=m[2] - .95, c95_lo=lo[2] - .95, c95_hi=hi[2] - .95))
f3 = pd.DataFrame(rows)
print("\n(3) none-NPE coverage (coverage - nominal) on A1 sets, [95% case bootstrap]")
for _, r in f3.iterrows():
    print(f"{r.set:38s} n={int(r.n):5d} err {r.err:.3f} [{r.err_lo:.3f},{r.err_hi:.3f}]  HPD68 {r.cov68_minus:+.3f} [{r.c68_lo:+.3f},{r.c68_hi:+.3f}]  HPD95 {r.cov95_minus:+.3f} [{r.c95_lo:+.3f},{r.c95_hi:+.3f}]")
f3.round(4).to_csv(ROOT / "results/summary/m7_dev_selection_check.csv", index=False)
print("non-finite:", nf)
