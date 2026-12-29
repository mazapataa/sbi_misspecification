"""Development values of the p = 0.5 mixture row (CLAUDE.md sec. 4.4 / 3k): coverage error at pi in {0,.25,.5,.75,1}, and max over pi of the loss; cluster bootstrap as in the addendum."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import make_m7_mixture_summary as M
t, _ = M.load()
t["cluster"] = t.cell + "|" + t.theta0_idx.astype(str) + "|" + t.rep.astype(str)
cols = [f"{m}{X}_{v}" for m in ("err", "c68", "c95") for X in "AD" for v in ("none", "corr", "mix50")]
cl = t.groupby("cluster"); C = cl[cols].mean(); ids = C.index
cell = cl.cell.first().to_numpy(); rng = np.random.default_rng(0)
parts = [np.where(cell == c)[0] for c in np.unique(cell)]
idx = np.stack([np.concatenate([p[rng.integers(0, len(p), len(p))] for p in parts]) for _ in range(M.B)])
def stat(get):                      # get(mean_series_like) -> value; returns point, boot
    pt = C.mean(); b = pd.DataFrame({c: C[c].to_numpy()[idx].mean(1) for c in cols})
    return get(pt), get(b)
pis = (0, .25, .5, .75, 1)
loss = lambda v, pi: (lambda s: pi * s[f"errD_{v}"] + (1 - pi) * s[f"errA_{v}"])
cov = lambda m, nom, pi: (lambda s: pi * s[f"{m}D_mix50"] + (1 - pi) * s[f"{m}A_mix50"] - nom)
rows = []
for pi in pis:
    for m, nom in (("c68", .68), ("c95", .95)):
        p_, b = stat(cov(m, nom, pi)); rows.append(dict(item=f"{m} error at pi={pi}", value=p_, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
mx = lambda v: (lambda s: np.maximum.reduce([loss(v, pi)(s) for pi in pis]))
res = {}
for v in ("none", "corr", "mix50"):
    p_, b = stat(mx(v)); res[v] = (p_, b); rows.append(dict(item=f"max-over-pi loss {v}", value=p_, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
d_p = res["mix50"][0] - min(res["none"][0], res["corr"][0]); d_b = res["mix50"][1] - np.minimum(res["none"][1], res["corr"][1])
rows.append(dict(item="max-loss(mix50) - min(max-loss(none), max-loss(corr))", value=d_p, lo=np.percentile(d_b, 2.5), hi=np.percentile(d_b, 97.5)))
worst = max(abs(r["value"]) for r in rows if "error at" in r["item"])
rows.append(dict(item="max |coverage error| over pi and level", value=worst, lo=np.nan, hi=np.nan))
T = pd.DataFrame(rows); print(T.round(4).to_string(index=False)); T.round(4).to_csv(ROOT / "results/summary/m7_dev_mix50_row.csv", index=False)
print("PASS coverage:", worst <= 0.03, " PASS max-loss:", d_p < 0)
