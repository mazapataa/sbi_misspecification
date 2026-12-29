"""Read-only: development values of the three re-registered section 4.4 statistics with bootstrap intervals (Part A table results/m7dev)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import make_m7_summary as M

B = 2000
rng = np.random.default_rng(0)
t, nf = M.load()
t = M.add_inclusion(t)
d1 = t[(t.cls == "D1") & t.inc3]
g = ["cell", "theta0_idx", "profile", "amp"]
bn = d1[d1.variant == "none"].groupby(g)[["err_lnA", "err_n"]].mean()
bc = d1[d1.variant == "corr_K5_post"].groupby(g)[["err_lnA", "err_n"]].mean().reindex(bn.index)
nn, nc = np.linalg.norm(bn, axis=1), np.linalg.norm(bc, axis=1)
a1 = t[(t.cls == "A1m") & (t.remedy == "none")].groupby(["cell", "theta0_idx"])[["err_lnA", "err_n"]].mean()
fl = np.linalg.norm(a1, axis=1)
print("(i) residual signed-bias norm vs A1 floor (K=5, theta_ref = posterior mean); 95% bootstrap over groups")
rows = []
for lo_ in (0.5, 1.0, 2.0):
    r = nc[nn >= lo_]
    br = np.array([np.median(r[rng.integers(0, len(r), len(r))]) for _ in range(B)])
    bf = np.array([np.median(fl[rng.integers(0, len(fl), len(fl))]) for _ in range(B)])
    m = np.median(r) - np.median(fl)
    bm = br - bf
    rows.append(dict(min_initial_bias=lo_, n_groups=len(r), residual=np.median(r), res_lo=np.percentile(br, 2.5), res_hi=np.percentile(br, 97.5),
                     floor=np.median(fl), floor_lo=np.percentile(bf, 2.5), floor_hi=np.percentile(bf, 97.5), margin=m, margin_lo=np.percentile(bm, 2.5),
                     margin_hi=np.percentile(bm, 97.5), pass_le_0p05=bool(m <= 0.05), upper_limit_pass=bool(np.percentile(bm, 97.5) <= 0.05)))
T = pd.DataFrame(rows); print(T.round(3).to_string(index=False)); T.round(4).to_csv(ROOT / "results/summary/m7_dev_44_residual.csv", index=False)
ps = pd.read_csv(ROOT / "results/summary/m7_dev_pstar_per_cell.csv")
s5 = ps[(ps.K == 5) & (ps.gain >= 0.3)].copy()
b = np.array([np.median(s5.pstar.to_numpy()[rng.integers(0, len(s5), len(s5))]) for _ in range(B)])
print(f"\n(ii) p* over the {len(s5)} groups with gain >= 0.3 (K=5): median {s5.pstar.median():.3f} [{np.percentile(b,2.5):.3f}, {np.percentile(b,97.5):.3f}] (bootstrap over groups); min {s5.pstar.min():.3f}, max {s5.pstar.max():.3f}")
print(s5.loc[[s5.pstar.idxmin(), s5.pstar.idxmax()], ["cell", "profile", "amp", "gain", "harm", "pstar", "pstar_lo", "pstar_hi"]].round(3).to_string())
print("   all groups' own 95% intervals inside [0.4, 0.6]:", int(((s5.pstar_lo >= 0.4) & (s5.pstar_hi <= 0.6)).sum()), "of", len(s5), "; min of lower limits", round(s5.pstar_lo.min(), 3), "max of upper limits", round(s5.pstar_hi.max(), 3))
s5.round(4).to_csv(ROOT / "results/summary/m7_dev_44_pstar_groups.csv", index=False)
d2 = t[(t.cls == "D2")]
rows = []
for (cell, a, b_), gg in d2.groupby(["cell", "theta_lnA", "theta_n"]):
    w = gg.pivot_table(index="rep", columns="remedy", values="err")
    d = (w["widen"] - w["none"]).to_numpy()
    bb = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    rows.append(dict(cell=cell, lnA=a, n=b_, diff=d.mean(), lo=np.percentile(bb, 2.5), hi=np.percentile(bb, 97.5)))
W = pd.DataFrame(rows)
print(f"\n(iii) widen - none D2 error over {len(W)} truth x cell cases: all negative: {bool((W['diff'] < 0).all())}; all intervals below 0: {bool((W.hi < 0).all())}")
w1 = W.loc[W['diff'].idxmax()]
print("   smallest margin (least negative):", w1.to_dict())
print("   range of differences: min %.3f, median %.3f, max %.3f; largest upper limit %.3f" % (W['diff'].min(), W['diff'].median(), W['diff'].max(), W.hi.max()))
W.round(4).to_csv(ROOT / "results/summary/m7_dev_44_widen_cases.csv", index=False)
