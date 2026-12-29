"""m5-fix D1: lognormal-only M4/M4b headline numbers, pre-fix (results/prefix_backup/wp2inf) against normalized (results/wp2inf).
4 sigma inclusion primary (as registered for M4), 3 sigma secondary. Median error [95% bootstrap CI] in the 0.1-1 sigma band; sign agreement;
unpaired K = 5 against the floor 1/(|b| sqrt(K)). Writes results/summary/m5fix_rerun_lognormal.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msbi import wp2

cfg = yaml.safe_load((ROOT / "configs/wp2_influence.yaml").read_text())
lo, hi = cfg["prior"]["lo"], cfg["prior"]["hi"]
rows = []
for lab, root in (("old", ROOT / "results/prefix_backup"), ("new", ROOT / "results")):
    for des in ("paired", "unpaired"):
        t, _ = wp2.load_m4(root, "wp2inf", des, where=lambda c: c["field"] == "lognormal")
        for rule, k in (("4sigma", 4), ("3sigma", 3)):
            tt = t[wp2.included_at(t, k, lo, hi)]
            band = tt[(tt.btrue_norm >= 0.1) & (tt.btrue_norm <= 1)]
            ncase = len(band[(band.K == 25) & (band.method == "infl_b")])
            for K in (1, 5, 25):
                for m in ("direct", "fisher", "infl_b", "infl_a"):
                    x = band[(band.K == K) & (band.method == m)].rel_err.to_numpy()
                    bs = np.median(np.random.default_rng(0).choice(x, (500, len(x))), axis=1)
                    rows.append(dict(set=lab, design=des, rule=rule, K=K, method=m, median=np.median(x), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n_band=ncase))
            if des == "unpaired" and rule == "4sigma":
                b5 = band[band.K == 5]
                for m in ("direct", "fisher", "infl_b", "infl_a"):
                    z = b5[b5.method == m]
                    fl = 1 / (z.btrue_norm * np.sqrt(5))
                    rows.append(dict(set=lab, design=des, rule=rule, K=5, method=m + "_over_floor", median=float(np.median(z.rel_err / fl)), n_band=ncase))
            if des == "paired" and rule == "4sigma":
                ex = tt[(tt.K == 25) & (tt.method == "infl_b")]
                rows.append(dict(set=lab, design=des, rule=rule, K=0, method="included_cases", median=len(ex), n_band=len(t[(t.K == 25) & (t.method == "infl_b")])))
df = pd.DataFrame(rows)
df.round(4).to_csv(ROOT / "results/summary/m5fix_rerun_lognormal.csv", index=False)
pd.set_option("display.width", 200)
for des in ("paired", "unpaired"):
    for rule in ("4sigma", "3sigma"):
        d = df[(df.design == des) & (df.rule == rule) & ~df.method.str.contains("over_floor|included")]
        d = d.assign(v=d.apply(lambda r: f"{r['median']:.3f} [{r.lo:.3f},{r.hi:.3f}]", axis=1))
        print(f"\n== lognormal, {des}, {rule}: band median error (n_band old/new = {df[(df.set=='old')&(df.design==des)&(df.rule==rule)].n_band.iloc[0]}/{df[(df.set=='new')&(df.design==des)&(df.rule==rule)].n_band.iloc[0]})")
        print(d.pivot_table(index=["method", "K"], columns="set", values="v", aggfunc="first")[["old", "new"]].to_string())
print(df[df.method.str.contains("over_floor|included")].to_string())
# sign agreement (paired, 4 sigma), lognormal
for lab, root in (("old", ROOT / "results/prefix_backup"), ("new", ROOT / "results")):
    t, _ = wp2.load_m4(root, "wp2inf", "paired", where=lambda c: c["field"] == "lognormal")
    t = t[wp2.included_at(t, 4, lo, hi)]
    print(lab, "sign agreement lognormal paired:", wp2.sign_table(t).round(4)[["method", "K", "sign_agreement"]].pivot(index="method", columns="K", values="sign_agreement").to_dict())
