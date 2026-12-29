"""m5-fix F4: WP2 tables for the CNN summary trained on per-map-normalized lognormal maps (experiment m5fix_cnninf).
Primary = the 3 MPS seeds pooled (cases pooled over seeds); the CPU seed is the cross-check. 3-sigma inclusion is primary (CLAUDE.md 3e).
Writes results/summary/m5fix_wp2_cnn_*.csv and prints them."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msbi import io, wp2

S = ROOT / "results" / "summary"
cfg = yaml.safe_load((ROOT / "configs" / "wp2_influence.yaml").read_text())
PRIMARY, CROSS = ["mps_seed0", "mps_seed1", "mps_seed2"], ["cpu_seed0"]
done = {io.load_run(d).config["cnn"] for d in io.list_runs(ROOT / "results", "m5fix_cnninf")}


def load(name, design):
    t, _ = wp2.load_m4(ROOT / "results", experiment="m5fix_cnninf", design=design, where=lambda c: c.get("cnn") == name)
    t["included"] = t["included_3sigma"]
    t["field"] = f"lognormal|{name}"
    return t


def pooled(names, design):
    return pd.concat([load(n, design) for n in names if n in done], ignore_index=True)


me, fl, ub, md = [], [], [], []
for label, names in (("primary: 3 MPS seeds pooled", PRIMARY), ("cross-check: CPU seed 0", CROSS)) + tuple((f"seed {n}", [n]) for n in PRIMARY):
    names = [n for n in names if n in done]
    if not names:
        continue
    tp, tu = pooled(names, "paired"), pooled(names, "unpaired")
    c = tp[(tp.K == 25) & (tp.method == "infl_b")]
    info = dict(set=label, cases=len(c), included3=int(c.included.sum()), included4=int(wp2.included_at(c, 4, cfg["prior"]["lo"], cfg["prior"]["hi"]).sum()),
                b_p10=np.percentile(c[c.included].btrue_norm, 10), b_p50=np.percentile(c[c.included].btrue_norm, 50), b_p90=np.percentile(c[c.included].btrue_norm, 90),
                band_cases=int(((c.btrue_norm >= .1) & (c.btrue_norm <= 1) & c.included).sum()), first_order_fail_cases=int(c[c.included].first_order_fails.sum()))
    md.append(info)
    me.append(wp2.median_error_table(tp, B=500).assign(set=label))
    if label.startswith(("primary", "cross")):
        fl.append(pd.concat([wp2.flag_v2_table(tp, K=K, design="paired", B=300) for K in (1, 5, 25)]).query("subset == 'all'").assign(set=label))
        eb = wp2.error_by_bin(tu[tu.K == 5])
        eb["set"] = label
        ub.append(eb)
cases = pd.DataFrame(md)
out_me, out_fl, out_ub = pd.concat(me), pd.concat(fl), pd.concat(ub)
cases.round(3).to_csv(S / "m5fix_wp2_cnn_cases.csv", index=False)
out_me.round(4).to_csv(S / "m5fix_wp2_cnn_median_error.csv", index=False)
out_fl.round(4).to_csv(S / "m5fix_wp2_cnn_flag_v2.csv", index=False)
out_ub.round(4).to_csv(S / "m5fix_wp2_cnn_unpaired_K5.csv", index=False)
# influence-map agreement
rows = []
for d in io.list_runs(ROOT / "results", "m5fix_cnninf"):
    r = io.load_run(d)
    for k in range(r.config["n_theta0"]):
        Ia, Ib = r.arrays[f"Ia_{k}"], r.arrays[f"Ib_{k}"]
        rows.append(dict(cnn=r.config["cnn"], theta0=k, map_rel_diff=np.linalg.norm(Ia - Ib) / np.linalg.norm(Ib), sigma_lnA=r.arrays[f"sigma_{k}"][0], sigma_n=r.arrays[f"sigma_{k}"][1]))
mp = pd.DataFrame(rows)
mp.round(4).to_csv(S / "m5fix_wp2_cnn_map_difference.csv", index=False)
print(cases.round(3).to_string(index=False))
for lab, g in out_me.groupby("set", sort=False):
    print(f"\n== {lab}")
    for sub in ("band", "overall"):
        m = g[g["subset"] == sub]
        print(f"paired, {sub} (n = {m.n_cases.iloc[0]}):")
        print(m.assign(v=m.apply(lambda r: f"{r['median']:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)).pivot(index="method", columns="K", values="v").loc[["direct", "fisher", "infl_a", "infl_b"]].to_string())
print("\nflag v2 (paired, 'all'):"); print(out_fl[["set", "K", "n_cases", "n_fail", "hit_rate", "hit_lo", "hit_hi", "false_alarm", "fa_lo", "fa_hi"]].round(3).to_string(index=False))
print("\nunpaired K = 5, median error by |b| bin against the floor 1/(|b| sqrt(K)):")
for lab, g in out_ub.groupby("set", sort=False):
    print(lab); print(g[["bin", "direct", "fisher", "infl_a", "infl_b", "curve", "n"]].round(3).to_string(index=False))
    r = g[["direct", "fisher", "infl_b"]].div(g.curve, axis=0)
    print("measured/floor (direct, Fisher, map b): range", round(float(r.min().min()), 2), "-", round(float(r.max().max()), 2), "| median", round(float(np.nanmedian(r.to_numpy())), 2))
print("\nmap difference ||I_a - I_b|| / ||I_b||:"); print(mp.groupby("cnn")[["map_rel_diff", "sigma_lnA", "sigma_n"]].agg(["median", "min", "max"]).round(3).to_string())
