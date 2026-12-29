"""Diagnostics on M6 (read-only): regenerates the run_wp3 test/training simulations with the same seeds and reports
 2. influence-feature redundancy, 4. scenario-bootstrap recall intervals (writes results/summary/m6_recall_bootstrap.csv), 5. misroute cost table."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, yaml
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from msbi import io, regimes as R
import run_wp3 as W

cfg = yaml.safe_load((ROOT / "configs/wp3_location.yaml").read_text())
tau, al, bt = cfg["tau"], cfg["alpha"], cfg["b_tol"]
specs = W.batch_specs(cfg)
run = io.load_run(io.list_runs(ROOT / "results", "wp3")[-1]); df = run.table
conf, pol = R.scenario_tables(df)
B = {}      # (n, regime, severity tuple) -> dict of per-dataset arrays
for n in cfg["n"]:
    tr = {}
    for k, (name, sev) in enumerate(specs):
        if "+" in name: continue
        M = cfg["M_train"] * (len([1 for s in specs if "+" not in s[0] and s[0] != "A1"]) // 3 if name == "A1" else 1)
        st = R.simulate(W.rng_for(cfg, n, k, 1), n, M, tau, **sev); f = R.features(st, n, tau)
        tr.setdefault(name, []).append((R.c2_cells(f, f["b_hat"], al, bt), R.c3_matrix(f, f)))
    y = np.concatenate([[nm] * len(c[0]) for nm, v in tr.items() for c in v]); cells = np.concatenate([c[0] for v in tr.values() for c in v])
    X = np.vstack([c[1] for v in tr.values() for c in v])
    c2 = R.LookupClassifier().fit(cells, y); c3 = R.fit_c3(X, y, seed=cfg["seed"])
    for k, (name, sev) in enumerate(specs):
        st = R.simulate(W.rng_for(cfg, n, k, 2), n, cfg["M_test"], tau, full=True, **sev); x = st.pop("x")
        f = R.features(st, n, tau)
        pr = {"C1": R.c1_labels(f, al, "p_model"), "C2": c2.predict(R.c2_cells(f, f["b_hat"], al, bt)), "C3": c3.predict(R.c3_matrix(f, f))}
        B[(n, name, tuple(sorted(sev.items())))] = dict(st=st, f=f, pr=pr, x=x)
        # sanity: identical to the stored run
        row = df[(df.kind == "pred") & (df.n == n) & (df.regime == name) & (df.classifier == "C2") & np.isclose(df.eps, sev.get("eps", 0.0)) & np.isclose(df.yshift, sev.get("yshift", 0.0))]
        row = row[np.isclose(row.offset.fillna(-1), sev.get("offset", -1))]
        assert abs(row.pred_A1.iloc[0] - np.mean(pr["C2"] == "A1")) < 1e-12, (n, name, sev)
print("regenerated simulations match the stored run (pred_A1 of C2 equal in all 54 x 3 batches)\n")

print("== 2. influence-feature redundancy")
rows = []
for n in cfg["n"]:
    keys = [k for k in B if k[0] == n]
    s2 = np.concatenate([B[k]["st"]["s2"] for k in keys]); b = np.concatenate([B[k]["f"]["b_hat"] for k in keys])
    c1 = np.concatenate([B[k]["pr"]["C1"] for k in keys]); c2l = np.concatenate([B[k]["pr"]["C2"] for k in keys])
    flag = np.abs(b) >= bt
    q = (bt / (n / (1 + n) * 5 * np.sqrt(n + 1)))            # eps_hat threshold
    qq = q * (1 - q) * 25                                       # s2 - 1 at that eps_hat
    s2star = 1 + qq
    best = max(((np.mean(flag == (s2 >= t)), t) for t in np.quantile(s2, np.linspace(0.001, 0.999, 999))), key=lambda z: z[0])
    rows.append(dict(n=n, datasets=len(s2), spearman_all=stats.spearmanr(np.abs(b), s2)[0], spearman_s2_gt1=stats.spearmanr(np.abs(b)[s2 > 1], s2[s2 > 1])[0],
                     frac_b_zero=np.mean(b == 0), s2_threshold_implied=s2star, flag_vs_s2_threshold_agreement=np.mean(flag == (s2 >= s2star)),
                     best_s2_threshold_agreement=best[0], best_threshold=best[1], flag_rate=flag.mean(), C1_eq_C2=np.mean(c1 == c2l)))
print(pd.DataFrame(rows).round(5).to_string(index=False))

print("\n== 4. per-class recall intervals, detectable subset (bootstrap over scenarios, B = 2000, seed 0) next to Wilson")
rng = np.random.default_rng(0); out = []
for clf in ("C1", "C2", "C3"):
    g = conf[(conf.classifier == clf) & conf.detectable]
    for l in R.LABELS:
        v = g[f"recall_{l}"].to_numpy(); bs = rng.choice(v, (2000, len(v))).mean(1)
        wl, wh = R.wilson(v.mean() * 4000 * len(v), 4000 * len(v))
        out.append(dict(classifier=clf, cls=l, scenarios=len(v), recall=v.mean(), boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5), wilson_lo=wl, wilson_hi=wh))
rb = pd.DataFrame(out); rb.round(4).to_csv(ROOT / "results/summary/m6_recall_bootstrap.csv", index=False); print(rb.round(3).to_string(index=False))

print("\n== 5. misroute cost: route_C2 minus always_robust, detectable scenarios, by true regime x routed remedy")
det = conf[(conf.classifier == "C2") & conf.detectable]
acc = defaultdict(float); tot_c2 = tot_rob = 0.0
cache = {}
def batch_err(key):
    if key not in cache:
        d = B[key]; n = key[0]; out_ = R.remedy_outcomes(d["st"], d["x"], n, tau)
        sd0 = (n + 1 / tau ** 2) ** -0.5
        cache[key] = {r: np.abs(out_[r]["mean"] - d["st"]["mu"]) / sd0 for r in R.REMEDIES}
    return cache[key]
for _, s in det.iterrows():
    for reg, sev in (("A1", {}), ("D1", dict(eps=s.eps)), ("D2", dict(offset=s.offset)), ("D3", dict(yshift=s.yshift))):
        key = (int(s.n), reg, tuple(sorted({k: (float(v) if not isinstance(v, str) else v) for k, v in sev.items()}.items())))
        key = next(k for k in B if k[0] == key[0] and k[1] == reg and all(np.isclose(a[1], b[1]) for a, b in zip(k[2], key[2])))
        e = batch_err(key); routed = np.array([R.ROUTE[l] for l in B[key]["pr"]["C2"]])
        for r in R.REMEDIES:
            m = routed == r
            if m.any():
                acc[(reg, r, "n")] += m.mean() / 4 / len(det)
                acc[(reg, r, "route")] += e[r][m].sum() / len(m) / 4 / len(det)
                acc[(reg, r, "robust")] += e["robust"][m].sum() / len(m) / 4 / len(det)
rows = []
for reg in R.LABELS:
    for r in R.REMEDIES:
        if (reg, r, "n") in acc:
            rows.append(dict(true_regime=reg, routed_remedy=r, weight=acc[(reg, r, "n")] * 4, contrib_route_C2=acc[(reg, r, "route")], contrib_always_robust=acc[(reg, r, "robust")],
                             gap=acc[(reg, r, "route")] - acc[(reg, r, "robust")]))
t = pd.DataFrame(rows); print(t.round(4).to_string(index=False))
tot = t.gap.sum(); print(f"\nsum of gaps = {tot:.4f} (stored table: route_C2 - always_robust = 0.0975)")
d1 = t[(t.true_regime == "D1") & (t.routed_remedy != "robust")].gap.sum()
print(f"true D1 routed away from robust: {d1:.4f} = {100 * d1 / tot:.1f}% of the gap; true D1 total {t[t.true_regime=='D1'].gap.sum():.4f}; other regimes {t[t.true_regime!='D1'].gap.sum():.4f}")
print(t.groupby("true_regime").gap.sum().round(4).to_string())
