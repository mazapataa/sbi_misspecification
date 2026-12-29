"""M6: WP3 analytic grid on the location model. Usage: python scripts/run_wp3.py configs/wp3_location.yaml [--force]

Per n: independent training batches (C2 lookup table, C3 gradient boosting) pooled over the severity grid; test batches of M_test datasets per
(regime, severity); the C1 / C1x / C2 / C3 label counts; the power of each check; and the outcome (error, coverage) of every remedy and every
routing policy (always-on none / widen / robust, routed by C1 / C2 / C3, oracle). Writes results/wp3/<run_id>/{results.parquet, arrays.npz}.
Scenario-level confusion matrices are assembled from the batches by msbi.regimes (a scenario is one severity per regime at one n).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from msbi import io, regimes as R

ROOT = Path(__file__).resolve().parents[1]


def batch_specs(cfg):
    """(regime name, severity dict) for A1, D1, D2, D3 and the mixtures."""
    s = [("A1", {})]
    s += [("D1", dict(eps=e)) for e in cfg["eps"]]
    s += [("D2", dict(offset=o)) for o in cfg["offset"]]
    s += [("D3", dict(yshift=y)) for y in cfg["yshift"]]
    s += [(m["name"], {k: v for k, v in m.items() if k != "name"}) for m in cfg["mixtures"]]
    return s


def rng_for(cfg, n, k, role):
    return np.random.default_rng([cfg["seed"], n, k, role])


def metrics(out, mu, n, tau):
    e = R.outcome_arrays(out, mu)
    sd0 = (n + 1 / tau ** 2) ** -0.5
    return dict(bias=float(e["err"].mean() / sd0), mean_abs_err=float(np.abs(e["err"]).mean() / sd0), rmse=float(np.sqrt((e["err"] ** 2).mean()) / sd0),
                cov68=float(e["cov68"].mean()), cov95=float(e["cov95"].mean()))


def routed(outs, remedy_per_dataset):
    """Posterior summary per dataset under the remedy chosen for that dataset."""
    res = {}
    for k in outs["none"]:
        res[k] = np.choose(remedy_per_dataset, [outs[r][k] for r in R.REMEDIES])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    d = ROOT / "results" / cfg["experiment"] / io.run_id(cfg["experiment"], cfg, cfg["seed"])
    if io.is_done(d) and not a.force:
        print("cached", d)
        return
    t0 = time.time()
    tau, al, bt = cfg["tau"], cfg["alpha"], cfg["b_tol"]
    specs = batch_specs(cfg)
    rows = []
    for n in cfg["n"]:
        # ---- training sets: independent seeds, pooled over the severity grid of the three single regimes (A1 gets the same total weight)
        tr = {}
        for k, (name, sev) in enumerate(specs):
            if "+" in name:
                continue
            M = cfg["M_train"] * (len([1 for s in specs if "+" not in s[0] and s[0] != "A1"]) // 3 if name == "A1" else 1)
            st = R.simulate(rng_for(cfg, n, k, 1), n, M, tau, **sev)
            f = R.features(st, n, tau)
            tr.setdefault(name, []).append((f, R.c2_cells(f, f["b_hat"], al, bt), R.c3_matrix(f, f)))
        y = np.concatenate([[nm] * len(c[1]) for nm, v in tr.items() for c in v])
        cells = np.concatenate([c[1] for v in tr.values() for c in v])
        X = np.vstack([c[2] for v in tr.values() for c in v])
        w = np.array([1.0 / np.mean(y == l) for l in y])
        c2 = R.LookupClassifier().fit(cells, y)
        c3 = R.fit_c3(X, y, seed=cfg["seed"])
        # ---- test batches
        for k, (name, sev) in enumerate(specs):
            st = R.simulate(rng_for(cfg, n, k, 2), n, cfg["M_test"], tau, full=True, **sev)
            x = st.pop("x")
            f = R.features(st, n, tau)
            preds = {"C1": R.c1_labels(f, al, "p_model"), "C1x": R.c1_labels(f, al, "p_var"),
                     "C2": c2.predict(R.c2_cells(f, f["b_hat"], al, bt)), "C3": c3.predict(R.c3_matrix(f, f))}
            base = dict(n=n, regime=name, eps=sev.get("eps", 0.0), offset=sev.get("offset", np.nan), yshift=sev.get("yshift", 0.0))
            rows.append(dict(base, kind="power", **{f"power_{c}": float(np.mean(f[c] < al)) for c in ("p_prior", "p_var", "p_y", "p_model")},
                             mean_b_hat=float(f["b_hat"].mean()), frac_b_hat_ge_tol=float(np.mean(np.abs(f["b_hat"]) >= bt))))
            for clf, pr in preds.items():
                rows.append(dict(base, kind="pred", classifier=clf, **{f"pred_{l}": float(np.mean(pr == l)) for l in R.LABELS}))
            outs = R.remedy_outcomes(st, x, n, tau)
            pol = {f"always_{r}": np.full(len(x), R.REMEDIES.index(r)) for r in R.REMEDIES}
            pol |= {f"route_{c}": np.array([R.REMEDIES.index(R.ROUTE[l]) for l in preds[c]]) for c in ("C1", "C2", "C3")}
            if name in R.LABELS:
                pol["oracle"] = np.full(len(x), R.REMEDIES.index(R.ROUTE[name]))
            for pn, idx in pol.items():
                rows.append(dict(base, kind="outcome", policy=pn, **metrics(routed(outs, idx), st["mu"], n, tau)))
            print(f"[{time.time() - t0:5.0f} s] n={n} {name} {sev}", flush=True)
    df = pd.DataFrame(rows)
    d.mkdir(parents=True, exist_ok=True)
    io.save_run(ROOT / "results", cfg["experiment"], cfg, cfg["seed"], table=df, wall_time=time.time() - t0)
    print(f"done in {time.time() - t0:.0f} s -> {d}")


if __name__ == "__main__":
    main()
