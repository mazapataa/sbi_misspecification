"""M6: WP3 summary tables from the run of scripts/run_wp3.py -> results/summary/m6_*.csv (small; committed).
Usage: python scripts/make_wp3_summary.py. Tables: pilot reproduction, classifier summary (balanced accuracy over detectable scenarios and over all,
bootstrap over scenarios; recalls with Wilson intervals), pooled confusion matrices, routing against the always-on remedies (paired differences
against the best always-on remedy), the power of every check per cell, and the mixtures."""
from pathlib import Path

import numpy as np
import pandas as pd

from msbi import io, regimes as R

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "results" / "summary"
M = 4000


def main():
    run = io.load_run(io.list_runs(ROOT / "results", "wp3")[-1])
    df, cfg = run.table, run.config
    conf, pol = R.scenario_tables(df)
    pilot = R.pilot_confusion()
    rows = [dict(model_check=k, truth=t, **{f"pred_{l}": v for l, v in zip(R.LABELS, cm[i])}, balanced_accuracy=R.balanced_accuracy(cm)) for k, cm in pilot.items() for i, t in enumerate(R.LABELS)]
    pd.DataFrame(rows).round(4).to_csv(S / "m6_pilot_reproduction.csv", index=False)
    # classifier summary
    cs = []
    for clf in conf.classifier.unique():
        for sub, mask in (("detectable", conf.detectable), ("all", conf.detectable | ~conf.detectable)):
            for n in ["all"] + sorted(conf.n.unique()):
                g = conf[(conf.classifier == clf) & mask & ((conf.n == n) if n != "all" else True)]
                if len(g) == 0:
                    continue
                m, lo, hi = R.bootstrap_mean(g.bal_acc.to_numpy())
                rec = {}
                for l in R.LABELS:
                    r = g[f"recall_{l}"].mean(); lo_, hi_ = R.wilson(r * M * len(g), M * len(g))
                    rec.update({f"recall_{l}": r, f"recall_{l}_lo": lo_, f"recall_{l}_hi": hi_})
                cs.append(dict(classifier=clf, subset=sub, n=n, scenarios=len(g), bal_acc=m, bal_lo=lo, bal_hi=hi, frac_scenarios_ge_0p8=float((g.bal_acc >= 0.8).mean()), **rec))
    pd.DataFrame(cs).round(4).to_csv(S / "m6_classifier_summary.csv", index=False)
    # pooled confusion matrices (single regimes), detectable scenarios, per n
    pr = df[(df.kind == "pred") & df.regime.isin(R.LABELS)]
    cm_rows = []
    for clf in pr.classifier.unique():
        for n in ["all"] + sorted(df.n.unique()):
            for t in R.LABELS:
                x = []
                for _, sc in conf[(conf.classifier == clf) & conf.detectable & ((conf.n == n) if n != "all" else True)].iterrows():
                    sel = pr[(pr.classifier == clf) & (pr.regime == t) & (pr.n == sc.n)]
                    sel = sel[{"A1": slice(None), "D1": np.isclose(sel.eps, sc.eps), "D2": np.isclose(sel.offset, sc.offset), "D3": np.isclose(sel.yshift, sc.yshift)}[t]] if t != "A1" else sel
                    x.append(sel[[f"pred_{l}" for l in R.LABELS]].iloc[0].to_numpy())
                cm_rows.append(dict(classifier=clf, n=n, truth=t, **{f"pred_{l}": v for l, v in zip(R.LABELS, np.mean(x, 0))}))
    pd.DataFrame(cm_rows).round(4).to_csv(S / "m6_confusion_detectable.csv", index=False)
    # routing
    ro = []
    for sub in ("detectable", "all"):
        g = pol[pol.detectable] if sub == "detectable" else pol
        w = g.pivot_table(index=["n", "eps", "offset", "yshift"], columns="policy", values=["mean_abs_err", "cov_err", "bias_abs"])
        for p in w["mean_abs_err"].columns:
            r = dict(subset=sub, policy=p, scenarios=len(w))
            for m in ("mean_abs_err", "cov_err", "bias_abs"):
                r[m] = w[m][p].mean()
            ro.append(r)
        for m in ("mean_abs_err", "cov_err"):
            best = w[m][["always_none", "always_widen", "always_robust"]].mean().idxmin()
            for p in ("route_C1", "route_C2", "route_C3", "oracle"):
                d = (w[m][p] - w[m][best]).to_numpy()
                mm, lo, hi = R.bootstrap_mean(d)
                ro.append(dict(subset=sub, policy=f"{p} minus best always-on ({best})", scenarios=len(w), **{m: mm, m + "_lo": lo, m + "_hi": hi}))
    pd.DataFrame(ro).round(5).to_csv(S / "m6_routing.csv", index=False)
    # per-regime outcome table (all single-regime batches)
    oc = df[(df.kind == "outcome") & df.regime.isin(R.LABELS)].copy()
    oc["cov_err"] = (abs(oc.cov68 - .68) + abs(oc.cov95 - .95)) / 2
    oc.groupby(["regime", "policy"])[["mean_abs_err", "cov_err", "bias"]].mean().round(5).reset_index().to_csv(S / "m6_routing_by_regime.csv", index=False)
    # power of every check per cell
    pw = df[(df.kind == "power")].drop(columns=["kind"]).dropna(axis=1, how="all")
    pw.round(4).to_csv(S / "m6_power_per_cell.csv", index=False)
    # mixtures: label distribution and policy outcomes
    mx = df[df.regime.str.contains(r"\+", regex=True)]
    lab = mx[mx.kind == "pred"].dropna(axis=1, how="all").drop(columns="kind")
    out = mx[mx.kind == "outcome"].dropna(axis=1, how="all").drop(columns="kind")
    lab.round(4).to_csv(S / "m6_mixtures_labels.csv", index=False)
    out.round(4).to_csv(S / "m6_mixtures_outcomes.csv", index=False)
    # detectability map: C2 scenarios with powers
    conf[conf.classifier == "C2"][["n", "eps", "offset", "yshift", "power_D1", "power_D2", "power_D3", "detectable", "bal_acc"]].round(4).to_csv(S / "m6_detectability_map.csv", index=False)
    print(pd.DataFrame(cs).query("n == 'all'")[["classifier", "subset", "scenarios", "bal_acc", "bal_lo", "bal_hi", "frac_scenarios_ge_0p8"]].round(3).to_string(index=False))
    print(pd.DataFrame(ro).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
