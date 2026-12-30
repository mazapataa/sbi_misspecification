"""Read-only diagnostic: coverage of the `none` NPEs on the Part A A1 observations, per cell x {seed 0, 1, 2, 3-seed ensemble}: the 100 A1 prior draws per
cell and the 200 matched A1 per cell, next to the M3 held-in calibration of the same NPEs (1,000 prior-drawn test simulations, results/wp2npe2)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from msbi import io, m7, npe
from run_m7_dev import build_observations

cfg = yaml.safe_load((ROOT / "configs/m7_dev.yaml").read_text())
lo, hi = cfg["prior"]["lo"], cfg["prior"]["hi"]
prior = npe.box_prior(lo, hi)
th0 = np.random.default_rng(cfg["theta0_seed"]).uniform(cfg["theta0_box"]["lo"], cfg["theta0_box"]["hi"], (cfg["n_theta0"], 2))
rows = []
for field in cfg["fields"]:
    for N in cfg["areas"]:
        for summ in cfg["summary_names"]:
            meta, theta, x = build_observations(cfg, field, N, summ, th0, np.random.default_rng([cfg["seed"], N, 1]))
            mem = {}
            for d in io.list_runs(ROOT / "results", cfg["base_npe_experiment"]):
                r = io.load_run(d)
                if (r.config["field"], r.config["N"], r.config["summary"]) == (field, N, summ):
                    mem[r.config["seed"]] = (npe.load_posterior(d, prior), r.table.iloc[0])
            ens = npe.EnsemblePosterior([mem[k][0] for k in sorted(mem)])
            for label, post in [(f"seed{k}", npe.EnsemblePosterior([mem[k][0]])) for k in sorted(mem)] + [("ensemble3", ens)]:
                bx = m7.BoxEnsemble(post, lo, hi)
                r = dict(cell=f"{field}:{N}:{summ}", model=label)
                for nm, sel in (("A1prior", meta.cls == "A1p"), ("A1matched", meta.cls == "A1m")):
                    s = sel.to_numpy()
                    _, f, _ = m7.evaluate(bx, x[s], theta[s], np.ones((s.sum(), 2)), cfg["S"], 11)
                    r.update({f"{nm}_n": int(s.sum()), f"{nm}_hpd68": float(np.mean(f <= 0.68)), f"{nm}_hpd95": float(np.mean(f <= 0.95))})
                if label.startswith("seed"):
                    tb = mem[int(label[4:])][1]
                    r.update(m3_hpd68=float(tb.hpd68), m3_hpd95=float(tb.hpd95))
                rows.append(r)
            print(field, N, summ, "done", flush=True)
T = pd.DataFrame(rows)
T.round(4).to_csv(ROOT / "results/summary/m7_dev_a1_coverage_by_seed.csv", index=False)
pd.set_option("display.width", 250)
print(T.round(3).to_string(index=False))
P = T.groupby("model")[["A1prior_hpd68", "A1prior_hpd95", "A1matched_hpd68", "A1matched_hpd95", "m3_hpd68", "m3_hpd95"]].mean()
print("\nmean over the 8 cells (n = 800 prior draws, 1,600 matched; M3 columns: held-in 1,000 sims per NPE):\n", P.round(3).to_string())
print("binomial s.e.: 100 draws 0.047 (68%) / 0.022 (95%); 800 draws 0.016 / 0.008; 200 matched 0.033 / 0.015; 1,600 0.012 / 0.005; 1,000 M3 sims 0.015 / 0.007")
