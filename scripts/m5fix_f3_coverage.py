"""F3 (m5-fix): posterior s.d. and HPD/TARP coverage on 5,000 fresh prior-drawn simulations (the M3 ensemble set, tag 103) for lognormal N = 64:
  old seed 0 on the pre-fix simulator, new seed 0 on normalized maps, old seed 0 evaluated on normalized maps (does it rely on the artifact?),
  and the committed 3-seed ensemble on the pre-fix simulator. Writes results/summary/m5fix_f3_coverage.csv."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "4"
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msbi import io, npe, simulate

cfg = yaml.safe_load((ROOT / "configs" / "wp2_npe.yaml").read_text())
torch.set_num_threads(4)
lo, hi = np.array(cfg["prior"]["lo"]), np.array(cfg["prior"]["hi"])
prior = npe.box_prior(lo, hi)
n, tag = 5000, 103
theta = np.random.default_rng([cfg["seed"], 103, tag]).uniform(lo, hi, (n, 2))   # as scripts/npe_ensemble.py
runs = {}
for exp in ("wp2npe2", "wp2npe2norm"):
    for d in io.list_runs(ROOT / "results", exp):
        c = io.load_run(d).config
        if c["field"] == "lognormal" and c["N"] == 64:
            runs.setdefault((exp, c["summary"]), {})[c["seed"]] = d
sims = {norm: simulate.prior_summaries("lognormal", 64, dict(cfg, lognormal_normalize=norm), theta, tag=tag) for norm in (False, True)}
rows = []
for summ in ("ps", "l1"):
    cases = [("old seed0, pre-fix sims", [runs[("wp2npe2", summ)][0]], False),
             ("old seed0, normalized sims", [runs[("wp2npe2", summ)][0]], True),
             ("new seed0, normalized sims", [runs[("wp2npe2norm", summ)][0]], True),
             ("old 3-seed ensemble, pre-fix sims", [runs[("wp2npe2", summ)][s] for s in (0, 1, 2)], False)]
    for lab, ds, norm in cases:
        ens = npe.EnsemblePosterior([npe.load_posterior(d, prior) for d in ds]) if len(ds) > 1 else npe.load_posterior(ds[0], prior)
        cal = npe.calibration(ens, theta, np.log(sims[norm][summ]), n_post=cfg["n_post"], lo=lo, hi=hi, seed=0)
        rep = npe.coverage_report(cal["f_hpd"], cal["f_tarp"], n, tol=0.02)
        rows.append(dict(summary=summ, case=lab, **rep, post_sd_lnA=cal["sd"][:, 0].mean(), post_sd_n=cal["sd"][:, 1].mean(), z_std_lnA=cal["z_std"][0], z_std_n=cal["z_std"][1]))
        print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.round(4).to_csv(ROOT / "results" / "summary" / "m5fix_f3_coverage.csv", index=False)
print(df[["summary", "case", "hpd68", "hpd95", "tarp68", "tarp95", "post_sd_lnA", "post_sd_n", "z_std_lnA", "z_std_n"]].round(4).to_string())
