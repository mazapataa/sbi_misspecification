"""F1 (m5-fix): is mean(ln x) a noise-free function of theta for the lognormal maps? Pre-registered: s.d. <= 1e-5 confirms,
>= 1e-3 refutes. Uses the same generator as the M5 training data (simulate.prior_maps, float32)."""
import json, sys
from pathlib import Path
import numpy as np, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msbi import fields, simulate, spectra
CFG = dict(yaml.safe_load((ROOT / "configs" / "wp2_influence.yaml").read_text()), batch=100)
N = 64
grid = fields.Grid(N, N * CFG["pixel"])
out = {}
for name, th in (("theta0", spectra.TH0), ("other", np.array([0.5, 1.6]))):
    P = simulate._spectrum(th, None)
    s2 = fields.gaussian_variance(P, grid)
    thetas = np.tile(th, (1000, 1))
    x = simulate.prior_maps("lognormal", N, CFG, thetas, tag=12345)
    for dt in ("float32", "float64"):
        m = np.log(x.astype(dt)).mean((1, 2))
        out[f"{name}_{dt}"] = dict(theta=list(map(float, th)), sd_mean_lnx=float(m.std()), mean_mean_lnx=float(m.mean()),
                                   minus_s2_over_2=float(-s2 / 2), abs_diff=float(abs(m.mean() + s2 / 2)))
    out[f"{name}_float32"]["sd_mean_x"] = float(x.astype(float).mean((1, 2)).std())
print(json.dumps(out, indent=1))
json.dump(out, open(ROOT / "results/m5fix/f1.json", "w"), indent=1)
