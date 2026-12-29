"""Simulator sanity battery (M7 preparation, 28 Dec 2026): no map statistic may be a deterministic function of theta (the F1 artifact
class of bug), and the Gaussian-field PS posterior may not be tighter than the exact Cramer-Rao bound. The same battery runs on the
pixel-space operators of the held-out loader, on the synthetic stand-in only (never the sealed file).

(a) Statistics: mean(x), mean(ln x) (lognormal), var(x), min, max over 500 maps at two thetas. Each across-map s.d. must exceed 1e-4, EXCEPT
    mean(x), which is constant BY CONSTRUCTION: 0 for a Gaussian field (no k = 0 mode) and 1 for the normalized lognormal field
    (x = exp(g)/mean(exp(g)), CLAUDE.md sec. 3f). A constant statistic is allowed only if it takes the same value at both thetas.
"""
from pathlib import Path

import numpy as np
import pytest

from msbi import heldout, simulate, spectra

ROOT = Path(__file__).resolve().parents[1]
STANDIN = Path(__file__).parent / "fixtures" / "heldout_pixel_standin.yaml"
CFG = {"seed": 20261229, "pixel": 0.4, "kmax": 5.0, "batch": 100}
THETAS = ((0.0, 2.0), (0.5, 2.4))
MIN_SD = 1e-4


def map_stats(x, lognormal):
    out = {"mean_x": x.mean((1, 2)), "var_x": x.var((1, 2)), "min": x.min((1, 2)), "max": x.max((1, 2))}
    if lognormal:
        out["mean_ln_x"] = np.log(x).mean((1, 2))
    return out


def battery(field, transform=None, constants=None):
    constants = constants or {}
    per_theta = []
    for j, th in enumerate(THETAS):
        x = simulate.prior_maps(field, 64, CFG, np.tile(th, (500, 1)), tag=300 + j).astype(float)
        if transform is not None:
            x = transform(x)
        per_theta.append({k: v for k, v in map_stats(x, field == "lognormal").items()})
    for k in per_theta[0]:
        sds = [np.std(s[k]) for s in per_theta]
        for sd, th in zip(sds, THETAS):
            if k in constants:
                assert sd < 1e-7 and abs(np.mean(per_theta[0][k]) - constants[k]) < 1e-6, (field, k, "expected constant", constants[k])
            else:
                assert sd > MIN_SD, (field, k, th, sd)
        if k in constants:
            assert abs(per_theta[0][k].mean() - per_theta[1][k].mean()) < 1e-6      # same value at both thetas


@pytest.mark.parametrize("field,consts", [("gaussian", {"mean_x": 0.0}), ("lognormal", {"mean_x": 1.0})])
def test_no_map_statistic_is_deterministic_in_theta(field, consts):
    battery(field, constants=consts)


@pytest.mark.parametrize("field", ["gaussian", "lognormal"])
def test_battery_on_the_heldout_pixel_operators_standin(field):
    spec = heldout.load_pixel_spec(STANDIN)
    rng = np.random.default_rng(11)
    battery(field, transform=lambda x: heldout.apply_pixel_operators(x, spec, rng), constants={})


def test_gaussian_ps_posterior_is_not_tighter_than_the_cramer_rao_bound():
    from msbi import io, npe
    import yaml
    members = [d for d in io.list_runs(ROOT / "results", "wp2npe2") if (lambda c: (c["field"], c["N"], c["summary"]) == ("gaussian", 64, "ps"))(io.load_run(d).config)]
    if len(members) < 3:
        pytest.skip("results/wp2npe2 not available")
    cfg = yaml.safe_load((ROOT / "configs/wp2_npe.yaml").read_text())
    prior = npe.box_prior(cfg["prior"]["lo"], cfg["prior"]["hi"])
    ens = npe.EnsemblePosterior([npe.load_posterior(d, prior) for d in members])
    import torch
    torch.manual_seed(0)
    S = simulate.prior_summaries("gaussian", 64, cfg, np.tile(spectra.TH0, (200, 1)), tag=310)["ps"]
    xs = torch.as_tensor(np.log(S), dtype=torch.float32)
    sd = np.stack([ens.sample_batched((1000,), x=xs[i:i + 1], show_progress_bars=False)[:, 0].numpy().std(0) for i in range(len(xs))])
    gb = spectra.lattice(64, 64 * cfg["pixel"], cfg["kmax"]).bins(20, 8)
    cr = np.sqrt(np.diag(np.linalg.inv(spectra.binned_info(spectra.TH0, gb))))
    med = np.median(sd, axis=0)
    assert np.all(med >= 0.95 * cr), (med, cr, med / cr)
    print("median posterior s.d.", med, "Cramer-Rao", cr, "ratio", med / cr)
