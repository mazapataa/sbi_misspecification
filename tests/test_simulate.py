import numpy as np
import pytest

from msbi import fields, simulate, spectra

CFG = {
    "seed": 11, "pixel": 0.4, "kmax": 5.0, "n_sims": 16, "batch": 8, "calib_maps": 16, "h": [0.05, 0.05],
    "half_step_check_max_N": 32, "profiles": ["S1", "S4", "T1", "O1"], "amplitude": 1.0,
    "summaries": {"ps": {"n_bins": 20, "min_modes": 8}, "sigmas_pix": [1, 2, 4, 8, 16],
                  "nu_edges": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]},
}


def test_settings_list():
    s = simulate.build_settings(CFG, 32)
    names = [x[0] for x in s]
    assert names[0] == "fid" and {"p0+", "p0-", "p1+", "p1-", "p0+h2", "p1-h2", "S1", "S4", "T1", "O1"} <= set(names)
    assert [x[0] for x in simulate.build_settings(CFG, 64)].count("p0+h2") == 0  # half-step check only for small N
    np.testing.assert_allclose(dict((x[0], x[1]) for x in s)["p1+"], [0.0, 2.05])
    np.testing.assert_allclose(dict((x[0], x[1]) for x in s)["p0-h2"], [-0.025, 2.0])


@pytest.mark.parametrize("field", ["gaussian", "lognormal"])
def test_run_cell_shapes_and_determinism(field):
    a = simulate.run_cell(field, 32, CFG, workers=1)
    b = simulate.run_cell(field, 32, CFG, workers=1)
    S = len(a["settings"])
    assert a["arrays"]["ps"].shape[:2] == (S, 16) and a["arrays"]["peaks"].shape[:2] == (S, 16)
    assert a["arrays"]["l1"].shape == (S, 16, 4)
    for k in a["arrays"]:
        np.testing.assert_array_equal(a["arrays"][k], b["arrays"][k])
    assert a["arrays"]["ps"].min() > 0 and np.isfinite(a["arrays"]["l1"]).all()


def test_parallel_equals_serial():
    a = simulate.run_cell("lognormal", 32, CFG, workers=1)
    b = simulate.run_cell("lognormal", 32, CFG, workers=2)
    for k in a["arrays"]:
        np.testing.assert_array_equal(a["arrays"][k], b["arrays"][k])


def test_common_random_numbers_pair_the_settings():
    r = simulate.run_cell("gaussian", 32, CFG, workers=1)
    names = r["settings"]
    ps = r["arrays"]["ps"]
    fid, plus = ps[names.index("fid")], ps[names.index("p1+")]
    # same seeds, slightly different n: the per-map binned spectra are almost perfectly correlated
    assert np.corrcoef(fid[:, 5], plus[:, 5])[0, 1] > 0.99
    # the paired difference is much smaller than the spread across maps
    assert np.std(plus[:, 5] - fid[:, 5]) < 0.1 * np.std(fid[:, 5])


def test_gaussian_ps_mean_matches_lattice_expectation():
    cfg = dict(CFG, n_sims=400, batch=40)
    r = simulate.run_cell("gaussian", 32, cfg, workers=1)
    gb = spectra.lattice(32, 32 * 0.4).bins()
    P0 = np.exp(spectra.design(gb.ku) @ spectra.TH0)
    ps = r["arrays"]["ps"][r["settings"].index("fid")]
    z = (ps.mean(0) - gb.mean(P0)) / np.sqrt(gb.var(P0) / 400)
    assert np.abs(z).max() < 4


def test_analyze_cell_columns():
    r = simulate.run_cell("gaussian", 32, dict(CFG, n_sims=200, batch=20), workers=1)
    df, boots = simulate.analyze_cell("gaussian", 32, r, dict(CFG, n_sims=200), B=20, seed=1)
    assert set(boots) == {"ps", "peaks", "l1"} and boots["ps"].shape == (20, 4, 5)
    assert {"field", "N", "summary", "profile", "d_eff", "gamma2", "gamma2_lo", "gamma2_hi", "gamma2_M", "lam",
            "b_lnA", "b_n", "gamma2_h2"} <= set(df.columns)
    assert set(df.summary) == {"ps", "peaks", "l1"} and set(df.profile) == {"S1", "S4", "T1", "O1"}


def test_setting_amplitude_override_matches_a_global_amplitude():
    a = simulate.run_cell("gaussian", 32, dict(CFG, amplitude=2.0), workers=1, settings=[("x", tuple(spectra.TH0), "S1")])
    b = simulate.run_cell("gaussian", 32, CFG, workers=1, settings=[("x", tuple(spectra.TH0), "S1", 2.0)])
    np.testing.assert_array_equal(a["arrays"]["ps"], b["arrays"]["ps"])
    c = simulate.run_cell("gaussian", 32, CFG, workers=1, settings=[("x", tuple(spectra.TH0), "S1", 0.5)])
    assert not np.allclose(a["arrays"]["ps"], c["arrays"]["ps"])


def test_lognormal_sigma2_scan_sets_the_fiducial_gaussian_variance_and_keeps_unit_mean():
    for target in (0.1, 0.6):
        cfg = dict(CFG, lognormal_sigma2=target, n_sims=64, batch=8)
        grid = fields.Grid(32, 32 * 0.4)
        c = simulate.ln_scale(32, cfg)
        P0 = simulate._spectrum(spectra.TH0, None)
        assert c**2 * fields.gaussian_variance(P0, grid) == pytest.approx(target)
    assert simulate.ln_scale(32, CFG) == 1.0
    # ln A stays identifiable: the summary responds to the amplitude parameter at fixed sigma_G^2
    a = simulate.prior_summaries("lognormal", 32, dict(CFG, lognormal_sigma2=0.3), np.tile([0.0, 2.0], (16, 1)), tag=8)["ps"]
    b = simulate.prior_summaries("lognormal", 32, dict(CFG, lognormal_sigma2=0.3), np.tile([0.4, 2.0], (16, 1)), tag=8)["ps"]
    assert np.median(b / a) > 1.3
