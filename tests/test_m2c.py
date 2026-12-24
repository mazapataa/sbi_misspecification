"""M2c: controlled area scan (P(k) = 0 below 0.49, analysis range [0.49, 5]), peak quantile binning, MC calibration."""
import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

from msbi import evidence, fields, geometry, simulate, spectra, summaries

KMIN = 0.49
CFG = {
    "seed": 11, "pixel": 0.4, "kmax": 5.0, "n_sims": 64, "batch": 8, "calib_maps": 32, "h": [0.05, 0.05],
    "half_step_check_max_N": 0, "profiles": ["S1", "S4", "T1", "O1"], "amplitude": 1.0,
    "field_kmin": KMIN, "analysis_kmin": KMIN,
    "summaries": {"ps": {"n_bins": 20, "min_modes": 8}, "sigmas_pix": [1, 2, 4, 8, 16],
                  "peaks_binning": "quantile", "peak_probs": [0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95],
                  "nu_edges": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]},
}


# ---- geometry with a common lower cutoff ----
def test_lattice_kmin_is_the_default_cutoff_at_N64():
    a, b = spectra.lattice(64, 25.6), spectra.lattice(64, 25.6, kmin=KMIN)
    np.testing.assert_array_equal(a.ku, b.ku)
    np.testing.assert_array_equal(a.mu, b.mu)


def test_lattice_kmin_range_and_count_at_N512():
    lt = spectra.lattice(512, 204.8, kmin=KMIN)
    kf = 2 * np.pi / 204.8
    assert lt.ku.min() >= KMIN * (1 - 1e-9) and lt.ku.max() < 5.0
    assert lt.mu.sum() == pytest.approx(np.pi * (25 - KMIN**2) / (2 * kf**2), rel=0.01)
    assert lt.bins().edges[0] == pytest.approx(KMIN, rel=1e-6)
    assert lt.modes().kc.min() >= KMIN * (1 - 1e-9)


def test_field_spectrum_is_cut_below_kmin():
    P = simulate._spectrum(spectra.TH0, None, KMIN)
    out = P(np.array([0.3, 0.48, 0.49, 1.0]))
    assert out[0] == 0 and out[1] == 0 and out[2] > 0 and out[3] == pytest.approx(1.0)
    assert simulate._spectrum(spectra.TH0, None, None)(np.array([0.3]))[0] == pytest.approx(0.3**-2)


def test_pixel_variance_is_nearly_independent_of_area_with_the_cut():
    # CLAUDE.md sec. 3b: the controlled scan keeps the non-Gaussianity fixed. Without the cut the lognormal pixel variance
    # goes from 0.89 (N = 64) to 1.63 (N = 512); with it, only the lattice discretisation is left (0.620 -> 0.584).
    P = simulate._spectrum(spectra.TH0, None, KMIN)
    var = [fields.lognormal_variance(P, fields.Grid(N, N * 0.4)) for N in (64, 128, 256, 512)]
    assert max(var) / min(var) < 1.07
    P0 = simulate._spectrum(spectra.TH0, None, None)
    var0 = [fields.lognormal_variance(P0, fields.Grid(N, N * 0.4)) for N in (64, 512)]
    assert var0[1] / var0[0] > 1.7


# ---- peak quantile binning ----
def _maps(n=16, seed=0, N=64, lognormal=True):
    grid = fields.Grid(N, N * 0.4)
    P = lambda k: np.divide(1.0, k**2, out=np.zeros_like(k), where=k > 0)
    g = fields.gaussian_field(P, grid, np.random.default_rng(seed), n=n)
    x = fields.lognormal_from_gaussian(g, fields.gaussian_variance(P, grid)) if lognormal else g
    return grid, np.fft.rfft2(x)


def test_peak_quantile_edges_give_the_requested_fractions():
    grid, xk = _maps()
    spec = summaries.SummarySpec(edges=spectra.lattice(64, 25.6).bins().edges)
    probs = (0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95)
    edges = summaries.peak_quantile_edges(xk, grid, spec, probs)
    assert len(edges) == len(probs) and np.all(np.diff(edges) > 0)
    spec_q = spec.with_peak_edges(edges)
    counts = summaries.summarize(xk, grid, spec_q)["peaks"]
    frac = counts.sum(0) / counts.sum()
    np.testing.assert_allclose(frac, np.diff(np.r_[0, probs, 1]), atol=0.005)  # same maps: exact up to ties


def test_quantile_bins_never_empty_when_the_field_changes_width():
    grid, xk = _maps(lognormal=True)
    spec = summaries.SummarySpec(edges=spectra.lattice(64, 25.6).bins().edges)
    edges = summaries.peak_quantile_edges(xk, grid, spec, (0.05, 0.5, 0.95))
    grid2, xk2 = _maps(seed=1, N=128)  # a different box: the sigma-binned version loses a bin there, the quantile one does not
    counts = summaries.summarize(xk2, grid2, spec.with_peak_edges(edges))["peaks"]
    assert (counts.sum(0) > 0).all()


# ---- the controlled scan runs ----
def test_run_cell_controlled_quantile():
    r = simulate.run_cell("lognormal", 32, CFG, workers=1)
    assert r["edges"][0] == pytest.approx(KMIN, rel=1e-6)
    fid = r["settings"].index("fid")
    peaks = r["arrays"]["peaks"][fid]
    assert peaks.shape[1] == 8 and (peaks.std(0) > 0).all()  # no empty / constant bin
    assert len(r["nu_edges"]) == 7


# ---- ratio between two runs and the corrected falsifier ----
PROFILES = ["S1", "S2", "S3", "S4", "S5", "T1", "O1"]


def _frame(scale):
    rows = []
    for field in ("gaussian", "lognormal"):
        for N in (64, 128):
            for summ in ("ps", "peaks", "l1"):
                for p in PROFILES:
                    g = scale(field, N, summ, p)
                    rows.append(dict(field=field, N=N, summary=summ, profile=p, gamma2=g, gamma2_lo=0.9 * g, gamma2_hi=1.1 * g))
    return pd.DataFrame(rows)


def _boots(df, noise=0.03, seed=2):
    rng = np.random.default_rng(seed)
    out = {}
    for (f, N), g in df.groupby(["field", "N"]):
        d = {}
        for summ in ("ps", "peaks", "l1"):
            base = np.array([g[(g.summary == summ) & (g.profile == p)].gamma2.iloc[0] for p in PROFILES])
            arr = np.zeros((60, len(PROFILES), len(geometry.METRICS)))
            arr[:, :, geometry.METRICS.index("gamma2")] = base * (1 + noise * rng.standard_normal((60, len(PROFILES))))
            d[summ] = arr
        out[(f, N)] = d
    return out


def test_area_decomposition_ratio():
    phys = _frame(lambda f, N, s, p: 1.0 * (N / 64) ** 0.5 * (1 + PROFILES.index(p)))
    ctrl = _frame(lambda f, N, s, p: 0.5 * (1 + PROFILES.index(p)))
    t = evidence.area_decomposition(phys, _boots(phys, seed=2), ctrl, _boots(ctrl, seed=3), PROFILES)
    r = t[(t.field == "lognormal") & (t.summary == "ps") & (t.N == 128) & (t.profile == "S2")].iloc[0]
    assert r.ratio == pytest.approx(2.0 * 2**0.5) and r.ratio_lo < r.ratio < r.ratio_hi
    assert len(t) == 2 * 3 * 2 * 5  # baryon-like profiles only


def test_corrected_falsifier_flags_factor_two():
    flat = _frame(lambda f, N, s, p: (1 + PROFILES.index(p)) * (1 + 0.1 * (N == 128)))
    steep = _frame(lambda f, N, s, p: (1 + PROFILES.index(p)) * (3.0 if (N == 128 and p == "S3") else 1.0))
    ok = evidence.corrected_area_falsifier(flat, _boots(flat), PROFILES)
    bad = evidence.corrected_area_falsifier(steep, _boots(steep), PROFILES)
    assert not ok.fails.any() and bad.set_index("profile").loc["S3", "fails"] and bad.fails.sum() == 1


# ---- Monte Carlo lambda_beta reproduces the chi^2 value when the null is chi^2 ----
def test_lambda_beta_mc_matches_noncentral_chi2():
    rng = np.random.default_rng(0)
    d, p = 10, 2
    J = rng.standard_normal((d, p))
    A = rng.standard_normal((d, d))
    C = A @ A.T / d + np.eye(d)
    Cinv = np.linalg.inv(C)
    s_null = rng.multivariate_normal(np.zeros(d), C, size=40000)
    u = rng.standard_normal(d)
    got = evidence.lambda_beta_mc(s_null, np.zeros(d), J, Cinv, u, betas=(0.5, 0.9))
    ref = {b: evidence.lambda_beta_chi2(d - p, 0.05, b) for b in (0.5, 0.9)}
    for b in (0.5, 0.9):
        assert got[b] == pytest.approx(ref[b], rel=0.05)


def test_lambda_beta_chi2_reproduces_the_18_dof_thresholds():
    assert evidence.lambda_beta_chi2(18, 0.05, 0.5) / 0.09 == pytest.approx(130, abs=1)
    assert evidence.lambda_beta_chi2(18, 0.05, 0.9) / 0.09 == pytest.approx(280, abs=1)
