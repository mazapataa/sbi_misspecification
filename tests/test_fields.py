import numpy as np
import pytest
from scipy import stats

from msbi import fields, spectra

L, N = 250.0, 64
NMAPS = 2000


def setup():
    grid = fields.Grid(N, L)
    edges = spectra.make_bins(L, kmax=0.9 * grid.knyq, nb=12).edges
    return grid, edges


def P_theta0(k):
    return np.divide(1.0, k**2, out=np.zeros_like(k), where=k > 0)  # A = 1, n = 2


def test_shapes_real_zero_mean_and_reproducible():
    grid, _ = setup()
    a = fields.gaussian_field(P_theta0, grid, np.random.default_rng(0), n=3)
    b = fields.gaussian_field(P_theta0, grid, np.random.default_rng(0), n=3)
    assert a.shape == (3, N, N) and a.dtype == np.float64
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a.mean(axis=(1, 2)), 0.0, atol=1e-12)


def test_mean_binned_power_within_3_standard_errors():
    grid, edges = setup()
    maps = fields.gaussian_field(P_theta0, grid, np.random.default_rng(0), n=NMAPS)
    Phat = fields.binned_power(maps, grid, edges)
    mean, var = fields.expected_binned_power(P_theta0, grid, edges)
    assert (fields.lattice_counts(grid, edges) > 0).all()
    z = (Phat.mean(0) - mean) / np.sqrt(var / NMAPS)
    print("z-scores per bin:", np.round(z, 2))
    assert np.abs(z).max() < 3.0
    assert np.mean(z**2) < 2.0  # no hidden overall bias


def test_flat_spectrum_binned_power_is_exactly_gamma():
    """Flat P: Phat_b / P ~ Gamma(n_b, 1/n_b) exactly, with n_b the half-plane lattice mode count."""
    grid, edges = setup()
    flat = lambda k: np.where(k > 0, 2.5, 0.0)
    maps = fields.gaussian_field(flat, grid, np.random.default_rng(11), n=NMAPS)
    Phat = fields.binned_power(maps, grid, edges) / 2.5
    nb = fields.lattice_counts(grid, edges)
    pvals = [stats.kstest(Phat[:, b], stats.gamma(a=nb[b], scale=1 / nb[b]).cdf).pvalue for b in range(len(nb))]
    print("KS p-values:", np.round(pvals, 3))
    assert min(pvals) > 1e-3


def test_lattice_counts_match_continuum_where_many_modes():
    grid, edges = setup()
    nb = fields.lattice_counts(grid, edges)
    cont = (edges[1:] ** 2 - edges[:-1] ** 2) * L**2 / (8 * np.pi)
    many = cont > 100
    assert many.any()
    np.testing.assert_allclose(nb[many] / cont[many], 1.0, atol=0.06)
    # the continuum N_b is NOT exact at low k: the lowest bins hold a handful of modes (PLAN M1 note)
    assert np.abs(nb[~many] / cont[~many] - 1).max() > 0.2


def test_k_grid():
    grid = fields.Grid(8, 2 * np.pi)
    assert grid.kf == pytest.approx(1.0) and grid.knyq == pytest.approx(4.0)
    assert grid.kmag.shape == (8, 8) and grid.kmag[0, 0] == 0


# ---- M2: lognormal fields, Poisson catalogs, the rfft generator used for common random numbers ----
from msbi import discrepancy  # noqa: E402


def P_small(k):  # a weak field (sigma_g^2 ~ 0.1) so that the lognormal moments have usable sample errors
    return 0.05 * np.divide(1.0, k**2, out=np.zeros_like(k), where=k > 0)


def test_lognormal_has_unit_mean():
    # m5-fix (28 Dec 2026): every map is normalized by its own mean, so each map has mean exactly 1.
    grid = fields.Grid(64, 25.6)
    x = fields.lognormal_field(P_small, grid, np.random.default_rng(0), n=400)
    assert (x > 0).all()
    np.testing.assert_allclose(x.mean(axis=(1, 2)), 1.0, rtol=0, atol=1e-12)


def test_lognormal_mean_log_varies_across_maps():
    # m5-fix: before the fix mean(ln x) = -sigma^2(theta)/2 exactly for every map (s.d. across maps ~ 1e-8, F1), a noise-free
    # function of theta that a CNN could read. After per-map normalization mean(ln x) must scatter from map to map.
    grid = fields.Grid(64, 25.6)
    g = fields.gaussian_field(P_small, grid, np.random.default_rng(5), n=300)
    s2 = fields.gaussian_variance(P_small, grid)
    old = np.exp(g - s2 / 2)  # the pre-fix simulator
    assert np.log(old).mean(axis=(1, 2)).std() < 1e-12
    new = fields.lognormal_from_gaussian(g, s2)
    m = np.log(new).mean(axis=(1, 2))
    assert m.std() > 1e-3 and m.std() > 1e6 * np.log(old).mean(axis=(1, 2)).std()
    # and it is the right scatter: ln mean(e^g) fluctuates by ~ s.d. of the pixel mean of e^g (a few per cent)
    assert abs(np.log(new).mean(axis=(1, 2)) + np.log(np.exp(g).mean(axis=(1, 2)))).max() < 1e-10


def test_lognormal_variance_matches_analytic_formula():
    grid = fields.Grid(64, 25.6)
    x = fields.lognormal_field(P_small, grid, np.random.default_rng(1), n=400)
    s2 = fields.gaussian_variance(P_small, grid)
    per_map = x.var(axis=(1, 2))  # pixel variance of each map; maps are independent
    z = (per_map.mean() - (np.exp(s2) - 1)) / (per_map.std(ddof=1) / np.sqrt(len(per_map)))
    assert abs(z) < 4
    assert fields.lognormal_variance(P_small, grid) == pytest.approx(np.exp(s2) - 1)


def test_gaussian_variance_matches_samples():
    grid = fields.Grid(64, 25.6)
    g = fields.gaussian_field(P_small, grid, np.random.default_rng(2), n=400)
    per_map = g.var(axis=(1, 2))
    z = (per_map.mean() - fields.gaussian_variance(P_small, grid)) / (per_map.std(ddof=1) / np.sqrt(400))
    assert abs(z) < 4


def test_poisson_catalog_mean_and_variance():
    grid = fields.Grid(64, 25.6)
    x = fields.lognormal_field(P_small, grid, np.random.default_rng(3), n=300)
    nbar = 3.0
    c = fields.poisson_catalog(x, nbar, np.random.default_rng(4))
    assert c.dtype.kind == "i" and c.shape == x.shape
    # mean: nbar; variance: nbar + nbar^2 Var(x) (shot noise plus clustering)
    m = c.mean(axis=(1, 2))
    assert abs((m.mean() - nbar) / (m.std(ddof=1) / np.sqrt(len(m)))) < 4
    v = c.var(axis=(1, 2))
    target = nbar + nbar**2 * fields.lognormal_variance(P_small, grid)
    assert abs((v.mean() - target) / (v.std(ddof=1) / np.sqrt(len(v)))) < 4


def test_rfft_generator_matches_lattice_expectation():
    grid, edges = setup()
    rng = np.random.default_rng(0)
    xk = fields.white_noise_ft(rng, NMAPS, grid)
    maps = fields.field_from_ft(xk, P_theta0, grid)
    assert maps.shape == (NMAPS, N, N)
    Phat = fields.binned_power_r(np.fft.rfft2(maps), grid, edges)
    mean, var = fields.expected_binned_power(P_theta0, grid, edges)
    z = (Phat.mean(0) - mean) / np.sqrt(var / NMAPS)
    print("rfft z-scores:", np.round(z, 2))
    assert np.abs(z).max() < 3.0 and np.mean(z**2) < 2.0
    # same estimator on the same maps through the full-FFT code path
    np.testing.assert_allclose(Phat, fields.binned_power(maps, grid, edges), rtol=1e-9)


def test_common_random_numbers_correlate_neighbouring_spectra():
    grid = fields.Grid(64, 25.6)
    xk = fields.white_noise_ft(np.random.default_rng(5), 4, grid)
    a = fields.field_from_ft(xk, lambda k: np.where(k > 0, k**-2.0, 0), grid)
    b = fields.field_from_ft(xk, lambda k: np.where(k > 0, 1.02 * k**-2.0, 0), grid)
    np.testing.assert_allclose(b, a * np.sqrt(1.02), rtol=1e-9, atol=1e-12)


def test_field_from_ft_is_deterministic():
    grid = fields.Grid(32, 12.8)
    a = fields.white_noise_ft(np.random.default_rng(9), 2, grid)
    b = fields.white_noise_ft(np.random.default_rng(9), 2, grid)
    np.testing.assert_array_equal(a, b)
