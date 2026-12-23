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
