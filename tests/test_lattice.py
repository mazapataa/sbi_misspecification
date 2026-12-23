"""Grid geometry (CLAUDE.md sec. 3a): lattice modes, merged bins, binned model, exact binned sampling."""
import numpy as np
import pytest

from msbi import discrepancy, fields, geometry, spectra

PIXEL = 0.4
AREAS = [64, 128, 256, 512]


def lat(N):
    return spectra.lattice(N, N * PIXEL)


@pytest.mark.parametrize("N", AREAS)
def test_lattice_modes_cover_analysis_range(N):
    lt = lat(N)
    kf = 2 * np.pi / lt.L
    assert lt.ku.min() == pytest.approx(2 * kf) and lt.ku.max() < spectra.KMAX_ALL < np.pi / PIXEL
    # half-plane mode count ~ area of the annulus / (2 kf^2) up to lattice discreteness
    expected = np.pi * (spectra.KMAX_ALL**2 - 4 * kf**2) / (2 * kf**2)
    assert lt.mu.sum() == pytest.approx(expected, rel=0.03)
    assert np.all(lt.mu == np.round(lt.mu))


def test_lattice_counts_are_the_fft_grid_counts():
    N = 64
    lt, grid = lat(N), fields.Grid(N, N * PIXEL)
    gb = lt.bins()
    np.testing.assert_array_equal(gb.n, fields.lattice_counts(grid, gb.edges))


@pytest.mark.parametrize("N", AREAS)
def test_merged_bins_have_at_least_8_modes(N):
    gb = lat(N).bins()
    assert gb.n.min() >= 8 and gb.B <= spectra.NB
    assert gb.n.sum() == lat(N).mu.sum()


def test_binned_mean_and_variance_match_fft_grid_expectation():
    N = 64
    lt, grid = lat(N), fields.Grid(N, N * PIXEL)
    gb = lt.bins()
    P = lambda k: np.divide(1.0, k**2, out=np.zeros_like(k), where=k > 0)
    mean, var = fields.expected_binned_power(P, grid, gb.edges)
    Pu = P(lt.ku)
    np.testing.assert_allclose(gb.mean(Pu), mean, rtol=1e-10)
    np.testing.assert_allclose(gb.var(Pu), var, rtol=1e-10)


def test_binned_sampler_moments():
    gb = lat(64).bins()
    Pu = np.exp(spectra.design(gb.ku) @ spectra.TH0)
    x = gb.sample(Pu, np.random.default_rng(2), 20000)
    np.testing.assert_allclose(x.mean(0) / gb.mean(Pu), 1.0, atol=0.01)
    np.testing.assert_allclose(x.var(0) / gb.var(Pu), 1.0, atol=0.06)


def test_binned_fit_recovers_noiseless_truth():
    gb = lat(128).bins()
    th = np.array([0.2, 2.3])
    mu, _ = gb.mean_and_grad(th)
    np.testing.assert_allclose(spectra.fit_binned(mu, gb)[0], th, atol=1e-9)


@pytest.mark.parametrize("N", AREAS)
def test_binned_pseudo_true_is_exactly_theta0_without_discrepancy(N):
    gb = lat(N).bins()
    mu0, _ = gb.mean_and_grad(spectra.TH0)
    np.testing.assert_allclose(spectra.pseudo_true_binned(mu0, gb), spectra.TH0, atol=1e-11)


def test_binned_fit_gradient_vanishes_at_pseudo_true():
    gb = lat(128).bins()
    Pu = np.exp(spectra.design(gb.ku) @ spectra.TH0 + discrepancy.get("S2")(gb.ku))
    mustar = gb.mean(Pu)
    th = spectra.pseudo_true_binned(mustar, gb)
    mu, d = gb.mean_and_grad(th)
    score = np.einsum("b,b,bi->i", gb.n, 1 - mustar / mu, d / mu[:, None])
    np.testing.assert_allclose(score, 0.0, atol=1e-8)


def test_per_mode_reference_matches_continuum_in_the_many_mode_limit():
    # Sanity check, not a pin: the per-mode lattice sum is exact, the continuum geometry evaluates P at the centre of 20
    # log bins (width ~0.12 in ln k) with continuum N_b, so the two agree only to the discretisation level (~5%).
    N = 512
    lt = lat(N)
    modes = lt.modes()
    cont = spectra.make_bins(lt.L)  # continuum bins over the same [2kf, 5] range
    for name in ["S1", "S5"]:
        dm = geometry.analyze(discrepancy.get(name), modes)
        dc = geometry.analyze(discrepancy.get(name), cont)
        np.testing.assert_allclose(dm.b_exact, dc.b_exact, rtol=0.05)
        assert dm.gamma2 == pytest.approx(dc.gamma2, rel=0.08)


def test_o1_orthogonal_on_the_lattice_modes():
    modes = lat(256).modes()
    o1 = discrepancy.make_o1(modes.L, 5.0, bins=modes)
    d = geometry.analyze(o1, modes)
    np.testing.assert_allclose(d.b_lin, 0.0, atol=1e-9)
    # no first-order bias, so the whole discrepancy is detectable: delta_perp = delta
    np.testing.assert_allclose(d.delta_perp, d.delta, atol=1e-9)
    assert d.lam_lin == pytest.approx(np.sum(modes.Nb * d.delta**2), rel=1e-6) and d.lam_lin > 0
