import numpy as np
import pytest

from msbi import discrepancy, spectra

LS = [250, 500, 1000, 2000]
PILOT_NAME = {"S1": "S1 f=.10 kb=1", "S2": "S2 f=.15 kb=.5", "S3": "S3 f=.05 kb=2", "S4": "S4 f=.20 kb=3 sharp",
              "S5": "S5 bump 5% at k=1", "T1": "D1 pure tilt eps=.02", "A1": "A1 none"}


@pytest.mark.parametrize("L", LS)
def test_bins_match_pilot(ref, L):
    e, kc, Nb = ref.bins(L)
    b = spectra.make_bins(L)
    np.testing.assert_allclose(b.edges, e, rtol=1e-14)
    np.testing.assert_allclose(b.kc, kc, rtol=1e-14)
    np.testing.assert_allclose(b.Nb, Nb, rtol=1e-14)


def test_Nb_formula():
    b = spectra.make_bins(1000)
    np.testing.assert_allclose(b.Nb, (b.edges[1:] ** 2 - b.edges[:-1] ** 2) * 1000**2 / (8 * np.pi), rtol=1e-14)
    assert b.g.shape == (20, 2)
    np.testing.assert_allclose(b.g[:, 1], -np.log(b.kc))


def test_first_truncates():
    b = spectra.make_bins(1000).first(7)
    assert b.kc.shape == (7,) and b.Nb.shape == (7,) and b.g.shape == (7, 2)


def test_gamma_sampler_moments():
    b = spectra.make_bins(250)
    P = np.exp(b.g @ spectra.TH0)
    x = spectra.sample_binned(P, b.Nb, np.random.default_rng(3), size=40000)
    assert x.shape == (40000, 20)
    np.testing.assert_allclose(x.mean(0) / P, 1.0, atol=0.02)
    np.testing.assert_allclose(x.var(0) / (P**2 / b.Nb), 1.0, atol=0.06)


def test_gamma_sampler_reproducible():
    b = spectra.make_bins(250)
    P = np.exp(b.g @ spectra.TH0)
    a = spectra.sample_binned(P, b.Nb, np.random.default_rng(5), size=4)
    c = spectra.sample_binned(P, b.Nb, np.random.default_rng(5), size=4)
    np.testing.assert_array_equal(a, c)


def test_whittle_fit_matches_pilot(ref):
    b = spectra.make_bins(500)
    P = np.exp(b.g @ spectra.TH0 + 0.05 * np.sin(3 * b.kc))
    draws = spectra.sample_binned(P, b.Nb, np.random.default_rng(1), size=50)
    np.testing.assert_allclose(spectra.whittle_fit(draws, b.Nb, b.g), ref.fit(draws, b.Nb, b.g), rtol=1e-10, atol=1e-12)


def test_whittle_fit_noiseless_recovers_truth():
    b = spectra.make_bins(1000)
    th = np.array([0.3, 2.4])
    np.testing.assert_allclose(spectra.whittle_fit(np.exp(b.g @ th), b.Nb, b.g)[0], th, atol=1e-9)


@pytest.mark.parametrize("L", [250, 1000, 2000])
@pytest.mark.parametrize("name", list(PILOT_NAME))
def test_pseudo_true_matches_pilot(ref, name, L):
    b = spectra.make_bins(L)
    delta = discrepancy.get(name)(b.kc)
    dtheta = spectra.pseudo_true_shift(delta, b)
    pstar = np.exp(b.g @ spectra.TH0 + delta)
    np.testing.assert_allclose(spectra.TH0 + dtheta, ref.fit(pstar, b.Nb, b.g)[0], atol=1e-9)
    # the pseudo-true value minimises sum_b N_b [ln P_th + P*/P_th]: gradient vanishes there
    r = pstar / np.exp(b.g @ (spectra.TH0 + dtheta))
    np.testing.assert_allclose(b.g.T @ (b.Nb * (1 - r)), 0.0, atol=1e-8)


def test_fisher_and_sigma():
    b = spectra.make_bins(1000)
    F = spectra.fisher(b)
    np.testing.assert_allclose(F, (b.g * b.Nb[:, None]).T @ b.g)
    np.testing.assert_allclose(spectra.sigma(b), np.sqrt(np.diag(np.linalg.inv(F))))
