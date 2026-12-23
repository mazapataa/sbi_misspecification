import numpy as np
import pytest

from msbi import fields, spectra, summaries

N, L = 64, 25.6
GRID = fields.Grid(N, L)
EDGES = spectra.lattice(N, L).bins().edges
P0 = lambda k: np.divide(1.0, k**2, out=np.zeros_like(k), where=k > 0)
SPEC = summaries.SummarySpec(edges=EDGES)


def maps(n=6, seed=0):
    return fields.gaussian_field(P0, GRID, np.random.default_rng(seed), n=n)


def test_shapes_and_determinism():
    x = maps()
    s1 = summaries.summarize(np.fft.rfft2(x), GRID, SPEC)
    s2 = summaries.summarize(np.fft.rfft2(x), GRID, SPEC)
    B = len(EDGES) - 1
    assert s1["ps"].shape == (6, B)
    assert s1["peaks"].shape == (6, len(SPEC.nu_edges) + 1)
    assert s1["l1"].shape == (6, len(SPEC.sigmas_pix) - 1)
    for k in s1:
        np.testing.assert_array_equal(s1[k], s2[k])


def test_ps_matches_binned_power():
    x = maps()
    s = summaries.summarize(np.fft.rfft2(x), GRID, SPEC)
    np.testing.assert_allclose(s["ps"], fields.binned_power(x, GRID, EDGES), rtol=1e-9)


def _brute_force_peaks(img):
    n = img.shape[0]
    out = []
    for i in range(n):
        for j in range(n):
            nb = [img[(i + a) % n, (j + b) % n] for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
            if img[i, j] > max(nb):
                out.append(img[i, j])
    return np.array(out)


def test_peak_counts_match_brute_force():
    rng = np.random.default_rng(3)
    img = rng.standard_normal((1, 16, 16))
    nu = (-1.0, 0.0, 1.0)
    got = summaries.peak_counts(img, 0.0, 1.0, nu)[0]
    heights = _brute_force_peaks(img[0])
    want = np.bincount(np.searchsorted(nu, heights), minlength=len(nu) + 1)
    np.testing.assert_array_equal(got, want)
    assert got.sum() == len(heights)


def test_peak_thresholds_are_in_units_of_the_reference_std():
    rng = np.random.default_rng(4)
    img = rng.standard_normal((1, 16, 16))
    a = summaries.peak_counts(img, 0.0, 1.0, (0.0, 1.0))
    b = summaries.peak_counts(3.0 * img + 2.0, 2.0, 3.0, (0.0, 1.0))
    np.testing.assert_array_equal(a, b)


def test_wavelet_l1_of_a_single_cosine():
    # DoG band response to a cosine of amplitude a at wavenumber k is a (exp(-s1^2 k^2/2) - exp(-s2^2 k^2/2));
    # the mean |cos| over the 16 pixels per period is the exact discrete value (0.6284, not 2/pi = 0.6366).
    k = 2 * np.pi * 4 / L
    a = 1.7
    x = a * np.cos(k * (L / N) * np.arange(N))[None, :] * np.ones((N, 1))
    l1 = summaries.summarize(np.fft.rfft2(x[None]), GRID, SPEC)["l1"][0]
    kp = k * (L / N)  # rad per pixel
    s = np.array(SPEC.sigmas_pix, float)
    resp = np.exp(-(s[:-1] * kp) ** 2 / 2) - np.exp(-(s[1:] * kp) ** 2 / 2)
    mean_abs_cos = np.abs(np.cos(kp * np.arange(N))).mean()
    np.testing.assert_allclose(l1, a * resp * mean_abs_cos, rtol=1e-9)


def test_l1_is_homogeneous_and_ps_quadratic():
    x = maps(3)
    a = summaries.summarize(np.fft.rfft2(x), GRID, SPEC)
    b = summaries.summarize(np.fft.rfft2(2 * x), GRID, SPEC)
    np.testing.assert_allclose(b["l1"], 2 * a["l1"], rtol=1e-9)
    np.testing.assert_allclose(b["ps"], 4 * a["ps"], rtol=1e-9)


def test_calibrate_reference_returns_pooled_mean_and_std():
    x = maps(8)
    m, s = summaries.calibrate_reference(np.fft.rfft2(x), GRID, SPEC)
    sm = summaries.smooth_bank(np.fft.rfft2(x), GRID, SPEC.sigmas_pix[:1])[0]
    assert m == pytest.approx(sm.mean()) and s == pytest.approx(sm.std())
