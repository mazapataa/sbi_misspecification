"""M7b development profiles and simulator (CLAUDE.md sec. 3l). Dev only; nothing here touches the sealed held-out files."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from msbi import m7, m7b

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "m7_dev.yaml").read_text())
TH = np.array([[0.0, 2.0], [0.2, 1.8], [-0.3, 2.3]])


@pytest.mark.parametrize("field", ["gaussian", "lognormal"])
@pytest.mark.parametrize("profile", [None, "S1", "T1"])
def test_summaries_all_reproduces_m7_summaries_at_bitwise(field, profile):
    a = m7b.summaries_all(field, 64, CFG, TH, 4321, profile, 1.0)
    for s in ("ps", "l1"):
        assert np.array_equal(a[s], m7.summaries_at(field, 64, CFG, TH, 4321, s, profile, 1.0))


@pytest.mark.parametrize("field", ["gaussian", "lognormal"])
@pytest.mark.parametrize("profile", ["Kb", "Ks"])
def test_kspace_profiles_at_zero_amplitude_equal_the_base_bitwise(field, profile):
    a, b = m7b.summaries_all(field, 64, CFG, TH, 99, profile, 0.0), m7b.summaries_all(field, 64, CFG, TH, 99)
    assert all(np.array_equal(a[s], b[s]) for s in a)


def test_kb_is_theta_independent_and_ks_moves_its_scale_with_ln_A():
    k = np.array([0.5, 1.0, 2.0])
    kb = m7b.kspace_dlnP("Kb", k, TH, 0.2)
    assert np.allclose(kb[0], kb[1]) and np.isclose(kb[0, 1], 0.2)                       # peak a at k = 1
    th = np.array([[0.0, 2.0], [np.log(2.0), 2.0]])
    ks = m7b.kspace_dlnP("Ks", np.array([0.5, 1.0]), th, 0.4)
    assert np.isclose(ks[0, 0], np.log(1 - 0.4 / 2)) and np.isclose(ks[1, 1], np.log(1 - 0.4 / 2))   # x = 1 at kb = 0.5 e^{ln A}


def test_boxcar_preserves_the_mean_and_scales_a_plane_wave_by_the_sinc_transfer():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(2, 16, 16))
    s = m7b.boxcar(m, 2.0)
    assert np.allclose(s.mean((-2, -1)), m.mean((-2, -1))) and s.var() < m.var()
    N, f = 32, 3 / 32
    wave = np.cos(2 * np.pi * f * np.arange(N))[None, :].repeat(N, 0)
    for w in (1.0, 2.0, 4.0):
        assert np.allclose(m7b.boxcar(wave, w), np.sinc(w * f) * wave, atol=1e-12)                # transfer sinc(w f) along x, 1 along y


def test_saturation_bounds_and_identity_limit():
    rng = np.random.default_rng(1)
    m = 1.0 + rng.normal(size=(3, 8, 8))
    s = m7b.saturate(m, 0.5)
    mu = m.mean((-2, -1), keepdims=True)
    assert (np.abs(s - mu) < 0.5).all()
    assert np.allclose(m7b.saturate(m, 1e6), m, atol=1e-9)


def test_pixel_profiles_pair_with_the_base_and_template_is_zero_without_discrepancy():
    c = float(m7b.final_maps("lognormal", 64, CFG, np.tile([0.0, 2.0], (4, 1)), 5).std(axis=(-2, -1)).mean())
    a = m7b.summaries_all("lognormal", 64, CFG, TH, 7, "Pt", 1e6, c_ref=c)               # saturation at c -> infinity: the base map
    b = m7b.summaries_all("lognormal", 64, CFG, TH, 7)
    assert all(np.allclose(a[s], b[s], atol=1e-6) for s in a)
    t = m7b.paired_template_all("gaussian", 64, CFG, TH[:2], 11, "Kb", 0.0, K=3)
    assert all(np.array_equal(v, np.zeros_like(v)) for v in t.values())


# ---- stage 4: generic operator families (synthetic inputs and dev parameters only; the sealed file is never parsed) ----------
def test_generic_gauss_lnk_operator_with_a_fixed_centre_equals_the_dev_Kb_profile():
    op = m7b.Operator("g", "k", lambda k, th: m7b.dlnP_gauss_lnk(k, th, 0.2, 1.0, 0.3, 0.0, 2.0))
    a, b = m7b.summaries_all("lognormal", 64, CFG, TH, 21, op), m7b.summaries_all("lognormal", 64, CFG, TH, 21, "Kb", 0.2)
    assert all(np.allclose(a[s], b[s], rtol=0, atol=1e-12) for s in a)


def test_generic_pixel_operator_equals_the_dev_Pc_profile_bitwise():
    op = m7b.Operator("box", "pixel", lambda m: m7b.boxcar(m, 2.0))
    a, b = m7b.summaries_all("gaussian", 64, CFG, TH, 22, op), m7b.summaries_all("gaussian", 64, CFG, TH, 22, "Pc", 2.0)
    assert all(np.array_equal(a[s], b[s]) for s in a)


def test_gauss_lnk_centre_moves_with_n_and_tanh_is_odd_about_k0():
    k = np.array([0.5, 1.0, np.exp(1.5 * 0.4)])
    th = np.array([[0.0, 2.0], [0.0, 2.4]])
    d = m7b.dlnP_gauss_lnk(k, th, 0.3, 1.0, 0.3, 1.5, 2.0)
    assert np.isclose(d[0, 1], 0.3) and np.isclose(d[1, 2], 0.3) and d[1, 1] < 0.3           # peak at kc = exp(1.5 (n - 2))
    t = m7b.dlnP_tanh(np.array([0.7, 0.7 * np.e, 0.7 / np.e]), th, 0.1, 0.7, 0.4)
    assert np.isclose(t[0, 0], 0) and np.isclose(t[0, 1], -t[0, 2]) and np.allclose(t[0], t[1])


def test_binomial_smoothing_transfer_and_mean():
    N, f = 32, 3 / 32
    wave = np.cos(2 * np.pi * f * np.arange(N))[None, :].repeat(N, 0)
    for s in (1, 2, 4):
        assert np.allclose(m7b.binomial_smooth(wave, s), np.cos(np.pi * f) ** (2 * s) * wave, atol=1e-12)   # [1,2,1]/4: cos^2(pi f) per pass
    m = np.random.default_rng(3).normal(size=(2, 16, 16))
    assert np.allclose(m7b.binomial_smooth(m, 3).mean((-2, -1)), m.mean((-2, -1)))


def test_bright_mask_replaces_only_pixels_above_u_by_the_premask_mean():
    m = np.random.default_rng(4).normal(size=(2, 8, 8))
    out = m7b.bright_mask(m, 1.0)
    mu = m.mean((-2, -1), keepdims=True)
    hit = m > 1.0
    assert np.allclose(out[hit], np.broadcast_to(mu, m.shape)[hit]) and np.array_equal(out[~hit], m[~hit])
    assert np.array_equal(m7b.bright_mask(m, 1e9), m)
