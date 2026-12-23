import numpy as np
import pytest

from msbi import discrepancy, spectra
from test_spectra import PILOT_NAME


def test_registry_has_development_profiles():
    for name in ["S1", "S2", "S3", "S4", "S5", "T1", "O1", "A1"]:
        assert name in discrepancy.REGISTRY


def test_sealed_family_not_in_development_code():
    # CLAUDE.md rule 6: the held-out family must not be implemented or registered before M7.
    assert not any(n.startswith("H-") for n in discrepancy.REGISTRY)


@pytest.mark.parametrize("name", list(PILOT_NAME))
def test_profiles_match_pilot(ref, name):
    k = np.geomspace(0.01, 5, 200)
    np.testing.assert_allclose(discrepancy.get(name)(k), ref.sims[PILOT_NAME[name]](k), rtol=1e-13, atol=1e-15)


def test_amplitude_multipliers_constant():
    assert discrepancy.AMPLITUDE_MULTIPLIERS == (0.25, 0.5, 1.0, 1.5, 2.0)


def test_amplitude_multiplier_scales_base_amplitude():
    k = np.geomspace(0.01, 5, 50)
    S2 = discrepancy.S2
    np.testing.assert_allclose(discrepancy.get("S1", 2.0)(k), np.log(1 - 0.20 * S2(k, 1)))
    np.testing.assert_allclose(discrepancy.get("S5", 0.5)(k), np.log(1 + 0.025 * np.exp(-0.5 * (np.log(k) / 0.3) ** 2)))
    np.testing.assert_allclose(discrepancy.get("T1", 1.5)(k), -0.03 * np.log(k))
    np.testing.assert_array_equal(discrepancy.get("A1", 2.0)(k), 0 * k)


@pytest.mark.parametrize("L,kmax", [(250, 1.0), (1000, 5.0), (1000, 0.5)])
def test_o1_orthogonal_to_model_up_to_kmax(L, kmax):
    prof = discrepancy.make_o1(L, kmax)
    b = spectra.make_bins(L)
    sel = b.kc <= kmax
    bj = b.first(int(sel.sum()))
    d = prof(bj.kc)
    np.testing.assert_allclose(bj.g.T @ (bj.Nb * d), 0.0, atol=1e-9 * np.abs(bj.Nb * d).sum())
    assert np.abs(d).max() > 1e-5  # not trivially zero (S5's bump sits at k = 1, so it is tiny for kmax = 0.5)


def test_get_unknown_raises():
    with pytest.raises(KeyError):
        discrepancy.get("nope")


def test_wp3_regime_names_are_reserved():
    # decision E: D1, D2, D3 belong to the WP3 regimes, so no M1/M2 profile may use them
    assert not {"D1", "D2", "D3"} & set(discrepancy.REGISTRY)
    assert {"T1", "O1"} <= set(discrepancy.REGISTRY)
