import numpy as np
import pytest

from msbi import discrepancy, geometry, spectra

NAMES = ["S1", "S2", "S3", "S4", "S5", "D1", "D3", "A1"]
LS = [250, 1000, 2000]


def analyze(name, L, m=1.0):
    b = spectra.make_bins(L)
    return geometry.analyze(discrepancy.get(name, m), b)


@pytest.mark.parametrize("L,expected", [(250, 0.0285), (2000, 0.0268)])
def test_gamma2_S1_matches_pilot(L, expected):
    assert analyze("S1", L).gamma2 == pytest.approx(expected, abs=0.002)


@pytest.mark.parametrize("L", [250, 500, 1000, 2000])
def test_gamma2_five_profiles_range(L):
    g = [analyze(n, L).gamma2 for n in ["S1", "S2", "S3", "S4", "S5"]]
    assert 0.015 < min(g) and max(g) < 1.0  # pilot: 0.02-0.97, far below 130


def test_pilot_numbers_S1_L1000():
    d = analyze("S1", 1000)
    np.testing.assert_allclose(d.b_exact, [-23.32, 15.20], atol=0.02)
    np.testing.assert_allclose(d.b_lin, [-23.34, 15.19], atol=0.02)
    np.testing.assert_allclose(d.b_res, [-0.013, -0.011], atol=0.002)


@pytest.mark.parametrize("L", LS)
@pytest.mark.parametrize("name", NAMES)
def test_residual_identity(name, L):
    """b_res = b_lin - (theta_dagger - theta0), exactly, in sigma units. No 'residual ~ 0' claim."""
    d = analyze(name, L)
    np.testing.assert_allclose(d.b_res, d.b_lin - d.b_exact, rtol=0, atol=1e-10)


def test_residual_S4_is_not_negligible():
    # CLAUDE.md sec. 3: S4 counter-example, b_res = (-0.90, -0.83) sigma at L = 1000, ~1.5% of the exact 57 sigma
    d = analyze("S4", 1000)
    np.testing.assert_allclose(d.b_res, [-0.90, -0.83], atol=0.02)


@pytest.mark.parametrize("L", LS)
def test_A1_null(L):
    d = analyze("A1", L)
    for v in (d.b_exact, d.b_lin, d.b_res, d.lam, d.lam_lin):
        np.testing.assert_allclose(v, 0.0, rtol=0, atol=1e-12)
    assert np.isnan(d.gamma2)


def test_gamma2_nan_when_bias_vanishes():
    assert np.isnan(geometry.gamma2(1.0, np.array([0.0, 1e-13])))
    assert geometry.gamma2(4.0, np.array([1.0, -2.0])) == pytest.approx(1.0)  # lam / max b^2


TEMPLATE_TOL = {"S1": 0.01, "S2": 0.01, "S3": 0.01, "S5": 0.01, "S4": 0.03}


# The S5 template error is 1.02% at L = 1000 and 1.03% at L = 2000 (0.99% at 250), above the 1% criterion.
# Kept as strict xfail so the criterion stays as specified and the miss stays visible (see M1 summary).
_S5_MISS = pytest.mark.xfail(strict=True, reason="S5 norm-relative template error 1.02-1.03% > 1% at L >= 1000")
CASES = [pytest.param(n, L, marks=_S5_MISS) if (n == "S5" and L >= 1000) else (n, L) for n in TEMPLATE_TOL for L in LS]


@pytest.mark.parametrize("name,L", CASES)
def test_template_error(name, L, record_property):
    d = analyze(name, L)
    norm_rel, per_comp = geometry.template_error(d)
    record_property("norm_rel", float(norm_rel))
    record_property("per_component_rel", [float(x) for x in per_comp])
    print(f"{name} L={L}: norm-relative {norm_rel:.4f}, per-component {np.round(per_comp, 4)}")
    assert np.all(np.isfinite(per_comp))
    assert norm_rel <= TEMPLATE_TOL[name]


def test_template_error_S4_lnA_component_is_large():
    # PLAN M1: for S4 the ln A component alone is off by ~22% (3.16 sigma against 4.06 sigma) at L = 1000
    _, per_comp = geometry.template_error(analyze("S4", 1000))
    assert per_comp[0] == pytest.approx(0.22, abs=0.02)


def test_gamma2_independent_of_area_for_S1():
    g = [analyze("S1", L).gamma2 for L in (250, 500, 1000, 2000)]
    assert max(g) / min(g) < 1.15


@pytest.mark.parametrize("L,kmax", [(1000, 1.0), (1000, 5.0)])
def test_D3_has_no_first_order_bias_but_is_detectable(L, kmax):
    b = spectra.make_bins(L)
    b = b.first(int(np.sum(b.kc <= kmax)))  # D3 is orthogonal for the bins up to its own k_max only
    d = geometry.analyze(discrepancy.make_d3(L, kmax), b)
    np.testing.assert_allclose(d.b_lin, 0.0, atol=1e-9)
    assert d.lam_lin > 1.0
    np.testing.assert_allclose(d.absorbed, 0.0, atol=1e-12)


def test_projector_splits_delta():
    b = spectra.make_bins(1000)
    d = geometry.analyze(discrepancy.get("S1"), b)
    delta = discrepancy.get("S1")(b.kc)
    Pi = geometry.projector(b)
    np.testing.assert_allclose(d.absorbed, Pi @ delta)
    np.testing.assert_allclose(d.delta_perp, delta - b.g @ (Pi @ delta))
    # Delta_perp is orthogonal to the tangent space in the C^-1 = diag(N_b) metric
    np.testing.assert_allclose(b.g.T @ (b.Nb * d.delta_perp), 0.0, atol=1e-8)
    np.testing.assert_allclose(d.b_lin, d.absorbed / spectra.sigma(b))


def test_table_rows_match_analyze():
    df = geometry.table(["S1", "A1"], [250, 1000])
    assert len(df) == 4 and set(df.profile) == {"S1", "A1"}
    row = df[(df.profile == "S1") & (df.L == 250)].iloc[0]
    assert row.gamma2 == pytest.approx(analyze("S1", 250).gamma2)
    assert np.isnan(df[df.profile == "A1"].gamma2).all()
