import numpy as np
import pytest

from msbi import discrepancy, geometry, spectra

NAMES = ["S1", "S2", "S3", "S4", "S5", "T1", "O1", "A1"]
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
    """Consistency guard, not evidence: b_res = b_lin - (theta_dagger - theta0) is an algebraic identity
    (r = delta - g.dtheta), so this checks the implementation. No 'residual ~ 0' claim."""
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


# Regression pins (decision A, 23 Dec 2026): norm-relative template error ||b_lin - b|| / ||b|| in percent at the
# continuum pilot geometry, taken from the pilot (reference/toy_checks_rq1_rq2_rq3.py, recomputed 23 Dec 2026).
# Template error is a property of each profile, not a test of the code, so these are pins, not thresholds.
TEMPLATE_PINS = {  # L = 250, 1000, 2000
    "S1": (0.06, 0.06, 0.06), "S2": (0.19, 0.19, 0.19), "S3": (0.08, 0.10, 0.10),
    "S4": (1.98, 2.12, 2.14), "S5": (0.99, 1.02, 1.03),
}
PIN_TOL_PP = 0.02  # percentage points


@pytest.mark.parametrize("name", list(TEMPLATE_PINS))
@pytest.mark.parametrize("i,L", list(enumerate(LS)))
def test_template_error_pins(name, i, L, record_property):
    d = analyze(name, L)
    norm_rel, per_comp = geometry.template_error(d)
    record_property("norm_rel", float(norm_rel))
    record_property("per_component_rel", [float(x) for x in per_comp])
    print(f"{name} L={L}: norm-relative {100*norm_rel:.3f}%, per-component {np.round(100*per_comp, 3)}%")
    assert np.all(np.isfinite(per_comp))
    assert abs(100 * norm_rel - TEMPLATE_PINS[name][i]) <= PIN_TOL_PP


def test_template_error_S4_lnA_component_is_large():
    # PLAN M1: for S4 the ln A component alone is off by ~22% (3.16 sigma against 4.06 sigma) at L = 1000
    _, per_comp = geometry.template_error(analyze("S4", 1000))
    assert per_comp[0] == pytest.approx(0.22, abs=0.02)


def test_gamma2_independent_of_area_for_S1():
    g = [analyze("S1", L).gamma2 for L in (250, 500, 1000, 2000)]
    assert max(g) / min(g) < 1.15


@pytest.mark.parametrize("L,kmax", [(1000, 1.0), (1000, 5.0)])
def test_O1_has_no_first_order_bias_but_is_detectable(L, kmax):
    b = spectra.make_bins(L)
    b = b.first(int(np.sum(b.kc <= kmax)))  # O1 is orthogonal for the bins up to its own k_max only
    d = geometry.analyze(discrepancy.make_o1(L, kmax), b)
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


def test_gamma2_M_pilot_values_L1000():
    # decision D: S1 gives gamma2 = 0.0275 and gamma2_M = 0.0018; S5 gives 0.968 and 0.963 (continuum, L = 1000)
    s1, s5 = analyze("S1", 1000), analyze("S5", 1000)
    assert s1.gamma2 == pytest.approx(0.0275, abs=5e-5) and s1.gamma2_M == pytest.approx(0.0018, abs=5e-5)
    assert s5.gamma2 == pytest.approx(0.968, abs=5e-4) and s5.gamma2_M == pytest.approx(0.963, abs=5e-4)


@pytest.mark.parametrize("L", LS)
@pytest.mark.parametrize("name", NAMES)
def test_gamma2_M_not_above_gamma2(name, L):
    d = analyze(name, L)
    if name == "A1":
        assert np.isnan(d.gamma2_M)
    else:
        assert d.gamma2_M <= d.gamma2 * (1 + 1e-12)


def test_gamma2_M_first_order_is_perp_over_parallel():
    # to first order gamma2_M = ||delta_perp||^2 / ||delta_par||^2 in the N_b metric: the ratio -> 1 as the amplitude -> 0
    b = spectra.make_bins(1000)
    def ratio(m):
        d = geometry.analyze(discrepancy.get("S1", m), b)
        first_order = d.lam_lin / (d.absorbed @ spectra.fisher(b) @ d.absorbed)
        return d.gamma2_M / first_order
    assert abs(ratio(0.05) - 1) < 0.01
    assert abs(ratio(0.05) - 1) < abs(ratio(1.0) - 1)
