"""Simulated geometry: finite-difference J with common random numbers, Hartlap-corrected C, bootstrap."""
import numpy as np
import pytest

from msbi import discrepancy, geometry, spectra

rng0 = np.random.default_rng(12)
D, P_ = 6, 2
J_TRUE = rng0.standard_normal((D, P_))
A_ = rng0.standard_normal((D, D))
C_TRUE = A_ @ A_.T / D + np.eye(D)
H = np.array([0.05, 0.1])


def synthetic(n, delta, seed=0):
    """s(theta) = s_fid + J theta exactly (common random numbers), alternative = s_fid + delta."""
    rng = np.random.default_rng(seed)
    s_fid = rng.multivariate_normal(np.zeros(D), C_TRUE, size=n)
    s_pm = np.stack([np.stack([s_fid - J_TRUE[:, i] * H[i], s_fid + J_TRUE[:, i] * H[i]]) for i in range(P_)])
    return s_fid, s_pm, {"alt": s_fid + delta}


def exact(delta):
    return geometry.linear_geometry(J_TRUE, np.linalg.inv(C_TRUE), delta)


def test_linear_geometry_matches_closed_form():
    delta = J_TRUE @ [0.3, -0.2] + np.array([0.0, 0.0, 0.4, 0.0, 0.0, -0.3])
    g = exact(delta)
    Ci = np.linalg.inv(C_TRUE)
    F = J_TRUE.T @ Ci @ J_TRUE
    absorbed = np.linalg.solve(F, J_TRUE.T @ Ci @ delta)
    perp = delta - J_TRUE @ absorbed
    np.testing.assert_allclose(g.absorbed, absorbed)
    assert g.lam == pytest.approx(perp @ Ci @ perp)
    np.testing.assert_allclose(g.b, absorbed / np.sqrt(np.diag(np.linalg.inv(F))))
    assert g.gamma2 == pytest.approx(g.lam / np.max(g.b**2))
    assert g.gamma2_M == pytest.approx(g.lam / (absorbed @ F @ absorbed)) and g.gamma2_M <= g.gamma2


def test_null_discrepancy_gives_nan_gamma():
    g = exact(J_TRUE @ [0.0, 0.0])
    assert np.isnan(g.gamma2) and np.isnan(g.gamma2_M) and g.lam == pytest.approx(0, abs=1e-20)


def test_hartlap_inverse_factor():
    C = np.eye(4) * 2.0
    np.testing.assert_allclose(geometry.hartlap_inverse(C, 100), (100 - 4 - 2) / 99 * np.eye(4) / 2.0)


def test_estimator_recovers_truth_with_common_random_numbers():
    delta = J_TRUE @ [0.3, -0.2] + np.array([0.0, 0.0, 0.4, 0.0, 0.0, -0.3])
    s_fid, s_pm, alt = synthetic(4000, delta)
    est = geometry.estimate_geometry(s_fid, s_pm, H, alt)["alt"]
    ref = exact(delta)
    # J is exact under CRN; C and Delta carry the sampling noise of 4000 maps (Delta is exact here: paired difference)
    assert est.lam == pytest.approx(ref.lam, rel=0.08)
    np.testing.assert_allclose(est.b, ref.b, rtol=0.08)
    assert est.gamma2 == pytest.approx(ref.gamma2, rel=0.12)


def test_constant_columns_are_dropped():
    delta = J_TRUE @ [0.3, -0.2]
    s_fid, s_pm, alt = synthetic(1000, delta)
    pad = lambda a: np.concatenate([a, np.zeros(a.shape[:-1] + (1,))], axis=-1)
    est = geometry.estimate_geometry(pad(s_fid), pad(s_pm), H, {"alt": pad(alt["alt"])})["alt"]
    assert est.d_eff == D


def test_bootstrap_interval_covers_the_estimate_and_is_reproducible():
    delta = J_TRUE @ [0.3, -0.2] + np.array([0.0, 0.0, 0.4, 0.0, 0.0, -0.3])
    s_fid, s_pm, alt = synthetic(1500, delta)
    est = geometry.estimate_geometry(s_fid, s_pm, H, alt)["alt"]
    a = geometry.bootstrap_geometry(s_fid, s_pm, H, alt, B=200, rng=np.random.default_rng(1))
    b = geometry.bootstrap_geometry(s_fid, s_pm, H, alt, B=200, rng=np.random.default_rng(1))
    np.testing.assert_array_equal(a["alt"], b["alt"])
    lo, hi = np.nanpercentile(a["alt"][:, geometry.METRICS.index("gamma2")], [2.5, 97.5])
    assert lo < est.gamma2 < hi
    # the bootstrap interval brackets the exact value too
    assert lo < exact(delta).gamma2 < hi


def test_analytic_ps_summary_geometry_close_to_per_mode_reference():
    # PS summary on the lattice: exact C = diag(var_b), J from the binned model, linear geometry (Delta = P* - P, a
    # linear difference). At a small amplitude the log and linear differences coincide, and the merged bins lose little
    # information about (ln A, n) compared with all modes, so the per-mode first-order b_lin must be reproduced.
    N = 256
    lat = spectra.lattice(N, N * spectra.PIXEL)
    gb = lat.bins()
    for name in ["S1", "S5"]:
        g_ps = geometry.analytic_ps_geometry(gb, discrepancy.get(name, 0.05))
        d_ref = geometry.analyze(discrepancy.get(name, 0.05), lat.modes())
        np.testing.assert_allclose(g_ps.b, d_ref.b_lin, rtol=0.02)
        assert g_ps.gamma2 == pytest.approx(d_ref.gamma2, rel=0.1)
        assert g_ps.gamma2_M <= g_ps.gamma2


def test_lattice_table_columns_and_null():
    df = geometry.lattice_table([64, 128], ["S1", "A1", "O1"])
    assert {"N", "L", "profile", "gamma2", "gamma2_M", "b_lnA", "b_n", "lam"} <= set(df.columns)
    a1 = df[df.profile == "A1"]
    assert np.isnan(a1.gamma2).all() and (a1.lam.abs() < 1e-12).all()
    assert (df.gamma2_M.dropna() <= df.gamma2.dropna() * (1 + 1e-9)).all()


def test_common_kmin_makes_gamma2_nearly_area_independent():
    # With the lower cutoff 2 k_f tied to each box, gamma^2 of S3 varies by a factor ~3.4 between N = 64 and 512
    # (the lever arm in k changes); over a common k_min = 0.491 the same profile varies by < 15%.
    kmin = 2 * 2 * np.pi / (64 * spectra.PIXEL)
    own = geometry.lattice_table([64, 512], ["S3"]).set_index("N").gamma2
    common = geometry.lattice_table([64, 128, 256, 512], ["S3"], kmin=kmin).gamma2
    assert own[512] / own[64] > 3.0
    assert common.max() / common.min() < 1.15
