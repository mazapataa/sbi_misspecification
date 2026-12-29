"""Influence maps and baselines on an exactly solvable problem: x | theta ~ N(mu0 + J theta, C), flat prior.

The exact posterior is N(F^-1 J^T C^-1 (x - mu0), F^-1), so the influence map is I = F^-1 J^T C^-1 and the template prediction
equals Pi Delta (b_lin). Every estimator is checked against these closed forms."""
import numpy as np
import pytest
import torch

from msbi import influence

rng0 = np.random.default_rng(4)
D, P = 8, 2
J = rng0.standard_normal((D, P))
A = rng0.standard_normal((D, D))
C = A @ A.T / D + np.eye(D)
Cinv = np.linalg.inv(C)
F = J.T @ Cinv @ J
I_EXACT = np.linalg.solve(F, J.T @ Cinv)
MU0 = rng0.standard_normal(D)


def exact_mean(x):
    return (np.atleast_2d(x) - MU0) @ I_EXACT.T


def test_estimator_a_recovers_the_exact_influence_map():
    rng = np.random.default_rng(1)
    n = 40000
    theta = rng.multivariate_normal(np.zeros(P), np.linalg.inv(F), n)           # exact posterior samples
    x = MU0 + theta @ J.T + rng.multivariate_normal(np.zeros(D), C, n)           # forward simulations at them
    Ia = influence.influence_covariance(theta, x, Cinv)
    assert Ia.shape == (P, D)
    np.testing.assert_allclose(Ia, I_EXACT, atol=0.05 * np.abs(I_EXACT).max())


def test_estimator_a_noise_shrinks_with_the_number_of_forward_simulations():
    def err(n, seed):
        rng = np.random.default_rng(seed)
        th = rng.multivariate_normal(np.zeros(P), np.linalg.inv(F), n)
        x = MU0 + th @ J.T + rng.multivariate_normal(np.zeros(D), C, n)
        return np.linalg.norm(influence.influence_covariance(th, x, Cinv) - I_EXACT)
    assert np.mean([err(20000, s) for s in range(5)]) < 0.5 * np.mean([err(512, s) for s in range(5)])


def test_estimator_b_finite_difference_of_the_posterior_mean():
    Ib = influence.influence_jacobian(lambda x: exact_mean(x)[0], MU0 + 0.3, np.full(D, 0.1))
    np.testing.assert_allclose(Ib, I_EXACT, atol=1e-10)


def test_template_propagation_equals_the_projection_and_fisher_formula():
    delta = rng0.standard_normal(D) * 0.1
    b = I_EXACT @ delta
    np.testing.assert_allclose(influence.fisher_prediction(J, Cinv, delta), b)
    sigma = np.sqrt(np.diag(np.linalg.inv(F)))
    np.testing.assert_allclose(influence.fisher_prediction(J, Cinv, delta) / sigma, b / sigma)


def test_fit_residual_is_orthogonal_to_the_influence_map():
    # exact identity: for the exact map, I . r = 0 for r = (I - J Pi) d, whatever d is
    d = rng0.standard_normal(D)
    r = influence.fit_residual(d, J, Cinv)
    np.testing.assert_allclose(I_EXACT @ r, 0.0, atol=1e-12)
    np.testing.assert_allclose(J.T @ Cinv @ r, 0.0, atol=1e-12)


def test_template_is_the_mean_paired_difference_of_the_first_K_runs():
    xa, xf = rng0.standard_normal((25, D)), rng0.standard_normal((25, D))
    np.testing.assert_allclose(influence.template(xa, xf, 5), (xa[:5] - xf[:5]).mean(0))
    np.testing.assert_allclose(influence.template(xa, xf, 1), xa[0] - xf[0])


def test_direct_shift_passes_the_paired_runs_through_the_posterior_mean():
    xa, xf = rng0.standard_normal((25, D)), rng0.standard_normal((25, D))
    got = influence.direct_shift(exact_mean, xa, xf, 5)
    np.testing.assert_allclose(got, (exact_mean(xa[:5]) - exact_mean(xf[:5])).mean(0))
    # for a linear posterior mean it equals the influence-map prediction
    np.testing.assert_allclose(got, I_EXACT @ influence.template(xa, xf, 5), atol=1e-12)


def test_band_contributions_sum_to_the_total():
    delta = rng0.standard_normal(D)
    bands = [np.arange(0, 3), np.arange(3, 6), np.arange(6, 8)]
    parts = influence.band_contributions(I_EXACT, delta, bands)
    assert parts.shape == (3, P)
    np.testing.assert_allclose(parts.sum(0), I_EXACT @ delta)


def test_validity_flag_rules():
    bhat = np.array([1.0, 0.1])
    floor = np.array([0.02, 0.02])
    assert not influence.validity_flag(np.array([0.2, 0.01]), bhat, floor)   # both below max(0.25 |b|, floor)
    assert influence.validity_flag(np.array([0.3, 0.01]), bhat, floor)       # 0.3 > 0.25 * 1.0
    assert not influence.validity_flag(np.array([0.01, 0.015]), bhat, floor) # 0.015 > 0.025? no: floor wins over 0.25 * 0.1 = 0.025
    assert influence.validity_flag(np.array([0.01, 0.03]), bhat, floor)      # above both


def test_relative_error_and_sign_agreement():
    bt = np.array([[0.5, -0.5], [0.0, 0.2]])
    bh = np.array([[0.4, -0.6], [0.1, -0.2]])
    np.testing.assert_allclose(influence.relative_error(bh, bt), [np.hypot(0.1, 0.1) / np.hypot(0.5, 0.5), np.hypot(0.1, 0.4) / 0.2])
    assert influence.sign_agreement(bh, bt, min_abs=0.1) == pytest.approx(2 / 3)  # components with |truth| >= 0.1: three, two agree


# ---- positive control: the exact-likelihood influence map reproduces b_lin ----
@pytest.mark.parametrize("profile", ["S1", "S2", "S5"])
def test_exact_likelihood_influence_map_reproduces_b_lin_within_5_percent(profile):
    """PLAN M4: with the exact likelihood (no NPE) estimator (a) reproduces the per-mode lattice b_lin within 5%."""
    from msbi import wp2
    r = wp2.exact_control(128, profile, amp=0.25, n_forward=20000, seed=1)
    print(f"{profile}: vs per-mode b_lin {r['rel_err_vs_per_mode']:.4f}; vs binned linear {r['rel_err_vs_binned_linear']:.4f}; binned vs per-mode {r['binned_vs_per_mode']:.4f}")
    assert r["rel_err_vs_per_mode"] < 0.05


def test_the_control_is_noisier_with_fewer_forward_simulations():
    from msbi import wp2
    big = np.mean([wp2.exact_control(128, "S1", 0.25, 20000, seed=s)["rel_err_vs_binned_linear"] for s in range(3)])
    small = np.mean([wp2.exact_control(128, "S1", 0.25, 512, seed=s)["rel_err_vs_binned_linear"] for s in range(3)])
    assert big < small


# ---- analysis helpers ----
def _fake_m4():
    import pandas as pd
    rng = np.random.default_rng(0)
    rows = []
    for c in range(60):
        bt = rng.uniform(0.2, 0.8, 2) * rng.choice([-1, 1], 2)
        for K in (1, 5):
            for meth, noise in (("good", 0.05), ("bad", 0.5)):
                bh = bt * (1 + noise * rng.standard_normal(2))
                rows.append(dict(field="gaussian", N=64, summary="ps", theta0_idx=0, profile="S1", amp=float(c), K=K, method=meth,
                                 bhat_lnA=bh[0], bhat_n=bh[1], btrue_lnA=bt[0], btrue_n=bt[1], included=True,
                                 first_order_fails=bool(c % 4 == 0), flag_a=bool(c % 4 == 0 or c % 10 == 1), flag_b=bool(c % 4 == 0 or c % 10 == 1)))
    t = pd.DataFrame(rows)
    t["btrue_norm"] = np.hypot(t.btrue_lnA, t.btrue_n)
    t["rel_err"] = influence.relative_error(t[["bhat_lnA", "bhat_n"]].to_numpy(), t[["btrue_lnA", "btrue_n"]].to_numpy())
    big = np.abs(t[["btrue_lnA", "btrue_n"]].to_numpy()) >= 0.1
    t["sign_n"] = big.sum(1)
    t["sign_ok"] = ((np.sign(t[["bhat_lnA", "bhat_n"]].to_numpy()) == np.sign(t[["btrue_lnA", "btrue_n"]].to_numpy())) & big).sum(1)
    return t


def test_median_error_table_orders_the_methods_and_brackets_the_median():
    from msbi import wp2
    t = _fake_m4()
    m = wp2.median_error_table(t, band=(0.1, 1.5), B=200).set_index(["subset", "method", "K"])
    assert m.loc[("band", "good", 1), "median"] < 0.15 < m.loc[("band", "bad", 1), "median"]
    r = m.loc[("band", "good", 5)]
    assert r.lo <= r["median"] <= r.hi and r.n_cases == 60


def test_sign_table_and_paired_difference():
    from msbi import wp2
    t = _fake_m4()
    s = wp2.sign_table(t, B=200).set_index(["method", "K"])
    assert s.loc[("good", 1), "sign_agreement"] > 0.99 and s.loc[("good", 1), "sign_agreement"] >= s.loc[("bad", 1), "sign_agreement"]  # 50% noise flips few signs
    d = wp2.paired_difference(t, "good", "bad", 1, band=(0.1, 1.5), B=200)
    assert d["median_diff"] < 0 and d["hi"] < 0


def test_flag_table_hit_rate_and_false_alarms():
    from msbi import wp2
    t = _fake_m4()
    t.loc[t.method == "good", "method"] = "infl_b"
    t = t[t.method == "infl_b"].assign(K=25)
    f = wp2.flag_table(t, K=25, which="b", B=200).set_index("subset").loc["all"]
    assert f.hit_rate == 1.0 and 0 < f.false_alarm < 0.2 and f.n_fail == 15


def test_error_by_bin_follows_the_analytic_curve_for_pure_template_noise():
    import pandas as pd
    from msbi import wp2
    rng = np.random.default_rng(3)
    rows = []
    for c in range(3000):
        bt = rng.uniform(0.15, 3.0, 2) * rng.choice([-1, 1], 2)
        for K in (5,):
            bh = bt + rng.standard_normal(2) / np.sqrt(K)               # template noise sigma/sqrt(K) per component
            rows.append(dict(field="x", N=1, summary="ps", theta0_idx=0, profile="S1", amp=float(c), K=K, method="direct", bhat_lnA=bh[0], bhat_n=bh[1],
                             btrue_lnA=bt[0], btrue_n=bt[1], included=True))
    t = pd.DataFrame(rows)
    t["btrue_norm"] = np.hypot(t.btrue_lnA, t.btrue_n)
    t["rel_err"] = influence.relative_error(t[["bhat_lnA", "bhat_n"]].to_numpy(), t[["btrue_lnA", "btrue_n"]].to_numpy())
    e = wp2.error_by_bin(t)
    e = e[e.n > 100]
    # the median of a 2-D Rayleigh variable is 1.177 sigma, so the measured error is 1.18 x the per-component curve
    np.testing.assert_allclose(e.direct / e.curve, np.sqrt(2 * np.log(2)), rtol=0.12)


def test_a1_floor_table_recovers_the_template_noise():
    import pandas as pd
    from msbi import wp2
    rng = np.random.default_rng(1)
    a1 = pd.DataFrame([dict(K=K, method="direct", bhat_lnA=x[0], bhat_n=x[1]) for K in (1, 25) for x in rng.standard_normal((4000, 2)) / np.sqrt(K)])
    f = wp2.a1_floor_table(a1).set_index("K")
    np.testing.assert_allclose(f.sd_lnA, f.analytic_sd, rtol=0.05)
    assert f.loc[25, "p95_norm"] < f.loc[1, "p95_norm"] / 4


def test_whitened_map_difference_ignores_zero_variance_directions():
    from msbi import influence
    C = np.diag([1.0, 1e-8])
    Ib = np.array([[1.0, 0.0]])
    Ia = np.array([[1.0, 1000.0]])          # huge disagreement only along a direction of tiny variance
    assert np.linalg.norm(Ia - Ib) / np.linalg.norm(Ib) > 100
    assert influence.whitened_map_difference(Ia, Ib, np.linalg.inv(C)) < 0.2
    assert influence.whitened_map_difference(Ib, Ib, np.linalg.inv(C)) == 0.0
    assert np.isclose(influence.whitened_map_difference(Ia, Ib, np.linalg.inv(5 * C)), influence.whitened_map_difference(Ia, Ib, np.linalg.inv(C)))
