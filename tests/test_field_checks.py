import numpy as np

from msbi import field_checks


def test_prior_predictive_check_is_uniform_on_draws_from_its_own_distribution():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((6, 6))
    draw = lambda n: rng.standard_normal((n, 6)) @ A + 2.0
    chk = field_checks.PriorPredictiveCheck(draw(20000))
    p = chk.pvalue(draw(20000))
    se = np.sqrt(0.05 * 0.95 / 20000)
    assert abs(np.mean(p < 0.05) - 0.05) < 4 * se and abs(np.mean(p < 0.5) - 0.5) < 4 * np.sqrt(0.25 / 20000)
    assert chk.pvalue(draw(1) + 100.0)[0] < 1e-3


def test_gof_check_null_rate_and_power_on_a_linear_model():
    rng = np.random.default_rng(1)
    d, h = 8, np.array([0.05, 0.05])
    Jtrue = rng.standard_normal((d, 2))
    mu0 = rng.standard_normal(d)
    fid = mu0 + rng.standard_normal((3000, d))
    pm = np.stack([np.stack([fid - h[i] * Jtrue[:, i], fid + h[i] * Jtrue[:, i]]) for i in range(2)])   # common random numbers: exact linear J
    null = mu0 + rng.standard_normal((20000, d))
    chk = field_checks.GofCheck(fid, pm, h, null)
    se = np.sqrt(0.05 * 0.95 / 5000)
    assert abs(np.mean(chk.pvalue(mu0 + rng.standard_normal((5000, d))) < 0.05) - 0.05) < 4 * se
    e = np.zeros(d); e[0] = 1.0
    perp = e - Jtrue @ np.linalg.lstsq(Jtrue, e, rcond=None)[0]
    assert np.mean(chk.pvalue(mu0 + 3 * perp / np.linalg.norm(perp) + rng.standard_normal((2000, d))) < 0.05) > 0.5
    # a shift inside the model tangent space is absorbed (not detected beyond alpha)
    assert abs(np.mean(chk.pvalue(mu0 + Jtrue @ [1.0, -1.0] + rng.standard_normal((5000, d))) < 0.05) - 0.05) < 4 * se
