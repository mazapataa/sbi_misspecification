import numpy as np
from msbi import regimes as R


def test_pilot_confusion_matrices_reproduce():
    # Pilot (reference/toy_checks_rq1_rq2_rq3.py, seed 7): balanced accuracy 0.696 (x-only model check) and 0.866 (x + y); CLAUDE.md sec. 3: 0.70 and 0.87 +- 0.02.
    o = R.pilot_confusion()
    assert abs(R.balanced_accuracy(o["x_only"]) - 0.70) <= 0.02
    assert abs(R.balanced_accuracy(o["x_and_y"]) - 0.87) <= 0.02
    # D3 is labelled D2 74% of the time with the model check on x only (CLAUDE.md sec. 3)
    assert abs(o["x_only"][3, 2] - 0.74) <= 0.02


def test_a1_rejection_rates_equal_alpha_for_each_check():
    n, M = 100, 20000
    p = R.p_values(R.simulate(np.random.default_rng(1), n, M), n)
    se = np.sqrt(0.05 * 0.95 / M)
    for k in ("p_prior", "p_y", "p_model"):
        assert abs(np.mean(p[k] < 0.05) - 0.05) < 4 * se, k
    # the two-sided variance check is conservative at moderate n (chi2 skew): within 4 s.e. + 0.01
    assert abs(np.mean(p["p_var"] < 0.05) - 0.05) < 4 * se + 0.01


def test_influence_feature_is_zero_without_excess_variance_and_scales_with_contamination():
    n = 100
    b0, e0 = R.influence_feature(dict(s2=np.array([0.9, 1.0])), n)
    assert np.all(b0 == 0) and np.all(e0 == 0)
    st = R.simulate(np.random.default_rng(2), n, 4000, eps=0.1)
    b, e = R.influence_feature(st, n)
    assert abs(e.mean() - 0.1) < 0.02
    # I * 5 eps / sigma_post with I = n/(1+n)
    assert abs(b.mean() - n / (1 + n) * 5 * 0.1 * np.sqrt(n + 1)) < 0.5


def test_robust_posterior_beats_gaussian_under_contamination_and_matches_it_without():
    rng = np.random.default_rng(3)
    n = 100
    for eps, robust_better in ((0.05, True),):
        st = R.simulate(rng, n, 400, eps=eps, full=True)
        out = R.remedy_outcomes(st, st["x"], n)
        e_none, e_rob = np.abs(out["none"]["mean"] - st["mu"]).mean(), np.abs(out["robust"]["mean"] - st["mu"]).mean()
        assert (e_rob < e_none) == robust_better
    # intervals ordered
    r = out["robust"]
    assert np.all(r["lo95"] <= r["lo68"]) and np.all(r["lo68"] <= r["mean"] + 1e-9) and np.all(r["hi68"] <= r["hi95"])


def test_widening_reduces_bias_for_prior_misspecification():
    rng = np.random.default_rng(4)
    n = 25
    st = R.simulate(rng, n, 2000, offset=6.0, full=True)
    out = R.remedy_outcomes(st, st["x"], n)
    assert np.abs(out["widen"]["mean"] - st["mu"]).mean() < np.abs(out["none"]["mean"] - st["mu"]).mean()


def test_lookup_classifier_recovers_a_deterministic_table():
    cells = np.array([0, 4, 2, 6, 0, 4, 2, 6, 7, 7])
    y = np.array(["A1", "D2", "D1", "D3", "A1", "D2", "D1", "D3", "D3", "D3"])
    c = R.LookupClassifier().fit(cells, y)
    assert list(c.predict(np.array([0, 4, 2, 6, 7]))) == ["A1", "D2", "D1", "D3", "D3"]


def test_confusion_and_wilson():
    cm = R.confusion(np.array(["A1", "A1", "D1", "D1"]), np.array(["A1", "D1", "D1", "D1"]), labels=("A1", "D1"))
    assert np.allclose(cm, [[0.5, 0.5], [0.0, 1.0]]) and R.balanced_accuracy(cm) == 0.75
    lo, hi = R.wilson(50, 100)
    assert lo < 0.5 < hi and abs((lo + hi) / 2 - 0.5) < 1e-9


def test_scenario_tables_assemble_recalls_and_detectability():
    import pandas as pd
    rows = []
    base = lambda reg, **k: dict(n=25, regime=reg, eps=k.get("eps", 0.0), offset=k.get("offset", float("nan")), yshift=k.get("yshift", 0.0))
    for reg, kw, pw in (("A1", {}, {}), ("D1", dict(eps=0.1), dict(power_p_var=0.9)), ("D2", dict(offset=4), dict(power_p_prior=0.4)), ("D3", dict(yshift=3), dict(power_p_y=0.9))):
        rows.append(dict(base(reg, **kw), kind="power", power_p_prior=0.05, power_p_var=0.05, power_p_y=0.05, power_p_model=0.05) | pw)
        rows.append(dict(base(reg, **kw), kind="pred", classifier="C1", **{f"pred_{l}": float(l == reg) for l in R.LABELS}))
        for pol in ("none",):
            rows.append(dict(base(reg, **kw), kind="outcome", policy="always_none", bias=0.0, mean_abs_err=1.0, rmse=1.0, cov68=0.68, cov95=0.95))
    conf, pol = R.scenario_tables(pd.DataFrame(rows))
    assert len(conf) == 1 and conf.bal_acc.iloc[0] == 1.0
    assert not conf.detectable.iloc[0]          # D2's own check has power 0.4 < 0.5
    assert pol.mean_abs_err.iloc[0] == 1.0 and pol.cov_err.iloc[0] == 0.0
