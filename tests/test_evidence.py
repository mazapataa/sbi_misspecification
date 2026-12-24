import numpy as np
import pandas as pd
import pytest

from msbi import evidence, geometry

PROFILES = ["S1", "S2", "S3", "S4", "S5", "T1", "O1"]


def fake_df():
    rows = []
    rng = np.random.default_rng(0)
    for field in ("gaussian", "lognormal"):
        for N in (64, 128):
            for summ, scale in (("ps", 1.0), ("peaks", 12.0), ("l1", 0.5)):
                for p in PROFILES:
                    g = scale * (1 + PROFILES.index(p)) * (1 + 0.1 * N / 64)
                    rows.append(dict(field=field, N=N, summary=summ, profile=p, gamma2=g, gamma2_lo=0.8 * g, gamma2_hi=1.2 * g,
                                     gamma2_M=0.9 * g, gamma2_M_lo=0.7 * g, gamma2_M_hi=g, d_eff=5))
    return pd.DataFrame(rows)


def fake_boots(df, scale_noise=0.05):
    rng = np.random.default_rng(1)
    boots = {}
    for (f, N), g in df.groupby(["field", "N"]):
        d = {}
        for summ in ("ps", "peaks", "l1"):
            base = np.array([g[(g.summary == summ) & (g.profile == p)].gamma2.iloc[0] for p in PROFILES])
            d[summ] = np.ones((50, 1, 5)) * 0
            arr = np.zeros((50, len(PROFILES), len(geometry.METRICS)))
            arr[:, :, geometry.METRICS.index("gamma2")] = base * (1 + scale_noise * rng.standard_normal((50, len(PROFILES))))
            d[summ] = arr
        boots[(f, N)] = d
    return boots


def test_thresholds_come_from_the_config():
    assert evidence.thresholds() == (130, 280)


def test_dp1_table_picks_the_largest_baryon_like_profile_and_flags():
    t = evidence.dp1_table(fake_df())
    assert len(t) == 2 * 2 * 3 and (t.profile == "S5").all()  # T1 and O1 are controls, excluded
    r = t[(t.field == "lognormal") & (t.summary == "peaks") & (t.N == 64)].iloc[0]
    assert r.gamma2 == pytest.approx(12.0 * 5 * 1.1) and r.reaches_130 == (r.gamma2 >= 130) and not r.reaches_280


def test_hos_over_ps_ratio_and_interval():
    df = fake_df()
    t = evidence.hos_over_ps(df, fake_boots(df), PROFILES)
    r = t[(t.summary == "peaks") & (t.N == 64) & (t.profile == "S1")].iloc[0]
    assert r.ratio == pytest.approx(12.0) and r.ratio_lo < 12.0 < r.ratio_hi
    assert set(t.field) == {"lognormal"}


def test_area_dependence_ratio():
    df = fake_df()
    t = evidence.area_dependence(df, fake_boots(df), PROFILES, "lognormal")
    assert np.allclose(t.ratio, 1.2 / 1.1)  # gamma^2 scales as (1 + 0.1 N / 64): N = 128 over N = 64
    assert (t.argmax_N == 128).all() and (t.argmin_N == 64).all()


def test_area_scaling_table_identity_and_driver():
    rows = []
    for N, n in ((64, 100), (128, 400)):
        for p in ("S1", "S2"):
            b = 0.1 * np.sqrt(n) * (1.5 if (p == "S2" and N == 128) else 1.0)   # S2: b grows faster than sqrt(n)
            lam = 0.05 * n * (1.0 if p == "S2" else 2.0 if N == 128 else 1.0)    # S1: lambda grows faster than n
            rows.append(dict(field="lognormal", summary="ps", profile=p, N=N, b_lnA=b, b_n=0.5 * b, lam=lam, gamma2=lam / b**2))
    t = evidence.area_scaling_table(pd.DataFrame(rows), {64: 100, 128: 400})
    r = t[t.N == 128].set_index("profile")
    for p in ("S1", "S2"):  # gamma^2 ratio = (lambda/n ratio) / (b/sqrt(n) ratio)^2, exactly
        assert r.loc[p, "gamma2_ratio"] == pytest.approx(r.loc[p, "lam_over_n"] / r.loc[p, "b_over_sqrtn"] ** 2)
    assert r.loc["S1", "driver"] == "lambda" and r.loc["S2", "driver"] == "b"
    assert (t[t.N == 64].b_over_sqrtn == 1).all()
