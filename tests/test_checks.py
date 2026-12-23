"""Goodness-of-fit rule: A1 rejection rate (decision F) and the scale-cut study."""
import numpy as np
import pytest

from msbi import checks, discrepancy, spectra

R_A1 = 2000


# At N = 512 one cut (j = 15) rejects at 0.0695, above the 0.0646 limit. A 16,000-draw run (results/summary/a1_rejection.csv,
# scripts/a1_calibration.py) shows a real drift, from 0.046 at j = 3 to 0.061 at j = 19 (+6.5 s.e.): the chi^2(j-2) null is slightly
# miscalibrated for merged bins of 8-50 modes. The criterion is kept as specified; the miss stays visible as a strict xfail.
_N512 = pytest.mark.xfail(strict=True, reason="GoF rule over-rejects under A1 at N = 512 (0.0695 at j = 15 > 0.0646)")


@pytest.mark.parametrize("N", [64, 128, 256, pytest.param(512, marks=_N512)])
def test_A1_per_test_rejection_rate_within_3_binomial_se(N):
    """Decision F: under A1 the per-test rejection rate of the GoF rule is 0.05 +- 3 binomial s.e. at every area.

    One test per scale cut j = 3..B (the pilot's per-test rates); 0.05 +- 3 sqrt(.05 .95 / R) is fixed by R.
    """
    gb = spectra.lattice(N, N * spectra.PIXEL).bins()
    rates = checks.gof_rejection_rates(gb, None, R_A1, np.random.default_rng(100 + N))
    se = np.sqrt(0.05 * 0.95 / R_A1)
    print(f"N={N}: B={gb.B}, rates min/max = {rates.min():.4f}/{rates.max():.4f} (limits {0.05-3*se:.4f}..{0.05+3*se:.4f})")
    assert np.all(np.abs(rates - 0.05) <= 3 * se)


def test_rejection_rate_rises_under_a_discrepancy_and_respects_the_noncentral_bound():
    # lambda evaluated at the Whittle pseudo-true value is not the minimum over theta, so P(ncx2(B-2, lambda) > crit)
    # is an upper bound on the power of the full-range test (it is not an estimate: measured 0.20 against 0.27 here).
    from scipy import stats
    gb = spectra.lattice(256, 256 * spectra.PIXEL).bins()
    prof = discrepancy.get("S4")
    Pu = np.exp(spectra.design(gb.ku) @ spectra.TH0 + prof(gb.ku))
    mustar = gb.mean(Pu)
    tdag = spectra.pseudo_true_binned(mustar, gb)
    mu_t, _ = gb.mean_and_grad(tdag)
    lam = np.sum(gb.n * (mustar / mu_t - 1) ** 2)
    bound = stats.ncx2.sf(stats.chi2.ppf(0.95, gb.B - 2), gb.B - 2, lam)
    R = 1000
    rate = checks.gof_rejection_rates(gb, prof, R, np.random.default_rng(1))[-1]
    null = checks.gof_rejection_rates(gb, None, R, np.random.default_rng(1))[-1]
    print(f"lambda = {lam:.2f}, noncentral bound {bound:.3f}, rate under S4 {rate:.3f}, under A1 {null:.3f}")
    assert rate > null + 0.08
    assert rate <= bound + 3 * np.sqrt(bound * (1 - bound) / R)


def test_scale_cut_study_columns_and_null():
    gb = spectra.lattice(128, 128 * spectra.PIXEL).bins()
    df = checks.scale_cut_study(gb, {"A1": discrepancy.get("A1"), "S1": discrepancy.get("S1")}, R=200, seed=3)
    assert {"profile", "kmax_oracle", "kmax_rule_med", "P_bias_gt_0p3", "gamma2"} <= set(df.columns)
    a1 = df[df.profile == "A1"].iloc[0]
    assert a1.P_bias_gt_0p3 == 0.0 and a1.kmax_oracle == pytest.approx(gb.edges[-1])
