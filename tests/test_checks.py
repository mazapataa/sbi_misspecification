"""Goodness-of-fit rule: A1 rejection rate (decision F) and the scale-cut study."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from msbi import checks, discrepancy, spectra

R_A1 = 2000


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


# ---- Monte Carlo null (replaces the chi^2(j - 2) reference; decision of 24 Dec 2026) ----
R_NULL, R_TEST = 20000, 2000


@pytest.mark.parametrize("N", [64, 128, 256])
def test_A1_rate_with_monte_carlo_null_on_independent_seeds(N):
    """Calibrated null: 20,000 replicates under A1, same fitting procedure; the rejection rate on independent draws is
    0.05 +- 3 binomial s.e. at every scale cut j. (N = 512 and the lognormal field are in `scripts/run_gof_null.py`,
    recorded in results/summary/a1_rejection_mc.csv and checked below.)"""
    gb = spectra.lattice(N, N * spectra.PIXEL).bins()
    null = checks.null_statistics(gb.sample(np.exp(spectra.design(gb.ku) @ spectra.TH0), np.random.default_rng([7, N, 0]), R_NULL), gb)
    crit = checks.critical_values(null)
    new = checks.null_statistics(gb.sample(np.exp(spectra.design(gb.ku) @ spectra.TH0), np.random.default_rng([7, N, 1]), R_TEST), gb)
    rates = checks.rejection_rates(new, crit)
    se = np.sqrt(0.05 * 0.95 / R_TEST)
    print(f"N={N}: rates {rates.min():.4f}..{rates.max():.4f}, limits +-{3 * se:.4f}")
    assert np.all(np.abs(rates - 0.05) <= 3 * se)


def test_critical_values_differ_from_chi2_where_bins_are_small():
    gb = spectra.lattice(128, 128 * spectra.PIXEL).bins()
    P0 = np.exp(spectra.design(gb.ku) @ spectra.TH0)
    crit = checks.critical_values(checks.null_statistics(gb.sample(P0, np.random.default_rng(1), 20000), gb))
    chi2 = stats.chi2.ppf(0.95, np.arange(3, gb.B + 1) - 2)
    assert np.all(np.abs(crit / chi2 - 1) < 0.1) and np.abs(crit / chi2 - 1).max() > 0.005  # close to chi^2 but not equal


def test_fit_binned_chunking_is_exact():
    gb = spectra.lattice(64, 64 * spectra.PIXEL).bins()
    P = gb.sample(np.exp(spectra.design(gb.ku) @ spectra.TH0), np.random.default_rng(2), 50)
    np.testing.assert_allclose(spectra.fit_binned(P, gb, chunk=7), spectra.fit_binned(P, gb), rtol=0, atol=1e-12)


# Primary 2,000-draw A1 checks (test seed tag 3) that exceed 3 binomial s.e. at some scale cut. Both were replicated on fresh
# independent draws (tag 4, 2,000 draws): within 3 s.e. (max |z| 1.54 and 0.92). Documented, not hidden: a change in the record
# changes this set and fails the test.
KNOWN_PRIMARY_EXCURSIONS = {("wp1", "gaussian", 512), ("wp1c", "lognormal", 256)}


def test_recorded_mc_a1_rates():
    path = checks.ROOT / "results" / "summary" / "a1_rejection_mc.csv"
    assert path.exists(), "run scripts/run_gof_null.py first"
    d = pd.read_csv(path)
    prim = d[d.test_tag == 3]
    assert set(prim.field) == {"gaussian", "lognormal"} and set(prim.N) == {64, 128, 256, 512} and set(prim.experiment) == {"wp1", "wp1c"}
    assert prim.groupby(["experiment", "field", "N"]).ngroups == 16 and (prim.Rtest == 2000).all() and (prim.R == 20000).all()
    beyond = {k for k, g in prim.groupby(["experiment", "field", "N"]) if (g.z_vs_0p05.abs() > 3).any()}
    assert beyond == KNOWN_PRIMARY_EXCURSIONS, beyond
    assert abs(prim.z_vs_0p05.mean()) < 1 and abs(prim.rate.mean() - 0.05) < 0.003  # no overall bias
    rep = d[d.test_tag == 4]
    assert {tuple(k) for k in rep[["experiment", "field", "N"]].drop_duplicates().values} == KNOWN_PRIMARY_EXCURSIONS
    assert (rep.z_vs_0p05.abs() <= 3).all()
