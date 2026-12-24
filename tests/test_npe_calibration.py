"""Calibration metrics (SBC ranks, HPD and TARP coverage) checked on analytic posteriors, and prior-sampled simulations."""
import numpy as np
import pytest
import torch
from scipy import stats

from msbi import npe, simulate, spectra

LO, HI = np.array([-3.0, -3.0]), np.array([3.0, 3.0])
SD = 0.3


class GaussianPosterior:
    """Exact posterior N(x, sd_used^2 I) for x = theta + 0.3 noise under a flat prior (box far away)."""
    def __init__(self, sd_used=SD, seed=0):
        self.sd, self.g = sd_used, torch.Generator().manual_seed(seed)

    def sample_batched(self, sample_shape, x, **kw):
        return x[None] + self.sd * torch.randn((*sample_shape, *x.shape), generator=self.g)

    def log_prob_batched(self, theta, x, **kw):
        return -0.5 * (((theta - x[None]) / self.sd) ** 2).sum(-1)


def make_tests(n=1000, seed=1):
    # theta* spread over +-50: effectively a flat prior, so N(x, 0.3^2) is the exact posterior (no box-edge truncation)
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-50, 50, (n, 2))
    return theta, theta + SD * rng.standard_normal((n, 2))


def run(post, n=1000, n_post=1000):
    theta, x = make_tests(n)
    return npe.calibration(post, theta, x, n_post=n_post, lo=LO, hi=HI, seed=3)


def test_exact_posterior_is_calibrated():
    c = run(GaussianPosterior())
    se = np.sqrt(0.68 * 0.32 / 1000)
    for key in ("hpd", "tarp"):
        for lev in (0.68, 0.95):
            cov = npe.coverage(c[f"f_{key}"], lev)
            assert abs(cov - lev) < 3 * np.sqrt(lev * (1 - lev) / 1000), (key, lev, cov)
    assert stats.kstest(c["ranks"][:, 0] / 1000, "uniform").pvalue > 1e-3
    assert stats.kstest(c["ranks"][:, 1] / 1000, "uniform").pvalue > 1e-3
    np.testing.assert_allclose(c["z_std"], 1.0, atol=0.08)
    assert c["mean"].shape == (1000, 2) and c["sd"].shape == (1000, 2)
    np.testing.assert_allclose(c["sd"].mean(), SD, rtol=0.02)


def test_overconfident_posterior_is_detected():
    c = run(GaussianPosterior(sd_used=0.7 * SD))
    assert npe.coverage(c["f_hpd"], 0.68) < 0.68 - 0.1 and npe.coverage(c["f_hpd"], 0.95) < 0.95 - 0.05
    # TARP with one random reference point per test is far less sensitive to overconfidence than HPD coverage (it is reported
    # alongside, not used for the acceptance criterion), so only its sign is checked here.
    assert npe.coverage(c["f_tarp"], 0.68) < 0.68 + 0.02
    assert stats.kstest(c["ranks"][:, 0] / 1000, "uniform").pvalue < 1e-3


def test_underconfident_posterior_is_detected():
    c = run(GaussianPosterior(sd_used=1.4 * SD))
    assert npe.coverage(c["f_hpd"], 0.68) > 0.68 + 0.1


def test_calibration_is_reproducible():
    a, b = run(GaussianPosterior(seed=5)), run(GaussianPosterior(seed=5))
    np.testing.assert_array_equal(a["f_hpd"], b["f_hpd"])
    np.testing.assert_array_equal(a["ranks"], b["ranks"])


def test_coverage_report_flags_tolerance():
    f = np.linspace(0, 1, 1001)  # perfectly uniform credibility levels
    rep = npe.coverage_report(f, f, n_test=1000, tol=0.03)
    assert rep["hpd68"] == pytest.approx(0.68, abs=0.002) and rep["fail"] is False
    bad = np.clip(f * 0.8, 0, 1)  # too many tests fall inside every region
    assert npe.coverage_report(bad, f, n_test=1000, tol=0.03)["fail"] is True


# ---- simulations at prior draws ----
CFG = {"seed": 11, "pixel": 0.4, "kmax": 5.0, "calib_maps": 8, "batch": 8,
       "summaries": {"ps": {"n_bins": 20, "min_modes": 8}, "sigmas_pix": [1, 2, 4, 8, 16]}}


@pytest.mark.parametrize("field", ["gaussian", "lognormal"])
def test_prior_summaries_at_the_fiducial_equal_the_fiducial_simulation(field):
    n = 16
    got = simulate.prior_summaries(field, 32, CFG, np.tile(spectra.TH0, (n, 1)), tag=4)
    ref = simulate.run_cell(field, 32, dict(CFG, n_sims=n, half_step_check_max_N=0, profiles=[], h=[0.05, 0.05], amplitude=1.0),
                            workers=1, settings=[("fid", tuple(spectra.TH0), None)], seed_tag=4)
    for k in ("ps", "l1"):
        np.testing.assert_allclose(got[k], ref["arrays"][k][0], rtol=1e-9)


def test_prior_summaries_respond_to_theta():
    n = 80
    th = np.tile(spectra.TH0, (n, 1))
    th[:, 1] += np.linspace(-0.4, 0.4, n)  # steeper spectrum -> less small-scale power
    s = simulate.prior_summaries("gaussian", 64, CFG, th, tag=5)
    gb = spectra.lattice(64, 64 * 0.4).bins()
    y = np.log(s["ps"][:, -1]) - np.log(s["ps"][:, 0])
    slope = np.polyfit(th[:, 1], y, 1)[0]
    assert abs(slope + np.log(gb.kc[-1] / gb.kc[0])) < 0.5  # analytic: d ln(P_hi / P_lo) / dn = -ln(k_hi / k_lo)
    assert s["ps"].shape[0] == n and s["l1"].shape == (n, 4)


# ---- the 3-seed mixture ensemble ----
class ShiftedPosterior(GaussianPosterior):
    """N(x + shift, sd^2): a member that disagrees with the others."""
    def __init__(self, shift, seed=0):
        super().__init__(seed=seed)
        self.shift = shift

    def sample_batched(self, sample_shape, x, **kw):
        return super().sample_batched(sample_shape, x + self.shift, **kw)

    def log_prob_batched(self, theta, x, **kw):
        return super().log_prob_batched(theta, x + self.shift, **kw)


def test_ensemble_shapes_and_mixture_density():
    members = [ShiftedPosterior(torch.tensor([d, 0.0]), seed=i) for i, d in enumerate((-0.3, 0.0, 0.3))]
    ens = npe.EnsemblePosterior(members)
    x = torch.zeros(4, 2)
    s = ens.sample_batched((1000,), x=x)
    assert s.shape == (1000, 4, 2)
    assert abs(float(s[..., 0].mean())) < 0.03 and float(s[..., 0].std()) > SD * 1.15  # mixture wider than a member
    th = torch.randn(7, 4, 2)
    lp = ens.log_prob_batched(th, x)
    ref = torch.logsumexp(torch.stack([m.log_prob_batched(th, x) for m in members]), 0) - np.log(3)
    torch.testing.assert_close(lp, ref)


def test_ensemble_of_identical_members_is_one_member():
    ens = npe.EnsemblePosterior([GaussianPosterior(seed=s) for s in range(3)])
    c = run(ens)
    for lev in (0.68, 0.95):
        assert abs(npe.coverage(c["f_hpd"], lev) - lev) < 3 * np.sqrt(lev * (1 - lev) / 1000)


def test_ensemble_sample_sizes_split_evenly():
    ens = npe.EnsemblePosterior([GaussianPosterior(seed=s) for s in range(3)])
    assert ens.sample_batched((1000,), x=torch.zeros(2, 2)).shape[0] == 1000
    assert ens.sample_batched((10,), x=torch.zeros(2, 2)).shape[0] == 10
