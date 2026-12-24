"""M3 smoke test: the M0 toy (box prior [-3, 3]^2, x = theta + 0.3 noise) trained to convergence, with no 30-epoch cap.

The M0 smoke test, capped at 30 epochs, gave a posterior s.d. of 0.261 (13% low). This turns it into a pass/fail check.
"""
import numpy as np
import pytest
import torch

from msbi import npe

SD = 0.3
XO = np.array([0.5, -0.5])
N_TRAIN, N_TEST = 20000, 1000


@pytest.fixture(scope="module")
def trained():
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    theta = rng.uniform(-3, 3, (N_TRAIN, 2))
    x = theta + SD * rng.standard_normal((N_TRAIN, 2))
    prior = npe.box_prior([-3, -3], [3, 3])
    post, info = npe.train_npe(theta, x, prior, seed=0)
    return post, info


def test_trains_to_convergence_without_the_epoch_cap(trained):
    _, info = trained
    assert info["epochs"] > 30 and info["epochs"] < info["max_num_epochs"]  # the 30-epoch cap is gone, early stopping fired


def test_posterior_mean_and_sd_match_the_analytic_values(trained):
    post, _ = trained
    s = npe.sample_posterior(post, XO[None].astype(np.float32), 4000)[:, 0]  # (4000, 2)
    np.testing.assert_allclose(s.mean(0), XO, atol=0.05)           # analytic posterior mean: x_o (box edges are > 8 sd away)
    np.testing.assert_allclose(s.std(0), SD, rtol=0.10)             # within 10% of 0.30 (the capped run gave 0.261)


def test_coverage_on_1000_test_simulations_within_0p03(trained):
    post, _ = trained
    rng = np.random.default_rng(99)
    theta = rng.uniform(-3, 3, (N_TEST, 2))  # calibration is defined for theta* drawn from the prior (U(-2.5, 2.5) mismatched TARP: 0.75)
    x = theta + SD * rng.standard_normal((N_TEST, 2))
    c = npe.calibration(post, theta, x, n_post=1000, lo=np.array([-3.0, -3.0]), hi=np.array([3.0, 3.0]), seed=1)
    for lev in (0.68, 0.95):
        cov = npe.coverage(c["f_hpd"], lev)
        tarp = npe.coverage(c["f_tarp"], lev)
        print(f"HPD coverage at {lev}: {cov:.3f}, TARP {tarp:.3f}")
        assert abs(cov - lev) <= 0.03 and abs(tarp - lev) <= 0.03
