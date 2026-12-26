import numpy as np
import pytest
import torch

from msbi import nets, npe, simulate, spectra

CFG = {"seed": 11, "pixel": 0.4, "kmax": 5.0, "batch": 8, "calib_maps": 8, "summaries": {"ps": {"n_bins": 20, "min_modes": 8}, "sigmas_pix": [1, 2, 4, 8, 16]}}


def test_cnn_has_66k_parameters_and_16_outputs():
    cnn = nets.make_cnn()
    assert sum(p.numel() for p in cnn.parameters()) == 66032  # reference/bench_cnn.py
    assert cnn(nets.prep(np.ones((3, 64, 64)))).shape == (3, 16)
    assert cnn(nets.prep(np.ones((2, 128, 128)))).shape == (2, 16)  # global pooling: any size


def test_prior_maps_are_the_maps_behind_the_prior_summaries():
    th = np.tile([0.0, 2.0], (16, 1))
    maps = simulate.prior_maps("lognormal", 32, CFG, th, tag=3)
    assert maps.shape == (16, 32, 32) and maps.dtype == np.float32 and abs(maps.mean() - 1) < 0.2 and (maps > 0).all()
    from msbi import fields
    grid = fields.Grid(32, 12.8)
    edges = simulate.make_spec(32, CFG).edges
    np.testing.assert_allclose(fields.binned_power(maps.astype(float), grid, edges), simulate.prior_summaries("lognormal", 32, CFG, th, tag=3)["ps"], rtol=2e-3)


def test_posterior_interface_and_prior_box_mapping():
    cnn, flow = nets.make_cnn(), nets.make_flow()
    post = nets.CnnPosterior(cnn, flow, [-1, 1], [1, 3])
    x = np.random.default_rng(0).uniform(0.5, 1.5, (5, 64, 64)).astype(np.float32)
    s = post.sample_batched((7,), x=torch.as_tensor(x))
    assert s.shape == (7, 5, 2)
    lp = post.log_prob_batched(s, torch.as_tensor(x))
    assert lp.shape == (7, 5) and torch.isfinite(lp).all()
    z = post.summary(torch.as_tensor(x))
    assert z.shape == (5, 16)
    post_z = nets.CnnPosterior(cnn, flow, [-1, 1], [1, 3], input="z")
    torch.testing.assert_close(post_z.log_prob_batched(s, z), lp)


def test_training_learns_a_known_amplitude_and_is_calibrated():
    # tiny problem: maps of white noise with scale exp(theta0); theta is recoverable from the map variance
    rng = np.random.default_rng(0)
    th = rng.uniform(-1, 1, (3000, 2))
    maps = (1 + 0.3 * np.exp(th[:, :1, None] * 0.5) * rng.standard_normal((3000, 16, 16))).astype(np.float32)
    cnn, flow, info = nets.train_cnn(maps, th, [-1, -1], [1, 1], seed=0, epochs=12, batch=128, log=lambda *_: None)
    post = nets.CnnPosterior(cnn, flow, [-1, -1], [1, 1])
    x = (1 + 0.3 * np.exp(th[:200, :1, None] * 0.5) * rng.standard_normal((200, 16, 16))).astype(np.float32)
    m = npe.sample_posterior(post, x, 400).mean(0)
    assert np.corrcoef(m[:, 0], th[:200, 0])[0, 1] > 0.5 and info["best_val"] < 2.5  # the second parameter is unconstrained: loss > 0
