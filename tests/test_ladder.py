import numpy as np
import pytest

from msbi import ladder


def test_gaussian_rung_in_log_variables_is_exact_to_monte_carlo():
    rows = ladder.run_rung(64, "log", "L0", profiles=("S1", "S5"), amp=0.25, n_fwd=40000, seed=1)
    for r in rows:
        assert r["ess"] > 5000
        assert r["err_vs_exact_derivative"] < 0.03 and r["err_vs_linear_projection"] < 0.03


def test_rungs_and_merging_have_the_advertised_bins():
    assert ladder.Rung(64, "raw", "L2m").n.min() >= 32 and ladder.Rung(64, "raw", "L2").n.min() >= 8
    assert ladder.Rung(64, "raw", "L2m").gb.B < ladder.Rung(64, "raw", "L2").gb.B


def test_l1_variance_depends_on_theta_but_the_log_gamma_variance_does_not():
    r = ladder.Rung(64, "raw", "L1")
    a, b = r.gb.mean_and_grad(np.array([0.0, 2.0]))[0], r.gb.mean_and_grad(np.array([0.5, 2.0]))[0]
    assert np.allclose(b / a, np.exp(0.5))                   # raw variance mu^2/n scales by exp(2 * 0.5)
    assert np.allclose(ladder.Rung(64, "log", "L2").C0, ladder.Rung(64, "log", "L0").C0)
