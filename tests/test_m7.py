"""M7 Part A library (src/msbi/m7.py): analytic and construction checks. Nothing here reads the sealed held-out files."""
import numpy as np
import torch

from msbi import m7, simulate

CFG = {"seed": 7, "pixel": 0.4, "kmax": 5.0, "batch": 25, "summaries": {"ps": {"n_bins": 20, "min_modes": 8}, "sigmas_pix": [1, 2, 4, 8, 16]}}


def test_profile_none_reproduces_prior_summaries_exactly():
    th = np.random.default_rng(0).uniform([-0.5, 1.5], [0.5, 2.5], (40, 2))
    for field in ("gaussian", "lognormal"):
        a = m7.summaries_at(field, 64, CFG, th, 11, "ps")
        b = np.log(simulate.prior_summaries(field, 64, CFG, th, tag=11)["ps"])
        assert np.array_equal(a, b)


def test_paired_template_is_much_quieter_than_unpaired_and_amplitude_zero_is_null():
    th = np.tile([0.0, 2.0], (200, 1))
    base = m7.summaries_at("gaussian", 64, CFG, th, 21, "ps")
    alt = m7.summaries_at("gaussian", 64, CFG, th, 21, "ps", "S1", 1.0)
    indep = m7.summaries_at("gaussian", 64, CFG, th, 22, "ps", "S1", 1.0)
    assert (alt - base).std(0).mean() < 0.35 * (indep - base).std(0).mean()      # common seeds cancel most of the noise
    assert np.abs((m7.summaries_at("gaussian", 64, CFG, th, 21, "ps", "S1", 0.0) - base)).max() < 1e-9
    assert np.abs((alt - base).mean(0)).max() > 0.05                              # and S1 really shifts the spectrum


def test_paired_template_cumulative_means_and_base_reuse():
    th = np.random.default_rng(1).uniform([-0.3, 1.7], [0.3, 2.3], (6, 2))
    cum, base = m7.paired_template("lognormal", 64, CFG, th, 31, "ps", "S2", 1.0, K=5)
    assert cum.shape == (6, 5, base.shape[2])
    alt = m7.summaries_at("lognormal", 64, CFG, np.repeat(th, 5, 0), 31, "ps", "S2", 1.0).reshape(6, 5, -1)
    assert np.allclose(cum[:, 0], alt[:, 0] - base[:, 0]) and np.allclose(cum[:, 4], (alt - base).mean(1))
    cum2, base2 = m7.paired_template("lognormal", 64, CFG, th, 31, "ps", "S2", 1.0, K=5, base=base)
    assert np.array_equal(cum, cum2) and base2 is base


class _Gauss:
    """Exact Gaussian 'posterior' N(x[:, :2], s^2) on a box, with the ensemble interface of npe.EnsemblePosterior."""
    def __init__(self, s=0.5, lo=-1.0, hi=1.0):
        self.s, self.lo, self.hi = s, lo, hi

    def sample_batched(self, shape, x, **kw):
        return (x[None, :, :2] + self.s * torch.randn(shape[0], len(x), 2)).clamp(self.lo, self.hi)   # like an NPE: samples stay inside the box

    def log_prob_batched(self, th, x, **kw):
        lp = -0.5 * (((th - x[None, :, :2]) / self.s) ** 2).sum(-1)
        inside = ((th >= self.lo) & (th <= self.hi)).all(-1)
        return torch.where(inside, lp, torch.full_like(lp, -float("inf")))


def test_evaluate_units_calibration_and_outside_support():
    rng = np.random.default_rng(2)
    n = 4000
    truth = rng.uniform(-0.2, 0.2, (n, 2))
    x = truth + 0.5 * rng.standard_normal((n, 2))                            # posterior centred on x with s.d. 0.5: calibrated
    sigma = np.full((n, 2), 0.5)
    err, f, mean = m7.evaluate(_Gauss(lo=-50, hi=50), x, truth, sigma, 400, 0)   # wide box: no truncation of the mock samples
    assert abs(err.std() - 1.0) < 0.05 and abs(err.mean()) < 0.05            # error in sigma units is N(0, 1)
    assert np.allclose(mean - truth, err * 0.5, atol=1e-5)
    assert abs(np.mean(f <= 0.68) - 0.68) < 0.03 and abs(np.mean(f <= 0.95) - 0.95) < 0.02
    _, f_out, _ = m7.evaluate(_Gauss(lo=-1.0, hi=1.0), x[:5], np.full((5, 2), 1.5), sigma[:5], 100, 0)
    assert np.all(f_out == 1.0)                                              # a truth outside the box is never covered
    sd = m7.posterior_sd(_Gauss(lo=-50, hi=50), x[:50], 2000, 1)
    assert np.abs(sd - 0.5).max() < 0.05


def test_inclusion_rule():
    assert m7.included([0.0, 2.0], [0.1, 0.1], [-1, 1], [1, 3], 3)
    assert not m7.included([0.8, 2.0], [0.1, 0.1], [-1, 1], [1, 3], 3)
    assert m7.included([0.8, 2.0], [0.1, 0.1], [-1, 1], [1, 3], 1)


def test_pstar_symmetry_and_degenerate_cases():
    assert m7.pstar(0.3, 0.3) == 0.5
    assert abs(m7.pstar(0.1, 0.3) - 0.25) < 1e-12
    assert m7.pstar(-0.2, 0.3) == 0.0 and np.isnan(m7.pstar(0.2, -0.1)) and np.isnan(m7.pstar(0.2, 0.0))
    assert np.allclose(m7.pstar(np.array([0.1, 0.2]), np.array([0.1, 0.6])), [0.5, 0.25])


def test_symmetric_error_gives_equal_harm_and_gain():
    """CLAUDE.md 3k prediction 2 (analytic): if the correction removes the shift b exactly, A1 harm E|e - b| - E|e| equals D1 gain E|e + b| - E|e|."""
    e = np.random.default_rng(3).standard_normal(200000)
    for b in (0.3, 1.0, 3.0):
        harm, gain = np.mean(np.abs(e - b)) - np.mean(np.abs(e)), np.mean(np.abs(e + b)) - np.mean(np.abs(e))
        assert abs(harm - gain) < 0.01
    b = 3.0                                                                    # large shift: gain -> |b| - E|e| = |b| - sqrt(2/pi), not |b|
    assert abs(np.mean(np.abs(e + b)) - np.mean(np.abs(e)) - (b - np.sqrt(2 / np.pi))) < 0.02


def test_case_bootstrap_interval_covers_the_mean_and_reproduces():
    v = np.random.default_rng(4).standard_normal(500)
    a, lo, hi = m7.case_bootstrap(v, 1000, 0)
    assert lo < a < hi and abs(a - v.mean()) < 1e-12
    assert m7.case_bootstrap(v, 1000, 0) == (a, lo, hi)
    assert abs((hi - lo) - 2 * 1.96 / np.sqrt(500)) < 0.03


def test_box_ensemble_projects_onto_the_box_and_raw_mode_does_not():
    class Raw(_Gauss):
        def sample_batched(self, shape, x, reject_outside_prior=True, **kw):
            assert reject_outside_prior is False                              # the wrapper never lets sbi's rejection sampler run
            return x[None, :, :2] + self.s * torch.randn(shape[0], len(x), 2)

    x = torch.full((3, 2), 5.0)
    proj = m7.BoxEnsemble(Raw(), [-1, -1], [1, 1]).sample_batched((50,), x=x)
    assert float(proj.max()) == 1.0 and float(proj.min()) >= -1.0 and float(proj.std(0).max()) < 1e-6   # all mass outside: pinned at the edge
    raw = m7.BoxEnsemble(Raw(), [-1, -1], [1, 1], project=False).sample_batched((2000,), x=x)
    assert abs(float(raw.mean()) - 5.0) < 0.05 and abs(float(raw.std()) - 0.5) < 0.05
    inside = m7.BoxEnsemble(Raw(s=0.1), [-5, -5], [5, 5]).sample_batched((50,), x=torch.zeros(2, 2))
    assert float(inside.abs().max()) < 1.0                                    # mass inside: untouched


class _Mix1D:
    """Mock flow N(mu(x), s^2) in two dims with mu = x[:, :2] + shift."""
    def __init__(self, shift, s=0.5):
        self.shift, self.s = shift, s

    def sample_batched(self, shape, x, **kw):
        return x[None, :, :2] + self.shift + self.s * torch.randn(shape[0], len(x), 2)

    def log_prob_batched(self, th, x, **kw):
        return -0.5 * (((th - x[None, :, :2] - self.shift) / self.s) ** 2).sum(-1) - 2 * float(np.log(self.s * np.sqrt(2 * np.pi)))


def test_draw_reproduces_evaluate_samples_and_mixture_is_calibrated_when_the_mix_equals_p():
    ens = _Mix1D(0.0)
    x = torch.randn(450, 2).numpy()
    a = m7.draw(ens, x, 50, 5)
    torch.manual_seed(5)
    assert torch.equal(a[:, :200], ens.sample_batched((50,), x=torch.as_tensor(x[:200])))   # same seed + batch start -> same samples
    # truth drawn from the mixture: with prob p the shifted model (corrected), else the unshifted one; the mixture credibility is uniform
    rng = np.random.default_rng(0)
    n, S, p = 20000, 1000, 0.25
    x = rng.standard_normal((n, 2)).astype(np.float32)
    qc, qn = _Mix1D(1.0), _Mix1D(0.0)
    from_c = rng.random(n) < p
    truth = x + np.where(from_c[:, None], 1.0, 0.0) + 0.5 * rng.standard_normal((n, 2))
    xt = torch.as_tensor(x)
    s_c, s_n = m7.draw(qc, x, S, 1), m7.draw(qn, x, S, 2)
    tt = torch.as_tensor(truth, dtype=torch.float32)
    lp = lambda q, th: m7.logp(q, th, x)
    mean, f = m7.mixture_remedy(p, s_c, s_n, lp(qc, s_c), lp(qn, s_c), lp(qc, s_n), lp(qn, s_n), lp(qc, tt[None])[0], lp(qn, tt[None])[0])
    f = f.numpy()
    assert abs(np.mean(f <= 0.68) - 0.68) < 0.013 and abs(np.mean(f <= 0.95) - 0.95) < 0.008      # s.e. 0.0033 / 0.0015
    assert np.allclose(mean.numpy(), x + p * 1.0, atol=0.1)                       # mean = p mean_c + (1 - p) mean_n
    # a pure remedy that is wrong for the truth under-covers; p = 0 and 1 recover the pure remedies
    m0, f0 = m7.mixture_remedy(0.0, s_c, s_n, lp(qc, s_c), lp(qn, s_c), lp(qc, s_n), lp(qn, s_n), lp(qc, tt[None])[0], lp(qn, tt[None])[0])
    assert torch.allclose(m0, s_n.mean(0)) and np.mean(f0.numpy() <= 0.68) < 0.6


# ---------------------------------------------------------------------------------------------------------------------------------
# M7b: template sensitivity D and the iterated template (CLAUDE.md sec. 3l)
# ---------------------------------------------------------------------------------------------------------------------------------
def _linear_model(G, c, K=100, n_fid=2000, seed=0):
    """Summaries s = J0 theta + e (e shared by every point of one run: common random numbers); alternative = base + c + G theta, so
    Delta(theta) = c + G theta and dDelta/dtheta = G exactly."""
    rng = np.random.default_rng(seed)
    J0 = np.array([[1.0, 0.2], [0.3, -1.0], [0.5, 0.5], [-0.4, 0.8]])
    th0, sigma = np.array([0.0, 2.0]), np.array([0.1, 0.05])
    e = rng.normal(size=(K, 4))
    diff_pm, base_pm = np.zeros((2, 2, K, 4)), np.zeros((2, 2, K, 4))
    for k in range(2):
        for s_, sgn in enumerate((-1, 1)):
            th = th0 + sgn * sigma[k] * np.eye(2)[k]
            base = th @ J0.T + e
            base_pm[k, s_] = base
            diff_pm[k, s_] = (base + c + th @ G.T) - base
    s_fid = th0 @ J0.T + rng.normal(size=(n_fid, 4))
    return J0, sigma, diff_pm, base_pm, s_fid


def test_template_sensitivity_is_zero_for_a_theta_independent_template():
    J0, sigma, diff_pm, base_pm, s_fid = _linear_model(np.zeros((4, 2)), np.array([0.3, -0.1, 0.2, 0.0]))
    r = m7.template_sensitivity(diff_pm, base_pm, s_fid, sigma, B=50)
    assert r["D"] < 1e-9 and r["D_hi"] < 1e-9 and r["n_boot_ok"] == 50


def test_template_sensitivity_recovers_the_projected_jacobian_in_sigma_units():
    M = np.array([[0.4, -0.2], [0.1, 0.3]])                         # dDelta/dtheta = J0 M lies in the tangent span: Pi (J0 M) = M for any C
    J0 = _linear_model(np.zeros((4, 2)), np.zeros(4))[0]
    _, sigma, diff_pm, base_pm, s_fid = _linear_model(J0 @ M, np.zeros(4))
    r = m7.template_sensitivity(diff_pm, base_pm, s_fid, sigma, B=20, rng=np.random.default_rng(1))
    A = M * sigma[None, :] / sigma[:, None]
    assert np.allclose(r["A"], A, atol=1e-9) and np.isclose(r["D"], np.linalg.norm(A, 2), atol=1e-9)
    assert r["D_lo"] <= r["D"] + 1e-9 and r["D_hi"] >= r["D"] - 1e-9


def test_iterated_template_equals_the_one_step_template_when_the_template_does_not_depend_on_theta():
    x, c = np.array([[1.0, 2.0], [0.5, 1.5]]), np.array([0.2, -0.3])
    r = m7.iterate_template(x, x.copy(), lambda th: np.broadcast_to(c, th.shape), lambda y: y, sigma=[0.1, 0.1])
    assert np.array_equal(r["theta"], x - c) and list(r["n_iter"]) == [2, 2] and r["converged"].all()
    assert np.array_equal(r["history"][1], x - c)                       # theta_ref(1) is the registered one-step ("post") template


def test_iterated_template_reaches_the_fixed_point_and_flags_divergence():
    x, c, G = np.array([[1.0, 2.0]]), np.array([0.2, -0.3]), np.array([[0.3, 0.1], [0.0, 0.2]])
    tf = lambda th: c + th @ G.T
    r = m7.iterate_template(x, x.copy(), tf, lambda y: y, sigma=[1.0, 1.0], tol=1e-10, max_iter=200)
    fp = np.linalg.solve(np.eye(2) + G, (x - c)[0])                      # theta* = x - c - G theta*
    assert r["converged"].all() and np.allclose(r["theta"][0], fp, atol=1e-9)
    bad = m7.iterate_template(x, x.copy(), lambda th: c + 1.5 * th, lambda y: y, sigma=[1.0, 1.0], tol=0.1, max_iter=5)
    assert not bad["converged"].any() and list(bad["n_iter"]) == [5] and bad["history"].shape == (6, 1, 2)
    two = m7.iterate_template(np.vstack([x, x]), np.vstack([x, x]), lambda th: np.where(np.arange(len(th))[:, None] == 0, c, c + 1.5 * th),
                              lambda y: y, sigma=[1.0, 1.0], tol=0.1, max_iter=5)
    assert list(two["n_iter"]) == [2, 5] and list(two["converged"]) == [True, False]
    assert np.array_equal(two["history"][-1][0], two["history"][2][0])  # a stopped row keeps its value
