"""M4c: a likelihood ladder for estimator (a) of the influence map, on the lattice-binned power spectrum of a Gaussian field.

Summary s = binned P-hat (variable 'raw') or ln P-hat ('log', what the NPEs use). Rungs:
  L0       s ~ N(m(theta), C0), C0 fixed at theta0 (diagonal; the true covariance at theta0)
  L1       s ~ N(m(theta), C(theta)), C(theta) = diag(mu_b(theta)^2 / n_b)   (raw only; in log variables the gamma variance is theta-independent)
  L2       the per-bin gamma likelihood, P-hat_b ~ Gamma(n_b, mu_b(theta)/n_b)
  L2-merged  L2 with bins merged to at least 32 modes
The posterior at the noise-free observation s_ref is sampled by importance sampling from a wide Gaussian (exactly the posterior of the rung, flat
prior); estimator (a) is the weighted Cov(theta, s) C0^-1 from forward simulations at those samples. References for the predicted bias I . Delta:
(i) the rung's linear projection b_ref = F^-1 J^T C0^-1 Delta; (ii) the exact derivative of the exact posterior mean (finite differences of the
importance-weighted mean, common samples); (iii) the per-mode lattice b_lin (theta units).
"""
import numpy as np
from scipy.special import digamma, gammaln, polygamma

from msbi import discrepancy, geometry, spectra


class Rung:
    def __init__(self, N, variable, rung, min_modes=8):
        self.variable, self.rung = variable, rung
        L = N * spectra.PIXEL
        self.lat = spectra.lattice(N, L)
        self.gb = self.lat.bins(min_modes=32 if rung == "L2m" else min_modes)
        gb, th0 = self.gb, spectra.TH0
        self.n = gb.n
        self.mu0, dmu = gb.mean_and_grad(th0)
        self.J = dmu if variable == "raw" else dmu / self.mu0[:, None]
        self.C0 = self.mu0**2 / self.n if variable == "raw" else polygamma(1, self.n)
        self.F = self.J.T @ (self.J / self.C0[:, None])
        self.shift = 0.0 if variable == "raw" else digamma(self.n) - np.log(self.n)
        self.s_ref = self.mu0 if variable == "raw" else np.log(self.mu0) + self.shift

    def mean(self, theta):                     # E[s] under the model (up to the constant shift in log variables)
        mu, _ = self.gb.mean_and_grad(theta)
        return mu if self.variable == "raw" else np.log(mu) + self.shift

    def loglik(self, theta, s):
        """log L(s | theta) for samples theta (n, 2) and an observation s (B,) (up to constants that do not depend on theta)."""
        mu, _ = self.gb.mean_and_grad(theta)
        n = self.n
        if self.rung in ("L2", "L2m"):
            if self.variable == "raw":
                return ((n - 1) * np.log(s) - s * n / mu - n * np.log(mu / n) - gammaln(n)).sum(-1)
            return ((n * s - np.exp(s) * n / mu - n * np.log(mu / n) - gammaln(n))).sum(-1)       # density of x = ln P-hat
        m = self.mean(theta)
        if self.rung == "L1":
            v = mu**2 / n
            return (-0.5 * (s - m) ** 2 / v - 0.5 * np.log(v)).sum(-1)
        return (-0.5 * (s - m) ** 2 / self.C0).sum(-1)

    def forward(self, theta, rng):
        mu, _ = self.gb.mean_and_grad(theta)
        n = self.n
        if self.rung in ("L2", "L2m"):
            g = rng.gamma(n, mu / n)
            return g if self.variable == "raw" else np.log(g)
        if self.rung == "L1":
            return mu + np.sqrt(mu**2 / n) * rng.standard_normal(mu.shape)
        return self.mean(theta) + np.sqrt(self.C0) * rng.standard_normal(mu.shape)


def template(rung, profile, amp):
    gb = rung.gb
    P0 = np.exp(spectra.design(gb.ku) @ spectra.TH0)
    prof = discrepancy.get(profile, amp)
    mu_star = gb.mean(P0 * np.exp(prof(gb.ku)))
    return (mu_star - rung.mu0) if rung.variable == "raw" else (np.log(mu_star) - np.log(rung.mu0))


def run_rung(N, variable, rung_name, profiles=("S1", "S2", "S4", "S5"), amp=1.0, n_fwd=80000, seed=0):
    r = Rung(N, variable, rung_name)
    rng = np.random.default_rng(seed)
    cov_prop = 4.0 * np.linalg.inv(r.F)
    th = rng.multivariate_normal(spectra.TH0, cov_prop, n_fwd)
    logq = -0.5 * np.einsum("ni,ij,nj->n", th - spectra.TH0, np.linalg.inv(cov_prop), th - spectra.TH0)

    def weights(s):
        lw = r.loglik(th, s) - logq
        w = np.exp(lw - lw.max())
        return w / w.sum()

    w0 = weights(r.s_ref)
    s_f = r.forward(th, rng)
    tb, sb = w0 @ th, w0 @ s_f
    Ia = ((w0[:, None] * (th - tb)).T @ (s_f - sb)) / r.C0                    # weighted Cov(theta, s) C0^-1  (C0 diagonal)
    h = 0.05 * np.sqrt(r.C0)
    Iex = np.stack([(weights(r.s_ref + h[j] * np.eye(len(h))[j]) @ th - weights(r.s_ref - h[j] * np.eye(len(h))[j]) @ th) / (2 * h[j]) for j in range(len(h))], axis=1)
    modes = r.lat.modes()
    rows = []
    for p in profiles:
        D = template(r, p, amp)
        b_a, b_ref, b_ex = Ia @ D, np.linalg.solve(r.F, r.J.T @ (D / r.C0)), Iex @ D
        b_pm = geometry.analyze(discrepancy.get(p, amp), modes).absorbed
        rel = lambda x, y: float(np.linalg.norm(x - y) / np.linalg.norm(y))
        rows.append(dict(N=N, variable=variable, rung=rung_name, bins=r.gb.B, min_n=float(r.n.min()), profile=p, amp=amp, n_fwd=n_fwd, seed=seed, ess=float(1 / (w0**2).sum()),
                         err_vs_linear_projection=rel(b_a, b_ref), err_vs_exact_derivative=rel(b_a, b_ex), err_vs_per_mode_blin=rel(b_a, b_pm),
                         exact_derivative_vs_linear=rel(b_ex, b_ref)))
    return rows
