"""Binned power spectra of a periodic 2-D Gaussian field: P(k; theta) = A k^-n, theta = (ln A, n).

Analytic side of the testbed (CLAUDE.md sec. 2): exact gamma likelihood of the binned estimate, Whittle
fit, pseudo-true value, Fisher matrix, first-order bias and noncentrality. Everything is float64.
Biases are returned in theta units; divide by `sigma(bins)` for the standardised bias b.
"""
from dataclasses import dataclass

import numpy as np

KMAX_ALL = 5.0
NB = 20
TH0 = np.array([0.0, 2.0])


@dataclass(frozen=True)
class Binning:
    """Log-spaced k bins from 2 k_f to kmax. Nb = independent half-plane modes per bin (continuum count)."""
    L: float
    edges: np.ndarray
    kc: np.ndarray
    Nb: np.ndarray

    @property
    def g(self):
        return design(self.kc)

    def first(self, j):
        """The first j bins (the scale cut k <= edges[j])."""
        return Binning(self.L, self.edges[: j + 1], self.kc[:j], self.Nb[:j])


def design(kc):
    """g = d ln P / d(ln A, n) = (1, -ln k)."""
    kc = np.asarray(kc, dtype=float)
    return np.stack([np.ones_like(kc), -np.log(kc)], axis=-1)


def make_bins(L, kmax=KMAX_ALL, nb=NB):
    kf = 2 * np.pi / L
    e = np.geomspace(2 * kf, kmax, nb + 1)
    kc = np.sqrt(e[1:] * e[:-1])
    Nb = (e[1:] ** 2 - e[:-1] ** 2) * L**2 / (8 * np.pi)
    return Binning(float(L), e, kc, Nb)


def sample_binned(Pstar, Nb, rng, size):
    """Binned estimates Phat_b ~ P*_b Gamma(N_b, 1/N_b), shape (size, nbins)."""
    Pstar, Nb = np.asarray(Pstar), np.asarray(Nb)
    return Pstar * rng.gamma(Nb, 1 / Nb, size=(size, len(Nb)))


def whittle_fit(Phat, Nb, g, iters=30):
    """Whittle maximum-likelihood fit of theta on binned spectra; Newton, vectorised over rows."""
    P = np.atleast_2d(Phat)
    th = np.linalg.lstsq(g, np.log(P).T, rcond=None)[0].T
    for _ in range(iters):
        r = P * np.exp(-(th @ g.T))
        grad = ((1 - r) * Nb) @ g
        H = np.einsum("nb,bi,bj->nij", r * Nb, g, g)
        th = th - np.linalg.solve(H, grad[..., None])[..., 0]
    return th


def fisher(bins):
    g = bins.g
    return (g * bins.Nb[:, None]).T @ g


def sigma(bins):
    """Posterior standard deviation of each parameter, sqrt(diag F^-1)."""
    return np.sqrt(np.diag(np.linalg.inv(fisher(bins))))


def linear_shift(delta, bins):
    """First-order shift F^-1 sum_b N_b g_b delta_b (theta units), delta = ln(P*/P_theta0)."""
    g = bins.g
    return np.linalg.solve(fisher(bins), g.T @ (bins.Nb * delta))


def pseudo_true_shift(delta, bins, iters=50, tol=1e-15):
    """theta_dagger - theta0 = argmin sum_b N_b [ln P_theta,b + P*_b / P_theta,b], by Newton.

    Solved for the offset from theta0, starting at the linear shift, so delta = 0 returns exactly 0.
    """
    g, N = bins.g, bins.Nb
    u = np.exp(delta)
    dth = linear_shift(delta, bins)
    for _ in range(iters):
        r = u * np.exp(-(g @ dth))
        grad = g.T @ (N * (1 - r))
        H = (g * (N * r)[:, None]).T @ g
        step = np.linalg.solve(H, grad)
        dth = dth - step
        if np.abs(step).max() <= tol * max(1.0, np.abs(dth).max()):
            break
    return dth


def residual_shift(delta, dtheta, bins, theta0=TH0):
    """F^-1 sum_b N_b g_b r_b with r = ln P* - ln P_theta_dagger (theta units). Never a bias estimate."""
    g = bins.g
    r = (g @ theta0 + delta) - g @ (theta0 + dtheta)
    return np.linalg.solve(fisher(bins), g.T @ (bins.Nb * r))


def noncentrality(delta, dtheta, bins):
    """Whittle goodness-of-fit noncentrality lambda = sum_b N_b (P*_b / P_theta_dagger,b - 1)^2."""
    return float(np.sum(bins.Nb * (np.exp(delta - bins.g @ dtheta) - 1) ** 2))
