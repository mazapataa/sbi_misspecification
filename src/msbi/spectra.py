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


# ---------------------------------------------------------------------------------------------------------
# Grid geometry (CLAUDE.md sec. 3a): lattice mode counts instead of the continuum N_b.
# ---------------------------------------------------------------------------------------------------------
PIXEL = 0.4  # fixed pixel size; area is scanned through N, L = N * PIXEL


@dataclass(frozen=True)
class Lattice:
    """Half-plane lattice modes of an N x N periodic grid with 2 k_f <= |k| < kmax, grouped by distinct |k|.

    `ku` are the distinct |k| = k_f sqrt(n^2), `mu` the number of independent (half-plane) modes at each.
    """
    N: int
    L: float
    kmax: float
    kmin: float
    ku: np.ndarray
    mu: np.ndarray

    def modes(self, kmin=None):
        """Per-mode reference geometry: a `Binning` whose entries are the distinct |k| with weight mu.

        All the `spectra` functions (F, theta_dagger, b_lin, lambda) then become exact per-mode sums. `kmin`
        optionally raises the lower cutoff above 2 k_f (to compare areas over a common k range).
        """
        lo = self.kmin if kmin is None else kmin
        keep = self.ku >= lo * (1 - 1e-9)
        return Binning(self.L, np.array([lo, self.kmax]), self.ku[keep], self.mu[keep].copy())

    def bins(self, nb=NB, min_modes=8):
        """Log-spaced bins over [2 k_f, kmax], merged until each holds at least `min_modes` modes."""
        e = np.geomspace(self.kmin, self.kmax, nb + 1)
        e[0] *= 1 - 1e-9  # the lowest modes sit exactly at the cutoff (2 k_f by default); keep them inside the first bin
        cnt = np.bincount(np.searchsorted(e, self.ku, side="right") - 1, weights=self.mu, minlength=nb)
        keep, acc = [0], 0.0
        for i, c in enumerate(cnt):
            acc += c
            if acc >= min_modes:
                keep.append(i + 1)
                acc = 0.0
        if keep[-1] != nb:  # leftover below the minimum: merge into the last bin
            if len(keep) > 1:
                keep[-1] = nb
            else:
                keep.append(nb)
        edges = e[keep]
        bin_of = np.searchsorted(edges, self.ku, side="right") - 1
        return GridBins(self.N, self.L, edges, self.ku, self.mu, bin_of)


def lattice(N, L, kmax=KMAX_ALL, kmin=None):
    """Half-plane lattice modes with kmin <= |k| < kmax; kmin defaults to 2 k_f (the area-dependent cutoff).
    A common kmin (M2c: 0.49) gives every area the same k content."""
    kf = 2 * np.pi / L
    if kmax >= np.pi * N / L:
        raise ValueError("kmax must lie below the Nyquist wavenumber")
    lo = 2 * kf if kmin is None else float(kmin)
    nmax = int(kmax / kf) + 1
    r = np.arange(-nmax, nmax + 1)
    n2 = (r[:, None] ** 2 + r[None, :] ** 2).ravel()
    k = kf * np.sqrt(n2)
    n2 = n2[(n2 >= 1) & (k >= lo * (1 - 1e-9)) & (k < kmax)]
    counts = np.bincount(n2)
    u = np.flatnonzero(counts)
    return Lattice(N, float(L), float(kmax), lo, kf * np.sqrt(u), counts[u] / 2.0)


@dataclass(frozen=True)
class GridBins:
    """Merged bins of a `Lattice`, with the exact binned model mu_b(theta) = mean over the bin's modes of P_theta."""
    N: int
    L: float
    edges: np.ndarray
    ku: np.ndarray
    mu: np.ndarray
    bin_of: np.ndarray

    @property
    def B(self):
        return len(self.edges) - 1

    @property
    def n(self):
        return np.bincount(self.bin_of, weights=self.mu, minlength=self.B)

    @property
    def kc(self):
        return np.exp(np.bincount(self.bin_of, weights=self.mu * np.log(self.ku), minlength=self.B) / self.n)

    @property
    def M1(self):
        """(U, B) matrix of 1/n_b at the bin of each distinct |k|."""
        M = np.zeros((len(self.ku), self.B))
        M[np.arange(len(self.ku)), self.bin_of] = 1.0 / self.n[self.bin_of]
        return M

    def first(self, j):
        keep = self.bin_of < j
        return GridBins(self.N, self.L, self.edges[: j + 1], self.ku[keep], self.mu[keep], self.bin_of[keep])

    def mean(self, P_u):
        """Lattice mean of P over each bin: the expectation of the binned estimate."""
        return (np.asarray(P_u) * self.mu) @ self.M1

    def var(self, P_u):
        """Variance (per map) of the binned estimate: sum_half P^2 / n_b^2."""
        return ((np.asarray(P_u) ** 2) * self.mu) @ self.M1 / self.n

    def mean_and_grad(self, theta):
        """mu_b(theta) and d mu_b / d theta for P_theta = exp(g . theta); theta has shape (..., 2)."""
        theta = np.asarray(theta, dtype=float)
        g = design(self.ku)
        P = np.exp(theta @ g.T) * self.mu
        M1 = self.M1
        mu = P @ M1
        return mu, np.stack([mu, (P * g[:, 1]) @ M1], axis=-1)

    def sample(self, Pstar_u, rng, size):
        """Exact draws of the binned estimate: sum over modes of P*_k Exp(1) / n_b, shape (size, B)."""
        gam = rng.gamma(self.mu, size=(size, len(self.mu)))
        return (gam * np.asarray(Pstar_u)) @ self.M1


def fit_binned(Phat, gb, iters=60, tol=1e-12, chunk=None):
    """Whittle fit of theta to binned estimates with the exact lattice model (Fisher scoring, vectorised).
    `chunk` fits the rows in blocks of that size (memory: a block needs rows x modes numbers)."""
    P = np.atleast_2d(Phat)
    if chunk is not None and len(P) > chunk:
        return np.concatenate([fit_binned(P[i:i + chunk], gb, iters, tol) for i in range(0, len(P), chunk)])
    th = np.linalg.lstsq(design(gb.kc), np.log(P).T, rcond=None)[0].T
    n = gb.n
    for _ in range(iters):
        mu, d = gb.mean_and_grad(th)
        dl = d / mu[..., None]
        score = np.einsum("b,rb,rbi->ri", n, 1 - P / mu, dl)
        info = np.einsum("b,rbi,rbj->rij", n, dl, dl)
        step = np.linalg.solve(info, score[..., None])[..., 0]
        th = th - step
        if np.abs(step).max() < tol:
            break
    return th


def pseudo_true_binned(mustar, gb):
    """theta_dagger for the binned summary when the estimate's expectation is `mustar` (infinite data)."""
    return fit_binned(np.asarray(mustar)[None], gb)[0]


def binned_info(theta, gb):
    """Fisher information of the binned summary, sum_b n_b dln(mu_b) dln(mu_b)^T, at theta."""
    mu, d = gb.mean_and_grad(theta)
    dl = d / mu[:, None]
    return (dl * gb.n[:, None]).T @ dl


def gof_stat(Phat, theta, gb):
    """Pearson goodness-of-fit statistic sum_b n_b (Phat_b / mu_b(theta) - 1)^2, rows of theta matched to rows of Phat."""
    mu, _ = gb.mean_and_grad(theta)
    return np.sum(gb.n * (np.asarray(Phat) / mu - 1) ** 2, axis=-1)
