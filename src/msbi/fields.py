"""Periodic 2-D Gaussian random fields by FFT, consistent with `spectra` (float64).

Conventions: pixel area a = L^2/N^2, delta_k = a * sum_r x(r) e^{-ik.r}, Phat_k = |delta_k|^2 / L^2, E Phat_k = P(k).
Half-plane modes have |delta_k|^2 = P(k) L^2 Exp(1) exactly, so a bin with n_b half-plane lattice modes and
flat P has Phat_b / P ~ Gamma(n_b, 1/n_b). `spectra.make_bins` uses the continuum count N_b, which differs
from the lattice count n_b at low k (few modes); `lattice_counts` / `expected_binned_power` give the exact
finite-grid values. Bins must stay below the Nyquist wavenumber (self-conjugate modes are not Exp(1)).
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    N: int
    L: float

    @property
    def kf(self):
        return 2 * np.pi / self.L

    @property
    def knyq(self):
        return np.pi * self.N / self.L

    @property
    def kmag(self):
        k1 = 2 * np.pi * np.fft.fftfreq(self.N, d=self.L / self.N)
        return np.sqrt(k1[:, None] ** 2 + k1[None, :] ** 2)


def gaussian_field(P, grid, rng, n=1):
    """n zero-mean real fields with power spectrum P(|k|) (callable, P(0) ignored), shape (n, N, N)."""
    N, L = grid.N, grid.L
    amp = np.sqrt(np.asarray(P(grid.kmag), dtype=float) * N**2 / L**2)
    amp[0, 0] = 0.0
    Z = np.fft.fft2(rng.standard_normal((n, N, N)))  # <|Z_k|^2> = N^2
    return np.fft.ifft2(Z * amp).real


def _bin_index(grid, edges):
    k = grid.kmag.ravel()
    idx = np.searchsorted(edges, k, side="right") - 1
    idx[(k <= 0) | (k >= edges[-1]) | (idx < 0)] = -1
    return idx


def _weights(grid, edges):
    """(N^2, nbins) indicator matrix and the full-plane mode count per bin."""
    idx = _bin_index(grid, edges)
    nb = len(edges) - 1
    W = np.zeros((idx.size, nb))
    ok = idx >= 0
    W[np.flatnonzero(ok), idx[ok]] = 1.0
    return W, W.sum(0)


def lattice_counts(grid, edges):
    """Independent (half-plane) lattice modes per bin."""
    return _weights(grid, edges)[1] / 2


def binned_power(maps, grid, edges):
    """Phat_b = mean of Phat_k over the modes in each bin, shape (n, nbins)."""
    N, L = grid.N, grid.L
    maps = np.asarray(maps)
    W, cnt = _weights(grid, edges)
    pk = (L**2 / N**4) * np.abs(np.fft.fft2(maps)) ** 2
    return pk.reshape(len(maps), -1) @ (W / cnt)


def expected_binned_power(P, grid, edges):
    """Exact finite-grid mean and variance (per map) of the binned estimate for spectrum P."""
    W, cnt = _weights(grid, edges)
    pk = np.asarray(P(grid.kmag), dtype=float).ravel()
    return (pk @ W) / cnt, 2 * (pk**2 @ W) / cnt**2


# ---------------------------------------------------------------------------------------------------------
# M2: lognormal fields, Poisson catalogs, and an rfft-based generator that supports common random numbers.
# ---------------------------------------------------------------------------------------------------------
from functools import lru_cache

import scipy.fft as sfft


@lru_cache(maxsize=None)
def _rlayout(N, L):
    """|k| on the rfft2 layout (N, N//2+1) and the weights that turn rfft entries into full-plane / half-plane sums."""
    k1 = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    ky = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)
    kmag = np.sqrt(k1[:, None] ** 2 + ky[None, :] ** 2)
    j = np.arange(N // 2 + 1)
    edge = (j == 0) | (j == N // 2)
    w_full = np.broadcast_to(np.where(edge, 1.0, 2.0), kmag.shape)  # entries with ky > 0 stand for two modes
    w_half = np.broadcast_to(np.where(edge, 0.5, 1.0), kmag.shape)  # independent modes per entry
    return kmag, w_full, w_half


def white_noise_ft(rng, n, grid):
    """rfft2 of n real white-noise maps; reuse it with different spectra for common random numbers."""
    return sfft.rfft2(rng.standard_normal((n, grid.N, grid.N)))


def _amp(P, grid):
    kmag = _rlayout(grid.N, grid.L)[0]
    Pk = np.asarray(P(np.where(kmag > 0, kmag, 1.0)), dtype=float)
    Pk = np.where(kmag > 0, Pk, 0.0)
    return np.sqrt(Pk * grid.N**2 / grid.L**2)


def field_from_ft(Zk, P, grid):
    """Real Gaussian maps with power spectrum P(|k|) from the white-noise transforms Zk, shape (n, N, N)."""
    return sfft.irfft2(Zk * _amp(P, grid), s=(grid.N, grid.N))


def gaussian_variance(P, grid):
    """Pixel variance of a field with spectrum P: (1 / L^2) sum over all lattice modes k != 0 of P(k)."""
    kmag, w_full, _ = _rlayout(grid.N, grid.L)
    Pk = np.where(kmag > 0, np.asarray(P(np.where(kmag > 0, kmag, 1.0)), dtype=float), 0.0)
    return float(np.sum(w_full * Pk) / grid.L**2)


def lognormal_from_gaussian(g, sigma2=None, normalize=True):
    """Per-map normalized lognormal field, 1 + delta = exp(g) / mean(exp(g)), from zero-mean Gaussian maps g (..., N, N).

    Simulator decision of 28 Dec 2026 (m5-fix). The earlier form exp(g - sigma^2/2) used the *ensemble* variance
    sigma^2(theta); because the k = 0 Gaussian mode is zero, mean(ln x) = -sigma^2(theta)/2 exactly for every map, a
    noise-free function of theta (s.d. across maps 3e-8, F1) that real data do not have: an observed overdensity is
    normalized by the map's own mean. Dividing by the empirical mean removes that constraint (sigma2 is accepted for
    backward compatibility and is not used: it cancels in the normalization). `normalize=False` reproduces the pre-fix
    simulator exp(g - sigma^2/2) (needs sigma2); it exists only to rerun the old M4/M5 results as a control (m5-fix F3)."""
    if not normalize:
        return np.exp(np.asarray(g) - sigma2 / 2)
    x = np.exp(np.asarray(g) - np.max(g, axis=(-2, -1), keepdims=True))  # max-shift for stability; cancels below
    return x / x.mean(axis=(-2, -1), keepdims=True)


def lognormal_field(P, grid, rng, n=1):
    return lognormal_from_gaussian(gaussian_field(P, grid, rng, n=n), gaussian_variance(P, grid))


def lognormal_variance(P, grid):
    """Pixel variance of the unit-mean lognormal field: exp(sigma^2) - 1."""
    return float(np.expm1(gaussian_variance(P, grid)))


def poisson_catalog(x, nbar, rng):
    """Pixelized Poisson catalog: counts ~ Poisson(nbar * x) for a unit-mean intensity x (mean count nbar per pixel)."""
    return rng.poisson(nbar * np.asarray(x))


@lru_cache(maxsize=8)
def _weights_r_cached(N, L, edges_bytes):
    edges = np.frombuffer(edges_bytes)
    kmag, _, w_half = _rlayout(N, L)
    k = kmag.ravel()
    idx = np.searchsorted(edges, k, side="right") - 1
    ok = (k > 0) & (k < edges[-1]) & (idx >= 0)
    W = np.zeros((k.size, len(edges) - 1))
    W[np.flatnonzero(ok), idx[ok]] = w_half.ravel()[ok]
    return W / W.sum(0)


def binned_power_r(xk, grid, edges):
    """Binned power from rfft2 transforms xk (n, N, N//2+1); equals `binned_power` on the same maps."""
    N, L = grid.N, grid.L
    pk = (L**2 / N**4) * np.abs(xk) ** 2
    W = _weights_r_cached(N, float(L), np.ascontiguousarray(edges, dtype=float).tobytes())
    return pk.reshape(len(xk), -1) @ W
