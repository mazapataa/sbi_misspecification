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
