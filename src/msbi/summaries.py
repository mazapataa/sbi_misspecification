"""Summary statistics of a pixelized field, computed from its rfft2 transform: binned power spectrum,
peak counts of the 1-pixel-smoothed field, and the multiscale wavelet l1 norm (difference of Gaussians).

Design choices fixed a priori (not tuned): Gaussian smoothings sigma = 1, 2, 4, 8, 16 pixels; the wavelet bands are
the differences of consecutive smoothings (4 scales), l1_j = mean |band_j|; peaks are the 8-neighbour local maxima of
the sigma = 1 pixel field, counted in height bins whose edges are fixed in units of the *fiducial* field's standard
deviation (`ref_mean`, `ref_std`, from `calibrate_reference`), with an underflow and an overflow bin.
"""
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft
from scipy import ndimage

from msbi import fields


@dataclass(frozen=True)
class SummarySpec:
    edges: np.ndarray                                   # power-spectrum bin edges
    sigmas_pix: tuple = (1.0, 2.0, 4.0, 8.0, 16.0)
    nu_edges: tuple = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    ref_mean: float = 0.0
    ref_std: float = 1.0

    def with_reference(self, mean, std):
        return SummarySpec(self.edges, self.sigmas_pix, self.nu_edges, float(mean), float(std))

    def with_peak_edges(self, edges):
        """Peak-height bin edges as absolute thresholds (quantile binning): mean 0, unit 1."""
        return SummarySpec(self.edges, self.sigmas_pix, tuple(float(e) for e in edges), 0.0, 1.0)


def smooth_bank(xk, grid, sigmas_pix):
    """Gaussian-smoothed maps for each sigma (in pixels), shape (n, N, N) each."""
    kmag = fields._rlayout(grid.N, grid.L)[0]
    kp2 = (kmag * grid.L / grid.N) ** 2
    return [sfft.irfft2(xk * np.exp(-0.5 * s**2 * kp2), s=(grid.N, grid.N)) for s in sigmas_pix]


def power_spectrum(xk, grid, edges):
    return fields.binned_power_r(xk, grid, edges)


def peak_heights(sm):
    """(map index, height) of every 8-neighbour local maximum (periodic)."""
    sm = np.asarray(sm)
    is_peak = sm >= ndimage.maximum_filter(sm, size=(1, 3, 3), mode="wrap")
    return np.nonzero(is_peak)[0], sm[is_peak]


def peak_quantile_edges(xk, grid, spec, probs):
    """Thresholds at the given quantiles of the peak-height distribution of the sigma = 1 pixel field of the maps xk
    (the A1 fiducial): fixed once per field type and N, so that no bin empties when the field's width changes."""
    sm = smooth_bank(xk, grid, spec.sigmas_pix[:1])[0]
    return np.quantile(peak_heights(sm)[1], probs)


def peak_counts(sm, ref_mean, ref_std, nu_edges):
    """Counts of 8-neighbour local maxima (periodic) per height bin nu = (value - ref_mean) / ref_std."""
    sm = np.asarray(sm)
    n = len(sm)
    nb = len(nu_edges) + 1
    i, h = peak_heights(sm)
    nu = (h - ref_mean) / ref_std
    b = np.searchsorted(np.asarray(nu_edges), nu)
    return np.bincount(i * nb + b, minlength=n * nb).reshape(n, nb)


def wavelet_l1(bank):
    """mean |G_j - G_{j+1}| over pixels for consecutive smoothings, shape (n, len(bank) - 1)."""
    return np.stack([np.abs(bank[j] - bank[j + 1]).mean(axis=(1, 2)) for j in range(len(bank) - 1)], axis=1)


def summarize(xk, grid, spec):
    bank = smooth_bank(xk, grid, spec.sigmas_pix)
    return {
        "ps": power_spectrum(xk, grid, spec.edges),
        "peaks": peak_counts(bank[0], spec.ref_mean, spec.ref_std, spec.nu_edges),
        "l1": wavelet_l1(bank),
    }


def calibrate_reference(xk, grid, spec):
    """Pooled mean and std of the sigma = 1 pixel field, from fiducial maps: the fixed unit for the peak heights."""
    sm = smooth_bank(xk, grid, spec.sigmas_pix[:1])[0]
    return float(sm.mean()), float(sm.std())
