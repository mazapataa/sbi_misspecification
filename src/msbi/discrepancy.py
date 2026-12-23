"""Development discrepancy profiles delta_lnP(k) = ln(P*/P_theta0), as functions of k, in a registry.

S1-S4: high-k suppression 1 - f S2(k/kb); S5: localised bump; D1: pure tilt (absorbed by construction);
D3: orthogonal to the model at a given k_max (detectable by construction; unrelated to WP3's D3 regime);
A1: none. `get(name, m)` multiplies the profile's base amplitude by m (AMPLITUDE_MULTIPLIERS).
The sealed held-out family is deliberately NOT implemented here (CLAUDE.md rule 6).
"""
import numpy as np

AMPLITUDE_MULTIPLIERS = (0.25, 0.5, 1.0, 1.5, 2.0)


def S2(k, kb, p=2):
    x = (k / kb) ** p
    return x / (1 + x)


def _suppression(f, kb, p=2):
    return lambda k, m=1.0: np.log(1 - m * f * S2(k, kb, p))


def _s5(k, m=1.0):
    return np.log(1 + m * 0.05 * np.exp(-0.5 * (np.log(k) / 0.3) ** 2))


def _d1(k, m=1.0):
    return -m * 0.02 * np.log(k)


def _a1(k, m=1.0):
    return 0 * np.asarray(k, dtype=float)


def make_d3(L, kmax, base="S5", m=1.0):
    """`base` with its (1, ln k) component removed over the bins with k_c <= kmax at area L.

    The coefficients are fixed by that binning, so the profile is orthogonal to the tangent space
    (in the N_b-weighted metric) for those bins only: that is the "given k_max".
    """
    from msbi.spectra import design, make_bins

    b = make_bins(L)
    j = int(np.sum(b.kc <= kmax))
    bj = b.first(j)
    d = REGISTRY[base](bj.kc, m)
    g = bj.g
    c = np.linalg.solve((g * bj.Nb[:, None]).T @ g, g.T @ (bj.Nb * d))
    return lambda k: REGISTRY[base](k, m) - design(k) @ c


REGISTRY = {
    "S1": _suppression(0.10, 1.0),
    "S2": _suppression(0.15, 0.5),
    "S3": _suppression(0.05, 2.0),
    "S4": _suppression(0.20, 3.0, p=4),
    "S5": _s5,
    "D1": _d1,
    "D3": lambda k, m=1.0: make_d3(1000, 5.0, "S5", m)(k),
    "A1": _a1,
}


def get(name, m=1.0):
    """Profile `name` with base amplitude times m, as a function of k."""
    fn = REGISTRY[name]
    return lambda k: fn(k, m)
