"""Absorbed/detectable split of a discrepancy (analytic version, Gaussian-field testbed).

Summary s = ln Phat_b with C^-1 = diag(N_b) to leading order, so Pi = F^-1 g^T diag(N_b) (CLAUDE.md sec. 2).
All b are standardised (units of sigma_k); `gamma2` follows the pilot: lambda / max_k b_k^2 with the exact b.
"""
from dataclasses import dataclass

import numpy as np

from msbi import spectra


@dataclass(frozen=True)
class Decomposition:
    sigma: np.ndarray
    delta: np.ndarray
    dtheta: np.ndarray       # theta_dagger - theta0
    absorbed: np.ndarray     # Pi Delta (theta units)
    delta_perp: np.ndarray   # (I - J Pi) Delta
    b_exact: np.ndarray
    b_lin: np.ndarray
    b_res: np.ndarray        # residual-propagated; equals b_lin - b_exact exactly
    lam: float               # Whittle noncentrality at theta_dagger
    lam_lin: float           # first-order version, sum_b N_b Delta_perp,b^2
    gamma2: float            # lam / max_k b_k^2 (pilot definition; the 130/280 thresholds refer to it)
    gamma2_M: float          # lam / (dtheta^T F dtheta), Fisher-norm version; <= gamma2


def projector(bins):
    """Pi = (J^T C^-1 J)^-1 J^T C^-1 with J = g, C^-1 = diag(N_b); shape (2, nbins)."""
    g = bins.g
    return np.linalg.solve(spectra.fisher(bins), g.T * bins.Nb)


def gamma2(lam, b):
    """lambda / max_k b_k^2; NaN when the bias vanishes (|b| < 1e-12), where the ratio is 0/0."""
    bmax = float(np.max(np.abs(b)))
    return float("nan") if bmax < 1e-12 else float(lam) / bmax**2


def gamma2_fisher(lam, dtheta, bins, b):
    """gamma^2_M = lambda / (dtheta^T F dtheta): parameterisation-invariant; NaN when |b| < 1e-12."""
    if float(np.max(np.abs(b))) < 1e-12:
        return float("nan")
    return float(lam) / float(dtheta @ spectra.fisher(bins) @ dtheta)


def analyze(profile, bins, theta0=spectra.TH0):
    delta = np.asarray(profile(bins.kc), dtype=float)
    sig = spectra.sigma(bins)
    dth = spectra.pseudo_true_shift(delta, bins)
    absorbed = projector(bins) @ delta
    perp = delta - bins.g @ absorbed
    b_exact = dth / sig
    lam = spectra.noncentrality(delta, dth, bins)
    gamma2_M = gamma2_fisher(lam, dth, bins, b_exact)
    return Decomposition(
        sigma=sig, delta=delta, dtheta=dth, absorbed=absorbed, delta_perp=perp,
        b_exact=b_exact, b_lin=absorbed / sig, b_res=spectra.residual_shift(delta, dth, bins, theta0) / sig,
        lam=lam, lam_lin=float(np.sum(bins.Nb * perp**2)), gamma2=gamma2(lam, b_exact), gamma2_M=gamma2_M,
    )


def template_error(dec):
    """(norm-relative error, per-component relative error) of b_lin against the exact b."""
    err = dec.b_lin - dec.b_exact
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.linalg.norm(err) / np.linalg.norm(dec.b_exact), np.abs(err) / np.abs(dec.b_exact)


def table(names, Ls, m=1.0):
    """One row per (profile, L): standardised biases, lambda, gamma^2 and the template error."""
    import pandas as pd
    from msbi import discrepancy

    rows = []
    for L in Ls:
        bins = spectra.make_bins(L)
        for name in names:
            d = analyze(discrepancy.get(name, m), bins)
            norm_rel, _ = template_error(d)
            rows.append(dict(L=L, profile=name, b_lnA=d.b_exact[0], b_n=d.b_exact[1], blin_lnA=d.b_lin[0], blin_n=d.b_lin[1],
                             bres_lnA=d.b_res[0], bres_n=d.b_res[1], lam=d.lam, gamma2=d.gamma2, gamma2_M=d.gamma2_M, template_rel=norm_rel))
    return pd.DataFrame(rows)
