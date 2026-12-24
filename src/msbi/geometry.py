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


# ---------------------------------------------------------------------------------------------------------
# M2: geometry of a vector summary s (linear Gaussian approximation), analytic and simulated.
# ---------------------------------------------------------------------------------------------------------
METRICS = ("b0", "b1", "lam", "gamma2", "gamma2_M")


@dataclass(frozen=True)
class LinearGeometry:
    b: np.ndarray            # first-order standardised bias Pi Delta / sigma
    absorbed: np.ndarray     # Pi Delta (theta units)
    sigma: np.ndarray        # sqrt(diag (J^T C^-1 J)^-1)
    lam: float               # Delta_perp^T C^-1 Delta_perp (C is the covariance of one map's summary, so n is inside)
    gamma2: float
    gamma2_M: float
    d_eff: int

    def metrics(self):
        return np.array([*self.b, self.lam, self.gamma2, self.gamma2_M])


def hartlap_inverse(C, n):
    """Hartlap-corrected inverse of a covariance estimated from n simulations: (n - d - 2)/(n - 1) C^-1."""
    d = C.shape[0]
    return (n - d - 2) / (n - 1) * np.linalg.inv(C)


def linear_geometry(J, Cinv, Delta):
    """Pi, absorbed shift, lambda, gamma^2 and gamma^2_M for tangent J (d, p), inverse covariance and shift Delta (d,)."""
    F = J.T @ Cinv @ J
    Finv = np.linalg.inv(F)
    absorbed = Finv @ (J.T @ Cinv @ Delta)
    sigma = np.sqrt(np.diag(Finv))
    b = absorbed / sigma
    perp = Delta - J @ absorbed
    lam = float(perp @ Cinv @ perp)
    if float(np.max(np.abs(b))) < 1e-12:
        g2 = g2M = float("nan")
    else:
        g2 = lam / float(np.max(b**2))
        g2M = lam / float(absorbed @ F @ absorbed)
    return LinearGeometry(b, absorbed, sigma, lam, g2, g2M, J.shape[0])


def _prepare(s_fid, s_pm, h, idx):
    """Columns with variance, the central-difference J (common random numbers) and the Hartlap inverse covariance."""
    sf = s_fid[idx]
    keep = sf.std(axis=0) > 1e-12 * np.maximum(1.0, np.abs(sf.mean(axis=0)))
    J = np.stack([(s_pm[i, 1][idx].mean(0) - s_pm[i, 0][idx].mean(0)) / (2 * h[i]) for i in range(len(h))], axis=1)[keep]
    C = np.atleast_2d(np.cov(sf[:, keep], rowvar=False))
    return keep, J, hartlap_inverse(C, len(sf))


def _estimate(prep, s_fid, s_alt, idx):
    keep, J, Cinv = prep
    out = {}
    for name, sa in s_alt.items():
        Delta = (sa[idx] - s_fid[idx]).mean(0)[keep]
        try:
            out[name] = linear_geometry(J, Cinv, Delta)
        except np.linalg.LinAlgError:
            out[name] = LinearGeometry(np.full(J.shape[1], np.nan), np.full(J.shape[1], np.nan), np.full(J.shape[1], np.nan),
                                       np.nan, np.nan, np.nan, int(keep.sum()))
    return out


def estimate_geometry(s_fid, s_pm, h, s_alt):
    """Simulated geometry of a summary: J by central differences with common random numbers, C from the fiducial
    simulations (Hartlap-corrected), Delta = mean paired difference to each alternative.

    s_fid (n, d); s_pm (p, 2, n, d) = summaries at theta0 -+ h_i e_i with the same seeds; s_alt {name: (n, d)}.
    """
    idx = np.arange(len(s_fid))
    return _estimate(_prepare(s_fid, s_pm, np.asarray(h, float), idx), s_fid, s_alt, idx)


def bootstrap_geometry(s_fid, s_pm, h, s_alt, B, rng):
    """Bootstrap over simulations (seeds resampled jointly, keeping the pairing): {name: (B, len(METRICS))}."""
    n = len(s_fid)
    h = np.asarray(h, float)
    out = {k: np.full((B, len(METRICS)), np.nan) for k in s_alt}
    for r in range(B):
        idx = rng.integers(0, n, n)
        try:
            est = _estimate(_prepare(s_fid, s_pm, h, idx), s_fid, s_alt, idx)
        except np.linalg.LinAlgError:
            continue
        for k, g in est.items():
            out[k][r] = g.metrics()
    return out


def analytic_ps_geometry(gb, profile, theta0=spectra.TH0):
    """Linear geometry of the binned power-spectrum summary on a Gaussian field: exact C = diag(var_b), J from the
    binned model, Delta = mean P*_b - mean P_b. No Hartlap correction (the covariance is exact)."""
    g = spectra.design(gb.ku)
    P0 = np.exp(g @ theta0)
    Pstar = P0 * np.exp(profile(gb.ku))
    _, J = gb.mean_and_grad(theta0)
    return linear_geometry(J, np.diag(1 / gb.var(P0)), gb.mean(Pstar) - gb.mean(P0))


def lattice_table(Ns, names, m=1.0, pixel=spectra.PIXEL, kmax=spectra.KMAX_ALL, kmin=None):
    """Per-mode analytic reference on the fixed-pixel grids: one row per (N, profile). `kmin` (default 2 k_f of each
    area) can be set to a common value to compare areas over the same k range."""
    import pandas as pd
    from msbi import discrepancy

    rows = []
    for N in Ns:
        L = N * pixel
        modes = spectra.lattice(N, L, kmax).modes(kmin)
        for name in names:
            prof = discrepancy.make_o1(L, kmax, "S5", m, bins=modes) if name == "O1" else discrepancy.get(name, m)
            d = analyze(prof, modes)
            nr, _ = template_error(d)
            rows.append(dict(N=N, L=L, profile=name, b_lnA=d.b_exact[0], b_n=d.b_exact[1], blin_lnA=d.b_lin[0], blin_n=d.b_lin[1],
                             lam=d.lam, gamma2=d.gamma2, gamma2_M=d.gamma2_M, template_rel=nr))
    return pd.DataFrame(rows)


def perp_direction(J, Cinv, Delta):
    """Delta_perp = (I - J Pi) Delta: the part of a shift that no parameter change can mimic."""
    return Delta - J @ linear_geometry(J, Cinv, Delta).absorbed
