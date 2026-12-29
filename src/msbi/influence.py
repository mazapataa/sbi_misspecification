"""Amortized influence maps and the information-matched baselines (WP2, M4).

For a posterior mean E_q[theta | x], the influence map is I = dE_q[theta | x] / dx (p x d). The first-order bias of a
discrepancy with template Delta (mean paired difference between an alternative and the training simulator) is I . Delta.
Estimator (a): I = Cov_q(theta, x(theta)) C^-1 from forward simulations at posterior samples (exact for a Gaussian
likelihood; Yantovski-Barth et al. 2026, Sec. 2). Estimator (b): central finite differences of the posterior mean.
Baselines with the same K runs: the direct posterior shift and the Fisher formula F^-1 J^T C^-1 Delta.
"""
import numpy as np


def influence_covariance(theta, x, Cinv):
    """Estimator (a): Cov(theta, x) C^-1 from posterior samples theta (n, p) and forward simulations x (n, d) at them."""
    tc, xc = theta - theta.mean(0), x - x.mean(0)
    return (tc.T @ xc / (len(theta) - 1)) @ Cinv


def influence_jacobian(mean_fn, x0, h):
    """Estimator (b): d mean_fn / dx at x0 by central differences with per-coordinate steps h; mean_fn maps (d,) to (p,)."""
    d = len(x0)
    cols = []
    for j in range(d):
        e = np.zeros(d)
        e[j] = h[j]
        cols.append((mean_fn(x0 + e) - mean_fn(x0 - e)) / (2 * h[j]))
    return np.stack(cols, axis=1)


def fisher_prediction(J, Cinv, delta):
    """Baseline (ii): F^-1 J^T C^-1 Delta, the linearised absorbed shift (theta units)."""
    return np.linalg.solve(J.T @ Cinv @ J, J.T @ Cinv @ delta)


def fit_residual(d, J, Cinv):
    """r = (I - J Pi) d: the part of an observed deviation d that no parameter change can mimic."""
    return d - J @ fisher_prediction(J, Cinv, d)


def template(x_alt, x_fid, K):
    """Mean paired difference of the first K runs (alternative and training simulator, common seeds)."""
    return (np.asarray(x_alt[:K]) - np.asarray(x_fid[:K])).mean(0)


def direct_shift(mean_fn, x_alt, x_fid, K):
    """Baseline (i): pass the same K paired runs through the posterior mean; mean_fn maps (n, d) to (n, p)."""
    return (mean_fn(np.asarray(x_alt[:K])) - mean_fn(np.asarray(x_fid[:K]))).mean(0)


def band_contributions(I, delta, bands):
    """Contribution of each scale band (index arrays into the summary) to the predicted bias: shape (n_bands, p)."""
    return np.stack([I[:, b] @ delta[b] for b in bands])


def validity_flag(I_r, bhat, floor, frac=0.25):
    """First-order-validity flag: |I . r_obs| > max(frac |bhat|, floor) for any parameter; `floor` is the noise level of
    |I . r| measured on A1 realizations. I . r equals the template's second-order error (CLAUDE.md sec. 3)."""
    return bool(np.any(np.abs(I_r) > np.maximum(frac * np.abs(bhat), floor)))


def relative_error(bhat, btrue):
    """||bhat - btrue|| / ||btrue|| per case (rows), in sigma units."""
    return np.linalg.norm(np.asarray(bhat) - np.asarray(btrue), axis=-1) / np.linalg.norm(np.asarray(btrue), axis=-1)


def sign_agreement(bhat, btrue, min_abs=0.1):
    """Fraction of components with |truth| >= min_abs whose predicted sign equals the true sign."""
    bhat, btrue = np.asarray(bhat), np.asarray(btrue)
    m = np.abs(btrue) >= min_abs
    return float(np.mean(np.sign(bhat[m]) == np.sign(btrue[m]))) if m.any() else float("nan")


def whitened_map_difference(Ia, Ib, Cinv):
    """Map disagreement in the whitened norm ||(Ia - Ib) C^{1/2}||_F / ||Ib C^{1/2}||_F (m5-fix D3). Maps are (p, d); Cinv is the
    (Hartlap) inverse covariance of the summary. Summary directions that no template excites (tiny variance) get weight sqrt(variance),
    which the plain Frobenius norm ignores; the ratio is unchanged by a scalar rescaling of C."""
    w, V = np.linalg.eigh(np.linalg.inv(Cinv))
    half = V * np.sqrt(np.clip(w, 0, None)) @ V.T
    return float(np.linalg.norm((Ia - Ib) @ half) / np.linalg.norm(Ib @ half))
