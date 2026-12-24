"""Goodness-of-fit checks on the binned power spectrum: rejection rates and the pilot's scale-cut study."""
import numpy as np
import pandas as pd
from scipy import stats

from msbi import spectra


def _spectra_u(gb, profile):
    P0 = np.exp(spectra.design(gb.ku) @ spectra.TH0)
    return P0, P0 if profile is None else P0 * np.exp(profile(gb.ku))


def gof_rejection_rates(gb, profile, R, rng, alpha=0.05, jmin=3):
    """Rejection rate of the chi^2(j - 2) goodness-of-fit test at each scale cut j = jmin..B, for data drawn exactly
    from the spectrum P* = P_theta0 exp(profile) (profile None = A1, no discrepancy)."""
    _, Pstar = _spectra_u(gb, profile)
    Phat = gb.sample(Pstar, rng, R)
    rates = []
    for j in range(jmin, gb.B + 1):
        gj = gb.first(j)
        th = spectra.fit_binned(Phat[:, :j], gj)
        stat = spectra.gof_stat(Phat[:, :j], th, gj)
        rates.append(np.mean(stat > stats.chi2.ppf(1 - alpha, j - 2)))
    return np.array(rates)


def scale_cut_study(gb, profiles, R=400, seed=1, jmin=3, b_tol=0.3, alpha=0.05):
    """Pilot's label-free scale-cut rule against the oracle cut, on the exact lattice binned model.

    Per profile: the oracle k_max (largest cut with max |b| <= b_tol at every smaller cut), the median k_max chosen by
    the rule (one cut below the first rejection), P(selected cut has max |b| > b_tol), and gamma^2 at the full range.
    """
    rng = np.random.default_rng(seed)
    P0, _ = _spectra_u(gb, None)
    js = np.arange(jmin, gb.B + 1)
    rows = []
    for name, fn in profiles.items():
        _, Pstar = _spectra_u(gb, fn)
        mustar = gb.mean(Pstar)
        Phat = gb.sample(Pstar, rng, R)
        maxb, lam, rej = [], [], []
        for j in js:
            gj = gb.first(j)
            tdag = spectra.pseudo_true_binned(mustar[:j], gj)
            sig = np.sqrt(np.diag(np.linalg.inv(spectra.binned_info(spectra.TH0, gj))))
            maxb.append(np.abs((tdag - spectra.TH0) / sig).max())
            mu_t, _ = gj.mean_and_grad(tdag)
            lam.append(np.sum(gj.n * (mustar[:j] / mu_t - 1) ** 2))
            th = spectra.fit_binned(Phat[:, :j], gj)
            rej.append(spectra.gof_stat(Phat[:, :j], th, gj) > stats.chi2.ppf(1 - alpha, j - 2))
        maxb, lam, rej = np.array(maxb), np.array(lam), np.stack(rej, axis=1)
        allok = np.cumprod(maxb <= b_tol).astype(bool)
        oracle = gb.edges[js[np.where(allok)[0].max()]] if allok.any() else np.nan
        first = np.where(rej.any(1), rej.argmax(1), rej.shape[1])
        si = np.clip(first - 1, 0, None)
        rows.append(dict(profile=name, kmax_oracle=oracle, kmax_rule_med=float(np.median(gb.edges[js[si]])),
                         P_bias_gt_0p3=float(np.mean(maxb[si] > b_tol)),
                         gamma2=float(lam[-1] / maxb[-1] ** 2) if maxb[-1] > 1e-6 else float("nan")))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------
# Monte Carlo null for the goodness-of-fit statistic (replaces chi^2(j - 2); decision of 24 Dec 2026)
# ---------------------------------------------------------------------------------------------------------
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def null_statistics(Phat, gb, jmin=3, chunk=2000, tol=1e-9):
    """GoF statistic sum_b n_b (Phat_b / mu_b(theta_hat) - 1)^2 at every scale cut j = jmin..B, for each row of binned
    estimates `Phat` (R, B), with the same Whittle fit as the data analysis. Shape (R, B - jmin + 1)."""
    Phat = np.asarray(Phat)
    cuts = [(j, gb.first(j)) for j in range(jmin, gb.B + 1)]
    out = np.empty((len(Phat), len(cuts)))
    for c in range(0, len(Phat), chunk):
        P = Phat[c:c + chunk]
        for k, (j, gj) in enumerate(cuts):
            out[c:c + chunk, k] = spectra.gof_stat(P[:, :j], spectra.fit_binned(P[:, :j], gj, tol=tol), gj)
    return out


def critical_values(stats_null, alpha=0.05):
    """The (1 - alpha) quantile of the null statistic at each scale cut."""
    return np.quantile(stats_null, 1 - alpha, axis=0)


def rejection_rates(stats_new, crit):
    return np.mean(np.asarray(stats_new) > crit, axis=0)
