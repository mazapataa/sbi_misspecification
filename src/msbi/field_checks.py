"""Field-level checks for WP3 on the testbeds (M7 Part A), each with a Monte Carlo null (never a chi^2 reference, CLAUDE.md sec. 3b).

 * Prior-predictive check: Mahalanobis distance of log(summary) from the prior-predictive mean, with the prior-predictive covariance.
   Null = the same statistic on R prior-drawn simulations (empirical p-value (1 + #{null >= stat}) / (R + 1)); an A1 observation is a
   prior draw, so the rejection rate is alpha by construction and is verified on fresh simulations.
 * Goodness-of-fit (posterior-predictive) check: the linearised GLS statistic r^T C^-1 r with the fitted parameters projected out
   (`evidence.gls_statistic`, the statistic behind the DP1 lambda_beta table), computed with the fiducial covariance and Jacobian of the WP1 run
   and its 20,000-replicate Monte Carlo null (results/gofnull). The null is at the fiducial theta0 (caveat: for lognormal fields the
   non-Gaussianity depends on theta; the dependence is measured by scripts/build_field_nulls.py and reported).
"""
import numpy as np

from msbi import evidence, geometry, io


def mahalanobis(logS, mean, Cinv):
    r = np.asarray(logS) - mean
    return np.einsum("ni,ij,nj->n", r, Cinv, r)


class PriorPredictiveCheck:
    def __init__(self, null_logS):
        null_logS = np.asarray(null_logS, dtype=float)
        self.mean = null_logS.mean(0)
        self.Cinv = np.linalg.inv(np.atleast_2d(np.cov(null_logS, rowvar=False)))
        self.null = np.sort(mahalanobis(null_logS, self.mean, self.Cinv))

    def stat(self, logS):
        return mahalanobis(logS, self.mean, self.Cinv)

    def pvalue(self, logS):
        t = self.stat(logS)
        return (1 + len(self.null) - np.searchsorted(self.null, t, side="left")) / (len(self.null) + 1)


class GofCheck:
    """GLS goodness-of-fit check for one summary of a WP1 cell; `null` = fiducial replicates of the raw summary (R, d)."""

    def __init__(self, s_fid, s_pm, h, null):
        keep, J, Cinv = geometry._prepare(s_fid, s_pm, np.asarray(h, float), np.arange(len(s_fid)))
        self.keep, self.mu0, self.Q = keep, s_fid.mean(0)[keep], evidence.gls_quadratic_form(J, Cinv)
        self.null = np.sort(evidence.gls_statistic(np.asarray(null)[:, keep], self.mu0, self.Q))

    def stat(self, S):
        return evidence.gls_statistic(np.asarray(S)[:, self.keep], self.mu0, self.Q)

    def pvalue(self, S):
        t = self.stat(S)
        return (1 + len(self.null) - np.searchsorted(self.null, t, side="left")) / (len(self.null) + 1)


def gof_check_from_runs(root, experiment, field, N, summary):
    """GofCheck from the cached WP1 run (fid and +-h settings) and its cached Monte Carlo null (results/gofnull)."""
    run = next(r for r in (io.load_run(d) for d in io.list_runs(root, experiment)) if (r.config["field"], r.config["N"]) == (field, N))
    null = next(r for r in (io.load_run(d) for d in io.list_runs(root, "gofnull")) if r.config["base_experiment"] == experiment
                and (r.config["field"], r.config["N"]) == (field, N))
    at = {n: i for i, n in enumerate(run.meta["settings"])}
    a = run.arrays[summary]
    s_pm = np.stack([np.stack([a[at[f"p{i}-"]], a[at[f"p{i}+"]]]) for i in range(2)])
    return GofCheck(a[at["fid"]], s_pm, run.config["h"], null.arrays[f"null_{summary}"])


class PearsonGofCheck:
    """The model-based GoF rule of CLAUDE.md sec. 3c for the PS summary: diagonal Pearson statistic with a Whittle fit (`checks.null_statistics`) at
    the full range, Monte Carlo null from the cached 20,000 fiducial replicates. Calibrated for Gaussian fields at every theta (measured);
    NOT for lognormal fields away from theta0 (the non-Gaussianity changes with theta)."""

    def __init__(self, gb, null_ps):
        from msbi import checks
        self.gb, self.null = gb, np.sort(checks.null_statistics(null_ps, gb)[:, -1])

    def pvalue(self, ps):
        from msbi import checks
        t = checks.null_statistics(ps, self.gb)[:, -1]
        return (1 + len(self.null) - np.searchsorted(self.null, t, side="left")) / (len(self.null) + 1)
